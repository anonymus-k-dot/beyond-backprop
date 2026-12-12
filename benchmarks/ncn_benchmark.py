"""Run the low-label image benchmark and NCN ablations. All fitting uses the GPU."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.datasets import FashionMNIST, MNIST

from patches import crossed_patches as cp
import ncn


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ncn"
BUDGETS = (1, 2, 4, 8, 16, 32, 64)
MAIN = ("ncn", "raw", "independent", "cnn")
FASHION_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"


def data(name):
    ds = FashionMNIST if name == "fashion" else MNIST
    if ds is FashionMNIST:
        ds.mirrors = [FASHION_URL]
    return [ds(ROOT / "data", train=training, download=True) for training in (True, False)]


def pools(labels):
    rng = np.random.default_rng(14015)
    columns = [rng.permutation(np.flatnonzero(labels.numpy() == c))[:5120] for c in range(10)]
    return np.stack(columns, 1).reshape(5, 1024, 10)


def cnn():
    return nn.Sequential(nn.Unflatten(1, (1, 28)), nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
                         nn.MaxPool2d(2), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(32*7*7, 10))


def fit(mode, x, y, seed):
    if mode == "cnn":
        torch.manual_seed(seed)
        net = cnn().to(x.device)
        opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01)
        gen = torch.Generator(device=x.device).manual_seed(seed)
        for step in range(200):
            idx = torch.randperm(len(y), generator=gen, device=x.device)[:64]
            opt.param_groups[0]["lr"] = .001 * (1 + math.cos(math.pi * step / 199)) / 2
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(net(x[idx]), y[idx]).backward()
            opt.step()
        return dict(weights=net.state_dict()), {}
    if mode in ("raw", "independent"):
        with torch.inference_mode():
            templates = cp.sample_templates(x, y, seed)
            raw, ind = cp.extract(x, templates, independent=mode=="independent")
            h = cp.channels(raw if mode=="raw" else ind, mode)
            return dict(templates=templates, head=cp.fit_head(h, y)), {}
    return ncn.fit(x, y, seed, mode)


@torch.inference_mode()
def predict(mode, model, x):
    if mode == "cnn":
        net = cnn().to(x.device).eval()
        net.load_state_dict(model["weights"])
    result = []
    for b in x.split(512):
        if mode == "cnn":
            p = net(b).argmax(1)
        elif mode in ("raw", "independent"):
            raw, ind = cp.extract(b, model["templates"], independent=mode=="independent")
            p = cp.classify(model["head"], cp.channels(raw if mode=="raw" else ind, mode))
        else:
            p = ncn.scores(model, b).argmax(1)
        result.append(p)
    return torch.cat(result)


def run_one(mode, train, test, idx, seed, save):
    x = train.data[idx].cuda().float() / 255
    y = train.targets[idx].cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model, stats = fit(mode, x, y, seed)
    torch.cuda.synchronize()
    record = dict(mode=mode, seed=seed, per_class=len(y)//10,
                  fit_seconds=time.perf_counter()-start, fit_peak_mib=torch.cuda.max_memory_allocated()/2**20,
                  train_index_sha256=hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(), **stats)
    record["train_correct"] = int((predict(mode, model, x) == y).sum())
    te = test.data.cuda().float() / 255
    pred = predict(mode, model, te).cpu()
    record["test_correct"] = int((pred == test.targets).sum())
    record["test_total"] = len(pred)
    record["prediction_sha256"] = hashlib.sha256(pred.numpy().astype("uint8").tobytes()).hexdigest()
    if save:
        torch.save(dict(mode=mode, model=model), save)
    return record


def jobs(name):
    for seed in range(5 if name == "fashion" else 3):
        for b in BUDGETS if name=="fashion" else (8, 64):
            modes = list(MAIN) if name=="fashion" else ["ncn", "cnn"]
            if seed < 3 and b in (8, 64):
                modes.extend(k for k in ncn.VARIANTS if k not in ("ncn", "fixed_width"))
            for mode in modes:
                yield seed, b, mode
    if name == "fashion":
        for b in (256, 1024):
            yield 0, b, "ncn"


def experiment(out):
    if not torch.cuda.is_available():
        raise RuntimeError("Training benchmark requires CUDA")
    out.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(40, 28, 28, device="cuda")
    labels = torch.arange(10, device="cuda").repeat(4)
    for mode in MAIN:
        fit(mode, dummy, labels, 123)
    del dummy, labels
    for name in ("fashion", "mnist"):
        train, test = data(name)
        indices = pools(train.targets)
        records = []
        current = None
        for seed, b, mode in jobs(name):
            if seed != current:
                print(name, "pool", seed, flush=True)
                current = seed
            save = out / f"{name}_{mode}.pt" if name=="fashion" and b==64 and seed==0 and mode in MAIN else None
            records.append(run_one(mode, train, test, indices[seed, :b].flatten(), seed, save))
        report = dict(dataset=name, gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                      gpu_capacity_bytes=torch.cuda.get_device_properties(0).total_memory,
                      allocation="PyTorch peak tensor allocation during fit including training tensors",
                      pool_seed=14015, runs=records)
        try:
            import psutil
            report["process_peak_working_set_bytes"] = getattr(psutil.Process().memory_info(), "peak_wset", None)
        except ImportError:
            pass
        (out / f"{name}.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf8")
        print(name, len(records), "fits complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    experiment(p.parse_args().out)
