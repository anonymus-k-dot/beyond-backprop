"""P38–39. Compare direct pixel readouts with matched NCN and external baselines."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.datasets import KMNIST

import ncn
from ncn.hybrid import refit_pixels
from benchmarks import ncn_benchmark as bench
from benchmarks.adaptive_split import DATASETS, MANIFEST, partition
from benchmarks.ncn_admission import digest, reserve
from benchmarks.ncn_readout import BUDGETS


EXTERNAL = ("cnn", "independent")
GRAPH = ("full", "zero", "pixels", "hybrid", "shuffled")


def dataset_split(name):
    dataset = KMNIST if name == "kmnist" else DATASETS[name]
    train = dataset(bench.ROOT / "data", train=True, download=False)
    pools = bench.pools(train.targets)
    if name == "kmnist":
        test = dataset(bench.ROOT / "data", train=False, download=False)
        training = {str(i): ids.tolist() for i, ids in enumerate(pools[0, :512].reshape(8, 640), 40)}
        held = np.arange(len(test.targets))
        source = "official-test"
    else:
        frozen = json.loads(MANIFEST.read_text(encoding="utf8"))[name]
        if partition(train.targets) != frozen:
            raise ValueError("P36 split differs")
        training = frozen["training"]
        used = np.concatenate([pools.ravel(), reserve(train.targets.numpy(), pools)])
        held = np.setdiff1d(np.arange(len(train.targets)), used)
        if len(held) != 6300 or np.intersect1d(held, used).size:
            raise ValueError("Unexpected P39 evaluation rows")
        test, source = train, "training-complement"
    indices = np.array(list(training.values()))
    if indices.shape != (8, 640) or np.unique(indices).size != indices.size:
        raise ValueError("Expected disjoint training pools")
    split = dict(training=training, evaluation=held.tolist(), source=source,
                 class_counts=test.targets[held].bincount(minlength=10).tolist())
    return train, test, split


def build(mode, x, y, seed):
    if mode in EXTERNAL:
        return bench.fit(mode, x, y, seed)[0]
    if mode == "hybrid":
        return ncn.fit_hybrid(x, y, seed)[0]
    if mode == "pixels":
        return ncn.fit_hybrid(x, y, seed, max_births=0)[0]
    if mode == "shuffled":
        graph, _ = ncn.fit(x, y, seed, "flat_shuffled_prototype", sketch_strength=0.)
        return refit_pixels(graph, x, y)
    return ncn.fit(x, y, seed, "flat_graph_prototype", sketch_strength={"full": 1., "zero": 0.}[mode])[0]


def measure(mode, train, ids, seed, evaluation, truth, checkpoint):
    x, y = train.data[ids].cuda().float()/255, train.targets[ids].cuda()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    start = time.perf_counter()
    model = build(mode, x, y, seed)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    extra = (torch.cuda.max_memory_allocated()-before) / 2**20
    row = dict(mode=mode, seed=seed, labels=len(y), train_hash=digest(ids),
               fit_seconds=elapsed, extra_mib=extra)
    if mode in EXTERNAL:
        pred = bench.predict(mode, model, evaluation)
    else:
        scores = ncn.scores(model, evaluation)
        pred = scores.argmax(1)
        row["test_error"] = float((scores-F.one_hot(truth, 10)).square().sum(1).mean())
        row["live"] = len(model["nodes"])
    correct = pred == truth
    row.update(correct=int(correct.sum()), total=len(truth),
               class_correct=truth[correct].bincount(minlength=10).tolist(),
               prediction_hash=digest(pred.cpu().numpy()))
    if checkpoint:
        torch.save(model, checkpoint)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        replay = ncn.scores(saved, evaluation.cpu()).argmax(1)
        if digest(replay.numpy()) != row["prediction_hash"]:
            raise ValueError("CPU checkpoint replay mismatch")
        row["checkpoint"] = checkpoint.name
    return row


def experiment(out, names):
    out.mkdir(parents=True, exist_ok=True)
    data = {name: dataset_split(name) for name in names}
    for name, (_, _, split) in data.items():
        (out / f"{name}_indices.json").write_text(json.dumps(split)+"\n", encoding="utf8")
    warm = torch.rand(80, 28, 28, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
    for mode in (*GRAPH, *EXTERNAL):
        build(mode, warm, torch.arange(80, device="cuda") % 10, 0)
    for name, (train, test, split) in data.items():
        held = split["evaluation"]
        evaluation = test.data[held].cuda().float()/255
        truth = test.targets[held].cuda()
        records = []
        for i, (seed, pool) in enumerate(split["training"].items()):
            for count in BUDGETS:
                endpoint = count in (80, 640)
                for mode in GRAPH + (EXTERNAL if endpoint else ()):
                    save = i == 0 and mode == "hybrid" and endpoint
                    checkpoint = out / f"{name}_{count}.pt" if save else None
                    records.append(measure(mode, train, pool[:count], int(seed), evaluation, truth, checkpoint))
            print(name, seed, "complete", flush=True)
        report = dict(dataset=name, gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                      evaluation_hash=digest(held), runs=records)
        (out / f"{name}.json").write_text(json.dumps(report, indent=1)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=bench.ROOT / "scratch/ncn_hybrid")
    parser.add_argument("--datasets", nargs="+", choices=(*DATASETS, "kmnist"),
                        default=(*DATASETS, "kmnist"))
    args = parser.parse_args()
    experiment(args.out, args.datasets)
