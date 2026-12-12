"""P36. Evaluate training-only strength selection against the frozen P36 controls."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

import ncn
from ncn.core import cosine_batch
from benchmarks.adaptive_split import DATASETS, MANIFEST, SEEDS, load_dataset, partition
from benchmarks.ncn_admission import digest
from benchmarks.ncn_audit import prediction_metrics
from benchmarks.ncn_benchmark import ROOT


MODES = ("full", "zero", "adaptive", "shuffled", "random", "centroids")


def centroids(x, y, seed, strength):
    # Use the same base and normalization as a zero-round flat graph.
    model, _ = ncn.fit(x, y, seed, "flat_graph_prototype", max_births=0,
                       sketch_strength=strength)
    target = F.one_hot(y, 10).double()
    chart = ncn.prototype_chart(x, model["pixel_mean"])
    directions = F.normalize(chart[:, 1:].T @ target, dim=0)
    a, d, h, scale = cosine_batch(chart, directions)
    model["nodes"] = [dict(id=j, parents=[], a=a[:, j:j+1], d=d[:, j:j+1], scale=scale[j])
                      for j in range(h.shape[1])]
    design = torch.cat((ncn.scaffold(x, model), h), 1)
    model["weights"], _, _ = ncn.readout(design, target)
    return model, {}


def build(mode, x, y, seed):
    if mode == "adaptive":
        return ncn.fit_adaptive(x, y, seed)
    budget_strength = {80: 0., 640: 1.}[len(y)]
    if mode == "centroids":
        return centroids(x, y, seed, budget_strength)
    variant, strength = {
        "full": ("flat_graph_prototype", 1.),
        "zero": ("flat_graph_prototype", 0.),
        "shuffled": ("flat_shuffled_prototype", budget_strength),
        "random": ("flat_random_direction", budget_strength),
    }[mode]
    return ncn.fit(x, y, seed, variant, sketch_strength=strength)


@torch.inference_mode()
def experiment(out):
    manifest = MANIFEST.read_text(encoding="utf8")
    splits = json.loads(manifest)
    datasets = {name: load_dataset(name) for name in DATASETS}
    for name, data in datasets.items():
        if partition(data.targets) != splits[name]:
            raise ValueError(f"{name} indices differ from the frozen manifest")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    # Initialize CUDA and warm up the linear algebra kernels without dataset images.
    dummy = torch.rand(80, 28, 28, device="cuda", generator=torch.Generator(device="cuda").manual_seed(1))
    build("adaptive", dummy, torch.arange(80, device="cuda") % 10, 0)
    for name, data in datasets.items():
        held = splits[name]["evaluation"]
        evaluation = data.data[held].cuda().float() / 255
        labels = data.targets[held].cuda()
        truth = F.one_hot(labels, 10).double()
        for seed in SEEDS:
            for count in (80, 640):
                ids = splits[name]["training"][str(seed)][:count]
                x, y = data.data[ids].cuda().float() / 255, data.targets[ids].cuda()
                for mode in MODES:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    before = torch.cuda.memory_allocated()
                    start = time.perf_counter()
                    model, trace = build(mode, x, y, seed)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    extra = (torch.cuda.max_memory_allocated() - before) / 2**20
                    scores = ncn.scores(model, evaluation)
                    pred_hash = digest(scores.argmax(1).cpu().numpy())
                    row = dict(dataset=name, seed=seed, labels=count, mode=mode,
                               train_hash=digest(ids), prediction_hash=pred_hash,
                               strength=model.get("sketch_strength", 1.), live=len(model["nodes"]),
                               fit_seconds=elapsed, extra_mib=extra,
                               **prediction_metrics(scores, truth, labels))
                    if mode == "adaptive":
                        row["fold_errors"] = trace["fold_errors"]
                        if seed == SEEDS.start:
                            path = out / f"{name}_{count}.pt"
                            torch.save(model, path)
                            saved = torch.load(path, map_location="cpu", weights_only=True)
                            replay = ncn.scores(saved, evaluation.cpu()).argmax(1)
                            if digest(replay.numpy()) != pred_hash:
                                raise ValueError("Checkpoint CPU replay mismatch")
                            row["checkpoint"] = path.name
                    records.append(row)
                    del model, scores, trace
            print(name, seed, "complete", flush=True)
    report = dict(gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  indices_sha256=hashlib.sha256(manifest.encode()).hexdigest(), runs=records)
    (out / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf8")
    print(len(records), "full-data fits", flush=True)


@torch.inference_mode()
def replay_budget(out):
    """Confirm the public budget policy and export CPU-replayable seed-30 graphs."""
    from benchmarks.verify_adaptive import verify

    rows = verify(out)
    splits = json.loads(MANIFEST.read_text(encoding="utf8"))
    for name in DATASETS:
        data = load_dataset(name)
        if partition(data.targets) != splits[name]:
            raise ValueError("Dataset differs from P36 manifest")
        evaluation = data.data[splits[name]["evaluation"]].float() / 255
        for seed in SEEDS:
            for count, mode in ((80, "zero"), (640, "full")):
                ids = splits[name]["training"][str(seed)][:count]
                model, _ = ncn.fit_budgeted(data.data[ids].cuda().float() / 255,
                                            data.targets[ids].cuda(), seed)
                expected = rows[name, count, seed, mode]["prediction_hash"]
                prediction = ncn.scores(model, evaluation.cuda()).argmax(1)
                if digest(prediction.cpu().numpy()) != expected:
                    raise ValueError("Budget policy differs from fixed-strength baseline")
                if seed == SEEDS.start:
                    path = out / f"budget_{name}_{count}.pt"
                    torch.save(model, path)
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    if digest(ncn.scores(saved, evaluation).argmax(1).numpy()) != expected:
                        raise ValueError("Budget checkpoint CPU replay mismatch")
    print("Matched 32 budget fits and 4 CPU checkpoint replays")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "scratch/ncn_adaptive")
    parser.add_argument("--replay-budget", action="store_true",
                        help="Check the budget rule against an existing run and save its checkpoints")
    args = parser.parse_args()
    if args.replay_budget:
        replay_budget(args.out)
    else:
        experiment(args.out)
