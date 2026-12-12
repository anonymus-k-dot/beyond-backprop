"""P35 development diagnostic on the previously evaluated P31 replication pools."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F
from torchvision.datasets import FashionMNIST, MNIST

import ncn
from benchmarks import ncn_benchmark as bench
from benchmarks.ncn_admission import digest
from benchmarks.ncn_audit import prediction_metrics
from benchmarks.ncn_guarded_benchmark import replication_split
from benchmarks.ncn_recursive_benchmark import verify_metrics


def grow_without_sketch(reference, images, targets, seed):
    """Disable the direct random features while retaining the same proposal stream."""
    generator = torch.Generator(device=images.device).manual_seed(seed)

    def noise(rows, cols):
        return torch.randn(rows, cols, device=images.device, dtype=torch.float64,
                           generator=generator) / rows**0.5

    projection = reference["projection"]
    torch.testing.assert_close(noise(*projection.shape), projection, atol=0, rtol=0)
    # Keep the 32 empty columns so the existing pruning offsets remain valid.
    model = dict(reference, nodes=[], projection=torch.zeros_like(projection),
                 mean=torch.zeros_like(reference["mean"]))
    chart = ncn.prototype_chart(images, model["pixel_mean"])
    return ncn.construct(model, ncn.scaffold(images, model), targets, noise, seed,
                         pixels_base=chart)[0]


def centroid_scores(model, images, targets, evaluation):
    """One positive cosine feature per class, with training-only normalization."""
    train = ncn.prototype_chart(images, model["pixel_mean"])[:, 1:]
    test = ncn.prototype_chart(evaluation, model["pixel_mean"])[:, 1:]
    directions = F.normalize(train.T @ targets, dim=0)
    features = (train @ directions).relu()
    scale = ncn.rms(features)
    design = torch.cat((ncn.scaffold(images, model), features / scale), 1)
    weights, _, _ = ncn.readout(design, targets)
    held = torch.cat((ncn.scaffold(evaluation, model), (test @ directions).relu() / scale), 1)
    return held @ weights


@torch.inference_mode()
def experiment():
    archive = json.loads((bench.OUT / "recursive/results.json").read_text(encoding="utf8"))
    rows = {(r["dataset"], r["labels"], r["seed"]): r for r in archive["runs"]
            if r["split"] == "replication" and r["mode"] == "flat_graph_prototype"}
    records = []
    for name, dataset in (("fashion", FashionMNIST), ("mnist", MNIST)):
        train = dataset(bench.ROOT / "data", train=True, download=False)
        pools, held = replication_split(train.targets.numpy(), bench.pools(train.targets))
        if digest(held) != archive["manifests"][name]["replication"]:
            raise ValueError("P32 evaluation indices changed")
        evaluation = train.data[held].cuda().float() / 255
        labels = train.targets[held].cuda()
        truth = F.one_hot(labels, 10).double()
        for count in (80, 640):
            group = []
            for seed, pool in enumerate(pools, start=10):
                saved = rows[name, count, seed]
                ids = pool[:count // 10].flatten()
                if digest(ids) != saved["train_hash"]:
                    raise ValueError("P32 training indices changed")
                x, y = train.data[ids].cuda().float() / 255, train.targets[ids].cuda()
                targets = F.one_hot(y, 10).double()
                flat, _ = ncn.fit(x, y, seed, "flat_graph_prototype")
                bare = grow_without_sketch(flat, x, targets, seed)
                scores = dict(flat=ncn.scores(flat, evaluation),
                              bare=ncn.scores(bare, evaluation),
                              centroids_sketch=centroid_scores(flat, x, targets, evaluation),
                              centroids=centroid_scores(bare, x, targets, evaluation))
                metrics = {k: prediction_metrics(v, truth, labels) for k, v in scores.items()}
                verify_metrics(metrics["flat"], saved["final"])
                if digest(scores["flat"].argmax(1).cpu().numpy()) != saved["prediction_hash"]:
                    raise ValueError("P32 class predictions changed")
                group.append(metrics)
                records.append(dict(dataset=name, labels=count, seed=seed, metrics=metrics,
                                    flat_units=len(flat["nodes"]), bare_units=len(bare["nodes"])))
            for mode in group[0]:
                acc = mean(100 * m[mode]["correct"] / m[mode]["total"] for m in group)
                error = mean(m[mode]["test_error"] for m in group)
                wins = sum(m[mode]["correct"] > m["flat"]["correct"] for m in group)
                print(name, count, mode, f"{acc:.2f}% error={error:.5f} wins_vs_flat={wins}/8")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=bench.ROOT / "scratch/ncn_scaffold")
    out = parser.parse_args().out
    runs = experiment()
    out.mkdir(parents=True, exist_ok=True)
    report = dict(split="replication", gpu=torch.cuda.get_device_name(),
                  torch_version=str(torch.__version__), runs=runs)
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
