"""P37 development sweep. Reuse two frozen graphs across readout experiments."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

import ncn
from benchmarks import ncn_benchmark as bench
from benchmarks.adaptive_split import DATASETS, load_dataset
from benchmarks.ncn_audit import prediction_metrics
from benchmarks.ncn_guarded_benchmark import replication_split
from benchmarks.ncn_recursive_benchmark import verify_metrics


BUDGETS = (80, 160, 320, 640)


def designs(model, images):
    """Get a flat graph's standardized sketch, unit pixels and frozen responses."""
    if model["variant"] != "flat_graph_prototype":
        raise ValueError("Expected a flat prototype graph")
    base = ncn.scaffold(images, dict(model, sketch_strength=1.))
    chart = ncn.prototype_chart(images, model["pixel_mean"])
    columns = [ncn.crossing(chart @ node["a"], chart @ node["d"]) / node["scale"]
               for node in model["nodes"]]
    return base, chart[:, 1:], torch.cat([base[:, :1], *columns], 1)


def candidates(base, pixels, h):
    for strength in (0., .125, .25, .5, 1.):
        yield f"sketch_{strength:g}", torch.cat((base[:, :1], base[:, 1:]*strength, h[:, 1:]), 1)
    for strength in (1, 2, 4, 8):
        yield f"pixels_{strength}", torch.cat((h, pixels*strength), 1)
        yield f"ridge_{strength}", torch.cat((h[:, :1], pixels*strength), 1)


@torch.inference_mode()
def experiment(out):
    archive = json.loads((bench.OUT / "scaffold/results.json").read_text(encoding="utf8"))
    prior = {(r["dataset"], r["seed"], r["labels"]): r["metrics"] for r in archive["runs"]}
    records = []
    for name in DATASETS:
        train = load_dataset(name)
        pools, held = replication_split(train.targets.numpy(), bench.pools(train.targets))
        evaluation = train.data[held].cuda().float()/255
        labels = train.targets[held].cuda()
        truth = F.one_hot(labels, 10).double()
        for count in BUDGETS:
            for seed, pool in enumerate(pools, 10):
                ids = pool.ravel()[:count]
                x, y = train.data[ids].cuda().float()/255, train.targets[ids].cuda()
                target = F.one_hot(y, 10).double()
                for grow in (0, 1):
                    model, _ = ncn.fit(x, y, seed, "flat_graph_prototype", sketch_strength=grow)
                    features = designs(model, torch.cat((x, evaluation)))
                    metrics = {}
                    for key, design in candidates(*features):
                        if grow and key.startswith("ridge"):
                            continue
                        weights, _, _ = ncn.readout(design[:count], target)
                        scores = design[count:] @ weights
                        metrics[key] = prediction_metrics(scores, truth, labels)
                        if key == f"sketch_{grow}":
                            torch.testing.assert_close(weights, model["weights"])
                            if count in (80, 640):
                                verify_metrics(metrics[key], prior[name, seed, count]["flat" if grow else "bare"])
                    records.append(dict(dataset=name, labels=count, seed=seed, grow=grow,
                                        live=len(model["nodes"]), metrics=metrics))
            print(name, count, "complete", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(dict(runs=records), indent=1)+"\n", encoding="utf8")
    return records


def summarize(records):
    for grow in (0, 1):
        rows = [r for r in records if r["grow"] == grow]
        print("Growth strength", grow, "Fashion then MNIST, 80/160/320/640")
        for mode in rows[0]["metrics"]:
            values = []
            for dataset in DATASETS:
                for count in BUDGETS:
                    group = [r["metrics"][mode] for r in rows if r["dataset"] == dataset and r["labels"] == count]
                    values.append(mean(100*m["correct"]/m["total"] for m in group))
            print(f"{mode:14}", " ".join(f"{v:5.2f}" for v in values), f"mean {mean(values):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=bench.ROOT / "scratch/ncn_readout")
    summarize(experiment(parser.parse_args().out))
