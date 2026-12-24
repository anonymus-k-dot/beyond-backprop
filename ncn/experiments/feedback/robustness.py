"""Exploratory delayed anchoring and repeated seeds on validation blocks."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import blocks, stats, validate
from .diagnose import OUT, measure, save, study
from ncn.src.delayed import DelayedRotation

ARMS = ("current", "anchor", "frozen", "delayed")
SEEDS = (0, 10000, 20000)


@torch.inference_mode()
def run(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    baseline = stats.read(folder / "validation.csv", blocks.COUNTS, validate.METHODS)
    rows = []
    for name in blocks.COUNTS:
        for i, seed, pixels, labels, ids, held in blocks.pools(name):
            test, truth = pixels[held].float()/255, labels[held]
            for n in study.p1.BUDGETS:
                x, y = pixels[ids[:n]].float()/255, labels[ids[:n]]
                for offset in SEEDS:
                    s = seed + offset
                    for method in ARMS:
                        if offset == 0 and method != "delayed":
                            for cap in (32, 128):
                                ref = baseline.table[name, i, n, method, cap]
                                rows.append({key: ref[key] for key in ("dataset", "block", "labels", "seed",
                                             "method", "cap", "hits", "total", "prediction_hash")})
                            continue
                        rule = DelayedRotation(s, "cpu") if method == "delayed" else validate.make_rule(method, s, y)
                        for point in measure(x, y, test, truth, s, method, rule=rule):
                            if point["cap"] in (32, 128):
                                rows.append(dict(dataset=name, block=i, labels=n, seed=s, method=method,
                                                 cap=point["cap"], hits=point["hits"], total=point["total"],
                                                 prediction_hash=point["prediction_hash"]))
        print(name, "complete", flush=True)
    save(folder, "seeds.csv", rows)


def summarize(folder):
    with (folder / "seeds.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    table = {(r["dataset"], int(r["block"]), int(r["labels"]), r["method"], int(r["cap"]), int(r["seed"])): r
             for r in rows}
    study.require(len(table) == len(rows) == 1440, "Incomplete seed study")
    reference = stats.read(folder / "validation.csv", blocks.COUNTS, validate.METHODS)
    pooled = {}
    for j, (name, size) in enumerate(blocks.COUNTS.items()):
        for i in range(size):
            seeds = [874000 + j * 100 + i + o for o in SEEDS]
            for n in study.p1.BUDGETS:
                for s in seeds:
                    study.require(table[name, i, n, "current", 32, s]["prediction_hash"] ==
                                  table[name, i, n, "delayed", 32, s]["prediction_hash"], "Early mismatch")
                for cap in (32, 128):
                    for method in ARMS:
                        batch = [table[name, i, n, method, cap, s] for s in seeds]
                        if method != "delayed":
                            old = reference.table[name, i, n, method, cap]
                            study.require(all(str(old[k]) == batch[0][k] for k in batch[0]), "Reused rows differ")
                        acc = [100 * int(r["hits"]) / int(r["total"]) for r in batch]
                        pooled[name, i, n, method, cap] = {"accuracy": np.mean(acc), **dict(zip(SEEDS, acc))}
    summary = stats.Study(pooled, blocks.COUNTS)
    for method in ARMS:
        print(method, "32", round(summary.mean(method, cap=32), 4), "128", round(summary.mean(method), 4),
              "individual seeds", [round(summary.mean(method, off), 4) for off in SEEDS])
    for a, b in (("anchor", "current"), ("anchor", "frozen"), ("frozen", "current"),
                 ("delayed", "current"), ("delayed", "anchor"), ("delayed", "frozen")):
        print(a, "minus", b, stats.interval(summary.difference(a, b)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run:
        run(args.folder)
    summarize(args.folder)
