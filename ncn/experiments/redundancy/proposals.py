"""Exploratory slot replacements on the already inspected fresh blocks."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import run
from .analyze import paired


@torch.inference_mode()
def experiment(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with (folder / "runs.csv").open(newline="") as f:
        refs = {(r["dataset"], int(r["block"]), int(r["labels"]), r["method"], int(r["width"])): r
                for r in csv.DictReader(f) if r["sample"] == "fresh"}
    records = []
    for index, name in enumerate(run.p1.DATASETS):
        train, test = run.p1.images(name), run.p1.images(name, train=False)
        for group, i, seed, ids, held in run.partitions(index, name, train, test):
            if group != "fresh":
                continue
            evaluation, truth = test.data[held].float() / 255, test.targets[held]
            for n in run.p1.BUDGETS:
                x, y = train.data[ids[:n]].float() / 255, train.targets[ids[:n]]
                for method in ("ncn", "shuffled", *run.REPLACEMENTS):
                    audit = []
                    fit = run.train_features(x, y, seed, method, audit=audit)
                    results = list(run.evaluate(fit, y, evaluation, truth))
                    base = method if method == "shuffled" else "ncn"
                    ref = refs[name, i, n, base, 32]
                    run.require(results[1]["prefix_hash"] == ref["prefix_hash"], "Initial features differ")
                    if method == base:
                        for point in results:
                            ref = refs[name, i, n, base, point["width"]]
                            run.require(point["prediction_hash"] == ref["prediction_hash"], "Replay mismatch")
                    for k, row in enumerate(results[2:]):
                        data = np.array(audit[k*32:(k+1)*32]).mean(axis=0)
                        records.append(dict(dataset=name, block=i, labels=n, method=method,
                                            width=row["width"], hits=row["hits"], total=row["total"],
                                            held_r=row["held_r"], first10_r=data[0], last2_r=data[1],
                                            first10_stability=data[2], last2_stability=data[3],
                                            first10_wins=data[4], alternative_wins=data[5],
                                            prediction_hash=row["prediction_hash"]))
        print(name, "complete", flush=True)
    with (folder / "proposals.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def summarize(folder):
    with (folder / "proposals.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    data = {(r["dataset"], int(r["block"]), int(r["labels"]), r["method"], int(r["width"])): r
            for r in records}
    run.require(len(data) == len(records) == 1080, "Incomplete proposal study")

    def scores(m):
        return np.array([[[int(data[name, i, n, m, 128]["hits"]) * 100 / 720
                           for n in run.p1.BUDGETS] for i in range(run.FRESH)] for name in run.p1.DATASETS])

    for method in ("ncn", "shuffled", *run.REPLACEMENTS):
        rows = [r for r in records if r["method"] == method]
        print(method, f"accuracy={scores(method).mean():.4f}%", "gap and interval:",
              [round(v, 4) for v in paired(scores(method) - scores("ncn"))])
        for field in ("held_r", "first10_r", "last2_r", "first10_stability", "last2_stability",
                      "first10_wins", "alternative_wins"):
            print(f"  {field}={np.mean([float(r[field]) for r in rows]):.5f}")
    print("Replacing two class slots minus replacing both contrast slots:",
          paired(scores("swap_two_classes") - scores("swap_contrasts")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=run.RESULTS)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run:
        experiment(args.folder)
    summarize(args.folder)
