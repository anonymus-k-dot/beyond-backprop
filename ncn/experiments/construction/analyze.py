"""Recompute paired comparisons without loading images or training models."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .run import CAPS, METHODS, OUT, file_hash, p1, require, sources, splits


def load(folder=OUT):
    path = folder / "runs.csv"
    meta = json.loads((folder / "manifest.json").read_text())
    require(meta["sources"] == sources(), "Source or development records changed")
    require(file_hash(path) == meta["runs_sha256"], "Run records changed")
    require(meta["replay_matches"] == 480, "Missing reference checks")
    rows = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            for k in ("block", "labels", "seed", "cap", "births", "live", "hits", "train_hits", "total"):
                row[k] = int(row[k])
            for k in ("error", "objective", "participation", "nearest", "late", "high", "fit_ms"):
                if row[k] != "":
                    row[k] = float(row[k])
                    require(math.isfinite(row[k]), k)
            key = tuple(row[k] for k in ("sample", "dataset", "block", "labels", "method", "track", "cap"))
            require(key not in rows and 0 <= row["live"] <= row["births"] <= row["cap"], "Inventory")
            require(0 <= row["hits"] <= row["total"] and 0 <= row["train_hits"] <= row["labels"], "Hits")
            require(row["total"] == (400 if key[0] == "fresh" else 1280), "Wrong sample size")
            if row["track"] == "fixed":
                require(row["live"] == row["cap"] == 128 and 0 <= row["late"] <= 1 and 0 <= row["high"] <= 1,
                        "Equal-width check failed")
            row["accuracy"] = 100 * row["hits"] / row["total"]
            row["train"] = 100 * row["train_hits"] / row["labels"]
            rows[key] = row

    for sample in ("fresh", "replay"):
        for name, count in counts(sample).items():
            for i, item in enumerate(meta["data"][sample + "/" + name]["blocks"]):
                require(i < count, "Extra blocks")
                for n in p1.BUDGETS:
                    prefix = sample, name, i, n
                    for method in METHODS if sample == "fresh" else METHODS[:2]:
                        prev = None
                        for cap in CAPS:
                            current = rows[prefix + (method, "normal", cap)]
                            require(current["seed"] == item["seed"], "Unpaired seed")
                            if prev:
                                require(current["objective"] <= prev["objective"] + 1e-9, "Loss increased")
                                if prev["births"] < prev["cap"]:
                                    require(prev["prediction_hash"] == current["prediction_hash"], "Restarted")
                            prev = current
                    if sample == "fresh":
                        for method in METHODS[:2]:
                            require(rows[prefix + (method, "fixed", 128)]["seed"] == item["seed"], "Seed")
                        for a, b in (("rotated", "late_mispaired"), ("original", "switch")):
                            require(rows[prefix + (a, "normal", 32)]["prediction_hash"] ==
                                    rows[prefix + (b, "normal", 32)]["prediction_hash"], "Branch mismatch")
    require(len(rows) == 3000, "Missing records")
    return rows


def counts(sample):
    return splits.COUNTS if sample == "fresh" else dict.fromkeys(p1.DATASETS, p1.BLOCKS)


def values(rows, method, field="accuracy", cap=128, track="normal", sample="fresh"):
    """One block-by-budget array per dataset. Each dataset gets the same weight."""
    return [np.array([[rows[sample, name, i, n, method, track, cap][field] for n in p1.BUDGETS]
                      for i in range(size)]) for name, size in counts(sample).items()]


def mean(rows, method, *args, **kwargs):
    return float(np.mean([a.mean() for a in values(rows, method, *args, **kwargs)]))


def paired(rows, a, b, *args, **kwargs):
    groups = [x - y for x, y in zip(values(rows, a, *args, **kwargs), values(rows, b, *args, **kwargs))]
    rng = np.random.default_rng(9151)
    draws = []
    for group in groups:
        ids = rng.integers(len(group), size=(20000, len(group)))
        draws.append(group.mean(axis=1)[ids].mean(axis=1))
    low, high = np.quantile(np.mean(draws, axis=0), [.025, .975])
    return float(np.mean([a.mean() for a in groups])), float(low), float(high)


def decisions(rows):
    drop, lower, _ = paired(rows, "original", "rotated", "late", track="fixed")
    distinct = (drop >= .05 and lower > 0 and
                mean(rows, "rotated", "high", track="fixed") < mean(rows, "original", "high", track="fixed") and
                mean(rows, "rotated", "participation", track="fixed") >
                mean(rows, "original", "participation", track="fixed"))
    delta, low, _ = paired(rows, "rotated", "original")
    datasets = [float((x - y).mean()) for x, y in zip(values(rows, "rotated"), values(rows, "original"))]
    accuracy = (delta >= .5 and low > 0 and min(datasets) >= -.5 and
                paired(rows, "rotated", "original", "error")[0] <= 0 and
                paired(rows, "rotated", "original", cap=32)[0] >= -.5)
    assignment = paired(rows, "rotated", "mispaired")[1] > 0
    feedback = assignment and all(paired(rows, "rotated", m)[1] > 0 for m in ("frozen", "late_mispaired"))
    return dict(distinct=distinct, accuracy=accuracy, assignment=assignment, feedback=feedback)


def interval(nums):
    effect, lo, hi = nums
    return f"{effect:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def report(rows):
    lines = ["# Construction study measurements", "",
             "Equal dataset weights. Accuracies are percentages. Intervals are paired 95% block bootstrap intervals.",
             "", "## Fresh images with stopping and pruning", "",
             "| Rule | 16 | 32 | 64 | 128 | Score error at 128 | Live | Training % | Median fit ms |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        curve = " | ".join(f"{mean(rows, method, cap=cap):.2f}" for cap in CAPS)
        ms = np.median(np.concatenate(values(rows, method, "fit_ms")))
        lines.append(f"| {method} | {curve} | {mean(rows, method, 'error'):.4f} | "
                     f"{mean(rows, method, 'live'):.2f} | {mean(rows, method, 'train'):.2f} | {ms:.1f} |")
    lines.extend(["", "### Rotation minus control in percentage points", "",
                  "| Control | Cap 32 | Cap 128 | 128 wins / ties / losses |", "|---|---:|---:|---:|"])
    for method in METHODS:
        if method == "rotated":
            continue
        delta = np.concatenate(values(rows, "rotated")) - np.concatenate(values(rows, method))
        lines.append(f"| {method} | {interval(paired(rows, 'rotated', method, cap=32))} | "
                     f"{interval(paired(rows, 'rotated', method))} | "
                     f"{(delta > 0).sum()} / {(delta == 0).sum()} / {(delta < 0).sum()} |")
    lines.extend(["", "## Equal width on fresh images", "",
                  "| Rule | Accuracy | Late correlation | Close matches % | Participation |",
                  "|---|---:|---:|---:|---:|"])
    for method in METHODS[:2]:
        v = [mean(rows, method, field, track="fixed") for field in ("accuracy", "late", "high", "participation")]
        lines.append(f"| {method} | {v[0]:.2f} | {v[1]:.4f} | {100*v[2]:.2f} | {v[3]:.2f} |")
    lines.extend(["", "Reduction in nearest correlation " +
                  interval(paired(rows, "original", "rotated", "late", track="fixed")),
                  "", "Accuracy change in points " + interval(paired(rows, "rotated", "original", track="fixed"))])
    for sample in ("fresh", "replay"):
        methods = METHODS if sample == "fresh" else METHODS[:2]
        for cap in (32, 128):
            lines.extend(["", f"## {sample.capitalize()} accuracy at cap {cap}", "",
                          "| Dataset | Labels | " + " | ".join(methods) + " |",
                          "|---|---:|" + "---:|" * len(methods)])
            table = [values(rows, m, cap=cap, sample=sample) for m in methods]
            for i, name in enumerate(counts(sample)):
                for j, n in enumerate(p1.BUDGETS):
                    cells = " | ".join(f"{v[i][:, j].mean():.2f}" for v in table)
                    lines.append(f"| {name} | {n} | {cells} |")
            pooled = " | ".join(f"{mean(rows, m, cap=cap, sample=sample):.2f}" for m in methods)
            lines.append(f"| **Mean** | Both | {pooled} |")
            lines.extend(["", "Rotated minus original " +
                          interval(paired(rows, "rotated", "original", cap=cap, sample=sample))])
    lines.extend(["", "## Decisions", ""])
    for key, passed in decisions(rows).items():
        lines.append(f"- {key} = {'pass' if passed else 'fail'}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = report(load(args.folder))
    if args.write:
        (args.folder / "tables.md").write_text(result, encoding="utf8")
    print(result)
