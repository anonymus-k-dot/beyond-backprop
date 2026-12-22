"""Verify records and compute paired block summaries for the redundancy study."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .run import FRESH, METHODS, RESULTS, WIDTHS, p1, require, sources

COUNTS = {"original": p1.BLOCKS, "fresh": FRESH}
LATE = (64, 96, 128)


def load(folder=RESULTS):
    meta = json.loads((folder / "manifest.json").read_text())
    require(meta["sources"] == sources(), "Protocol, code or Phase 1 data changed")
    require(meta["replay_matches"] == 720, "Missing replays")
    path = folder / "runs.csv"
    require(p1.digest(path.read_bytes().replace(b"\r\n", b"\n")) == meta["runs_sha256"], "CSV changed")
    rows = {}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            for field in ("block", "labels", "width", "hits", "weak_hits", "strong_hits", "total",
                          "train_hits", "seed", "high_count"):
                row[field] = int(row[field])
            for field in ("error", "held_r", "train_r", "candidate_r", "participation", "gain", "cosine"):
                row[field] = float(row[field])
                require(math.isfinite(row[field]), field)
            key = tuple(row[k] for k in ("sample", "dataset", "block", "labels", "method", "width"))
            require(key not in rows, "Duplicate key")
            require(row["total"] == (720 if row["sample"] == "fresh" else 1280), "Evaluation count")
            require(all(0 <= row[k] <= row["total"] for k in ("hits", "weak_hits", "strong_hits")), "Hits")
            require(all(0 <= row[k] <= 1 for k in ("candidate_r", "train_r", "held_r", "cosine")), "Correlation")
            require(0 < row["participation"] <= row["width"] + 1e-8, "Participation ratio")
            row["accuracy"] = 100 * row["hits"] / row["total"]
            row["train"] = 100 * row["train_hits"] / row["labels"]
            row["weak"] = 100 * row["weak_hits"] / row["total"]
            row["strong"] = 100 * row["strong_hits"] / row["total"]
            row["high"] = 100 * row["high_count"] / (16 if row["width"] <= 32 else 32)
            rows[key] = row
    expected = 0
    for name in p1.DATASETS:
        for split in meta["splits"][name]["blocks"]:
            group, i = split["group"], split["block"]
            for n in p1.BUDGETS:
                for width in WIDTHS:
                    common = rows[group, name, i, n, "ncn", width]
                    for method in METHODS[:2] if group == "original" else METHODS:
                        row = rows[group, name, i, n, method, width]
                        require(row["seed"] == split["seed"], "Unpaired seed")
                        if width <= 32 and method != "shuffled":
                            for k in ("prefix_hash", "prediction_hash", "held_r", "error"):
                                require(row[k] == common[k], f"Different starts for {method}")
                        expected += 1
    require(len(rows) == expected == 3720, "Incomplete grid")
    return rows


def values(rows, method, field="accuracy", width=128, group="fresh"):
    """Dataset × disjoint block × nested budget. Late intervals each contain 32 births."""
    widths = LATE if width == "late" else (width,)
    return np.array([[[np.mean([rows[group, name, i, n, method, w][field] for w in widths])
                       for n in p1.BUDGETS] for i in range(COUNTS[group])] for name in p1.DATASETS])


def paired(delta):
    blocks = delta.mean(axis=2)
    count = blocks.shape[1]
    rng = np.random.default_rng(7182)
    ids = rng.integers(count, size=(len(blocks), 20000, count))
    draws = np.stack([data[idx].mean(axis=1) for data, idx in zip(blocks, ids)]).mean(axis=0)
    low, high = np.quantile(draws, [.025, .975])
    return float(blocks.mean()), float(low), float(high)


def decisions(rows):
    def diff(a, b, group="fresh", corr=False):
        args = ("held_r", "late", group) if corr else ("accuracy", 128, group)
        return paired(values(rows, a, *args) - values(rows, b, *args))

    old = diff("ncn", "shuffled", "original", True)
    new = diff("ncn", "shuffled", corr=True)
    pattern = old[0] > 0 and new[0] > 0 and new[1] > 0
    reversal = (values(rows, "ncn", width=32).mean() > values(rows, "shuffled", width=32).mean()
                and diff("ncn", "shuffled")[0] < 0)
    gain = diff("diverse", "ncn")
    supported = (pattern and reversal and diff("ncn", "diverse", corr=True)[0] >= .05
                 and gain[0] >= .5 and gain[1] > 0 and diff("diverse", "placebo")[0] > 0)
    return dict(repeated=bool(pattern), reversal=bool(reversal), contributor=bool(supported))


def report(rows):
    lines = ["# Redundancy measurements", "",
             "Accuracies are percentages. Correlation and cosine average births 33-128. "
             "The final participation ratio and squared score error use all 128 features."]
    for group in COUNTS:
        methods = METHODS[:2] if group == "original" else METHODS
        lines.extend(["", f"## {group.capitalize()} blocks", "",
                      "| Method | 16 | 32 | 64 | 96 | 128 | Train 128 | Error 128 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for m in methods:
            acc = [values(rows, m, "accuracy", w, group).mean() for w in WIDTHS]
            acc.append(values(rows, m, "train", 128, group).mean())
            error = values(rows, m, "error", 128, group).mean()
            lines.append(f"| {m} | " + " | ".join(f"{v:.2f}" for v in acc) + f" | {error:.4f} |")
        lines.extend(["", "| Method | All proposals r | Chosen train r | Held-out r | >=.95 (%) | "
                      "Cosine | Mean gain x 1000 | Participation |", "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for m in methods:
            stats = [values(rows, m, k, "late", group).mean()
                     for k in ("candidate_r", "train_r", "held_r", "high", "cosine", "gain")]
            stats[-1] *= 1000
            stats.append(values(rows, m, "participation", 128, group).mean())
            lines.append(f"| {m} | " + " | ".join(f"{v:.3f}" for v in stats) + " |")
        lines.extend(["", "| Difference | Late held-out r [95%] | Accuracy at 128 in pp [95%] |",
                      "|---|---:|---:|"])
        for a, b in [("ncn", "shuffled")] + [(m, "ncn") for m in methods[2:]] + (
                [("diverse", "placebo"), ("switch", "shuffled"), ("switch", "covariance")]
                if group == "fresh" else []):
            cells = []
            for field, width in [("held_r", "late"), ("accuracy", 128)]:
                delta = values(rows, a, field, width, group) - values(rows, b, field, width, group)
                avg, lo, hi = paired(delta)
                cells.append(f"{avg:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            lines.append(f"| {a} minus {b} | " + " | ".join(cells) + " |")
        for title, field, w in (("Accuracy at 128 (%)", "accuracy", 128), ("Late correlation", "held_r", "late")):
            lines.extend(["", f"### {title}", "", "| Dataset | Labels | " + " | ".join(methods) + " |",
                          "|---|---:|" + "---:|" * len(methods)])
            means = [values(rows, m, field, w, group).mean(axis=1) for m in methods]
            for j, name in enumerate(p1.DATASETS):
                for k, n in enumerate(p1.BUDGETS):
                    lines.append(f"| {name} | {n} | " + " | ".join(f"{v[j,k]:.3f}" for v in means) + " |")
    lines.extend(["", "## Readout sensitivity on fresh blocks", "",
                  "Accuracy at 128 features with only the final ridge penalty changed.", "",
                  "| Method | 0.003 | 0.03 | 0.3 |", "|---|---:|---:|---:|"])
    for m in METHODS:
        lines.append(f"| {m} | " + " | ".join(f"{values(rows, m, k).mean():.2f}"
                     for k in ("weak", "accuracy", "strong")) + " |")
    lines.extend(["", "## Protocol decisions", ""])
    for key, yes in decisions(rows).items():
        lines.append(f"- {key} = {'yes' if yes else 'no'}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    text = report(load(args.folder))
    if args.write:
        (args.folder / "tables.md").write_text(text, encoding="utf8")
    print(text)
