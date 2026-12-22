"""Check Phase 1 measurements and recompute paired comparisons without training."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .run import BLOCKS, BUDGETS, CAPS, DATASETS, GROWTH, PENALTIES, RESULTS, digest, source_hashes

CONTROLS = ("frozen", "shuffled", "random", "ridge")


def require(test, reason):
    if not test:
        raise ValueError(reason)


def load(folder=RESULTS):
    manifest = json.loads((folder / "manifest.json").read_text())
    path = folder / "runs.csv"
    require(digest(path.read_bytes().replace(b"\r\n", b"\n")) == manifest["runs_sha256"], "CSV changed")
    require(manifest["sources"] == source_hashes(), "Run source or protocol changed")
    rows = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            for field in ("block", "labels", "cap", "births", "live", "train_hits", "hits", "total", "seed"):
                row[field] = int(row[field])
            for field in ("objective", "error", "ridge_sum"):
                row[field] = float(row[field])
                require(math.isfinite(row[field]) and row[field] >= 0, field)
            key = tuple(row[k] for k in ("dataset", "block", "labels", "track", "method", "cap"))
            require(key not in rows, f"Duplicate {key}")
            require(0 <= row["hits"] <= row["total"] == 1280, "Evaluation count")
            require(0 <= row["train_hits"] <= row["labels"], "Training count")
            require(0 <= row["live"] <= row["births"] <= row["cap"], "Capacity")
            require(len(bytes.fromhex(row["prediction_hash"])) == 32, "Prediction digest")
            require(row["seed"] == manifest["datasets"][key[0]]["blocks"][key[1]]["seed"], "Pairing")
            rows[key] = row
    for dataset in DATASETS:
        for block in range(BLOCKS):
            for n in BUDGETS:
                prefix = (dataset, block, n)
                require(rows[prefix + ("direct", "ridge", 0)]["ridge_sum"] in PENALTIES, "Ridge penalty")
                rows[prefix + ("null", "ncn", 32)]
                for method in GROWTH:
                    require(rows[prefix + ("fixed", method, 32)]["live"] == 32, "Fixed width")
                    prev = None
                    for cap in CAPS:
                        row = rows[prefix + ("growth", method, cap)]
                        if prev:
                            require(row["births"] >= prev["births"], "Birth count decreased")
                            require(row["objective"] <= prev["objective"] + 1e-10, "Objective increased")
                            if prev["births"] < prev["cap"]:
                                for k in ("births", "live", "prediction_hash", "objective"):
                                    require(prev[k] == row[k], "Changed after stopping")
                        prev = row
                        if cap == 0 or (cap == 1 and method == "frozen"):
                            ref = rows[prefix + ("growth", "ncn", cap)]
                            for k in ("objective", "train_hits", "prediction_hash", "error"):
                                require(row[k] == ref[k], "Unmatched baseline or first feature")
    require(len(rows) == len(DATASETS) * BLOCKS * len(BUDGETS) * (len(GROWTH) * (len(CAPS) + 1) + 2),
            "Unexpected measurements")
    return rows


def matrix(rows, method, cap=32, track="growth", field="accuracy"):
    """Dataset by paired block by label budget."""
    if method == "ridge":
        track, cap = "direct", 0

    def value(r):
        if field == "accuracy":
            return 100 * r["hits"] / r["total"]
        if field == "train":
            return 100 * r["train_hits"] / r["labels"]
        return r[field]

    return np.array([[[value(rows[name, i, n, track, method, cap]) for n in BUDGETS]
                      for i in range(BLOCKS)] for name in DATASETS])


def comparisons(rows):
    rng = np.random.default_rng(89431)
    indices = rng.integers(BLOCKS, size=(len(DATASETS), 20000, BLOCKS))
    ncn = matrix(rows, "ncn")
    for control in CONTROLS:
        delta = ncn - matrix(rows, control)
        blocks = delta.mean(axis=2)
        bootstrap = np.stack([values[ids].mean(axis=1) for values, ids in zip(blocks, indices)]).mean(axis=0)
        low, high = np.quantile(bootstrap, [0.00625, 0.99375])
        by_data = blocks.mean(axis=1)
        passed = delta.mean() >= 1 and low > 0 and np.all(by_data > 0)
        yield dict(control=control, mean=float(delta.mean()), low=float(low), high=float(high),
                   wins=int((delta > 0).sum()), ties=int((delta == 0).sum()), losses=int((delta < 0).sum()),
                   datasets=dict(zip(DATASETS, by_data.tolist())), passed=bool(passed))


def summary(rows):
    lines = ["# Phase 1 measurements", "", "## Primary comparisons", "",
             "NCN minus each control in percentage points at 32 allowed rounds. "
             "Intervals resample paired blocks. Wins, ties and losses count both nested budgets separately.",
             "", "| Control | Mean | 98.75% interval | MNIST | Fashion | KMNIST | W / T / L | Decision |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for c in comparisons(rows):
        means = " | ".join(f"{v:+.2f}" for v in c["datasets"].values())
        lines.append(f"| {c['control']} | {c['mean']:+.2f} | [{c['low']:+.2f}, {c['high']:+.2f}] | {means} | "
                     f"{c['wins']} / {c['ties']} / {c['losses']} | {'Pass' if c['passed'] else 'Fail'} |")
    for title, track, field in [
        ("Held-out accuracy at 32 rounds (%)", "growth", "accuracy"),
        ("Training accuracy at 32 rounds (%)", "growth", "train"),
        ("Held-out squared score error at 32 rounds", "growth", "error"),
        ("Live features at 32 rounds", "growth", "live"),
        ("Held-out accuracy with 32 forced features (%)", "fixed", "accuracy"),
        ("Held-out accuracy at 128 rounds (%)", "growth128", "accuracy"),
        ("Live features at 128 rounds", "growth128", "live"),
    ]:
        methods = list(GROWTH)
        if track == "growth" and field != "live":
            methods.append("ridge")
            if field == "accuracy":
                methods.append("null")
        lines.extend(["", "## " + title, "", "| Dataset | Labels | " + " | ".join(methods) + " |",
                      "|---|---:|" + "---:|" * len(methods)])
        data = []
        for method in methods:
            if method == "null":
                m = matrix(rows, "ncn", track="null")
            else:
                m = matrix(rows, method, 128 if track == "growth128" else 32, track.removesuffix("128"), field)
            data.append(m.mean(axis=1))
        for i, name in enumerate(DATASETS):
            for j, n in enumerate(BUDGETS):
                lines.append(f"| {name} | {n} | " + " | ".join(f"{v[i, j]:.4f}" if field == "error"
                             else f"{v[i, j]:.2f}" for v in data) + " |")
        lines.append("| **Mean** | Both | " + " | ".join(f"{v.mean():.4f}" if field == "error"
                     else f"{v.mean():.2f}" for v in data) + " |")
    lines.extend(["", "## Mean across all six settings", "",
                  "Caps count allowed rounds. Models that stop early keep their last prediction.",
                  "", "| Cap | NCN train % | NCN test % | Frozen % | Shuffled % | Random % | Ridge % | NCN live |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for cap in CAPS:
        values = [matrix(rows, "ncn", cap, field="train").mean()]
        values.extend(matrix(rows, m, cap).mean() for m in (*GROWTH, "ridge"))
        values.append(matrix(rows, "ncn", cap, field="live").mean())
        lines.append(f"| {cap} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS)
    parser.add_argument("--write", action="store_true", help="save tables.md in the result directory")
    args = parser.parse_args()
    result = summary(load(args.folder))
    if args.write:
        (args.folder / "tables.md").write_text(result, encoding="utf8")
    print(result)
