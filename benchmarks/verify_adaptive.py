"""Recompute the P36 decision from the saved counts with the standard library."""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
import struct


ARCHIVE = Path(__file__).resolve().parents[1] / "results/ncn/adaptive"
DATASETS = ("fashion", "mnist")
BUDGETS = (80, 640)
MODES = ("full", "zero", "adaptive", "shuffled", "random", "centroids")
SEEDS = range(30, 38)


def verify(path):
    manifest = (ARCHIVE / "indices.json").read_text(encoding="utf8")
    indices = json.loads(manifest)
    report = json.loads((path / "results.json").read_text(encoding="utf8"))
    if hashlib.sha256(manifest.encode()).hexdigest() != report["indices_sha256"]:
        raise ValueError("Changed split manifest")
    rows = {(r["dataset"], r["labels"], r["seed"], r["mode"]): r for r in report["runs"]}
    if len(rows) != len(report["runs"]) or rows.keys() != set(product(DATASETS, BUDGETS, SEEDS, MODES)):
        raise ValueError("Unexpected fit inventory")
    for name in DATASETS:
        split = indices[name]
        used = set(split["evaluation"])
        if len(used) != len(split["evaluation"]) or len(used) != 2560:
            raise ValueError("Invalid evaluation indices")
        for seed in SEEDS:
            ids = split["training"][str(seed)]
            if len(ids) != 640 or len(set(ids)) != 640 or used.intersection(ids):
                raise ValueError("Training indices overlap")
            used.update(ids)
            for count in BUDGETS:
                expected = hashlib.sha256(struct.pack(f"<{count}q", *ids[:count])).hexdigest()
                for mode in MODES:
                    row = rows[name, count, seed, mode]
                    if (row["train_hash"] != expected or row["total"] != 2560
                            or not 0 <= row["correct"] <= row["total"]
                            or not isfinite(row["test_error"]) or row["test_error"] < 0):
                        raise ValueError("Invalid metrics or unpaired training rows")
                    if mode == "adaptive":
                        losses = {float(k): v for k, v in row["fold_errors"].items()}
                        if (set(losses) != {0., .25, .5, 1.} or
                                any(len(v) != 4 or not all(map(isfinite, v)) for v in losses.values())):
                            raise ValueError("Invalid fold scores")
                        strength = min(losses, key=lambda s: (sum(losses[s]), s))
                        if strength in (0., 1.):
                            other = rows[name, count, seed, "full" if strength else "zero"]
                            for key in ("prediction_hash", "correct", "test_error", "live"):
                                if row[key] != other[key]:
                                    raise ValueError("Refit differs from the fixed-strength run")
                    else:
                        strength = {"full": 1., "zero": 0.}.get(mode, float(count == 640))
                    if row["strength"] != strength:
                        raise ValueError("Strength does not match the declared rule")
    return rows


def summarize(rows):
    deltas = {}
    errors = {}
    for mode in (*MODES, "budget"):
        runs = []
        for name, count in product(DATASETS, BUDGETS):
            actual = ("zero" if count == 80 else "full") if mode == "budget" else mode
            group = [rows[name, count, s, actual] for s in SEEDS]
            baseline = [rows[name, count, s, "full"] for s in SEEDS]
            runs.extend(group)
            acc = mean(100 * r["correct"] / r["total"] for r in group)
            gains = [100 * (a["correct"] - b["correct"]) / a["total"] for a, b in zip(group, baseline)]
            error = mean(r["test_error"] for r in group)
            deltas[mode, name, count] = mean(gains)
            errors[mode, name, count] = error - mean(r["test_error"] for r in baseline)
            print(f"{mode:10} {name:7} {count:3} {acc:6.2f}% {mean(gains):+5.2f} pp "
                  f"wins={sum(g > 0 for g in gains)}/8 error={error:.5f}")
        print(f"Median fit {1000*median(r['fit_seconds'] for r in runs):.1f} ms, "
              f"peak {max(r['extra_mib'] for r in runs):.2f} MiB, "
              f"mean units {mean(r['live'] for r in runs):.2f}")
        if mode == "adaptive":
            for count in BUDGETS:
                print(count, "strengths", dict(Counter(r["strength"] for r in runs if r["labels"] == count)))

    passed = {}
    for mode in ("adaptive", "budget"):
        low = [deltas[mode, name, 80] for name in DATASETS]
        high = [deltas[mode, name, 640] for name in DATASETS]
        error = mean(errors[mode, name, 80] for name in DATASETS)
        passed[mode] = mean(low) >= 2 and min(low) > 0 and error < 0 and min(high) >= -.5
        print(f"{mode} 80-label gain {mean(low):+.3f} pp, error change {error:+.5f}, "
              f"worst 640-label change {min(high):+.3f} pp, passed={passed[mode]}")
    margin = mean(deltas["adaptive", d, n] - deltas["budget", d, n]
                  for d, n in product(DATASETS, BUDGETS))
    if passed["adaptive"] and (not passed["budget"] or margin > .5):
        decision = "adaptive"
    elif passed["budget"]:
        decision = "budget"
    else:
        decision = "full"
    print(f"Adaptive minus budget {margin:+.3f} pp. Recommendation: {decision}")
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ARCHIVE, help="Directory containing results.json")
    summarize(verify(parser.parse_args().out))
