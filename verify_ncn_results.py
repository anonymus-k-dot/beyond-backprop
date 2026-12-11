"""Recompute the P32 comparison from per-fit counts, offline, without PyTorch."""
import json
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent / "results" / "ncn"
SEEDS = {"replay": range(3), "replication": range(10, 18), "fresh": range(20, 28)}
SETTINGS = list(product(("fashion", "mnist"), (80, 640)))
FLAT, RECURSIVE = "flat_graph_prototype", "recursive_prototype"
BASELINES = ("ridge", "ncn", "prototype")
MODES = (*BASELINES, FLAT, RECURSIVE, "random_parent_prototype", "recursive_shuffled_prototype")


def index(report):
    rows = {}
    for row in report["runs"]:
        key = tuple(row[k] for k in ("split", "dataset", "labels", "seed", "mode"))
        if key in rows:
            raise ValueError(f"Duplicate fit {key}")
        rows[key] = row
    return rows


def accuracy(row, phase="final"):
    return 100 * row[phase]["correct"] / row[phase]["total"]


def check_match(a, b, phase):
    x, y = a[phase], b[phase]
    if (x["correct"] != y["correct"] or x["total"] != y["total"]
            or not isclose(x["test_error"], y["test_error"], rel_tol=0, abs_tol=1e-9)):
        raise ValueError(f"Unmatched {phase} metrics for {a['mode']} seed {a['seed']}")


def main():
    report = json.loads((ROOT / "recursive/results.json").read_text(encoding="utf8"))
    rows = index(report)
    prior = index(json.loads((ROOT / "guarded/results.json").read_text(encoding="utf8")))
    pools = [(split, d, n, s) for split, seeds in SEEDS.items()
             for (d, n), s in product(SETTINGS, seeds)]
    if rows.keys() != {(*p, m) for p in pools for m in MODES}:
        raise ValueError("Unexpected P32 fit inventory")
    matched = 0
    for p in pools:
        group = {m: rows[(*p, m)] for m in MODES}
        if len({r["train_hash"] for r in group.values()}) != 1:
            raise ValueError(f"Unpaired training indices for {p}")
        for mode in (FLAT, RECURSIVE, "random_parent_prototype"):
            check_match(group[mode], group["prototype"], "first")
        if p[0] != "fresh":
            for m in BASELINES:
                previous = prior[(*p, m)]
                if group[m]["train_hash"] != previous["train_hash"]:
                    raise ValueError(f"Training pool changed for {p}")
                for phase in ("first", "final"):
                    check_match(group[m], previous, phase)
                matched += 1
    print(f"{len(rows)} fits, {matched} matched P31 baselines")
    fresh = [p for p in pools if p[0] == "fresh"]
    for n in (80, 640):
        gains = [accuracy(rows[(*p, FLAT)], "first") - accuracy(rows[(*p, "ridge")])
                 for p in fresh if p[2] == n]
        print(f"First prototype at {n} labels {mean(gains):+.2f} pp, "
              f"{sum(g > 0 for g in gains)}/{len(gains)} gains")

    print("Fresh accuracy (%)             F-80   F-640    M-80   M-640    Mean")
    scores = {}
    for m in MODES:
        values = [mean(accuracy(rows[(*p, m)]) for p in fresh if p[1:3] == setting)
                  for setting in SETTINGS]
        scores[m] = values
        print(f"{m:28}" + "".join(f"{v:8.2f}" for v in [*values, mean(values)]))
    for mode in (FLAT, RECURSIVE):
        runs = [rows[(*p, mode)] for p in fresh]
        print(f"{mode} median fit {1000 * median(r['fit_seconds'] for r in runs):.1f} ms, "
              f"peak extra {max(r['extra_mib'] for r in runs):.1f} MiB")
    pairs = [(rows[(*p, RECURSIVE)], rows[(*p, FLAT)]) for p in fresh]
    wins = sum(accuracy(a) > accuracy(b) for a, b in pairs)
    deltas = [a - b for a, b in zip(scores[RECURSIVE], scores[FLAT])]
    drop = mean(b["final"]["test_error"] - a["final"]["test_error"] for a, b in pairs)
    positive = sum(d > 0 for d in deltas)
    passed = mean(deltas) > 0 and drop > 0 and positive >= 3
    print(f"Recursive minus flat {mean(deltas):+.2f} pp, {wins}/{len(pairs)} wins, "
          f"{positive}/4 settings, squared error change {-drop:+.5f}, passed={passed}")
    saved = report["decision"]
    if (not isclose(mean(deltas), saved["gain_pp"], abs_tol=1e-10)
            or not isclose(drop, saved["error_reduction"], abs_tol=1e-10)
            or positive != saved["positive_settings"] or passed != saved["passed"]):
        raise ValueError("Per-fit results disagree with the saved decision")


if __name__ == "__main__":
    main()
