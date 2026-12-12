"""Verify P39 paired counts and compute the predeclared decision without PyTorch."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import struct


ROOT = Path(__file__).resolve().parents[1] / "results/ncn"
NAMES = ("fashion", "mnist", "kmnist")
BUDGETS = (80, 160, 320, 640)
MODES = ("full", "zero", "pixels", "hybrid", "shuffled")
EXTERNAL = ("cnn", "independent")


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}q", *ids)).hexdigest()


def load(out, name):
    split = json.loads((out / f"{name}_indices.json").read_text(encoding="utf8"))
    report = json.loads((out / f"{name}.json").read_text(encoding="utf8"))
    held, sizes = split["evaluation"], split["class_counts"]
    transfer = name == "kmnist"
    expected = 10000 if transfer else 6300
    if (report["dataset"] != name or len(set(held)) != expected or len(held) != expected
            or digest(held) != report["evaluation_hash"] or len(sizes) != 10
            or sum(sizes) != expected or min(sizes) <= 0):
        raise ValueError("Invalid evaluation split")
    if transfer:
        if split["source"] != "official-test" or held != list(range(10000)):
            raise ValueError("Expected official KMNIST test indices")
    else:
        p36 = json.loads((ROOT / "adaptive/indices.json").read_text(encoding="utf8"))[name]
        if split["training"] != p36["training"] or set(held).intersection(p36["evaluation"]):
            raise ValueError("Unexpected P36 overlap or changed training indices")
    start = 40 if transfer else 30
    seeds = range(start, start+8)
    rows = {(r["seed"], r["labels"], r["mode"]): r for r in report["runs"]}
    keys = {(s, n, m) for s in seeds for n in BUDGETS
            for m in MODES + (EXTERNAL if n in (80, 640) else ())}
    if rows.keys() != keys or len(report["runs"]) != len(keys):
        raise ValueError("Unexpected fit inventory")
    used = set() if transfer else set(held)
    for s in seeds:
        pool = split["training"][str(s)]
        if len(pool) != 640 or len(set(pool)) != 640 or used.intersection(pool):
            raise ValueError("Training pools overlap")
        used.update(pool)
    for (s, n, mode), r in rows.items():
        hits = r["class_correct"]
        if (digest(split["training"][str(s)][:n]) != r["train_hash"] or r["total"] != expected
                or len(hits) != 10 or sum(hits) != r["correct"]
                or any(not 0 <= c <= k for c, k in zip(hits, sizes))):
            raise ValueError("Unpaired training rows or inconsistent counts")
        if mode in MODES and (not math.isfinite(r["test_error"]) or r["test_error"] < 0):
            raise ValueError("Invalid score error")
        if mode == "hybrid" and r["live"] != rows[s, n, "zero"]["live"]:
            raise ValueError("Refit changed graph size")
        r["accuracy"] = 100*r["correct"]/expected
        r["macro"] = 100*mean(c/k for c, k in zip(hits, sizes))
    return rows


def average(rows, mode, count, field="accuracy"):
    if mode == "budget":
        mode = "zero" if count == 80 else "full"
    return mean(row[field] for (_, n, m), row in rows.items() if n == count and m == mode)


def decision(reports):
    def difference(name, n, mode, field="accuracy"):
        rows = reports[name]
        return average(rows, "hybrid", n, field) - average(rows, mode, n, field)

    low = [difference(d, 80, "full") for d in NAMES[:2]]
    high = [difference(d, 640, "full") for d in NAMES[:2]]
    error = mean(difference(d, 80, "full", "test_error") for d in NAMES[:2])
    margins = {d: {m: mean(difference(d, n, m) for n in BUDGETS)
                   for m in ("budget", "pixels", "shuffled")} for d in NAMES}
    passed = (mean(low) >= 2 and min(low) > 0 and error < 0 and min(high) >= -.5
              and all(value > 0 for group in margins.values() for value in group.values()))
    return dict(gain80=mean(low), error80=error, worst640=min(high), margins=margins, passed=passed)


def verify_local(path, reports, hybrid_dir):
    """Check the post-hoc patch comparisons against the original per-pool rows."""
    runs = json.loads((path / "results.json").read_text(encoding="utf8"))["runs"]
    expected = {(name, s, n) for name, rows in reports.items()
                for s, n, m in rows if m == "independent"}
    if len(expected) != len(runs) or expected != {(r["dataset"], r["seed"], r["labels"]) for r in runs}:
        raise ValueError("Unexpected patch inventory")
    modes = ("matched", "shuffled", "ridge", "hybrid", "independent")
    for name in NAMES:
        split = json.loads((hybrid_dir / f"{name}_indices.json").read_text(encoding="utf8"))
        for n in (80, 640):
            group = [r for r in runs if r["dataset"] == name and r["labels"] == n]
            for r in group:
                metrics = r["metrics"]
                for m in ("independent", "hybrid"):
                    ref = reports[name][r["seed"], n, m]
                    if (r["train_hash"] != ref["train_hash"] or r["evaluation_hash"] != digest(split["evaluation"])
                            or metrics[m]["correct"] != ref["correct"]):
                        raise ValueError("P39 and P40 comparisons differ")
                for m in modes:
                    if metrics[m]["total"] != len(split["evaluation"]) or not 0 <= metrics[m]["correct"] <= metrics[m]["total"]:
                        raise ValueError("Invalid P40 counts")
            print(name, n, {m: round(mean(100*r["metrics"][m]["correct"]/r["metrics"][m]["total"]
                                         for r in group), 2) for m in modes})


def main(out, local):
    reports = {name: load(out, name) for name in NAMES}
    print("Accuracy at 80, 160, 320 and 640 labels. Timing uses endpoint fits only.")
    for name, rows in reports.items():
        print(name, len(rows), "fits")
        for mode in (*MODES, "budget", *EXTERNAL):
            counts = (80, 640) if mode in EXTERNAL else BUDGETS
            values = [f"{average(rows, mode, n):6.2f}" if n in counts else "     -" for n in BUDGETS]
            times = [r["fit_seconds"] for (_, n, m), r in rows.items()
                     if n in (80, 640) and (m == mode or (mode == "budget" and m == ("zero" if n == 80 else "full")))]
            print(f"{mode:12}", *values, f"{1000 * median(times):7.1f} ms")
        for mode in ("budget", "hybrid"):
            print(mode, "macro", *(f"{average(rows, mode, n, 'macro'):.2f}" for n in BUDGETS))
    print(json.dumps(decision(reports), indent=2))
    if local:
        verify_local(local, reports, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "hybrid")
    parser.add_argument("--local", type=Path, help="Also check P40 results in this directory")
    args = parser.parse_args()
    main(args.out, args.local)
