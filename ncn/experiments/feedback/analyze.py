"""Offline replay checks, intervention estimates and validation decisions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import angles, blocks, stats, validate
from .diagnose import CAPS, CONTROLS, FACTORS, OUT, previous, study
from .stats import interval

EFFECTS = {
    "Freeze anchor": dict(anchor=.5, frozen=.5, current=-.5, probe=-.5),
    "Freeze probe": dict(probe=.5, frozen=.5, current=-.5, anchor=-.5),
    "Interaction": dict(frozen=1., anchor=-1., probe=-1., current=1.),
}


def load(folder=OUT):
    counts = study.splits.COUNTS
    dev = stats.read(folder / "development.csv", counts, FACTORS + CONTROLS)
    fixed = stats.read(folder / "diagnostics.csv", counts, FACTORS, True)
    extra = stats.read(folder / "angles.csv", counts, angles.VARIANTS)
    dev.table.update(extra.table)
    truth = previous.load()
    with (study.OUT / "selection.csv").open(newline="") as f:
        match = {(r["dataset"], int(r["block"]), int(r["labels"]), r["method"], int(r["width"])):
                 r["prediction_hash"] for r in csv.DictReader(f)}
    for (name, i, n, method, cap), r in dev.table.items():
        if method in ("current", "frozen"):
            old = "rotated" if method == "current" else method
            study.require(r["prediction_hash"] == truth["fresh", name, i, n, old, "normal", cap]["prediction_hash"],
                          "Original comparison changed")
            if cap != 64:
                study.require(fixed.table[name, i, n, method, cap]["prediction_hash"] == match[name, i, n, old, cap],
                              "Fixed-width replay changed")
    meta = json.loads((folder / "manifest.json").read_text())
    file = folder / "validation.csv"
    study.require(validate.sources() == meta["sources"] and study.file_hash(file) == meta["validation_sha256"],
                  "Validation source or data mismatch")
    normal = stats.read(file, blocks.COUNTS, validate.METHODS)
    forced = stats.read(file, blocks.COUNTS, FACTORS, True)
    return dev, fixed, normal, forced


def decisions(normal):
    result = {}
    for base in ("current", "frozen"):
        gap, low, _ = normal.difference("anchor", base, confidence=.975)
        result[base] = gap >= .25 and low > 0
    safe = all(normal.difference("anchor", base, cap=32)[0] >= -.50 and
               all((a-b).mean() >= -.50 for a, b in zip(normal.groups("anchor"), normal.groups(base)))
               for base in ("current", "frozen"))
    result["replace both"] = all(result.values()) and safe
    return result


def report(dev, fixed, normal, forced):
    lines = ["# Initial versus current error measurements", "",
             "Accuracy is in percent. Deltas are in percentage points. Datasets receive equal weight.",
             "The interval level is 95% except for the two primary validation comparisons marked 97.5%."]

    for title, s, methods in [("Development with normal growth", dev, FACTORS + CONTROLS + angles.VARIANTS),
                               ("Development with fixed width", fixed, FACTORS),
                               ("Validation with normal growth", normal, validate.METHODS),
                               ("Validation with fixed width", forced, FACTORS)]:
        lines.extend(["", "## " + title, "",
                      "| Method | 32 | 64 | 128 | Error | Live | Participation | Fit ms |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for m in methods:
            acc = " | ".join(f"{s.mean(m, cap=c):.3f}" for c in CAPS)
            ms = np.median(np.concatenate(s.groups(m, "fit_ms")))
            lines.append(f"| {m} | {acc} | {s.mean(m, 'error'):.4f} | {s.mean(m, 'live'):.2f} | "
                         f"{s.mean(m, 'participation'):.2f} | {ms:.1f} |")
        lines.extend(["", "### Paired effects at 128", "", "| Comparison | Accuracy change [interval] |",
                      "|---|---:|"])
        for label, weights in EFFECTS.items():
            lines.append(f"| {label} | {interval(s.contrast(weights))} |")
        for a, b in [("frozen", "current"), ("anchor", "current"), ("anchor", "frozen"),
                     ("probe", "current")] + ([("anchor", "mispaired")] if s is normal else []):
            main = s is normal and a == "anchor" and b in ("current", "frozen")
            est = s.difference(a, b, confidence=.975 if main else .95)
            lines.append(f"| {a} minus {b}{' (97.5%)' if main else ''} | {interval(est)} |")
        if s in (normal, forced):
            lines.extend(["", "### Accuracy by setting at 128", "", "| Dataset | Labels | " +
                          " | ".join(methods) + " |", "|---|---:|" + "---:|" * len(methods)])
            for i, name in enumerate(s.counts):
                for j, n in enumerate(study.p1.BUDGETS):
                    cells = " | ".join(f"{s.groups(m)[i][:, j].mean():.3f}" for m in methods)
                    lines.append(f"| {name} | {n} | {cells} |")
    lines.extend(["", "## Class requests in fixed-width development runs", "",
                  "Means over the births in each interval. Gain includes all twelve proposal slots.",
                  "", "| Method | Births | Matching mass | Matching energy | Effective examples | "
                  "Initial cosine | Rotation sine | Residual RMS | Gain x 1000 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for method in FACTORS:
        for lo, cap in zip((1, 33, 65), CAPS):
            fields = ("matching_mass", "matching_energy", "effective_examples", "alignment", "rotation", "rms")
            cells = " | ".join(f"{fixed.mean(method, k, cap):.4f}" for k in fields)
            lines.append(f"| {method} | {lo}-{cap} | {cells} | {1000*fixed.mean(method, 'mean_gain', cap):.4f} |")
    lines.extend(["", "## Validation decisions", ""])
    lines.extend(f"- {k} = {'pass' if v else 'fail'}" for k, v in decisions(normal).items())
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    text = report(*load(args.folder))
    if args.write:
        (args.folder / "tables.md").write_text(text, encoding="utf8")
    print(text)
