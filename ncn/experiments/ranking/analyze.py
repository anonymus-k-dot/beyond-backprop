"""Validate results and produce paired comparisons without the datasets."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ncn.experiments.feedback import stats
from . import run
from .run import ARMS, CONTROLS, CAPS, OUT, study

require = study.require
FIELDS = ("accuracy", "live", "error", "participation")
LOWER_Q = .05 / 6
MARGIN = .50


def load(folder, panel):
    new = panel == "new"
    counts = run.data.COUNTS if new else run.blocks.COUNTS
    meta = json.loads((folder / (panel + ".json")).read_text())
    path = folder / (panel + ".csv")
    require(meta["sources"] == run.sources(), "Study implementation or protocol changed")
    require(meta["csv_sha256"] == study.file_hash(path), "CSV checksum mismatch")
    require(meta["unique_images"] == (32900 if new else 27600), "Image inventory")
    inventory = {(b["dataset"], b["block"]): b for b in meta["blocks"]}
    require(len(inventory) == len(meta["blocks"]) == sum(counts.values()), "Block inventory")
    raw = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            for k in ("block", "seed", "labels", "cap", "live", "births", "hits", "total"):
                r[k] = int(r[k])
            key = tuple(r[k] for k in ("dataset", "block", "labels", "track", "seed", "method", "cap"))
            require(key not in raw and 0 <= r["live"] <= r["births"] <= r["cap"], str(key))
            expected = 300 if new else 400 if r["dataset"] == "qmnist" else 200
            require(0 <= r["hits"] <= r["total"] == expected, "Evaluation count")
            if r["track"] == "fixed":
                require(r["cap"] == r["live"], "Fixed width changed")
            elif r["cap"] == 128:
                require(0 <= int(r["timed_step"]) <= r["births"], "Invalid timed checkpoint")
                require(0 <= int(r["timed_hits"]) <= r["total"], "Invalid timed accuracy")
                r["timed"] = 100 * int(r["timed_hits"]) / r["total"]
                if float(r["fit_ms"]) <= run.MS:
                    require(int(r["timed_hits"]) == r["hits"], "Timed endpoint mismatch")
            r["accuracy"] = 100 * r["hits"] / r["total"]
            raw[key] = r

    checks = matches = identical = 0
    if not new:
        ref = run.diagnose.OUT
        earlier = stats.read(ref / "validation.csv", counts, ("current", "anchor", "probe", "frozen",
                                                               "mispaired", "original"))
        old = json.loads((ref / "manifest.json").read_text())
        for b in old["blocks"]:
            record = inventory[b["dataset"], b["block"]]
            require(record["pixels"] == b["image_hash"] and record["labels"] == b["label_hash"], "Changed data")

    pooled = {}
    for j, (name, size) in enumerate(counts.items()):
        for i in range(size):
            base = (522000 if new else 874000) + 100*j + i
            require(inventory[name, i]["seed"] == base, "Seed mismatch")
            for n, track in [(80, "normal"), (640, "normal")] + ([(640, "fixed")] if new else []):
                normal = track == "normal"
                offsets = run.OFFSETS if new and normal else (0,)
                for m in ARMS if normal else ARMS + CONTROLS:
                    for cap in CAPS:
                        batch = [raw[name, i, n, track, base + off, m, cap] for off in offsets]
                        checks += len(batch)
                        if not new and m in ("current", "frozen"):
                            prior = earlier.table[name, i, n, m, cap]
                            require(prior["prediction_hash"] == batch[0]["prediction_hash"], "Replay mismatch")
                            matches += 1
                        if m == "labels" and n == 80:
                            identical += sum(r["prediction_hash"] == raw[name, i, n, track, r["seed"],
                                                                        "frozen", cap]["prediction_hash"] for r in batch)
                        fields = FIELDS + (("timed", "timed_step", "fit_ms") if normal and cap == 128 else ())
                        means = {k: np.mean([float(r[k]) for r in batch]) for k in fields}
                        means.update({off: r["accuracy"] for off, r in zip(offsets, batch)})
                        pooled[name, i, n, track, m, cap] = means
    require(len(raw) == checks, "Extra rows")
    return Panel(pooled, counts), matches, identical


class Panel:
    def __init__(self, table, counts):
        self.table = table
        self.counts = counts
        rng = np.random.default_rng(9151)
        self.draws = [rng.integers(size, size=(20000, size)) for size in counts.values()]

    def groups(self, m, n=640, field="accuracy", cap=128, track="normal"):
        return [np.array([self.table[name, i, n, track, m, cap][field] for i in range(count)])
                for name, count in self.counts.items()]

    def mean(self, *args, **kwargs):
        return float(np.mean([a.mean() for a in self.groups(*args, **kwargs)]))

    def compare(self, a, b, **kwargs):
        paired = [x-y for x, y in zip(self.groups(a, **kwargs), self.groups(b, **kwargs))]
        means = [v.mean() for v in paired]
        draws = np.mean([v[ix].mean(1) for v, ix in zip(paired, self.draws)], axis=0)
        low, high, bound = np.quantile(draws, [.025, .975, LOWER_Q])
        return (np.mean(means), low, high), bound, min(means)


def sensitivity(panel):
    """Explore Monte Carlo error near the cutoff without changing the planned decision."""
    rng = np.random.default_rng(70419)
    comparisons = [(a, b) for a in ARMS[2:] for b in ARMS[:2]]
    values = np.empty((1000000, len(comparisons)))
    for start in range(0, len(values), 10000):
        draws = [rng.integers(size, size=(10000, size)) for size in panel.counts.values()]
        means = {m: np.mean([g[ix].mean(1) for g, ix in zip(panel.groups(m), draws)], axis=0) for m in ARMS}
        values[start:start+10000] = np.stack([means[a]-means[b] for a, b in comparisons], axis=1)
    return dict(zip(comparisons, np.quantile(values, LOWER_Q, axis=0)))


def report(folder=OUT):
    new, _, equal = load(folder, "new")
    old, matches, old_equal = load(folder, "replay")
    lines = ["# Ranking study measurements", "",
             "Accuracy is in percent and changes are in percentage points. All datasets receive equal weight.",
             "Each paired interval is descriptive 95%. The separate one-sided bounds govern the primary decisions.",
             "", f"Earlier baseline predictions matched in {matches}/360 checks. At 80 labels, centered labels and "
             f"frozen predictions matched in {equal}/315 new and {old_equal}/90 earlier cases.", "",
             "## Primary comparisons at 640 labels and 128 allowed rounds", "",
             "| Proposal minus baseline | Difference [95% interval] | Lower bound | Worst dataset | Within 0.50 |",
             "|---|---:|---:|---:|---|"]
    for m in ARMS[2:]:
        for base in ARMS[:2]:
            effect, bound, worst = new.compare(m, base)
            decision = "pass" if bound > -MARGIN else "inconclusive"
            if effect[2] < -MARGIN:
                decision = "deficit"
            lines.append(f"| {m} minus {base} | {stats.interval(effect)} | {bound:+.3f} | {worst:+.3f} | {decision} |")
    lines += ["", "Bounds use the 0.05/6 quantile. A pass against both baselines is required. A worst dataset "
              "below -1.00 is a separate caution. Deficit marks a descriptive interval wholly below -0.50."]

    lines += ["", "### Exploratory check of bootstrap precision", "",
              "After observing a bound close to -0.50, we repeated the calculation with 1,000,000 draws and "
              "seed 70419. The prespecified 20,000-draw decisions above are unchanged by definition.",
              "", "| Proposal minus baseline | Recomputed lower bound |", "|---|---:|"]
    for (m, base), value in sensitivity(new).items():
        lines.append(f"| {m} minus {base} | {value:+.4f} |")
    for title, panel in [("New tasks", new), ("Earlier validation blocks", old)]:
        for n in (640, 80):
            lines.extend(["", f"## {title} with {n} labels", "",
                          "| Method | 32 | 64 | 128 | Error | Live | Participation | Fit ms | 50 ms | Rounds in 50 ms |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
            for m in ARMS:
                acc = " | ".join(f"{panel.mean(m, n, cap=c):.3f}" for c in CAPS)
                rest = " | ".join(f"{panel.mean(m, n, field):.4f}" if field == "error" else
                                  f"{panel.mean(m, n, field):.3f}" for field in
                                  ("error", "live", "participation", "fit_ms", "timed", "timed_step"))
                lines.append(f"| {m} | {acc} | {rest} |")
            lines += ["", "| Dataset at 128 | " + " | ".join(ARMS) + " |", "|---|" + "---:|"*len(ARMS)]
            for j, name in enumerate(panel.counts):
                cells = " | ".join(f"{panel.groups(m, n)[j].mean():.3f}" for m in ARMS)
                lines.append(f"| {name} | {cells} |")
            lines += ["", "| Change | At 128 | At 50 ms |", "|---|---:|---:|"]
            for a, b in [(m, base) for m in ARMS[2:] for base in ARMS[:2]] + [("bank", "labels"), ("bank", "images")]:
                cells = " | ".join(stats.interval(panel.compare(a, b, n=n, field=f)[0]) for f in ("accuracy", "timed"))
                lines.append(f"| {a} minus {b} | {cells} |")
    lines += ["", "## New tasks at 640 labels by seed offset", "",
              "| Method | 0 | 10000 | 20000 |", "|---|---:|---:|---:|"]
    for m in ARMS:
        lines.append(f"| {m} | " + " | ".join(f"{new.mean(m, field=off):.3f}" for off in run.OFFSETS) + " |")
    lines += ["", "## Fixed width at 640 labels on new tasks, first seed", "",
              "| Method | 32 | 64 | 128 | Error at 128 | Participation at 128 |",
              "|---|---:|---:|---:|---:|---:|"]
    for m in ARMS + CONTROLS:
        acc = " | ".join(f"{new.mean(m, cap=c, track='fixed'):.3f}" for c in CAPS)
        lines.append(f"| {m} | {acc} | {new.mean(m, field='error', track='fixed'):.4f} | "
                     f"{new.mean(m, field='participation', track='fixed'):.3f} |")
    lines += ["", "| Change | Width 32 | Width 128 |", "|---|---:|---:|"]
    for a, b in [(m, base) for m in ARMS[2:] for base in ARMS[:2]] + [(m.split('_')[0], m) for m in CONTROLS]:
        cells = " | ".join(stats.interval(new.compare(a, b, cap=c, track="fixed")[0]) for c in (32, 128))
        lines.append(f"| {a} minus {b} | {cells} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    text = report(args.folder)
    if args.write:
        (args.folder / "tables.md").write_text(text, encoding="utf8")
    print(text)
