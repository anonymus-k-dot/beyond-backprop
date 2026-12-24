"""Reconstruct paired comparisons from the committed records without image files."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ncn.experiments.feedback.stats import interval
from ncn.experiments.ranking.analyze import Panel
from . import run
from .run import MAIN, EXTRA, FIXED, CAPS, OFFSETS, OUT, data, study

require = study.require


def load(folder=OUT):
    table, matched = {}, 0
    sources = run.sources()
    for j, (name, count) in enumerate(data.COUNTS.items()):
        meta = json.loads((folder / (name + ".json")).read_text())
        file = folder / (name + ".csv")
        require(study.file_hash(file) == meta["csv_sha256"], "CSV changed")
        require(meta["sources"] == sources, "Training sources changed")
        require(len(meta["blocks"]) == count, "Inventory mismatch")
        rows = {}
        with file.open(newline="") as f:
            for r in csv.DictReader(f):
                for k in ("block", "labels", "seed", "cap", "hits", "total", "births", "live"):
                    r[k] = int(r[k])
                key = tuple(r[k] for k in ("block", "labels", "track", "method", "cap", "seed"))
                require(key not in rows and r["dataset"] == name, "Duplicate or mislabeled data")
                require(0 <= r["hits"] <= r["total"] == 500, "Incorrect evaluation count")
                require(0 <= r["live"] <= r["births"] <= r["cap"], "Feature inventory")
                if r["track"] == "fixed":
                    require(r["live"] == r["cap"], "Fixed width changed")
                if r["cap"] in (32, 128, 256):
                    require(0 <= float(r["separation"]) <= 1, "Invalid separation")
                r["accuracy"] = r["hits"] / 5
                r["reached"] = 100 * int(r["births"] == r["cap"])
                rows[key] = r
        checks = 0
        for i in range(count):
            base = 735000 + 100*j + i
            block = meta["blocks"][i]
            require(block["seed"] == base and block["block"] == i, "Block seed mismatch")
            for n in study.p1.BUDGETS:
                for cap in CAPS:
                    def digest(m):
                        return rows[i, n, "normal", m, cap, base]["prediction_hash"]

                    matched += int(digest("bank") == digest("immediate"))
                    if cap <= 32:
                        require(digest("current") == digest("delayed"), "Delayed anchor prefix")
                    if n == 80:
                        require(digest("frozen") == digest("labels"), "Frozen class identity")
                for track, methods in (("normal", MAIN + EXTRA), ("fixed", FIXED)):
                    for m in methods:
                        offsets = OFFSETS if m in MAIN and track == "normal" else (0,)
                        last = None
                        for cap in CAPS:
                            batch = [rows[i, n, track, m, cap, base+off] for off in offsets]
                            checks += len(batch)
                            if last:
                                for a, b in zip(last, batch):
                                    require(a["births"] <= b["births"], "Births decreased")
                                    if a["births"] < a["cap"]:
                                        require(all(a[k] == b[k] for k in ("births", "live", "prediction_hash")),
                                                "Stopped training restarted")
                            last = batch
                            fields = ["accuracy", "live", "births", "reached"]
                            if cap in (32, 128, 256):
                                fields.extend(["separation", "participation"])
                            values = {k: np.mean([float(r[k]) for r in batch]) for k in fields}
                            values.update({off: r["accuracy"] for off, r in zip(offsets, batch)})
                            table[name, i, n, track, m, cap] = values
        require(len(rows) == checks == 3450, "Unexpected record count")
    return Panel(table, data.COUNTS), matched


def effect(panel, n, cap, track="normal", start=None, field="accuracy"):
    """Subtract schedules within pairs, then optionally subtract their earlier gap."""
    def paired(c):
        a, b = [panel.groups(m, n, field, c, track) for m in FIXED]
        return [x-y for x, y in zip(a, b)]

    diffs = paired(cap)
    if start is not None:
        diffs = [x-y for x, y in zip(diffs, paired(start))]
    pooled = np.mean([v.mean() for v in diffs])
    draws = np.mean([v[ix].mean(1) for v, ix in zip(diffs, panel.draws)], axis=0)
    lo, hi = np.quantile(draws, [.025, .975])
    all_values = np.round(np.concatenate(diffs), 10)
    wins = tuple(int((np.sign(all_values) == sign).sum()) for sign in (1, 0, -1))
    return (pooled, lo, hi), [v.mean() for v in diffs], wins


def decision(p):
    est, tasks, _ = effect(p, 80, 128)
    return {"Gain of at least 0.50": est[0] >= .50 - 1e-12,
            "Positive lower endpoint": est[1] > 1e-12, "Positive on all three tasks": min(tasks) > 1e-12}


def change(p, method, n, before, after, track, first=False):
    """Paired within-method changes, with the same seed when comparing growth rules."""
    a = p.groups(method, n, 0 if first else "accuracy", before, "normal" if first else track)
    b = p.groups(method, n, 0 if first else "accuracy", after, track)
    diffs = [y - x for x, y in zip(a, b)]
    draws = np.mean([v[ix].mean(1) for v, ix in zip(diffs, p.draws)], axis=0)
    return interval((np.mean([v.mean() for v in diffs]), *np.quantile(draws, [.025, .975])))


def report(folder=OUT):
    p, matched = load(folder)
    gates = decision(p)
    lines = ["# Gradual rotation measurements", "",
             "Accuracy and completion are percentages. Differences are percentage points. Brackets show "
             "paired 95% bootstrap intervals. Only the 80-label, 128-round comparison is primary.", "",
             "## Replication decision", ""]
    for criterion, passed in gates.items():
        lines.append(f"- {criterion} = {'pass' if passed else 'fail'}")
    lines += [f"- All three criteria = {'pass' if all(gates.values()) else 'fail'}", "",
              f"Immediate rotation matched {matched}/450 historical bank prediction hashes on the same inputs.",
              "Wins, ties and losses compare gradual with immediate after averaging seeds within each block."]

    for n in study.p1.BUDGETS:
        lines += ["", f"## {n} labels, ordinary growth and three seeds", "",
                  "| Method | " + " | ".join(map(str, CAPS)) + " |", "|---|" + "---:|"*len(CAPS)]
        for m in MAIN:
            cells = " | ".join(f"{p.mean(m,n,cap=c):.3f}" for c in CAPS)
            lines.append(f"| {m} | {cells} |")
        for track in ("normal", "fixed"):
            title = "Ordinary growth" if track == "normal" else "Forced width, first seed only"
            lines += ["", f"### {title}", "",
                      "| Cap | Gradual | Immediate | Difference [interval] | notMNIST | EuroSAT | SVHN | W/T/L |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for c in CAPS:
                estimate, tasks, wins = effect(p, n, c, track)
                acc = " | ".join(f"{p.mean(m, n, cap=c, track=track):.3f}" for m in FIXED)
                by_task = " | ".join(f"{v:+.3f}" for v in tasks)
                lines.append(f"| {c} | {acc} | {interval(estimate)} | {by_task} | {'/'.join(map(str, wins))} |")
            lines += ["", "| Interval | Gradual change | Immediate change | Change in gradual lead |",
                      "|---|---:|---:|---:|"]
            for a, b in [(32, 128), (128, 256)]:
                cells = " | ".join(change(p, m, n, a, b, track) for m in FIXED)
                lines.append(f"| {a} to {b} | {cells} | {interval(effect(p, n, b, track, start=a)[0])} |")
            lines += ["", "| Cap | Method | Mean live | Reached cap (%) | Class separation (%) | Participation |",
                      "|---|---|---:|---:|---:|---:|"]
            for c in (32, 128, 256):
                for m in FIXED:
                    cells = " | ".join(f"{p.mean(m,n,k,c,track)*scale:.3f}" for k, scale in
                                       [("live", 1), ("reached", 1), ("separation", 100), ("participation", 1)])
                    lines.append(f"| {c} | {m} | {cells} |")
        lines += ["", "### Exploratory forced width minus ordinary growth, paired first seed", "",
                  "| Method | 128 | 256 |", "|---|---:|---:|"]
        for m in FIXED:
            cells = " | ".join(change(p, m, n, c, c, "fixed", first=True) for c in (128, 256))
            lines.append(f"| {m} | {cells} |")
        lines += ["", "### Ordinary growth at 128 rounds", "",
                  "| Method | notMNIST | EuroSAT | SVHN | Gradual minus method |",
                  "|---|---:|---:|---:|---:|"]
        for m in MAIN:
            cells = " | ".join(f"{v.mean():.3f}" for v in p.groups(m, n))
            gap = interval(p.compare("gradual", m, n=n)[0]) if m != "gradual" else ""
            lines.append(f"| {m} | {cells} | {gap} |")
        lines += ["", "| Cap | Offset 0 gain | Offset 10000 gain | Offset 20000 gain |", "|---|---:|---:|---:|"]
        for c in CAPS:
            values = " | ".join(f"{effect(p,n,c,field=off)[0][0]:+.3f}" for off in OFFSETS)
            lines.append(f"| {c} | {values} |")
        lines += ["", "### All methods with the first seed only", "",
                  "| Method | 16 | 32 | 64 | 128 | 256 | Gradual minus method at 128 |",
                  "|---|" + "---:|"*6]
        for m in MAIN + EXTRA:
            cells = " | ".join(f"{p.mean(m,n,0,c):.3f}" for c in CAPS)
            gap = interval(p.compare("gradual", m, n=n, field=0)[0]) if m != "gradual" else ""
            lines.append(f"| {m} | {cells} | {gap} |")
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
