"""Offline inventory checks, paired bootstrap intervals and decision table."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ncn.experiments.feedback.stats import interval
from ncn.experiments.ranking.analyze import Panel
from . import run, screen
from .run import MAIN, EXTRA, FIXED, CAPS, data, study, prior
from .screen import OUT

require = study.require
TESTS = (("bank", 32, .50, 0.), ("current", 32, None, -.50), ("bank", 128, None, -.50))


def load(folder=OUT):
    meta = json.loads((folder / "manifest.json").read_text())
    require(meta["sources"] == run.sources(), "Changed training code or protocol")
    for filename in ("screen.csv", "validation.csv"):
        require(meta["files"][filename] == study.file_hash(folder / filename), "Result checksum mismatch")
    require(study.file_hash(prior.OUT / "new.csv") == meta["previous"], "Changed screen baselines")
    blocks = {(b["dataset"], b["block"]): b for b in meta["blocks"]}
    require(len(blocks) == len(meta["blocks"]) == 28, "Block count")
    old = json.loads((run.diagnose.OUT / "manifest.json").read_text())
    previous = {(b["dataset"], b["block"]): b["train"] for b in old["blocks"]}
    raw = {}
    with (folder / "validation.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            for k in ("block", "labels", "seed", "hits", "total", "cap", "births", "live"):
                r[k] = int(r[k])
            key = tuple(r[k] for k in ("dataset", "block", "labels", "track", "method", "cap", "seed"))
            require(key not in raw and 0 <= r["hits"] <= r["total"] == data.TEST[r["dataset"]], str(key))
            require(0 <= r["live"] <= r["births"] <= r["cap"], "Growth count")
            require(0 <= float(r["separation"]) <= 1, "Invalid class separation")
            if r["track"] == "fixed":
                require(r["live"] == r["cap"], "Invalid fixed width")
            elif r["cap"] == 128:
                require(0 <= int(r["timed_hits"]) <= r["total"], "Timed accuracy")
                require(0 <= int(r["timed_step"]) <= r["births"], "Timed prefix")
                r["timed"] = 100 * int(r["timed_hits"]) / r["total"]
                if float(r["fit_ms"]) < prior.MS:
                    require(int(r["timed_hits"]) == r["hits"], "Timed endpoint")
            r["accuracy"] = 100 * r["hits"] / r["total"]
            raw[key] = r
    pooled, checks = {}, 0
    for j, (name, size) in enumerate(data.COUNTS.items()):
        for i in range(size):
            base = 626000 + 100*j + i
            block = blocks[name, i]
            require(block["seed"] == base, "Changed seed")
            if name != "cifar10":
                require(block["train"] == previous[name, i], "Wrong prior training group")
            for off in prior.OFFSETS:
                for cap in CAPS:
                    key = (name, i, 80, "normal")
                    require(raw[*key, "labels", cap, base+off]["prediction_hash"] ==
                            raw[*key, "frozen", cap, base+off]["prediction_hash"], "Intercept-only mismatch")
            require(raw[name, i, 640, "normal", "current", 32, base]["prediction_hash"] ==
                    raw[name, i, 640, "normal", "delayed", 32, base]["prediction_hash"], "Delayed mismatch")
            for n, mode, methods in [(80, "normal", MAIN), (640, "normal", MAIN + EXTRA), (640, "fixed", FIXED)]:
                for m in methods:
                    seeds = prior.OFFSETS if mode == "normal" and m in MAIN else (0,)
                    for cap in CAPS:
                        rows = [raw[name, i, n, mode, m, cap, base+off] for off in seeds]
                        checks += len(rows)
                        fields = ["accuracy", "live", "births", "error", "participation", "separation"]
                        if cap == 128:
                            fields.append("fit_ms")
                            if mode == "normal":
                                fields.extend(["timed", "timed_step"])
                        values = {k: np.mean([float(r[k]) for r in rows]) for k in fields}
                        values.update({off: r["accuracy"] for off, r in zip(seeds, rows)})
                        pooled[name, i, n, mode, m, cap] = values
    require(checks == len(raw) == 2576, "Incomplete panel")
    return Panel(pooled, data.COUNTS)


def decision(panel, base, cap, minimum, threshold):
    pairs = [a-b for a, b in zip(panel.groups("adjust", cap=cap), panel.groups(base, cap=cap))]
    draws = np.mean([v[ix].mean(1) for v, ix in zip(pairs, panel.draws)], axis=0)
    bound = np.quantile(draws, .05/3)
    mean = np.mean([v.mean() for v in pairs])
    passed = (minimum is None or mean >= minimum) and bound > threshold
    return mean, bound, "pass" if passed else "fail"


def report(folder=OUT):
    scores, choice = screen.summary(folder)
    require(choice == "adjust", "Screen choice")
    p = load(folder)
    lines = ["# Prototype study measurements", "",
             "Accuracy and separation are percentages. Differences are percentage points. Brackets show paired "
             "descriptive 95% intervals. The three one-sided decision bounds use the 0.05/3 quantile.", "",
             "## Development on prior blocks, 640 labels and first seed", "",
             "| Method | 32 | 128 |", "|---|---:|---:|"]
    for m in (*prior.ARMS, *screen.VARIANTS):
        lines.append(f"| {m} | {scores[m, 32]:.3f} | {scores[m, 128]:.3f} |")
    lines += ["", "## Planned decisions on separate evaluation images", "",
              "| Adjusted minus | Cap | Difference | Lower bound | Decision |", "|---|---:|---:|---:|---|"]
    for base, cap, minimum, threshold in TESTS:
        effect, bound, outcome = decision(p, base, cap, minimum, threshold)
        lines.append(f"| {base} | {cap} | {effect:+.3f} | {bound:+.3f} | {outcome} |")
    for n, mode, methods in [(640, "normal", MAIN), (80, "normal", MAIN), (640, "fixed", FIXED)]:
        lines += ["", f"## {n} labels, {mode} growth", "",
                  "| Method | 32 | 128 | Live 32 | Live 128 | Separation 32 | Separation 128 | "
                  "Participation 32 | Participation 128 | Error 128 | Fit ms |",
                  "|---|" + "---:|"*10]
        for m in methods:
            values = []
            for field in ("accuracy", "live", "separation", "participation"):
                for cap in CAPS:
                    value = p.mean(m, n, field, cap, mode)
                    values.append(100*value if field == "separation" else value)
            values.extend(p.mean(m, n, field, 128, mode) for field in ("error", "fit_ms"))
            lines.append(f"| {m} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
        for cap in CAPS:
            lines += ["", f"| Dataset at {cap} | " + " | ".join(methods) + " |", "|---|" + "---:|"*len(methods)]
            for j, name in enumerate(p.counts):
                cells = " | ".join(f"{p.groups(m, n, cap=cap, track=mode)[j].mean():.3f}" for m in methods)
                lines.append(f"| {name} | {cells} |")
        lines += ["", "| Adjusted minus | At 32 | At 128 |", "|---|---:|---:|"]
        for m in methods[1:]:
            cells = " | ".join(interval(p.compare("adjust", m, n=n, track=mode, cap=c)[0]) for c in CAPS)
            lines.append(f"| {m} | {cells} |")
        if mode == "normal":
            lines += ["", "| Method | Accuracy at 50 ms | Mean rounds | Adjusted minus method |",
                      "|---|---:|---:|---:|"]
            for m in methods:
                delta = interval(p.compare("adjust", m, n=n, field="timed")[0]) if m != "adjust" else ""
                lines.append(f"| {m} | {p.mean(m, n, 'timed'):.3f} | {p.mean(m, n, 'timed_step'):.2f} | {delta} |")
    lines += ["", "## Other methods and ablations, 640 labels, normal growth, first seed only", "",
              "| Method | 32 | 128 | Adjusted minus method at 32 | At 128 |", "|---|---:|---:|---:|---:|"]
    for m in MAIN + EXTRA:
        values = [p.mean(m, field=0, cap=c) for c in CAPS]
        changes = [interval(p.compare("adjust", m, field=0, cap=c)[0]) if m != "adjust" else "" for c in CAPS]
        lines.append(f"| {m} | {values[0]:.3f} | {values[1]:.3f} | {changes[0]} | {changes[1]} |")
    lines += ["", "## 640 labels, normal growth by seed offset", "", "| Method | Cap | 0 | 10000 | 20000 |",
              "|---|---:|---:|---:|---:|"]
    for m in MAIN:
        for cap in CAPS:
            cells = " | ".join(f"{p.mean(m, field=off, cap=cap):.3f}" for off in prior.OFFSETS)
            lines.append(f"| {m} | {cap} | {cells} |")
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
