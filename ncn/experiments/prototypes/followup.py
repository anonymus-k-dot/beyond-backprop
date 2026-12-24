"""Exploratory. Does applying the scatter correction only early help retention?"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ncn.src import core, prototypes
from . import analyze, data, run, screen
from .run import prior, study


class Release(prototypes.PrototypeBank):
    """Switch to unadjusted axes on round 33, continuing both random streams."""

    def adjust(self, sums, within):
        self.raw = sums
        return super().adjust(sums, within)

    def directions(self, x, noise):
        if self.step == 32:
            self.sums = self.raw
        return super().directions(x, noise)


@torch.inference_mode()
def experiment(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    analyze.load(folder)
    rows = []
    for name, i, base, pixels, labels, ids, held in data.pools():
        test, truth = pixels[held].float()/255, labels[held]
        for n in study.p1.BUDGETS:
            x, y = pixels[ids[:n]].float()/255, labels[ids[:n]]
            for off in prior.OFFSETS:
                seed = base + off
                for m in ("ramp", "release"):
                    if m == "ramp" and n == 640 and off == 0:
                        continue  # Already measured in the planned comparison.
                    snapshots = {}

                    def capture(step, model, weights):
                        if step == 32:
                            snapshots[step] = dict(model, nodes=model["nodes"].copy(), weights=weights)

                    rule = Release(y, seed) if m == "release" else run.proposal(m, seed, y)
                    final, _ = core._fit(x, y, seed, max_births=128, proposal=rule, snapshot=capture)
                    for cap in run.CAPS:
                        state = snapshots.get(cap, final)
                        pred = core.scores(state, test).argmax(1)
                        rows.append(dict(dataset=name, block=i, labels=n, method=m, cap=cap, seed=seed,
                                         hits=int((pred == truth).sum()), total=len(test), live=len(state["nodes"]),
                                         prediction_hash=study.p1.digest(pred.numpy().astype("u1"))))
        if (i+1) % 5 == 0:
            print(name, i+1, flush=True)
    run.diagnose.save(folder, "followup.csv", rows)


def report(folder=screen.OUT):
    p = analyze.load(folder)
    with (folder / "validation.csv").open(newline="") as f:
        refs = [r for r in csv.DictReader(f) if r["track"] == "normal" and r["method"] in ("adjust", "ramp")]
    with (folder / "followup.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    study.require(len(rows) == 616, "Exploratory row count")
    table = {(r["dataset"], int(r["block"]), int(r["labels"]), r["method"], int(r["cap"]), int(r["seed"])): r
             for r in refs + rows}
    study.require(len(table) == len(refs) + len(rows), "Duplicate rows")
    for j, (name, count) in enumerate(data.COUNTS.items()):
        for i in range(count):
            seeds = [626000 + 100*j + i + off for off in prior.OFFSETS]
            for n in study.p1.BUDGETS:
                for seed in seeds:
                    study.require(table[name, i, n, "adjust", 32, seed]["prediction_hash"] ==
                                  table[name, i, n, "release", 32, seed]["prediction_hash"], "Early change")
                for cap in run.CAPS:
                    for m in ("ramp", "release"):
                        group = [table[name, i, n, m, cap, s] for s in seeds]
                        for r in group:
                            study.require(0 <= int(r["hits"]) <= int(r["total"]) == data.TEST[name], "Invalid score")
                        p.table[name, i, n, "normal", m, cap] = {
                            "accuracy": np.mean([100 * int(r["hits"])/int(r["total"]) for r in group]),
                            "live": np.mean([float(r["live"]) for r in group])}
    lines = ["# Exploratory follow-up", "",
             "These blocks informed the switch. All three seed offsets are averaged per block.",
             "All 168 adjusted and release prediction hashes matched at cap 32. Intervals are descriptive 95%."]
    for n in (640, 80):
        lines += ["", f"## {n} labels", "",
                  "| Method | Accuracy 32 | Accuracy 128 | Live at 128 |", "|---|---:|---:|---:|"]
        for m in ("bank", "current", "frozen", "labels", "adjust", "release", "ramp"):
            lines.append(f"| {m} | {p.mean(m,n,cap=32):.3f} | {p.mean(m,n):.3f} | {p.mean(m,n,'live'):.2f} |")
        lines += ["", "| Change | At 32 | At 128 |", "|---|---:|---:|"]
        for m in ("release", "ramp"):
            for base in ("bank", "adjust", "current", "frozen", "labels"):
                cells = " | ".join(analyze.interval(p.compare(m, base, n=n, cap=c)[0]) for c in run.CAPS)
                lines.append(f"| {m} minus {base} | {cells} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=screen.OUT)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.run:
        experiment(args.folder)
    text = report(args.folder)
    if args.write:
        (args.folder / "followup.md").write_text(text, encoding="utf8")
    print(text)
