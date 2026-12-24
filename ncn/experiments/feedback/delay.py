"""Test the 32-round switch on additional evaluation images. See delay.md."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import blocks, stats, validate
from .diagnose import OUT, measure, save, study
from .robustness import SEEDS
from ncn.src.delayed import DelayedRotation

COUNTS = {"qmnist": 18, "kmnist": 6}
ARMS = ("current", "frozen", "delayed", "both_late")


def pools():
    seen = set()
    for name in blocks.COUNTS:
        pixels, _, train, test = blocks.data(name)
        seen.update(study.p1.digest(pixels[k].numpy()) for k in np.r_[train.flatten(), test.flatten()])
    study.require(len(seen) == 27600, "Validation inventory")
    for j, (name, size) in enumerate(COUNTS.items()):
        rng = np.random.default_rng(91300 + j)
        pixels, labels, old = study.splits.new_data(name)
        excluded = seen.union(study.p1.digest(pixels[k].numpy()) for k in old.flatten())
        if name == "qmnist":
            for train in (True, False):
                excluded.update(study.p1.digest(im) for im in study.p1.images("mnist", train=train).data.numpy())
            ids = blocks.unique_blocks(pixels, labels, excluded, size, 104, rng)
            training, tests = ids[:, :640], ids[:, 640:]
        else:
            train, test = study.p1.images(name), study.p1.images(name, train=False)
            excluded.update(study.p1.digest(im) for im in test.data.numpy())
            prior = study.p1.reference()[0].get(name, {})
            for pool in [prior.get("evaluation", []), *prior.get("training", {}).values()]:
                excluded.update(study.p1.digest(pixels[k].numpy()) for k in pool)
            training = []
            for group, i, _, ids, held in study.prior.partitions(2, name, train, test):
                used = ids if group == "fresh" else np.r_[ids, held]
                excluded.update(study.p1.digest(pixels[k].numpy()) for k in used)
                if group == "original" and 10 <= i < 10 + size:
                    training.append(ids)
            tests = blocks.unique_blocks(pixels, labels, excluded, size, 20, rng)
        for i, (ids, held) in enumerate(zip(training, tests, strict=True)):
            for k in np.r_[ids, held]:
                key = study.p1.digest(pixels[k].numpy())
                study.require(key not in seen, "Repeated image")
                seen.add(key)
            for part in (ids[:80], ids, held):
                study.require(torch.all(labels[part].bincount(minlength=10) == len(part)//10), "Unbalanced")
            yield name, i, 913000 + j*100 + i, pixels, labels, ids, held


@torch.inference_mode()
def run(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for name, i, seed, pixels, labels, ids, held in pools():
        test, truth = pixels[held].float()/255, labels[held]
        digest = study.p1.digest(pixels[np.r_[ids, held]].numpy())
        for n in study.p1.BUDGETS:
            x, y = pixels[ids[:n]].float()/255, labels[ids[:n]]
            for offset in SEEDS:
                s = seed + offset
                for method in np.random.default_rng(s+n).permutation(ARMS):
                    if method in ("delayed", "both_late"):
                        rule = DelayedRotation(s, "cpu", freeze_probes=method == "both_late")
                    else:
                        rule = validate.make_rule(method, s, y)
                    for r in measure(x, y, test, truth, s, method, rule=rule):
                        if r["cap"] in (32, 128):
                            rows.append(dict(dataset=name, block=i, images=digest, labels=n, seed=s,
                                             **{k: r[k] for k in ("method", "cap", "live", "hits", "total",
                                                "prediction_hash", "participation", "error", "fit_ms")}))
        print(name, i+1, flush=True)
    save(folder, "delay.csv", rows)


def summarize(folder):
    with (folder / "delay.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    table = {(r["dataset"], int(r["block"]), int(r["labels"]), r["method"], int(r["cap"]), int(r["seed"])): r
             for r in rows}
    study.require(len(table) == len(rows) == 1152, "Incomplete follow-up")
    pooled = {}
    for j, (name, size) in enumerate(COUNTS.items()):
        for i in range(size):
            seeds = [913000 + j*100 + i + off for off in SEEDS]
            images = set()
            for n in study.p1.BUDGETS:
                for s in seeds:
                    hashes = {table[name, i, n, m, 32, s]["prediction_hash"] for m in ("current", "delayed", "both_late")}
                    study.require(len(hashes) == 1, "Early mismatch")
                for cap in (32, 128):
                    for m in ARMS:
                        batch = [table[name, i, n, m, cap, s] for s in seeds]
                        images.update(r["images"] for r in batch)
                        acc = [100 * int(r["hits"]) / int(r["total"]) for r in batch]
                        extra = {k: np.mean([float(r[k]) for r in batch]) for k in ("live", "participation", "error")}
                        pooled[name, i, n, m, cap] = {"accuracy": np.mean(acc), **extra, **dict(zip(SEEDS, acc))}
            study.require(len(images) == 1, "Mismatched image blocks")
    summary = stats.Study(pooled, COUNTS)
    for m in ARMS:
        print(m, "32", round(summary.mean(m, cap=32), 4), "128", round(summary.mean(m), 4),
              "seeds", [round(summary.mean(m, off), 4) for off in SEEDS],
              "live, participation, error", [round(summary.mean(m, k), 4) for k in ("live", "participation", "error")])
        for name, group in zip(COUNTS, summary.groups(m)):
            print(name, group.mean(axis=0).round(4))
    print("frozen minus current", stats.interval(summary.difference("frozen", "current")), "descriptive")
    for base in ("current", "frozen", "both_late"):
        main = base != "both_late"
        effect = summary.difference("delayed", base, confidence=.975 if main else .95)
        safe = all((a-b).mean() >= -.5 for a, b in zip(summary.groups("delayed"), summary.groups(base)))
        passed = effect[0] >= .25 and effect[1] > 0 and safe
        outcome = ("pass" if passed else "fail") if main else "descriptive"
        print("delayed minus", base, stats.interval(effect), outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run:
        run(args.folder)
    summarize(args.folder)
