"""Exploratory follow-up on the same blocks after inspecting the 128-round reversal."""
import argparse
import csv
import json
from pathlib import Path

import torch

from . import run
from .analyze import load, require


@torch.inference_mode()
def extend(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prior = load(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    previous, _ = run.reference()
    rows = []
    for name in run.DATASETS:
        info = manifest["datasets"][name]
        data = run.images(name)
        require(run.digest(data.data.numpy()) == info["image_hash"], "Image data changed")
        require(run.digest(data.targets.numpy()) == info["labels_hash"], "Labels changed")
        old = previous.get(name, {})
        excluded = set(old.get("evaluation", []))
        for pool in old.get("training", {}).values():
            excluded.update(pool)
        for i, (train, held) in enumerate(run.blocks(data, excluded, info["split_seed"])):
            block = info["blocks"][i]
            require(run.digest(held.astype("<i8")) == block["test"], "Test mismatch")
            test = data.data[held].float() / 255
            for n in run.BUDGETS:
                ids = train[:n]
                require(run.digest(ids.astype("<i8")) == block["train"][str(n)], "Train mismatch")
                x, y = data.data[ids].float() / 255, data.targets[ids]
                for method in run.GROWTH:
                    models = run.trajectory(x, y, block["seed"], method, fixed=True, caps=(32, 64, 128))
                    for cap, (model, births) in models.items():
                        require(len(model["nodes"]) == births == cap, "Width mismatch")
                        values = run.metrics(run.core.scores(model, x), y, run.core.scores(model, test),
                                             data.targets[held], model["weights"], run.core.READOUT, cap)
                        if cap == 32:
                            ref = prior[name, i, n, "fixed", method, 32]
                            require(all(ref[k] == v for k, v in values.items()), "32-feature replay mismatch")
                        else:
                            rows.append(dict(dataset=name, block=i, labels=n, method=method, width=cap,
                                             total=len(held), **values))
        print(name, "complete", flush=True)
    with (folder / "width.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(folder):
    prior = load(folder)
    with (folder / "width.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    values = {(r["dataset"], int(r["block"]), int(r["labels"]), r["method"], int(r["width"])):
              int(r["hits"]) * 100 / int(r["total"]) for r in rows}
    require(len(values) == len(rows) == 2 * len(run.DATASETS) * run.BLOCKS * len(run.BUDGETS) * len(run.GROWTH),
            "Incomplete width follow-up")
    for cap in (32, 64, 128):
        for method in run.GROWTH:
            scores = []
            for name in run.DATASETS:
                for n in run.BUDGETS:
                    if cap == 32:
                        scores.append(sum(prior[name, i, n, "fixed", method, cap]["hits"] * 100 / 1280
                                          for i in range(run.BLOCKS)) / run.BLOCKS)
                    else:
                        scores.append(sum(values[name, i, n, method, cap] for i in range(run.BLOCKS)) / run.BLOCKS)
            print(cap, method, "mean", round(sum(scores) / len(scores), 4), "by setting", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=run.RESULTS)
    parser.add_argument("--run", action="store_true", help="rebuild width.csv before reporting")
    args = parser.parse_args()
    if args.run:
        extend(args.folder)
    summarize(args.folder)
