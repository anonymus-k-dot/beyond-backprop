"""Optional data checks and public-API replay. See the report for cache requirements."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

import ncn
from .run import OUT, OFFSETS, data, previous, study

require = study.require


def historical():
    refs = {}
    for file in ("validation.csv", "followup.csv"):
        with (previous.screen.OUT / file).open(newline="") as f:
            for r in csv.DictReader(f):
                if r["method"] == "ramp":
                    key = (r["dataset"], int(r["block"]), int(r["labels"]), int(r["seed"]), int(r["cap"]))
                    refs[key] = r["prediction_hash"]
    checks = 0
    for name, i, base, pixels, labels, ids, held in previous.data.pools():
        for n in study.p1.BUDGETS:
            for off in OFFSETS:
                seed = base + off
                for cap in (32, 128):
                    model, _ = ncn.fit_gradual(pixels[ids[:n]].float()/255, labels[ids[:n]], seed, max_births=cap)
                    pred = ncn.scores(model, pixels[held].float()/255).argmax(1)
                    require(study.p1.digest(pred.numpy().astype("u1")) == refs[name, i, n, seed, cap],
                            "Historical ramp prediction changed")
                    checks += 1
    require(checks == len(refs) == 336, "Historical replay count")
    print(checks, "previous ramp predictions matched", flush=True)


def verify(folder):
    seen = set()
    checks = 0
    for name in data.COUNTS:
        meta = json.loads((folder / (name + ".json")).read_text())
        with (folder / (name + ".csv")).open(newline="") as f:
            refs = {(int(r["block"]), int(r["labels"])): r["prediction_hash"] for r in csv.DictReader(f)
                    if r["method"] == "gradual" and r["cap"] == "128" and r["track"] == "normal"
                    and int(r["seed"]) < 745000}
        for i, seed, pixels, labels, ids, held in data.pools(name):
            block = meta["blocks"][i]
            idx = np.r_[ids, held]
            for field, array in (("train", ids.astype("<i8")), ("held", held.astype("<i8")),
                                 ("pixels", pixels[idx].numpy()), ("labels", labels[idx].numpy())):
                require(study.p1.digest(array) == block[field], "Sample changed")
            keys = {study.p1.digest(im) for im in pixels[idx].numpy()}
            require(seen.isdisjoint(keys), "Cross-task duplicates")
            seen.update(keys)
            for n in study.p1.BUDGETS:
                model, _ = ncn.fit_gradual(pixels[ids[:n]].float()/255, labels[ids[:n]], seed, max_births=128)
                pred = ncn.scores(model, pixels[held].float()/255).argmax(1)
                require(study.p1.digest(pred.numpy().astype("u1")) == refs[i, n], "Public fit changed")
                checks += 1
    require(len(seen) == 51300 and checks == 90, "Replay inventory")
    print(len(seen), "unique images and", checks, "public fits matched")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.historical:
        historical()
    verify(args.folder)
