"""Run the six proposal changes on known blocks. See screen.md."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ncn.src import core
from ncn.experiments.ranking import run as prior
from ncn.experiments.feedback.diagnose import save
from .trial import Trial

OUT = prior.OUT.parent / "prototypes"
DEFAULT = OUT.parent / "runs" / "prototypes"
VARIANTS = {
    "ramp": (0, True, False),
    "adjust": (4, True, False),
    "strong": (1, True, False),
    "jump": (4, False, False),
    "local": (0, True, True),
    "local_adjust": (4, True, True),
}


@torch.inference_mode()
def run(folder, download=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    for name, i, seed, pixels, labels, ids, held in prior.data.pools(download):
        x, y = pixels[ids].float()/255, labels[ids]
        test, truth = pixels[held].float()/255, labels[held]
        for method, config in VARIANTS.items():
            snapshots = {}

            def capture(step, model, weights):
                if step == 32:
                    snapshots[step] = dict(model, nodes=model["nodes"].copy(), weights=weights)

            model, _ = core._fit(x, y, seed, max_births=128, proposal=Trial(y, seed, *config), snapshot=capture)
            for cap in (32, 128):
                state = snapshots.get(cap, model)
                pred = core.scores(state, test).argmax(1)
                rows.append(dict(dataset=name, block=i, seed=seed, method=method, cap=cap, live=len(state["nodes"]),
                                 hits=int((pred == truth).sum()), total=len(held),
                                 prediction_hash=prior.study.p1.digest(pred.numpy().astype("u1"))))
        if (i+1) % 5 == 0:
            print(name, i+1, flush=True)
    save(folder, "screen.csv", rows)


def summary(folder):
    with (folder / "screen.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    prior.study.require(len(rows) == 420, "Development count")
    with (prior.OUT / "new.csv").open(newline="") as f:
        rows += [r for r in csv.DictReader(f) if r["track"] == "normal" and r["labels"] == "640"
                 and int(r["seed"]) < 530000 and r["cap"] != "64"]
    table = {(r["dataset"], int(r["block"]), r["method"], int(r["cap"])): r for r in rows}
    prior.study.require(len(rows) == len(table) == 770, "Screen pairing")
    scores = {}
    for m in (*prior.ARMS, *VARIANTS):
        for cap in (32, 128):
            values = []
            for j, (name, count) in enumerate(prior.data.COUNTS.items()):
                batch = [table[name, i, m, cap] for i in range(count)]
                for i, r in enumerate(batch):
                    prior.study.require(int(r["seed"]) == 522000 + 100*j + i and int(r["total"]) == 300, "Pairing")
                values.append(np.mean([100*int(r["hits"])/int(r["total"]) for r in batch]))
            scores[m, cap] = np.mean(values)
    eligible = [m for m in VARIANTS if scores[m, 128] >= scores["bank", 128] - .50]
    return scores, max(eligible or VARIANTS, key=lambda m: scores[m, 32])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.run:
        run(args.folder, args.download)
    scores, choice = summary(args.folder)
    for m in (*prior.ARMS, *VARIANTS):
        print(m, round(scores[m, 32], 4), round(scores[m, 128], 4))
    print("Selected", choice)
