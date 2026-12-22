"""Development screen on the first four Phase 1 blocks per dataset."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from ncn.experiments.redundancy import run as prior
from ncn.src import core
from ncn.src.rotation import Rotation

VARIANTS = ("original", "linear", "square", "threshold", "weighted", "local", "constant")
OUT = prior.RESULTS.parent / "construction"


class Trial(Rotation):
    def __init__(self, seed, variant):
        super().__init__(seed, "cpu")
        self.variant = variant

    def strength(self, similarity):
        if self.variant == "square":
            return similarity.square()
        if self.variant == "threshold":
            return ((similarity - .45) / .45).clamp(0, 1)
        if self.variant == "constant":
            return torch.full_like(similarity, .75)
        return similarity

    def probes(self, x, requests):
        if self.variant == "local":
            return super().probes(x, requests)
        g = torch.randn(requests.shape, dtype=x.dtype, generator=self.rng)
        if self.variant == "weighted":
            scale = requests.square().mean(0).sqrt().clamp_min(1e-10)
            return x.T @ (g * (1. + requests / scale))
        return x.T @ g


def measure(x, y, held, truth, seed, variant):
    rule = Trial(seed, variant)
    snapshots = {}

    def save(step, model, weights):
        rule.observe(step, model, weights)
        if step == 32:
            snapshots[step] = dict(model, nodes=model["nodes"].copy(), weights=weights)

    proposal = core.propose if variant == "original" else rule
    final, _ = core._fit(x, y, seed, max_births=128, proposal=proposal, snapshot=save)
    for cap in (32, 128):
        model = snapshots.get(cap, final)
        scores = core.scores(model, held)
        hits = int((scores.argmax(1) == truth).sum())
        error = float((scores - torch.nn.functional.one_hot(truth, 10)).square().sum() / len(held))
        yield dict(variant=variant, cap=cap, hits=hits, total=len(held), error=error, live=len(model["nodes"]))


@torch.inference_mode()
def run(folder):
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    for idx, name in enumerate(prior.p1.DATASETS):
        data = prior.p1.images(name)
        for _, block, seed, train, held in prior.partitions(idx, name, data, None):
            if block == 4:
                break
            for n in (80, 640):
                ids = train[:n]
                for v in VARIANTS:
                    for row in measure(data.data[ids].float()/255, data.targets[ids],
                                       data.data[held].float()/255, data.targets[held], seed, v):
                        records.append(dict(dataset=name, block=block, labels=n, **row))
        print(name, flush=True)
    with (folder / "pilot.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def summarize(folder):
    with (folder / "pilot.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for v in VARIANTS:
        for cap in (32, 128):
            group = [r for r in rows if r["variant"] == v and int(r["cap"]) == cap]
            acc = np.array([100 * int(r["hits"]) / int(r["total"]) for r in group])
            print(v, cap, f"{acc.mean():.3f}%", "by budget", acc.reshape(-1, 2).mean(0).round(2),
                  "error", round(np.mean([float(r["error"]) for r in group]), 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT.parent / "runs" / "construction")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run:
        run(args.folder)
    summarize(args.folder)
