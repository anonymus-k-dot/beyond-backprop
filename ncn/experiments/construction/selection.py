"""Exploratory decomposition of residual use in construction and selection."""
import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from . import run
from .analyze import load, paired

CONDITIONS = {
    "rotated": ("rotated", "current"),
    "mispaired": ("mispaired", "current"),
    "frozen": ("frozen", "current"),
    "late_mispaired": ("late_mispaired", "current"),
    "rank_frozen": ("rotated", "frozen"),
    "rank_mispaired": ("rotated", "mispaired"),
    "late_rank_mispaired": ("rotated", "late"),
    "both_mispaired": ("mispaired", "mispaired"),
}


def path(x, y, seed, condition):
    """The only change to candidate ranking is which residual enters the gain numerator."""
    proposal_name, rank = CONDITIONS[condition]
    proposal = run.Proposal(proposal_name, seed)
    rng = torch.Generator().manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed + 2000000)

    def noise(n, k):
        return torch.randn(n, k, generator=rng, dtype=torch.double) / n**.5

    core = run.core
    model, _ = core.fit(x, y, seed, max_births=0)
    run.require(torch.equal(noise(196, core.SKETCH), model["projection"]), "RNG mismatch")
    design, chart = core.inputs(model, core.pixels(x))
    target = F.one_hot(y, 10).double()
    _, initial, inv = core.readout(design, target)
    residual = initial
    proposal.rotation.observe(0, model, model["weights"])
    for step in range(128):
        a, d, candidates, scale = proposal(chart, residual, noise)
        score_residual = initial if rank == "frozen" else residual
        if rank == "mispaired" or (rank == "late" and step >= 32):
            score_residual = residual[torch.randperm(len(y), generator=shuffle)]
        j = int(core.gain(design, candidates, score_residual, inv).argmax())
        model["nodes"].append(dict(id=step, a=a[:, j:j+1].clone(), d=d[:, j:j+1].clone(), scale=scale[j].clone()))
        design = torch.cat([design, candidates[:, j:j+1]], 1)
        model["weights"], residual, inv = core.readout(design, target)
        if step + 1 in (32, 128):
            yield step + 1, dict(model, nodes=model["nodes"].copy())


@torch.inference_mode()
def experiment(folder):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    previous = load(folder)
    rows = []
    for name in run.splits.NAMES:
        for block, seed, pixels, labels, ids, held in run.splits.pools(name):
            test, truth = pixels[held].float()/255, labels[held]
            for n in run.p1.BUDGETS:
                x, y = pixels[ids[:n]].float()/255, labels[ids[:n]]
                hashes = {}
                for method in CONDITIONS:
                    for cap, model in path(x, y, seed, method):
                        logits = run.core.scores(model, test)
                        pred = logits.argmax(1)
                        digest = run.p1.digest(pred.numpy().astype("u1"))
                        hashes[method, cap] = digest
                        rows.append(dict(dataset=name, block=block, labels=n, method=method,
                                         width=cap, hits=int((pred == truth).sum()), total=len(held),
                                         prediction_hash=digest))
                ref = previous["fresh", name, block, n, "rotated", "fixed", 128]
                run.require(hashes["rotated", 128] == ref["prediction_hash"], "Primary mismatch")
                for branch in ("late_rank_mispaired", "late_mispaired"):
                    run.require(hashes["rotated", 32] == hashes[branch, 32], "Early branch mismatch")
        print(name, "complete", flush=True)
    with (folder / "selection.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary(folder):
    rows = {}
    with (folder / "selection.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = ("fresh", r["dataset"], int(r["block"]), int(r["labels"]), r["method"], "fixed", int(r["width"]))
            run.require(key not in rows and 0 <= int(r["hits"]) <= int(r["total"]) == 400, "Invalid selection row")
            rows[key] = dict(accuracy=100 * int(r["hits"]) / int(r["total"]))
    run.require(len(rows) == 960, "Incomplete selection results")
    from .analyze import mean, interval
    for method in CONDITIONS:
        acc = [mean(rows, method, cap=cap, track="fixed") for cap in (32, 128)]
        delta = paired(rows, "rotated", method, track="fixed")
        print(f"{method:22} {acc[0]:.3f}% {acc[1]:.3f}%   rotated minus method {interval(delta)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=run.OUT)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.run:
        experiment(args.folder)
    summary(args.folder)
