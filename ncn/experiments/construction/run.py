"""Train the locked construction comparison without changing the public NCN default."""
import argparse
import csv
import json
from pathlib import Path
import platform
import time

import torch
import torch.nn.functional as F
import numpy as np
import torchvision

from ncn.src import core, rotation
from ncn.experiments.phase1.analyze import load as phase1_records, require
from . import splits
from .pilot import OUT
from .splits import prior

p1 = prior.p1
CAPS = (16, 32, 64, 128)
METHODS = ("original", "rotated", "mispaired", "frozen", "late_mispaired", "shuffled", "covariance", "switch")
HERE = Path(__file__).resolve().parent


def file_hash(path):
    return p1.digest(path.read_bytes().replace(b"\r\n", b"\n"))


def sources():
    paths = [HERE / name for name in ("run.py", "splits.py", "protocol.md", "pilot.py")]
    paths.extend(Path(module.__file__) for module in (core, rotation, prior, p1))
    paths.extend([prior.RESULTS / "manifest.json", p1.RESULTS / "manifest.json", OUT / "pilot.csv"])
    return {p.relative_to(HERE.parents[2]).as_posix(): file_hash(p) for p in paths}


class Proposal:
    """Training-only perturbations of the request stream, with unchanged selection."""

    def __init__(self, method, seed):
        require(method in METHODS, method)
        self.method = method
        self.step = 0
        self.rotation = rotation.Rotation(seed, "cpu")
        self.permutation = torch.Generator().manual_seed(seed + 1000000)
        self.initial = None

    def __call__(self, chart, residual, noise):
        method = self.method
        step = self.step
        self.step += 1
        if method == "covariance":
            g = torch.randn(len(chart), core.PROPOSALS, dtype=chart.dtype, generator=self.rotation.rng)
            return core.from_directions(chart, F.normalize(chart[:, 1:].T @ g, dim=0))
        if method == "frozen":
            if self.initial is None:
                self.initial = residual.clone()
            residual = self.initial
        if method in ("mispaired", "shuffled") or (method in ("late_mispaired", "switch") and step >= 32):
            residual = residual[torch.randperm(len(chart), generator=self.permutation)]
        if method in ("original", "shuffled", "switch"):
            return core.propose(chart, residual, noise)
        return self.rotation(chart, residual, noise)


def fit_path(x, y, seed, method, fixed):
    proposal = Proposal(method, seed)
    snapshots = {}

    def capture(step, model, weights):
        proposal.rotation.observe(step, model, weights)
        if step in CAPS and not fixed:
            snapshots[step] = dict(model, nodes=model["nodes"].copy(), weights=weights)

    start = time.perf_counter()
    final, trace = core._fit(x, y, seed, proposal=proposal, snapshot=capture,
                             max_births=128, fixed_width=fixed)
    milliseconds = 1000 * (time.perf_counter() - start)
    births = sum(b["accepted"] for b in trace["trace"])
    return [(cap, min(cap, births), snapshots.get(cap, final), milliseconds)
            for cap in ((128,) if fixed else CAPS)]


def diversity(model, held):
    """Response similarity among the live features, in order of admission."""
    _, chart = core.inputs(model, core.pixels(held))
    columns = [core.crossing(chart, node["a"], node["d"]) / node["scale"] for node in model["nodes"]]
    if not columns:
        return 0., 0., 0., 0.
    z = prior.standardized(torch.cat(columns, 1))
    gram = z.T @ z
    participation = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
    nearest = gram.abs().triu(1).amax(0).clamp_max(1)
    late = nearest[32:]
    return (float(participation), float(nearest.mean()), float(late.mean()) if len(late) else "",
            float((late >= .95).double().mean()) if len(late) else "")


def measure(x, y, held, truth, seed, method, fixed):
    for cap, births, model, ms in fit_path(x, y, seed, method, fixed):
        live = len(model["nodes"])
        stats = p1.metrics(core.scores(model, x), y, core.scores(model, held), truth,
                           model["weights"], core.READOUT, live)
        participation, nearest, late, high = diversity(model, held)
        yield dict(method=method, track="fixed" if fixed else "normal", cap=cap, births=births, live=live,
                   total=len(held), **stats, participation=participation, nearest=nearest,
                   late=late, high=high, fit_ms=round(ms, 3) if cap == 128 else "")


def old_blocks(name):
    dataset = p1.images(name)
    for group, i, seed, ids, held in prior.partitions(p1.DATASETS.index(name), name, dataset,
                                                      p1.images(name, train=False)):
        if group != "original":
            break
        yield i, seed, dataset.data, dataset.targets, ids, held


@torch.inference_mode()
def run(folder, download=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder.mkdir(exist_ok=True, parents=True)
    ref = phase1_records()
    meta = dict(python=platform.python_version(), torch=str(torch.__version__), torchvision=torchvision.__version__,
                numpy=np.__version__, threads=1, device="cpu", sources=sources(), data={})
    start = time.perf_counter()
    rows = []
    matches = 0
    for sample, datasets in (("fresh", splits.NAMES), ("replay", p1.DATASETS)):
        for name in datasets:
            blocks = splits.pools(name, download) if sample == "fresh" else old_blocks(name)
            data = meta["data"][sample + "/" + name] = dict(blocks=[])
            for i, seed, pixels, labels, ids, test in blocks:
                if i == 0:
                    data.update(images=p1.digest(pixels.numpy()), labels=p1.digest(labels.numpy()))
                data["blocks"].append(dict(seed=seed, train=[p1.digest(ids[:n].astype("<i8")) for n in p1.BUDGETS],
                                           evaluation=p1.digest(test.astype("<i8"))))
                held, truth = pixels[test].float() / 255, labels[test]
                for n in p1.BUDGETS:
                    x, y = pixels[ids[:n]].float() / 255, labels[ids[:n]]
                    starts = {}
                    plans = [(method, False) for method in (METHODS if sample == "fresh" else METHODS[:2])]
                    if sample == "fresh":
                        plans.extend((m, True) for m in METHODS[:2])
                    # Rotate timing order independently of every model's random stream.
                    for pos in np.random.default_rng(seed + n).permutation(len(plans)):
                        method, fixed = plans[pos]
                        for r in measure(x, y, held, truth, seed, method, fixed):
                            if r["cap"] == 32:
                                starts[method] = r["prediction_hash"]
                            if sample == "replay" and method == "original":
                                archived = ref[name, i, n, "growth", "ncn", r["cap"]]
                                require(r["prediction_hash"] == archived["prediction_hash"], "Replay mismatch")
                                matches += 1
                            rows.append(dict(sample=sample, dataset=name, block=i, labels=n, seed=seed, **r))
                    if sample == "fresh":
                        require(starts["original"] == starts["switch"], "Switch differs before branching")
                        require(starts["rotated"] == starts["late_mispaired"], "Mispairing started too soon")
                if (i + 1) % 6 == 0:
                    print(sample, name, i + 1, f"{time.perf_counter()-start:.1f}s", flush=True)
    require(matches == 480, "Incomplete reference comparison")
    meta["replay_matches"] = matches
    with (folder / "runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta["runs_sha256"] = file_hash(folder / "runs.csv")
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(len(rows), "records,", matches, "exact reference predictions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT.parent / "runs" / "construction")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.download)
