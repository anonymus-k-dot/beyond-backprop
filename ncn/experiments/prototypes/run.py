"""Locked follow-up. Save block-level measurements and reproducibility information."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from ncn.src import anchored, core, delayed, prototypes, rotation, ranking
from ncn.experiments.ranking import run as prior
from ncn.experiments.construction import run as study
from ncn.experiments.feedback import blocks, diagnose
from . import data, screen, trial

HERE = Path(__file__).resolve().parent
MAIN = ("adjust", "bank", "labels", "images", "current", "frozen")
EXTRA = ("original", "anchor", "delayed", "ramp", "jump")
FIXED = ("adjust", "bank", "labels", "current", "frozen")
CAPS = (32, 128)


def sources():
    paths = [HERE / name for name in ("protocol.md", "screen.md", "run.py")]
    paths += [Path(m.__file__) for m in (data, screen, trial, prototypes, ranking, core, rotation, anchored,
                                         delayed, prior, prior.data, study, study.splits, study.p1, blocks)]
    return {p.relative_to(HERE.parents[2]).as_posix(): study.file_hash(p) for p in paths}


def proposal(method, seed, y):
    if method == "adjust":
        return prototypes.PrototypeBank(y, seed)
    if method == "original":
        return core.propose
    if method == "anchor":
        return anchored.AnchoredRotation(seed, y.device)
    if method == "delayed":
        return delayed.DelayedRotation(seed, y.device)
    if method in ("ramp", "jump"):
        return trial.Trial(y, seed, *screen.VARIANTS[method])
    return prior.proposal(method, seed, y)


def fit(x, y, seed, method, fixed):
    start = time.perf_counter()
    rule = proposal(method, seed, y)
    observer = getattr(getattr(rule, "rotation", rule), "observe", None)
    snapshots = {}
    timed = None

    def capture(step, model, weights):
        nonlocal timed
        if observer is not None:
            observer(step, model, weights)
        within = not fixed and (step == 0 or (time.perf_counter() - start) * 1000 <= prior.MS)
        if within or step in CAPS:
            state = dict(model, weights=weights, nodes=model["nodes"].copy())
            if step in CAPS:
                snapshots[step] = state
            if within:
                timed = step, state

    model, trace = core._fit(x, y, seed, max_births=128, fixed_width=fixed, proposal=rule, snapshot=capture)
    elapsed = 1000 * (time.perf_counter() - start)
    for cap in CAPS:
        snapshots.setdefault(cap, model)
    return snapshots, sum(r["accepted"] for r in trace["trace"]), elapsed, timed


def features(model, test, truth):
    if not model["nodes"]:
        return 0., 0.
    _, chart = core.inputs(model, core.pixels(test))
    raw = torch.cat([core.crossing(chart, node["a"], node["d"]) / node["scale"] for node in model["nodes"]], 1)
    z = F.normalize(raw - raw.mean(0), dim=0)
    gram = z.T @ z
    participation = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
    target = F.one_hot(truth, 10).double()
    class_sums = target.T @ z
    fraction = (class_sums.square() / target.sum(0).clamp_min(1)[:, None]).sum(0)
    return float(participation), float(fraction.mean())


def measure(x, y, test, truth, seed, method, fixed):
    models, births, ms, timed = fit(x, y, seed, method, fixed)
    for cap, model in models.items():
        score = core.scores(model, test)
        pred = score.argmax(1)
        err = float((score - F.one_hot(truth, 10)).square().sum() / len(test))
        participation, separation = features(model, test, truth)
        timed_hits = step = ""
        if cap == 128 and timed is not None:
            step, prefix = timed
            timed_hits = int((core.scores(prefix, test).argmax(1) == truth).sum())
        yield dict(method=method, seed=seed, track="fixed" if fixed else "normal", cap=cap,
                   hits=int((pred == truth).sum()), total=len(test), live=len(model["nodes"]),
                   births=min(cap, births), error=round(err, 8), participation=round(participation, 6),
                   separation=round(separation, 7), fit_ms=round(ms, 3) if cap == 128 else "",
                   timed_step=step, timed_hits=timed_hits, prediction_hash=study.p1.digest(pred.numpy().astype("u1")))


@torch.inference_mode()
def run(folder, download=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    study.require(screen.summary(folder)[1] == "adjust", "Development selection changed")
    inventory, rows = [], []
    for name, i, base, pixels, labels, ids, held in data.pools(download):
        indices = np.r_[ids, held]
        inventory.append(dict(dataset=name, block=i, seed=base, train=study.p1.digest(ids.astype("<i8")),
                              held=study.p1.digest(held.astype("<i8")), pixels=study.p1.digest(pixels[indices].numpy()),
                              labels=study.p1.digest(labels[indices].numpy())))
        test, truth = pixels[held].float()/255, labels[held]
        for n in study.p1.BUDGETS:
            x, y = pixels[ids[:n]].float()/255, labels[ids[:n]]
            for offset in prior.OFFSETS:
                seed = base + offset
                jobs = [(m, False) for m in MAIN]
                if n == 640 and offset == 0:
                    jobs += [(m, False) for m in EXTRA] + [(m, True) for m in FIXED]
                for j in np.random.default_rng(seed+n).permutation(len(jobs)):
                    m, fixed = jobs[j]
                    for record in measure(x, y, test, truth, seed, m, fixed):
                        rows.append(dict(dataset=name, block=i, labels=n, **record))
        print(name, i+1, len(rows), flush=True)
    study.require(len(rows) == 2576, "Unexpected inventory")
    diagnose.save(folder, "validation.csv", rows)
    hashes = {f: study.file_hash(folder / f) for f in ("screen.csv", "validation.csv")}
    meta = dict(python=platform.python_version(), torch=str(torch.__version__), torchvision=torchvision.__version__,
                numpy=np.__version__, device="cpu", threads=1, sources=sources(), blocks=inventory, files=hashes,
                previous=study.file_hash(prior.OUT / "new.csv"))
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=screen.DEFAULT)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.download)
