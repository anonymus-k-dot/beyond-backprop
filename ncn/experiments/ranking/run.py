"""Train the paired ranking study and store per-block evidence, never weights."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import PIL
import torch
import torch.nn.functional as F

from ncn.src import core, rotation, ranking
from ncn.experiments.construction import run as study
from ncn.experiments.feedback import blocks, diagnose
from . import data

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "ranking"
DEFAULT = OUT.parent / "runs" / "ranking"
ARMS = ("current", "frozen", "labels", "bank", "images")
CONTROLS = ("bank_initial", "bank_random", "images_random")
OFFSETS = (0, 10000, 20000)
CAPS = (32, 64, 128)
MS = 50


def sources():
    paths = [HERE / "protocol.md", Path(__file__)]
    paths.extend(Path(m.__file__) for m in (data, core, ranking, rotation, blocks, study, study.p1, diagnose))
    return {p.relative_to(HERE.parents[2]).as_posix(): study.file_hash(p) for p in paths}


def proposal(method, seed, y):
    if method in ("current", "frozen"):
        return study.Proposal("rotated" if method == "current" else method, seed)
    if method == "labels":
        return ranking.LabelRotation(y, seed)
    study.require(method in ("bank", "images"), "Unknown rule")
    return ranking.Bank(seed, y.device, y if method == "bank" else None)


def fit(x, y, seed, method, fixed=False):
    """Measure one trajectory. All held-out operations occur after this returns."""
    start = time.perf_counter()
    rule = proposal(method, seed, y)
    observer = getattr(rule, "rotation", rule)
    snapshots = {}
    timed = None

    def capture(step, model, weights):
        nonlocal timed
        if hasattr(observer, "observe"):
            observer.observe(step, model, weights)
        elapsed = 1000 * (time.perf_counter() - start)
        record_time = not fixed and (elapsed <= MS or step == 0)
        if step in CAPS or record_time:
            state = dict(model, nodes=model["nodes"].copy(), weights=weights)
            if step in CAPS:
                snapshots[step] = state
            if record_time:
                timed = (step, state)

    final, trace = core._fit(x, y, seed, max_births=128, proposal=rule, snapshot=capture, fixed_width=fixed)
    elapsed = 1000 * (time.perf_counter() - start)
    births = sum(r["accepted"] for r in trace["trace"])
    for cap in CAPS:
        snapshots.setdefault(cap, final)
    return snapshots, births, elapsed, timed


def control(x, y, seed, method):
    """Replay a fixed bank and change only selection. Refit the true readout."""
    source, rank = method.split("_")
    rule = proposal(source, seed, y)
    model, _ = core.fit(x, y, seed, max_births=0)
    design, chart = core.inputs(model, core.pixels(x))
    target = F.one_hot(y, 10).double()
    _, initial, inv = core.readout(design, target)
    draw = torch.Generator().manual_seed(seed)
    selector = torch.Generator().manual_seed(seed + 2000000)

    def noise(n, k):
        return torch.randn(n, k, generator=draw, dtype=torch.double) / n**.5

    study.require(torch.equal(noise(196, core.SKETCH), model["projection"]), "Projection changed")
    snapshots = {}
    current = initial
    for step in range(1, 129):
        a, d, candidates, scale = rule(chart, None, noise)
        if rank == "random":
            j = int(torch.randint(core.PROPOSALS, (), generator=selector))
        else:
            study.require(rank in ("initial", "current"), "Unknown ranker")
            signal = initial if rank == "initial" else current
            j = int(core.gain(design, candidates, signal, inv).argmax())
        model["nodes"].append(dict(id=step-1, a=a[:, j:j+1].clone(), d=d[:, j:j+1].clone(), scale=scale[j].clone()))
        design = torch.cat([design, candidates[:, j:j+1]], 1)
        model["weights"], current, inv = core.readout(design, target)
        if step in CAPS:
            snapshots[step] = dict(model, nodes=model["nodes"].copy())
    return snapshots


def retrospective(download):
    for name in blocks.COUNTS:
        for record in blocks.pools(name, download):
            yield name, *record


def records(x, y, test, truth, seed, method, fixed):
    if method in CONTROLS:
        models = control(x, y, seed, method)
        births, ms, timed = 128, None, None
    else:
        models, births, ms, timed = fit(x, y, seed, method, fixed)
    for cap, model in models.items():
        scores = core.scores(model, test)
        hits = int((scores.argmax(1) == truth).sum())
        error = float((scores - F.one_hot(truth, 10)).square().sum() / len(test))
        participation = study.diversity(model, test)[0]
        timed_hits = timed_step = ""
        if cap == 128 and timed is not None:
            timed_step, checkpoint = timed
            timed_hits = int((core.scores(checkpoint, test).argmax(1) == truth).sum())
        yield dict(seed=seed, method=method, track="fixed" if fixed else "normal", cap=cap,
                   hits=hits, total=len(test), live=len(model["nodes"]), births=min(cap, births),
                   error=round(error, 8), participation=round(participation, 6),
                   fit_ms=round(ms, 3) if cap == 128 and ms is not None else "",
                   timed_step=timed_step, timed_hits=timed_hits,
                   prediction_hash=study.p1.digest(scores.argmax(1).numpy().astype("u1")))


@torch.inference_mode()
def run(folder, panel, download=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    primary = panel == "new"
    pools = data.pools if primary else retrospective
    rows, inventory, seen = [], [], set()
    for name, i, base, pixels, labels, ids, held in pools(download):
        index = np.r_[ids, held]
        for image in pixels[index].numpy():
            key = study.p1.digest(image)
            study.require(key not in seen, "Duplicate image")
            seen.add(key)
        inventory.append(dict(dataset=name, block=i, seed=base, pixels=study.p1.digest(pixels[index].numpy()),
                              labels=study.p1.digest(labels[index].numpy()), indices=study.p1.digest(index.astype("<i8"))))
        test, truth = pixels[held].float()/255, labels[held]
        for n in study.p1.BUDGETS:
            x, y = pixels[ids[:n]].float()/255, labels[ids[:n]]
            for off in OFFSETS if primary else (0,):
                seed = base + off
                jobs = [(m, False) for m in ARMS]
                if primary and n == 640 and off == 0:
                    jobs.extend((m, True) for m in ARMS + CONTROLS)
                for j in np.random.default_rng(seed+n).permutation(len(jobs)):
                    method, fixed = jobs[j]
                    for record in records(x, y, test, truth, seed, method, fixed):
                        rows.append(dict(dataset=name, block=i, labels=n, **record))
        print(panel, name, i+1, len(rows), flush=True)
    diagnose.save(folder, panel + ".csv", rows)
    manifest = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                    pillow=PIL.__version__, device="cpu", threads=1, sources=sources(), blocks=inventory,
                    unique_images=len(seen), csv_sha256=study.file_hash(folder / (panel + ".csv")))
    (folder / (panel + ".json")).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--panel", choices=("new", "replay", "all"), default="all")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    for panel in (("new", "replay") if args.panel == "all" else (args.panel,)):
        run(args.folder, panel, args.download)
