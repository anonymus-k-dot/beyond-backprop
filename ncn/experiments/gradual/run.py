"""Run the independent schedule test. Use one output pair per dataset."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np
import PIL
import torch

from ncn.src import core, gradual
from ncn.experiments.prototypes import run as previous
from ncn.experiments.construction import run as study
from ncn.experiments.feedback.diagnose import save
from . import data

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "results" / "gradual"
DEFAULT = OUT.parent / "runs" / "gradual"
CAPS = (16, 32, 64, 128, 256)
MAIN = ("gradual", "immediate", "adjust", "current", "frozen")
EXTRA = ("bank", "labels", "images", "original", "anchor", "delayed")
FIXED = ("gradual", "immediate")
OFFSETS = (0, 10000, 20000)


class Immediate(gradual.GradualBank):
    """Change only the sine schedule. The first batch remains unrotated."""
    def strength(self, step):
        return .90


def sources():
    files = [Path(__file__), HERE / "protocol.md", Path(data.__file__), Path(gradual.__file__)]
    return {**previous.sources(), **{p.relative_to(HERE.parents[2]).as_posix(): study.file_hash(p) for p in files}}


def fit(x, y, seed, method, fixed=False):
    if method in FIXED:
        cls = gradual.GradualBank if method == "gradual" else Immediate
        rule = cls(y, seed)
    else:
        rule = previous.proposal(method, seed, y)
    observer = getattr(getattr(rule, "rotation", rule), "observe", None)
    snapshots = {}

    def capture(step, model, weights):
        if observer is not None:
            observer(step, model, weights)
        if step in CAPS:
            snapshots[step] = dict(model, weights=weights, nodes=model["nodes"].copy())

    final, trace = core._fit(x, y, seed, max_births=max(CAPS), fixed_width=fixed, proposal=rule, snapshot=capture)
    births = sum(r["accepted"] for r in trace["trace"])
    for cap in CAPS:
        yield cap, min(cap, births), snapshots.get(cap, final)


def measure(x, y, test, truth, seed, method, fixed):
    for cap, births, model in fit(x, y, seed, method, fixed):
        values = core.scores(model, test)
        pred = values.argmax(1)
        participation = separation = ""
        if cap in (32, 128, 256):
            p, s = previous.features(model, test, truth)
            participation, separation = round(p, 6), round(s, 7)
        yield dict(method=method, track="fixed" if fixed else "normal", seed=seed, cap=cap,
                   hits=int((pred == truth).sum()), total=len(test), births=births, live=len(model["nodes"]),
                   participation=participation, separation=separation,
                   prediction_hash=study.p1.digest(pred.numpy().astype("u1")))


@torch.inference_mode()
def run(name, folder, download=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, inventory = [], []
    for i, base, pixels, labels, ids, held in data.pools(name, download):
        idx = np.r_[ids, held]
        inventory.append(dict(block=i, seed=base, train=study.p1.digest(ids.astype("<i8")),
                              held=study.p1.digest(held.astype("<i8")), pixels=study.p1.digest(pixels[idx].numpy()),
                              labels=study.p1.digest(labels[idx].numpy())))
        test, truth = pixels[held].float()/255, labels[held]
        for n in study.p1.BUDGETS:
            x, y = pixels[ids[:n]].float()/255, labels[ids[:n]]
            for off in OFFSETS:
                seed = base + off
                jobs = [(m, False) for m in MAIN]
                if off == 0:
                    jobs += [(m, False) for m in EXTRA] + [(m, True) for m in FIXED]
                for j in np.random.default_rng(seed+n).permutation(len(jobs)):
                    method, fixed = jobs[j]
                    for r in measure(x, y, test, truth, seed, method, fixed):
                        rows.append(dict(dataset=name, block=i, labels=n, **r))
        print(name, i+1, len(rows), flush=True)
    study.require(len(rows) == 3450, "Incomplete dataset")
    save(folder, name + ".csv", rows)
    meta = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                pillow=PIL.__version__, device="cpu", threads=1, sources=sources(), blocks=inventory,
                csv_sha256=study.file_hash(folder / (name + ".csv")))
    if name == "svhn":
        import scipy
        meta["scipy"] = scipy.__version__
    (folder / (name + ".json")).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--dataset", choices=data.COUNTS)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    for task in ([args.dataset] if args.dataset else data.COUNTS):
        run(task, args.folder, args.download)
