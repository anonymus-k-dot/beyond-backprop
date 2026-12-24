"""Test the selected rule on separate evaluation images."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np
import torch
import torchvision

from ncn.src import anchored
from . import blocks
from .diagnose import CAPS, FACTORS, OUT, Diagnostic, measure, save, study

METHODS = FACTORS + ("mispaired", "original")
HERE = Path(__file__).resolve().parent


def sources():
    paths = [HERE / f for f in ("validation.md", "diagnosis.md", "blocks.py", "diagnose.py",
                                 "angles.py", "validate.py")]
    paths.extend(Path(m.__file__) for m in (study, study.splits, study.core, study.rotation, anchored))
    return {p.relative_to(HERE.parents[2]).as_posix(): study.file_hash(p) for p in paths}


class PermutedProbe(anchored.AnchoredRotation):
    def __init__(self, seed):
        super().__init__(seed, "cpu")
        self.rng_order = torch.Generator().manual_seed(seed + 1000000)

    def __call__(self, chart, residual, noise):
        if self.initial is not None:
            residual = residual[torch.randperm(len(residual), generator=self.rng_order)]
        return super().__call__(chart, residual, noise)


def make_rule(method, seed, y):
    if method == "anchor" or method == "frozen":
        return anchored.AnchoredRotation(seed, "cpu", freeze_probes=method == "frozen")
    if method == "mispaired":
        return PermutedProbe(seed)
    if method == "probe":
        return Diagnostic(method, seed, y)
    return study.Proposal("rotated" if method == "current" else "original", seed)


@torch.inference_mode()
def run(folder, download=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta = dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                torchvision=torchvision.__version__, device="cpu", threads=1, sources=sources(), blocks=[])
    rows, seen = [], set()
    for name in blocks.COUNTS:
        for i, seed, pixels, labels, train, held in blocks.pools(name, download):
            for idx in np.concatenate([train, held]):
                key = study.p1.digest(pixels[idx].numpy())
                study.require(key not in seen, "Duplicate across validation blocks")
                seen.add(key)
            meta["blocks"].append(dict(dataset=name, block=i, seed=seed,
                train=study.p1.digest(train.astype("<i8")), held=study.p1.digest(held.astype("<i8")),
                image_hash=study.p1.digest(pixels[np.r_[train, held]].numpy()),
                label_hash=study.p1.digest(labels[np.r_[train, held]].numpy())))
            test, truth = pixels[held].float()/255, labels[held]
            for n in study.p1.BUDGETS:
                x, y = pixels[train[:n]].float()/255, labels[train[:n]]
                jobs = [(False, method) for method in METHODS] + [(True, method) for method in FACTORS]
                for j in np.random.default_rng(seed + n).permutation(len(jobs)):
                    fixed, method = jobs[j]
                    rule = make_rule(method, seed, y)
                    for r in measure(x, y, test, truth, seed, method, fixed, rule):
                        rows.append(dict(dataset=name, block=i, labels=n, seed=seed, **r))
        print(name, len(rows), "records", flush=True)
    study.require(len(seen) == 27600 and len(rows) == 600 * len(CAPS), "Unexpected inventory")
    meta["unique_images"] = len(seen)
    save(folder, "validation.csv", rows)
    meta["validation_sha256"] = study.file_hash(folder / "validation.csv")
    (folder / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT.parent / "runs" / "feedback")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.download)
