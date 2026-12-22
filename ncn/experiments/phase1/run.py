"""Run the locked Phase 1 protocol. No weights or image files are saved."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
import torch.nn.functional as F

from ncn.experiments.replay import reference
from ncn.src import core
from shared.datasets import images

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results" / "phase1"
DATASETS = ("mnist", "fashion", "kmnist")
BLOCKS = 20
BUDGETS = (80, 640)
CAPS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
GROWTH = ("ncn", "frozen", "shuffled", "random")
PENALTIES = (0.01, 0.1, 0.3, 1., 3., 10., 30., 100.)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_hashes():
    paths = [HERE / "protocol.md", HERE / "run.py", Path(core.__file__),
             HERE.parent / "indices.json", HERE.parent / "replay.py", HERE.parents[2] / "shared" / "datasets" / "__init__.py"]
    return {p.relative_to(HERE.parents[2]).as_posix(): digest(p.read_bytes().replace(b"\r\n", b"\n"))
            for p in paths}


def blocks(data, excluded, seed):
    """Each unique pixel array has at most one role across all 20 blocks."""
    raw = data.data.numpy()
    labels = data.targets.numpy()
    seen = {digest(raw[i]) for i in excluded}
    classes = [[] for _ in range(10)]
    for i, image in enumerate(raw):
        key = digest(image)
        if key not in seen:
            classes[labels[i]].append(i)
            seen.add(key)
    rng = np.random.default_rng(seed)
    per_class = BLOCKS * (64 + 128)
    if min(map(len, classes)) < per_class:
        raise ValueError("Insufficient distinct images")
    ordered = np.stack([rng.permutation(c)[:per_class] for c in classes], axis=1)
    for block in ordered.reshape(BLOCKS, 192, 10):
        yield block[:64].flatten(), block[64:].flatten()


def proposal_for(method, seed):
    if method == "ncn":
        return core.propose
    if method == "random":
        def random_directions(chart, residual, noise):
            directions = F.normalize(noise(chart.shape[1] - 1, core.PROPOSALS), dim=0)
            return core.from_directions(chart, directions)
        return random_directions
    if method == "shuffled":
        generator = torch.Generator().manual_seed(seed + 1000000)

        def shuffled(chart, residual, noise):
            order = torch.randperm(len(residual), generator=generator)
            return core.propose(chart, residual[order], noise)
        return shuffled
    if method != "frozen":
        raise ValueError(method)
    initial = None

    def frozen(chart, residual, noise):
        nonlocal initial
        if initial is None:
            initial = residual.clone()
        return core.propose(chart, initial, noise)
    return frozen


def trajectory(x, y, seed, method, *, fixed=False, caps=CAPS):
    snapshots = {}

    def save(step, model, weights):
        if step in caps:
            # Later pruning mutates the node list, never the retained node tensors.
            snapshots[step] = (dict(model, nodes=model["nodes"].copy(), weights=weights), step)

    final, trace = core._fit(x, y, seed, max_births=max(caps), fixed_width=fixed,
                             proposal=proposal_for(method, seed), snapshot=save)
    births = sum(e["accepted"] for e in trace["trace"])
    return {cap: snapshots.get(cap, (final, births)) for cap in caps}


def ridge_design(train, test):
    mean = train.mean(0)

    def transform(x):
        return torch.cat([torch.ones_like(x[:, :1]), F.normalize(x - mean, dim=1)], 1)

    return transform(train), transform(test)


def ridge_weights(design, target, penalty):
    gram = design.T @ design
    gram.diagonal()[1:].add_(penalty)
    return torch.linalg.solve(gram, design.T @ target)


def direct_ridge(x, y, held):
    # Each consecutive group of ten contains one of each class.
    train = core.pixels(x)
    target = F.one_hot(y, 10).double()
    fold = torch.arange(len(y)) // 10 % 4
    validation = torch.empty(len(PENALTIES), *target.shape, dtype=target.dtype)
    for i in range(4):
        keep = fold != i
        design, val = ridge_design(train[keep], train[~keep])
        for j, penalty in enumerate(PENALTIES):
            validation[j, ~keep] = val @ ridge_weights(design, target[keep], penalty)
    hits = (validation.argmax(2) == y).sum(1)
    errors = (validation - target).square().sum((1, 2))
    best = min(range(len(PENALTIES)), key=lambda j: (-int(hits[j]), float(errors[j]), PENALTIES[j]))
    penalty = PENALTIES[best]
    design, test = ridge_design(train, core.pixels(held))
    weights = ridge_weights(design, target, penalty)
    return design @ weights, test @ weights, weights, penalty


def metrics(train, y, test, truth, weights, penalty, live=0):
    loss = (train - F.one_hot(y, 10)).square().sum() / len(y)
    objective = loss + penalty * weights[1:].square().sum() + core.NODE_COST * live
    pred = test.argmax(1)
    return dict(train_hits=int((train.argmax(1) == y).sum()), hits=int((pred == truth).sum()),
                error=float((test - F.one_hot(truth, 10)).square().sum() / len(truth)),
                objective=float(objective), prediction_hash=digest(pred.numpy().astype("u1")))


def compare(x, y, held, truth, seed):
    train, test, weights, penalty = direct_ridge(x, y, held)
    yield dict(track="direct", method="ridge", cap=0, births=0, live=0, ridge_sum=penalty,
               **metrics(train, y, test, truth, weights, penalty / len(y)))
    for track in ("growth", "fixed", "null"):
        labels = y
        if track == "null":
            perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed + 2000000))
            labels = y[perm]
        for method in (GROWTH if track != "null" else ("ncn",)):
            models = trajectory(x, labels, seed, method, fixed=track == "fixed",
                                caps=CAPS if track == "growth" else (32,))
            for cap, (model, births) in models.items():
                live = len(model["nodes"])
                values = metrics(core.scores(model, x), labels, core.scores(model, held), truth,
                                 model["weights"], core.READOUT, live)
                yield dict(track=track, method=method, cap=cap, births=births, live=live,
                           ridge_sum=core.READOUT * len(y), **values)


@torch.inference_mode()
def run(out, download=False):
    import torchvision

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    previous, _ = reference()
    manifest = dict(python=platform.python_version(), numpy=np.__version__, torch=str(torch.__version__),
                    torchvision=torchvision.__version__, device="cpu", threads=1,
                    sources=source_hashes(), datasets={})
    rows = []
    for index, name in enumerate(DATASETS):
        data = images(name, download=download)
        old = previous.get(name, {})
        excluded = set(old.get("evaluation", []))
        for pool in old.get("training", {}).values():
            excluded.update(pool)
        split_seed = 73101 + index
        info = dict(image_hash=digest(data.data.numpy()), labels_hash=digest(data.targets.numpy()),
                    split_seed=split_seed, excluded_indices=len(excluded), blocks=[])
        manifest["datasets"][name] = info
        for block, (train, held) in enumerate(blocks(data, excluded, split_seed)):
            seed = 88000 + 100 * index + block
            info["blocks"].append(dict(seed=seed, test=digest(held.astype("<i8")),
                                       train={str(n): digest(train[:n].astype("<i8")) for n in BUDGETS}))
            test = data.data[held].float() / 255
            for n in BUDGETS:
                ids = train[:n]
                x, y = data.data[ids].float() / 255, data.targets[ids]
                for result in compare(x, y, test, data.targets[held], seed):
                    rows.append(dict(dataset=name, block=block, seed=seed, labels=n, total=len(held), **result))
            if (block + 1) % 5 == 0:
                print(f"{name} {block + 1}/{BLOCKS} blocks  {time.perf_counter() - started:.1f}s", flush=True)
    with (out / "runs.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    manifest["runs_sha256"] = digest((out / "runs.csv").read_bytes())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(f"{len(rows)} measurements saved in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS.parent / "runs" / "phase1")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(args.out, args.download)
