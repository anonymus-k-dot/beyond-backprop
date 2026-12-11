"""Compare in-fold and held-fold admission for the same NCN proposal mechanism."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import ncn
import ncn_benchmark as bench


OUT = bench.OUT / "admission"
FOLDS = 4
PER_CLASS = (8, 64)
SEEDS = range(5)
CONTROLS = ("ncn", "fixed_width", "ridge")


def digest(a):
    return hashlib.sha256(np.asarray(a, dtype="<i8").tobytes()).hexdigest()


def fold_ids(labels, seed):
    rng = np.random.default_rng(1600 + seed)
    y = labels.cpu().numpy()
    folds = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        group = rng.permutation(np.flatnonzero(y == c))
        if len(group) % FOLDS or len(group) < FOLDS:
            raise ValueError("Each class must have equal representation in every fold")
        folds[group] = np.arange(len(group)) % FOLDS
    return torch.as_tensor(folds, device=labels.device)


def reserve(labels, pools):
    unused = np.ones(len(labels), dtype=bool)
    unused[pools.ravel()] = False
    rng = np.random.default_rng(16015)
    return np.concatenate([rng.choice(np.flatnonzero(unused & (labels == c)), 250, replace=False)
                           for c in range(10)])


def candidate(base, cache, design, y, build, noise, variant, seed, step):
    """Everything returned here is invariant to changes in the admission labels."""
    f, target = design[build], y[build]
    old_w, residual, inv = ncn.readout(f, target)
    parents = ncn.select_parents({i: h[build] for i, h in cache.items()}, residual)
    chart = ncn.chart_for(base, cache, parents)
    a, d, h, scale = ncn.propose(chart[build], residual, noise, variant, seed, step)
    gains = ncn.gain(f, h, residual, inv)
    j = int(gains.argmax())
    node = dict(id=step, parents=parents, a=a[:, j:j+1].clone(),
                d=d[:, j:j+1].clone(), scale=scale[j].clone())
    column = ncn.crossing(chart @ node["a"], chart @ node["d"]) / node["scale"]
    augmented = torch.cat([design, column], dim=1)
    new_w, _, _ = ncn.readout(augmented[build], target)
    return node, column, float(gains[j]), design @ old_w, augmented @ new_w


@torch.inference_mode()
def fit_rotated(images, labels, seed, variant, held_gate, folds):
    gen = torch.Generator(device=images.device).manual_seed(seed)
    def noise(rows, cols):
        return torch.randn(rows, cols, device=images.device, dtype=torch.float64, generator=gen) / rows**0.5

    projection = noise(196, ncn.SKETCH)
    u = ncn.pixels(images) @ projection
    model = dict(version=1, variant=variant, projection=projection, mean=u.mean(0),
                 scale=u.std(0, unbiased=False).clamp_min(.01), nodes=[])
    base = ncn.scaffold(images, model)
    design = base
    y = F.one_hot(labels, 10).double()
    cache, trace = {}, []
    for step in range(ncn.MAX_BIRTHS):
        fold = step % FOLDS
        build = folds != fold
        node, column, gain, before, after = candidate(base, cache, design, y, build, noise,
                                                       variant, seed, step)
        delta = ((y-before).square() - (y-after).square()).sum(1)
        build_gain, held_gain = float(delta[build].mean()), float(delta[~build].mean())
        gate_gain = held_gain if held_gate else build_gain
        accepted = min(gain, gate_gain) > ncn.NODE_COST
        if accepted:
            model["nodes"].append(node)
            cache[step] = column
            design = torch.cat([design, column], dim=1)
        trace.append(dict(fold=fold, ridge_gain=gain, build_mse_gain=build_gain,
                          held_mse_gain=held_gain, accepted=accepted))
    model["weights"], _, _ = ncn.readout(design, y)
    return model, trace


@torch.inference_mode()
def experiment(out):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this benchmark")
    out.mkdir(parents=True, exist_ok=True)
    runs, manifests = [], {}
    for name in ("fashion", "mnist"):
        train, test = bench.data(name)
        pools = bench.pools(train.targets)
        blind = reserve(train.targets.numpy(), pools)
        assert not np.intersect1d(blind, pools).size
        manifests[name] = dict(holdout_indices=blind.tolist(), holdout_sha256=digest(blind))
        held_x, held_y = train.data[blind].cuda().float()/255, train.targets[blind].cuda()
        test_x, test_y = test.data.cuda().float()/255, test.targets.cuda()
        for seed in SEEDS:
            for per_class in PER_CLASS:
                ids = pools[seed, :per_class].flatten()
                x, y = train.data[ids].cuda().float()/255, train.targets[ids].cuda()
                folds = fold_ids(y, seed)
                modes = [(v, None) for v in CONTROLS]
                modes += [(v, g) for v in ("ncn", "fixed_width") for g in ("build", "held")]
                for variant, gate in modes:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    if gate is None:
                        model, _ = ncn.fit(x, y, seed, variant)
                        trace = []
                    else:
                        model, trace = fit_rotated(x, y, seed, variant, gate=="held", folds)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter()-start
                    p = bench.predict(variant, model, held_x)
                    official = bench.predict(variant, model, test_x)
                    runs.append(dict(dataset=name, seed=seed, total_labels=len(y), variant=variant,
                                     gate=gate or "original", train_indices_sha256=digest(ids),
                                     fold_ids_sha256=digest(folds.cpu().numpy()), trace=trace,
                                     live=len(model["nodes"]), seconds=elapsed,
                                     train_correct=int((ncn.scores(model,x).argmax(1)==y).sum()),
                                     held_correct=int((p==held_y).sum()), held_total=len(held_y),
                                     official_correct=int((official==test_y).sum()), official_total=len(test_y),
                                     held_prediction_sha256=digest(p.cpu().numpy())))
                    if name=="fashion" and seed==0 and per_class==64 and variant=="ncn" and gate=="held":
                        torch.save(model, out/"fashion_ncn.pt")
            print(name, "pool", seed, "complete", flush=True)
    report = dict(gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__), folds=FOLDS,
                  per_class=PER_CLASS, holdout_seed=16015, manifests=manifests, runs=runs)
    (out/"results.json").write_text(json.dumps(report, indent=1)+"\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    experiment(p.parse_args().out)
