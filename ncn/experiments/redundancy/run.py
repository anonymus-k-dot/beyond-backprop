"""Paired fixed-width diagnostics. The public NCN learner stays unchanged."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ncn.experiments.phase1 import run as p1
from ncn.experiments.phase1.analyze import load, require
from ncn.src import core

HERE = Path(__file__).resolve().parent
RESULTS = p1.RESULTS.parent / "redundancy"
WIDTHS = (16, 32, 64, 96, 128)
METHODS = ("ncn", "shuffled", "diverse", "placebo", "switch", "contrasts", "covariance")
REPLACEMENTS = ("swap_classes", "swap_two_classes", "swap_contrasts")
FRESH = 12


def sources():
    return {p.relative_to(HERE.parents[2]).as_posix(): p1.digest(p.read_bytes().replace(b"\r\n", b"\n"))
            for p in (HERE / "protocol.md", HERE / "run.py", p1.RESULTS / "manifest.json",
                      p1.RESULTS / "width.csv", Path(p1.__file__), Path(core.__file__))}


def fresh_blocks(train, test, excluded, seed):
    raw = train.data.numpy()
    seen = {p1.digest(raw[i]) for i in excluded}
    rng = np.random.default_rng(seed)

    def draw(data, count):
        classes = [[] for _ in range(10)]
        for idx, (image, y) in enumerate(zip(data.data.numpy(), data.targets.numpy())):
            key = p1.digest(image)
            if key not in seen:
                classes[y].append(idx)
                seen.add(key)
        require(min(map(len, classes)) >= count * FRESH, "Too few distinct images")
        chosen = np.stack([rng.permutation(c)[:count * FRESH] for c in classes], axis=1)
        return chosen.reshape(FRESH, count * 10)

    return zip(draw(train, 64), draw(test, 72))


def partitions(index, name, train, test):
    info = json.loads((p1.RESULTS / "manifest.json").read_text())["datasets"][name]
    require(p1.digest(train.data.numpy()) == info["image_hash"], "Training images changed")
    require(p1.digest(train.targets.numpy()) == info["labels_hash"], "Training labels changed")
    prior = p1.reference()[0].get(name, {})
    excluded = set(prior.get("evaluation", []))
    for ids in prior.get("training", {}).values():
        excluded.update(ids)
    original = list(p1.blocks(train, excluded, info["split_seed"]))
    for i, (ids, held) in enumerate(original):
        block = info["blocks"][i]
        require(p1.digest(held.astype("<i8")) == block["test"], "Old evaluation indices changed")
        for n in p1.BUDGETS:
            require(p1.digest(ids[:n].astype("<i8")) == block["train"][str(n)], "Old train indices changed")
        excluded.update(ids)
        excluded.update(held)
        yield "original", i, block["seed"], ids, held
    for i, (ids, held) in enumerate(fresh_blocks(train, test, excluded, 19631 + index)):
        yield "fresh", i, 151000 + 100 * index + i, ids, held


def standardized(h):
    return F.normalize(h - h.mean(0), dim=0)


def nearest(previous, proposed):
    if not previous.shape[1]:
        return proposed.new_zeros(proposed.shape[1])
    return (previous.T @ proposed).abs().amax(0).clamp_max(1)


def choose(gains, correlations, mode, generator):
    if mode in ("diverse", "placebo"):
        weights = 1 - correlations.square()
        if mode == "placebo":
            weights = weights[torch.randperm(len(weights), generator=generator)]
        return int((gains * weights).argmax())
    return int(gains.argmax())


def train_features(x, y, seed, method, *, audit=None):
    """Trace the production proposal and gain calculations without cost stopping."""
    require(method in METHODS + REPLACEMENTS, "Unknown method")
    model, _ = core.fit(x, y, seed, max_births=0)
    base, chart = core.inputs(model, core.pixels(x))
    target = F.one_hot(y, 10).double()
    generator = torch.Generator().manual_seed(seed)
    placebo = torch.Generator().manual_seed(seed + 3000000)
    replacement = torch.Generator().manual_seed(seed + 4000000)

    def noise(n, k):
        return torch.randn(n, k, dtype=torch.double, generator=generator) / n**0.5

    # Align the contrast draws with core._fit after its initial projection.
    require(torch.equal(noise(chart.shape[1] - 1, core.SKETCH), model["projection"]), "RNG mismatch")
    shuffle = p1.proposal_for("shuffled", seed)
    h = chart.new_empty(len(x), 0)
    normalized = h
    directions, scales, records = [], [], []
    checkpoints = {}
    _, residual, inv = core.readout(base, target)
    design = base
    previous = None
    for step in range(WIDTHS[-1]):
        mode = method if step >= 32 or method == "shuffled" else "ncn"
        if mode in ("contrasts", "covariance"):
            if mode == "contrasts":
                requests = (residual @ noise(10, core.PROPOSALS)).relu()
            else:
                requests = noise(len(x), core.PROPOSALS)
            direction = F.normalize(chart[:, 1:].T @ requests, dim=0)
            a, _, candidates, scale = core.from_directions(chart, direction)
        else:
            propose = shuffle if mode in ("shuffled", "switch") else core.propose
            a, _, candidates, scale = propose(chart, residual, noise)
            if mode in REPLACEMENTS:
                # Make the same ten alternatives available to all three experiments.
                # Only the indicated slots are replaced before computing gains.
                g = torch.randn(len(x), 10, generator=replacement, dtype=torch.double)
                alternate = F.normalize(chart[:, 1:].T @ g, dim=0)
                direction = -a[1:]
                slots = replacement_slots(mode, step)
                direction[:, slots] = alternate[:, :len(slots)]
                a, _, candidates, scale = core.from_directions(chart, direction)
        gains = core.gain(design, candidates, residual, inv)
        z = standardized(candidates)
        corr = nearest(normalized, z)
        j = choose(gains, corr, mode, placebo)
        if audit is not None and step >= 32:
            # Diagnostics added after the primary experiment. No selection uses these.
            drift = (previous * z).sum(0).abs()
            audit.append([float(corr[:10].mean()), float(corr[10:].mean()),
                          float(drift[:10].mean()), float(drift[10:].mean()),
                          float(j < 10), float(j in replacement_slots(mode, step))])
        previous = z
        records.append([float(corr.mean()), float(corr[j]), float(gains[j]),
                        float(j < 10) if mode not in ("contrasts", "covariance") else np.nan])
        directions.append(-a[1:, j])
        scales.append(scale[j])
        h = torch.cat([h, candidates[:, j:j+1]], dim=1)
        normalized = torch.cat([normalized, z[:, j:j+1]], dim=1)
        design = torch.cat([base, h], dim=1)
        weights, residual, inv = core.readout(design, target)
        if step + 1 in WIDTHS:
            checkpoints[step + 1] = weights
    return model, base, h, torch.stack(directions, 1), torch.stack(scales), np.array(records), checkpoints


def replacement_slots(mode, step):
    if mode == "swap_classes":
        return list(range(10))
    if mode == "swap_two_classes":
        first = 2 * ((step - 32) % 5)
        return [first, first + 1]
    if mode == "swap_contrasts":
        return [10, 11]
    return []


def checkpoint_stats(train, target, test, truth, weights):
    prediction = test @ weights
    pred = prediction.argmax(1)
    result = dict(hits=int((pred == truth).sum()), total=len(truth),
                  train_hits=int(((train @ weights).argmax(1) == target.argmax(1)).sum()),
                  error=float((prediction - F.one_hot(truth, 10)).square().sum() / len(test)),
                  prediction_hash=p1.digest(pred.numpy().astype("u1")))
    for key, penalty in (("weak_hits", .003), ("strong_hits", .3)):
        alternative = p1.ridge_weights(train, target, penalty * len(target))
        result[key] = int(((test @ alternative).argmax(1) == truth).sum())
    return result


def evaluate(fitted, y, held, truth):
    model, base, h, directions, scales, records, checkpoints = fitted
    target = F.one_hot(y, 10).double()
    test_base, chart = core.inputs(model, core.pixels(held))
    a = torch.cat([chart.new_ones(1, len(scales)), -directions])
    d = torch.zeros_like(a)
    d[0] = 1
    responses = core.crossing(chart, a, d) / scales
    z = standardized(responses)
    corr = z.T @ z
    closest = corr.abs().triu(1).amax(0).clamp_max(1)
    cosine = (directions.T @ directions).abs().triu(1).amax(0).clamp_max(1)
    start = 0
    for width, weights in checkpoints.items():
        train = torch.cat([base, h[:, :width]], 1)
        test = torch.cat([test_base, responses[:, :width]], 1)
        values = checkpoint_stats(train, target, test, truth, weights)
        gram = corr[:width, :width]
        rank = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
        window = slice(start, width)
        proposed, selected, gain, class_pick = records[window].mean(axis=0)
        yield dict(width=width, **values, candidate_r=proposed, train_r=selected,
                   held_r=float(closest[window].mean()), high_count=int((closest[window] >= .95).sum()),
                   cosine=float(cosine[window].mean()), participation=float(rank), gain=gain,
                   class_fraction="" if np.isnan(class_pick) else class_pick,
                   prefix_hash=p1.digest(directions[:, :width].contiguous().numpy()))
        start = width


@torch.inference_mode()
def run(out, download=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    prior = load()
    with (p1.RESULTS / "width.csv").open(newline="") as f:
        extended = {(r["dataset"], int(r["block"]), int(r["labels"]), r["method"], int(r["width"])): r
                    for r in csv.DictReader(f)}
    meta = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                sources=sources(), device="cpu", threads=1, splits={})
    rows = []
    matches = 0
    for index, name in enumerate(p1.DATASETS):
        train = p1.images(name, download=download)
        test = p1.images(name, train=False, download=download)
        info = dict(test_images=p1.digest(test.data.numpy()), test_labels=p1.digest(test.targets.numpy()), blocks=[])
        meta["splits"][name] = info
        for group, i, seed, ids, held in partitions(index, name, train, test):
            dataset = train if group == "original" else test
            evaluation, truth = dataset.data[held].float() / 255, dataset.targets[held]
            info["blocks"].append(dict(group=group, block=i, seed=seed, held=p1.digest(held.astype("<i8")),
                                       train=[p1.digest(ids[:n].astype("<i8")) for n in p1.BUDGETS]))
            for n in p1.BUDGETS:
                x, y = train.data[ids[:n]].float() / 255, train.targets[ids[:n]]
                require(torch.all(y.bincount() == n // 10) and torch.all(truth.bincount() == len(held) // 10),
                        "Unbalanced block")
                for method in METHODS[:2] if group == "original" else METHODS:
                    fitted = train_features(x, y, seed, method)
                    for row in evaluate(fitted, y, evaluation, truth):
                        width = row["width"]
                        if group == "original" and width in (32, 64, 128):
                            ref = (prior[name, i, n, "fixed", method, 32] if width == 32 else
                                   extended[name, i, n, method, width])
                            require(ref["prediction_hash"] == row["prediction_hash"], "Phase 1 replay mismatch")
                            matches += 1
                        if width == 32 and method != "shuffled":
                            pair = (row["prefix_hash"], row["prediction_hash"])
                            if method == "ncn":
                                prefix = pair
                            require(pair == prefix, "Unmatched branch")
                        rows.append(dict(sample=group, dataset=name, block=i, seed=seed, labels=n, method=method, **row))
            if i in (0, 9, 11, 19):
                print(name, group, i + 1, f"{time.perf_counter() - started:.1f}s", flush=True)
    require(matches == 720, "Incomplete Phase 1 replication")
    meta["replay_matches"] = matches
    with (out / "runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta["runs_sha256"] = p1.digest((out / "runs.csv").read_bytes())
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(len(rows), "records,", matches, "reproduced prediction hashes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS.parent / "runs" / "redundancy")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(args.out, args.download)
