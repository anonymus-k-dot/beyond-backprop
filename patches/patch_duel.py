"""Train and use a digit classifier made of competing patch pairs and vote tables."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import DEV, load_mnist


SIDE, PATCH = 28, 12
ANCHORS = [(r, c) for r in (2, 8, 14) for c in (2, 8, 14)]
PAIRS, BINS, ROUNDS = 12, 8, 4
FEATURES = len(ANCHORS) * PAIRS
OUT = Path(__file__).resolve().parents[1] / "results" / "patch_duel"


def unit_patch(patches):
    return F.normalize(patches - patches.mean(-1, keepdim=True), dim=-1, eps=1e-5)


def choose_pairs(labels, scores, rng, adaptive):
    """Sample an example, then an example of its strongest rival class."""
    classes = np.arange(scores.shape[1])
    by_class = [np.flatnonzero(labels == c) for c in classes]
    n_pairs = FEATURES
    if adaptive:
        rival_scores = scores.copy()
        rival_scores[np.arange(len(labels)), labels] = -np.inf
        rivals = rival_scores.argmax(1)
        gap = scores[np.arange(len(labels)), labels] - rival_scores.max(1)
        weights = np.maximum(1.0 - gap, 0.05) ** 2
        first = rng.choice(len(labels), n_pairs, p=weights / weights.sum())
        opponents = rivals[first]
    else:
        first = rng.integers(len(labels), size=n_pairs)
        opp_offsets = rng.integers(1, len(classes), size=n_pairs)
        opponents = (labels[first] + opp_offsets) % len(classes)
    second = [rng.choice(by_class[c]) for c in opponents]
    return np.stack([first, second], axis=1).reshape(len(ANCHORS), PAIRS, 2)


def extract_pairs(images, indices):
    patches = []
    for idx, (r, c) in zip(indices, ANCHORS):
        sub = images[idx, r:r + PATCH, c:c + PATCH].flatten(-2)
        patches.append(unit_patch(sub))
    return torch.stack(patches)


def responses(images, pairs):
    """For each prototype take its best cosine match over nine nearby positions."""
    n = len(images)
    output = images.new_empty(n, len(ANCHORS), PAIRS, 2)
    for start in range(0, n, 1024):
        batch = images[start:start + 1024]
        for loc, (r, c) in enumerate(ANCHORS):
            region = batch[:, r-2:r+PATCH+2, c-2:c+PATCH+2]
            windows = region.unfold(1, PATCH, 2).unfold(2, PATCH, 2)
            windows = unit_patch(windows.reshape(len(batch), 9, PATCH * PATCH))
            similarities = windows @ pairs[loc].flatten(0, 1).T
            output[start:start+len(batch), loc] = similarities.amax(1).reshape(-1, PAIRS, 2)
    return output.reshape(n, FEATURES, 2)


def encode(matches, cuts=None):
    margin = matches[..., 0] - matches[..., 1]
    strength = matches.amax(-1)
    if cuts is None:
        levels = matches.new_tensor([0.25, 0.50, 0.75])
        cuts = torch.cat([torch.quantile(margin, levels, dim=0),
                          strength.median(dim=0).values[None]], dim=0)
    codes = (margin[None] > cuts[:3, None]).sum(0) * 2 + (strength > cuts[3])
    return codes, cuts


def fit_votes(codes, residual):
    """Solve the joint ridge problem for one bank of eight-entry vote tables."""
    width = FEATURES * BINS
    offsets = torch.arange(FEATURES, device=codes.device) * BINS
    gram = residual.new_zeros(width, width)
    rhs = residual.new_zeros(width, residual.shape[1])
    for idx, target in zip(codes.split(2048), residual.split(2048)):
        design = residual.new_zeros(len(idx), width)
        design.scatter_(1, idx + offsets, 1.0)
        gram.addmm_(design.T, design)
        rhs.addmm_(design.T, target)
    gram.diagonal().add_(0.001 * len(codes))
    return torch.linalg.solve(gram, rhs).reshape(FEATURES, BINS, -1)


def votes(codes, table):
    features = torch.arange(FEATURES, device=codes.device)
    return torch.cat([table[features, chunk].sum(1) for chunk in codes.split(2048)])


@torch.inference_mode()
def fit(images, labels, seed, adaptive=True):
    rng = np.random.default_rng(seed)
    target = F.one_hot(labels, 10).float()
    prior = target.mean(0)
    scores = prior.repeat(len(labels), 1)
    banks = []
    for step in range(ROUNDS):
        indices = choose_pairs(labels.cpu().numpy(), scores.cpu().numpy(), rng, adaptive and step > 0)
        pairs = extract_pairs(images, torch.as_tensor(indices, device=images.device))
        codes, cuts = encode(responses(images, pairs))
        table = fit_votes(codes, target - scores)
        scores += votes(codes, table)
        banks.append(dict(pairs=pairs, cuts=cuts, table=table))
    return dict(version=1, prior=prior, banks=banks)


@torch.inference_mode()
def predict(model, images):
    """Classify a batch of [N, 28, 28] grayscale float images in [0, 1]."""
    if model["version"] != 1:
        raise ValueError("Unsupported Patch Duel checkpoint")
    if images.ndim != 3 or images.shape[1:] != (SIDE, SIDE):
        raise ValueError("Expected images with shape [N, 28, 28]")
    if not len(images):
        return torch.empty(0, device=images.device, dtype=torch.long)
    scores = model["prior"].repeat(len(images), 1)
    for bank in model["banks"]:
        codes, _ = encode(responses(images, bank["pairs"]), bank["cuts"])
        scores += votes(codes, bank["table"])
    return scores.argmax(1)


def mnist_images(x):
    # Undo common.load_mnist normalization, remove its bias column and recover exact pixels.
    pixels = ((x[:, :SIDE * SIDE] * 0.3081 + 0.1307) * 255).round().clamp(0, 255)
    return (pixels / 255).reshape(-1, SIDE, SIDE)


def synchronize():
    if DEV == "cuda":
        torch.cuda.synchronize()


def experiment(out):
    data = load_mnist()
    images = {k: mnist_images(data["X" + k]) for k in ("tr", "va", "te")}
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in (0, 1, 2):
        for adaptive in (True, False):
            synchronize()
            start = time.perf_counter()
            model = fit(images["tr"], data["ytr"], seed, adaptive)
            synchronize()
            elapsed = time.perf_counter() - start
            if seed == 0 and adaptive:
                torch.save(model, out / "model.pt")
                model = torch.load(out / "model.pt", map_location=DEV, weights_only=True)
            record = dict(seed=seed, adaptive=adaptive, train_seconds=elapsed)
            for split in ("va", "te"):
                pred = predict(model, images[split])
                record[split + "_correct"] = int((pred == data["y" + split]).sum())
            records.append(record)
            print(json.dumps(record), flush=True)
    report = dict(device=torch.cuda.get_device_name() if DEV == "cuda" else "cpu",
                  torch_version=str(torch.__version__), sizes={k: len(v) for k, v in images.items()},
                  rounds=ROUNDS, pairs_per_round=FEATURES, bins=BINS, runs=records)
    (out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="run the benchmark and save a trained model")
    train.add_argument("--out", type=Path, default=OUT)
    infer = sub.add_parser("predict", help="classify a 28x28 light-on-dark digit image")
    infer.add_argument("image", type=Path)
    infer.add_argument("--model", type=Path, default=OUT / "model.pt")
    args = parser.parse_args()
    if args.command == "train":
        experiment(args.out)
    else:
        from PIL import Image
        with Image.open(args.image) as image:
            arr = np.array(image.convert("L"), dtype=np.float32) / 255
        model = torch.load(args.model, map_location=DEV, weights_only=True)
        print(int(predict(model, torch.from_numpy(arr).to(DEV)[None]).item()))
