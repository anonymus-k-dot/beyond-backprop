"""Backpropagation-free image classifier with two-site crossed-template units."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import DEV, load_mnist
from patches.patch_duel import ANCHORS, PATCH, SIDE, mnist_images, unit_patch


SITES = list(combinations(range(len(ANCHORS)), 2))
PER_SITE_PAIR = 12
MODES = ("crossed", "raw", "gap", "independent")
OUT = Path(__file__).resolve().parents[1] / "results" / "crossed_patches"


def sample_templates(images, labels, seed):
    rng = np.random.default_rng(seed)
    labels = labels.cpu().numpy()
    classes = np.unique(labels)
    by_label = {c: np.flatnonzero(labels == c) for c in classes}
    templates = []
    for left, right in SITES:
        first = rng.integers(len(images), size=PER_SITE_PAIR)
        second = [rng.choice(by_label[rng.choice(classes[classes != labels[i]])]) for i in first]
        indices = torch.as_tensor(np.stack([first, second], axis=1), device=images.device)
        sites = []
        for index in (left, right):
            r, c = ANCHORS[index]
            sites.append(unit_patch(images[indices, r:r+PATCH, c:c+PATCH].flatten(-2)))
        templates.append(torch.stack(sites))
    return torch.stack(templates)


def assembly_scores(left, right):
    """Inputs [..., displacement, exemplar], output [..., AA/AB/BA/BB]."""
    return (left.unsqueeze(-1) + right.unsqueeze(-2)).amax(-3).flatten(-2)


def site_windows(images):
    windows = []
    for r, c in ANCHORS:
        region = images[:, r-2:r+PATCH+2, c-2:c+PATCH+2]
        views = region.unfold(1, PATCH, 2).unfold(2, PATCH, 2)
        windows.append(unit_patch(views.reshape(len(images), 9, PATCH * PATCH)))
    return windows


def extract(images, templates, independent=False):
    shape = (len(images), len(SITES), PER_SITE_PAIR, 4)
    raw = images.new_empty(shape)
    separate = images.new_empty(shape) if independent else None
    for start in range(0, len(images), 512):
        chunk = images[start:start + 512]
        windows = site_windows(chunk)
        for i, sites in enumerate(SITES):
            maps = []
            for side, site in enumerate(sites):
                sim = windows[site] @ templates[i, side].flatten(0, 1).T
                maps.append(sim.reshape(len(chunk), 9, PER_SITE_PAIR, 2).transpose(1, 2))
            raw[start:start+len(chunk), i] = assembly_scores(*maps)
            if independent:
                separate[start:start+len(chunk), i] = torch.cat([m.amax(-2) for m in maps], dim=-1)
    return raw.flatten(1, 2), separate.flatten(1, 2) if independent else None


def channels(raw, mode):
    if mode in ("raw", "independent"):
        return raw.flatten(1)
    aa, ab, ba, bb = raw.unbind(dim=-1)
    interaction = aa + bb - ab - ba if mode == "crossed" else (aa - bb).abs()
    return torch.stack([aa + ab + ba + bb, aa + ab - ba - bb,
                        aa + ba - ab - bb, interaction], dim=-1).flatten(1)


def encode(values, cuts, scale):
    return ((values.unsqueeze(-1) - cuts) / scale[:, None]).clamp_min_(0).flatten(1)


def fit_head(values, labels, num_classes=10):
    levels = values.new_tensor([0.25, 0.5, 0.75])
    cuts = torch.cat([torch.quantile(block.contiguous(), levels, dim=0).T
                      for block in values.split(64, dim=1)])
    scale = values.std(dim=0, unbiased=False).clamp_min_(1e-4)
    width = cuts.numel()
    target = F.one_hot(labels, num_classes).to(values.dtype)
    prior = target.mean(0)
    if len(values) < width and len(values) <= 1024:
        # The same centered ridge problem in sample space for small training sets.
        h = encode(values, cuts, scale).double()
        mean = h.mean(0)
        h -= mean
        kernel = h @ h.T
        kernel.diagonal().add_(0.001 * len(values))
        weights = h.T @ torch.linalg.solve(kernel, (target - prior).double())
        return dict(cuts=cuts, scale=scale, weights=weights.to(values.dtype),
                    bias=(prior - mean @ weights).to(values.dtype))
    gram = values.new_zeros(width, width)
    rhs = values.new_zeros(width, num_classes)
    sums = values.new_zeros(width)
    for x, y in zip(values.split(1024), target.split(1024)):
        h = encode(x, cuts, scale)
        sums += h.sum(0)
        gram.addmm_(h.T, h)
        rhs.addmm_(h.T, y - prior)
    mean = sums / len(values)
    gram.addr_(sums, mean, alpha=-1)
    gram.diagonal().add_(0.001 * len(values))
    weights = torch.linalg.solve(gram, rhs)
    return dict(cuts=cuts, scale=scale, weights=weights, bias=prior - mean @ weights)


def classify(head, values):
    return torch.cat([(encode(x, head["cuts"], head["scale"]) @ head["weights"]
                       + head["bias"]).argmax(1) for x in values.split(1024)])


@torch.inference_mode()
def predict(model, images):
    """Predict digits for float images of shape [N, 28, 28] with intensity in [0, 1]."""
    if model["version"] != 1 or images.ndim != 3 or images.shape[1:] != (SIDE, SIDE):
        raise ValueError("Expected a v1 checkpoint and [N,28,28] input")
    raw, _ = extract(images, model["templates"])
    return classify(model["head"], channels(raw, "crossed"))


def witness():
    # Same four individual maxima, opposite alignment between the two sites.
    left = torch.eye(2).unsqueeze(0)
    aligned = assembly_scores(left, left)
    swapped = assembly_scores(left, left.flip(-1))
    torch.testing.assert_close(channels(aligned, "gap"), channels(swapped, "gap"))
    return [channels(m, "crossed")[0, -1].item() for m in (aligned, swapped)]


@torch.inference_mode()
def benchmark(out):
    data = load_mnist()
    images = {k: mnist_images(data["X" + k]) for k in ("tr", "va", "te")}
    out.mkdir(parents=True, exist_ok=True)
    report = dict(seeds=[0, 1, 2], units=len(SITES) * PER_SITE_PAIR, hinges=[.25, .5, .75],
                  ridge_per_example=.001, sizes={k: len(v) for k, v in images.items()},
                  witness_interactions=witness(), device=DEV, torch_version=str(torch.__version__),
                  runs=[])
    for seed in report["seeds"]:
        templates = sample_templates(images["tr"], data["ytr"], seed)
        features = {k: extract(x, templates, independent=True) for k, x in images.items()}
        predictions = {}
        for mode in MODES:
            index = int(mode == "independent")
            head = fit_head(channels(features["tr"][index], mode), data["ytr"])
            record = dict(seed=seed, mode=mode)
            for k in ("va", "te"):
                pred = classify(head, channels(features[k][index], mode))
                record[k + "_correct"] = int((pred == data["y"+k]).sum())
            predictions[mode] = pred
            if seed == 0 and mode == "crossed":
                torch.save(dict(version=1, templates=templates, head=head), out / "model.pt")
            report["runs"].append(record)
            print(json.dumps(record), flush=True)
        correct = predictions["crossed"] == data["yte"]
        for record in report["runs"][-len(MODES):]:
            other = predictions[record["mode"]] == data["yte"]
            record["crossed_only_correct"] = int((correct & ~other).sum())
            record["control_only_correct"] = int((~correct & other).sum())
        del features
    (out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--out", type=Path, default=OUT)
    infer = sub.add_parser("predict")
    infer.add_argument("image", type=Path)
    infer.add_argument("--model", type=Path, default=OUT / "model.pt")
    args = parser.parse_args()
    if args.command == "train":
        benchmark(args.out)
    else:
        from PIL import Image
        with Image.open(args.image) as image:
            x = torch.tensor(np.array(image.convert("L")), device=DEV).float()[None] / 255
        model = torch.load(args.model, map_location=DEV, weights_only=True)
        print(predict(model, x).item())
