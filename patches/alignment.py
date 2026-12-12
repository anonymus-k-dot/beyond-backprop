"""Compare the crossed-patch encodings on equal versus opposite part displacements."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from patches import crossed_patches as cp


OUT = Path(__file__).resolve().parents[1] / "results" / "alignment"
SIZES = {"train": 2048, "val": 256, "test": 1024}  # numbers of four-image groups
OFFSETS = ((-2, -2), (-2, 2), (2, -2), (2, 2))
DATA_SEED = 20261129


def shape_bank(count, rng):
    """Sample twelve-pixel glyphs spanning a 5x5 box, unique up to square symmetries."""
    keys, glyphs = set(), []
    while len(glyphs) < count:
        glyph = np.zeros((5, 5), dtype=np.uint8)
        glyph.flat[rng.choice(glyph.size, 12, replace=False)] = 1
        if not all(edge.any() for edge in (glyph[0], glyph[-1], glyph[:, 0], glyph[:, -1])):
            continue
        rotations = [np.rot90(glyph, i) for i in range(4)]
        key = min(view.tobytes() for r in rotations for view in (r, r[:, ::-1]))
        if key not in keys:
            keys.add(key)
            glyphs.append(glyph)
    return np.stack(glyphs)


def make_split(pairs, device):
    images = np.zeros((len(pairs), 4, 28, 28), dtype=np.uint8)
    for index, (left, right) in enumerate(OFFSETS):
        for site, (shift, col) in enumerate(((left, 1), (right, 22))):
            images[:, index, 12+shift:17+shift, col:col+5] = pairs[:, site]
    # Every crop seen with one label occurs pixel-for-pixel with the other label.
    for crop, mates in ((images[..., :14], (1, 2)), (images[..., 14:], (2, 1))):
        if not (np.array_equal(crop[:, 0], crop[:, mates[0]])
                and np.array_equal(crop[:, 3], crop[:, mates[1]])):
            raise ValueError("Single-part balance failed")
    labels = torch.tensor([int(a == b) for a, b in OFFSETS], device=device).repeat(len(pairs))
    return torch.from_numpy(images.reshape(-1, 28, 28)).to(device, torch.float32), labels


def dataset(device):
    pairs = shape_bank(2 * sum(SIZES.values()), np.random.default_rng(DATA_SEED)).reshape(-1, 2, 5, 5)
    groups = np.split(pairs, np.cumsum(list(SIZES.values()))[:-1])
    return {split: make_split(group, device) for split, group in zip(SIZES, groups)}


def geometry(images):
    # Predict from whether the two vertical intensity centroids are on the same side of row 14.
    rows = torch.arange(28, device=images.device, dtype=images.dtype)
    above = []
    for half in images.split(14, dim=2):
        weights = half.sum(2)
        above.append((weights @ rows) < 14 * weights.sum(1))
    return (above[0] == above[1]).long()


def metrics(correct):
    grouped = correct.reshape(-1, 4)
    return dict(correct=int(grouped.sum()), images=correct.numel(),
                all_four_correct=int(grouped.all(1).sum()), quartets=len(grouped))


def paired_difference(candidate, control):
    # Average across the three fixed template seeds first, resample entire test quartets.
    per_image = np.stack(candidate).astype(float) - np.stack(control)
    diffs = per_image.reshape(len(candidate), -1, 4).mean((0, 2))
    rng = np.random.default_rng(43)
    means = [diffs[rng.integers(len(diffs), size=(128, len(diffs)))].mean(1) for _ in range(32)]
    limits = np.quantile(np.concatenate(means), [.025, .975])
    return dict(percentage_points=100 * diffs.mean(), quartet_bootstrap_95=(100 * limits).tolist())


@torch.inference_mode()
def experiment(out):
    if not torch.cuda.is_available():
        raise RuntimeError("The alignment benchmark requires CUDA; prediction can also run on CPU.")
    data = dataset("cuda")
    out.mkdir(parents=True, exist_ok=True)
    report = dict(gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  data_seed=DATA_SEED, split_quartets=SIZES, offsets=OFFSETS, seeds=[0, 1, 2],
                  geometry={k: metrics(geometry(x) == y) for k, (x, y) in data.items()}, runs=[])
    train, labels = data["train"]
    correctness = {mode: [] for mode in cp.MODES}
    for seed in report["seeds"]:
        templates = cp.sample_templates(train, labels, seed)
        features = {k: cp.extract(x, templates, independent=True) for k, (x, _) in data.items()}
        for mode in cp.MODES:
            idx = int(mode == "independent")
            head = cp.fit_head(cp.channels(features["train"][idx], mode), labels, num_classes=2)
            run = dict(seed=seed, mode=mode)
            for split in ("val", "test"):
                pred = cp.classify(head, cp.channels(features[split][idx], mode))
                correct = pred == data[split][1]
                run[split] = metrics(correct)
                if split == "test":
                    correctness[mode].append(correct.cpu().numpy())
            if seed == 0 and mode == "crossed":
                torch.save(dict(version=1, templates=templates, head=head), out / "model.pt")
            report["runs"].append(run)
            print(json.dumps(run), flush=True)
    report["crossed_minus_control"] = {mode: paired_difference(correctness["crossed"], correctness[mode])
                                       for mode in cp.MODES if mode != "crossed"}
    (out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    experiment(parser.parse_args().out)
