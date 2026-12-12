"""Paired sample-efficiency experiment for crossed-patch units on centered strokes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from patches import alignment
from patches import crossed_patches as cp


OUT = Path(__file__).resolve().parents[1] / "results" / "centered_strokes"
BUDGETS = (4, 8, 16, 32, 64, 128, 256)
SEEDS = (0, 1, 2, 3, 4)
MODES = ("crossed", "raw", "gap")
N_TEST = 1024
DATA_SEED = 13029
DIAGONAL = np.arange(1, 6)


def backgrounds(count):
    rng = np.random.default_rng(DATA_SEED)
    # One representative of each opposed pixel pair, excluding the two reserved strokes.
    sites = [(r, c) for r in range(7) for c in range(7) if 7*r + c < 24
             and not (1 <= r <= 5 and (c == r or c == 6-r))]
    sites = np.array(sites)
    keys, accepted = set(), []
    while len(accepted) < count:
        r, c = sites[rng.choice(len(sites), 8, replace=False)].T
        bg = np.zeros((7, 7), dtype=np.uint8)
        bg[r, c] = bg[6-r, 6-c] = 1
        rotations = [np.rot90(bg, i) for i in range(4)]
        key = min(v.tobytes() for turn in rotations for v in (turn, turn[:, ::-1]))
        if key not in keys:
            keys.add(key)
            accepted.append(bg)
    return np.stack(accepted).reshape(-1, 2, 7, 7)


def render(pairs, device):
    n = len(pairs)
    variants = np.repeat(pairs[:, :, None], 2, axis=2)
    variants[:, :, 0, DIAGONAL, DIAGONAL] = 1
    variants[:, :, 1, DIAGONAL, 6-DIAGONAL] = 1
    # Equal 1-D projections rule out both centroid and row/column histogram shortcuts.
    assert np.array_equal(variants, variants[..., ::-1, ::-1])
    for axis in (-1, -2):
        projections = variants.sum(axis=axis)
        assert np.array_equal(projections[:, :, 0], projections[:, :, 1])
    x = np.zeros((n, 4, 28, 28), dtype=np.uint8)
    for j, (left, right) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        x[:, j, 11:18, :7] = variants[:, 0, left]
        x[:, j, 11:18, 21:] = variants[:, 1, right]
    for half, mates in ((x[..., :14], [1, 2]), (x[..., 14:], [2, 1])):
        assert np.array_equal(half[:, [0, 3]], half[:, mates])
    labels = np.tile([1, 0, 0, 1], n)
    x = x.reshape(-1, 28, 28)
    # Read one non-central diagonal pixel from each glyph, independently of the labels.
    assert np.array_equal(x[:, 12, 1] == x[:, 12, 22], labels)
    return torch.from_numpy(x).to(device, torch.float32), torch.tensor(labels, device=device)


def summarize(runs):
    curve = {}
    for n in BUDGETS:
        row = {}
        for mode in MODES:
            correct = [r["test"]["correct"] for r in runs if r["training_pairs"] == n and r["mode"] == mode]
            row[mode] = 100 * np.mean(correct) / (4 * N_TEST)
        curve[n] = row
    overall = {mode: np.mean([row[mode] for row in curve.values()]) for mode in MODES}
    at90 = {mode: next((n for n, row in curve.items() if row[mode] >= 90), None) for mode in MODES}
    return dict(mean_accuracy_pct=curve, mean_across_budgets_pct=overall, first_90pct_pairs=at90)


@torch.inference_mode()
def experiment(out):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the GPU benchmark")
    out.mkdir(parents=True, exist_ok=True)
    max_pairs = max(BUDGETS)
    bank = backgrounds(2 * (len(SEEDS)*max_pairs + N_TEST))
    test_x, test_y = render(bank[-N_TEST:], "cuda")
    runs = []
    for seed in SEEDS:
        pool = bank[seed*max_pairs:(seed+1)*max_pairs]
        train_x, train_y = render(pool, "cuda")
        for n in BUDGETS:
            x, y = train_x[:4*n], train_y[:4*n]
            templates = cp.sample_templates(x, y, seed)
            tr, _ = cp.extract(x, templates)
            te, _ = cp.extract(test_x, templates)
            for mode in MODES:
                head = cp.fit_head(cp.channels(tr, mode), y, num_classes=2)
                pred = cp.classify(head, cp.channels(te, mode))
                runs.append(dict(seed=seed, training_pairs=n, mode=mode,
                                 test=alignment.metrics(pred == test_y)))
                if seed == 0 and n == max_pairs and mode == "crossed":
                    torch.save(dict(version=1, templates=templates, head=head), out / "model.pt")
        print(f"Completed training pool {seed + 1}/{len(SEEDS)}", flush=True)
    report = dict(data_seed=DATA_SEED, seeds=SEEDS, training_pairs=BUDGETS, test_pairs=N_TEST,
                  gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  images_per_pair=4, fixed_pixel_oracle_correct=len(test_y), runs=runs, **summarize(runs))
    (out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["mean_accuracy_pct"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    experiment(parser.parse_args().out)
