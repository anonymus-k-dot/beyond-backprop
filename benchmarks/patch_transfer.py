"""Run the frozen raw-patch transfer comparisons on CUDA."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks import ncn_benchmark as bench


MODES = ("raw", "independent", "cnn")


def optical_digits():
    import sklearn
    from sklearn.datasets import load_digits

    digits = load_digits()
    images = torch.from_numpy(digits.images).float().unsqueeze(1)
    images = F.interpolate(images, size=(28, 28), mode="bilinear", align_corners=False)
    images = (images[:, 0] * (255 / 16)).round().to(torch.uint8)
    train = SimpleNamespace(data=images, targets=torch.from_numpy(digits.target).long())
    by_class = [np.flatnonzero(digits.target == c) for c in range(10)]
    test_idx = np.concatenate([rows[-64:] for rows in by_class])
    test = SimpleNamespace(data=images[test_idx], targets=train.targets[test_idx])
    rng = np.random.default_rng(14015)
    indices = np.stack([rng.permutation(rows[:-64])[:80] for rows in by_class], 1).reshape(5, 16, 10)
    if np.intersect1d(indices, test_idx).size or np.unique(indices).size != indices.size:
        raise ValueError("Training pools or test examples overlap")
    return train, test, indices, (1, 2, 4, 8, 16), dict(
        sklearn_version=sklearn.__version__, test_source_rows=test_idx.tolist())


def kmnist():
    from torchvision.datasets import KMNIST

    train, test = [KMNIST(bench.ROOT / "data", train=flag, download=False) for flag in (True, False)]
    return train, test, bench.pools(train.targets), bench.BUDGETS, dict(test_partition="official")


def experiment(name, out):
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA")
    train, test, indices, budgets, metadata = optical_digits() if name == "optical_digits" else kmnist()
    out.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        bench.fit(mode, torch.rand(40, 28, 28, device="cuda"), torch.arange(10, device="cuda").repeat(4), 123)
    runs = []
    checkpoint = out / "raw.pt"
    for seed, pool in enumerate(indices):
        for b in budgets:
            rows = pool[:b].flatten()
            for mode in MODES:
                save = checkpoint if seed == 0 and b == max(budgets) and mode == "raw" else None
                runs.append(bench.run_one(mode, train, test, rows, seed, save))
        print(f"Finished pool {seed + 1}/{len(indices)}", flush=True)
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    replay = bench.predict(saved["mode"], saved["model"], test.data.float() / 255)
    digest = hashlib.sha256(replay.numpy().astype("uint8").tobytes()).hexdigest()
    reference = next(r for r in runs if r["mode"] == "raw" and r["seed"] == 0 and r["per_class"] == max(budgets))
    report = dict(dataset=name, budgets_per_class=list(budgets), pool_seed=14015,
                  train_source_rows=indices[:, :max(budgets)].tolist(), test_total=len(test.targets),
                  torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  cpu_replay_sha256=digest, cpu_replay_matches_gpu=digest == reference["prediction_sha256"],
                  runs=runs, **metadata)
    (out / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("kmnist", "optical_digits"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    experiment(args.dataset, args.out or bench.ROOT / "results" / "patch_transfer" / args.dataset)
