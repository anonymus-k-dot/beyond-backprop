"""Freeze P36 indices before fitting. Only the training-set labels are needed."""
import argparse
import json
from pathlib import Path

import numpy as np
from torchvision.datasets import FashionMNIST, MNIST

from benchmarks import ncn_benchmark as bench
from benchmarks.ncn_admission import digest, reserve
from benchmarks.ncn_guarded_benchmark import replication_split


DATASETS = {"fashion": FashionMNIST, "mnist": MNIST}
MANIFEST = bench.OUT / "adaptive" / "indices.json"
SEEDS = range(30, 38)


def partition(labels):
    pools = bench.pools(labels)
    previous, held = replication_split(labels.numpy(), pools)
    excluded = np.concatenate([
        pools[0].ravel(), pools[1:, :64].ravel(), reserve(labels.numpy(), pools),
        previous.ravel(), held, pools[1:, 192:320].ravel(), pools[1:, 512:768].ravel(),
    ])
    training = pools[1:, 320:448].reshape(len(SEEDS), 640)
    evaluation = pools[1:, 448:512].ravel()
    used = np.concatenate([training.ravel(), evaluation])
    if np.unique(used).size != used.size or np.intersect1d(used, excluded).size:
        raise ValueError("Overlapping NCN partitions")
    return dict(labels_sha256=digest(labels.numpy()), excluded_sha256=digest(excluded),
                training={str(s): row.tolist() for s, row in zip(SEEDS, training)},
                evaluation=evaluation.tolist())


def load_dataset(name):
    return DATASETS[name](bench.ROOT / "data", train=True, download=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=bench.ROOT / "scratch/adaptive/indices.json")
    path = parser.parse_args().out
    splits = {name: partition(load_dataset(name).targets) for name in DATASETS}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(splits, f)
        f.write("\n")
