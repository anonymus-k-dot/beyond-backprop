"""Disjoint image blocks for testing the redesigned proposal rule."""
import json

import numpy as np
import torch
from torchvision.datasets import QMNIST

from shared.datasets import CACHE
from ncn.experiments.redundancy import run as prior

COUNTS = {"qmnist": 12, "fashion": 6, "kmnist": 12}
NAMES = tuple(COUNTS)


def new_data(name, download=False):
    """Exclude known images by pixel content before shuffling within each class."""
    index = NAMES.index(name)
    base = prior.p1.DATASETS[index]
    train = prior.p1.images(base, download=download)
    test = prior.p1.images(base, train=False, download=download)
    old = prior.p1.reference()[0].get(base, {})
    seen = {prior.p1.digest(train.data.numpy()[i]) for pool in
            [old.get("evaluation", []), *old.get("training", {}).values()] for i in pool}
    if name == "qmnist":
        # Exclude every pixel-identical MNIST image, including those outside prior protocols.
        for data in (train, test):
            seen.update(prior.p1.digest(image) for image in data.data.numpy())
        ds = QMNIST(CACHE, what="test50k", download=download)
        images, labels = ds.data, ds.targets[:, 0].contiguous()
    else:
        manifest = json.loads((prior.RESULTS / "manifest.json").read_text())["splits"][base]
        for group, i, _, ids, held in prior.partitions(index, base, train, test):
            record = manifest["blocks"][i + (20 if group == "fresh" else 0)]
            assert_same = prior.p1.digest(ids.astype("<i8")) == record["train"][1]
            prior.require(assert_same and prior.p1.digest(held.astype("<i8")) == record["held"],
                          "Prior partition changed")
            evaluation = test if group == "fresh" else train
            seen.update(prior.p1.digest(train.data.numpy()[k]) for k in ids)
            seen.update(prior.p1.digest(evaluation.data.numpy()[k]) for k in held)
        images, labels = train.data, train.targets
    classes = [[] for _ in range(10)]
    for i, (pixels, label) in enumerate(zip(images.numpy(), labels.numpy())):
        key = prior.p1.digest(pixels)
        if key not in seen:
            classes[label].append(i)
            seen.add(key)
    rng = np.random.default_rng(721500 + index)
    count = COUNTS[name] * 104
    prior.require(min(map(len, classes)) >= count, "Insufficient fresh images")
    blocks = np.stack([rng.permutation(c)[:count] for c in classes], axis=1).reshape(COUNTS[name], 1040)
    prior.require(len(np.unique(blocks)) == blocks.size, "Duplicate row")
    return images, labels, blocks


def pools(name, download=False):
    pixels, labels, blocks = new_data(name, download)
    for i, row in enumerate(blocks):
        ids, held = row[:640], row[640:]
        for part in (ids[:80], ids, held):
            prior.require(torch.all(labels[part].bincount(minlength=10) == len(part) // 10), "Class imbalance")
        yield i, 732000 + NAMES.index(name) * 100 + i, pixels, labels, ids, held
