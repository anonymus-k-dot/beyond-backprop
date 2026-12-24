"""Hold out evaluation images before comparing possible repairs."""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import USPS

from shared.datasets import CACHE
from .diagnose import study

COUNTS = {"qmnist": 12, "fashion": 6, "kmnist": 6, "usps": 6}


def unique_blocks(images, labels, excluded, nblocks, per_class, rng):
    seen = set(excluded)
    classes = [[] for _ in range(10)]
    for idx, (image, label) in enumerate(zip(images.numpy(), labels.numpy())):
        key = study.p1.digest(image)
        if key not in seen:
            seen.add(key)
            classes[label].append(idx)
    count = nblocks * per_class
    study.require(min(map(len, classes)) >= count, "Not enough unique held-out images")
    ids = np.stack([rng.permutation(c)[:count] for c in classes], 1)
    return ids.reshape(nblocks, -1)


def data(name, download=False):
    index = list(COUNTS).index(name)
    rng = np.random.default_rng(84130 + index)
    count = COUNTS[name]
    if name == "usps":
        dataset = USPS(CACHE, train=True, download=download)
        raw = torch.as_tensor(dataset.data).float()
        x = F.interpolate(raw[:, None], size=(28, 28), mode="bilinear", align_corners=False)
        pixels, labels = x[:, 0].round().byte(), torch.as_tensor(dataset.targets).long()
        ids = unique_blocks(pixels, labels, set(), count, 84, rng)
        return pixels, labels, ids[:, :640], ids[:, 640:]

    pixels, labels, used = study.splits.new_data(name, download)
    excluded = {study.p1.digest(pixels[k].numpy()) for k in used.flatten()}
    if name == "qmnist":
        for train in (True, False):
            mnist = study.p1.images("mnist", train=train)
            excluded.update(study.p1.digest(im) for im in mnist.data.numpy())
        ids = unique_blocks(pixels, labels, excluded, count, 104, rng)
        return pixels, labels, ids[:, :640], ids[:, 640:]

    # Reuse known training pools only. The evaluation portion is new to all listed studies.
    train, test = study.p1.images(name), study.p1.images(name, train=False)
    excluded.update(study.p1.digest(im) for im in train.data.numpy())
    trains = []
    for group, i, _, ids, held in study.prior.partitions(index, name, train, test):
        if group == "fresh":
            excluded.update(study.p1.digest(test.data[k].numpy()) for k in held)
        elif 4 <= i < 4 + count:
            trains.append(ids)
    held = unique_blocks(test.data, test.targets, excluded, count, 20, rng)
    return (torch.cat([train.data, test.data]), torch.cat([train.targets, test.targets]),
            np.stack(trains), held + len(train.data))


def pools(name, download=False):
    pixels, labels, train, test = data(name, download)
    for i, (ids, held) in enumerate(zip(train, test, strict=True)):
        for part in (ids[:80], ids, held):
            study.require(torch.all(labels[part].bincount(minlength=10) == len(part) // 10), "Unbalanced")
        yield i, 874000 + list(COUNTS).index(name) * 100 + i, pixels, labels, ids, held
