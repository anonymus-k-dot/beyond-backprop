"""Hold out new processed images for validation. No test labels enter training."""
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.datasets import USPS

from shared.datasets import CACHE
from ncn.experiments.feedback import blocks
from ncn.experiments.ranking import data as earlier
from ncn.experiments.construction.run import splits, p1, require

COUNTS = {"cifar10": 12, "qmnist": 10, "usps": 6}
TEST = {"cifar10": 300, "qmnist": 180, "usps": 200}


def hashes(pixels):
    return {p1.digest(im) for im in pixels.numpy()}


def sample(name, rng, download):
    count = COUNTS[name]
    if name == "cifar10":
        pixels, labels, cut = earlier.dataset(name, download)
        # Replay the last task's within-class permutations before drawing unused rows.
        old_rng = np.random.default_rng(52202)
        old_train = blocks.unique_blocks(pixels[:cut], labels[:cut], set(), 20, 64, old_rng)
        training = hashes(pixels[:cut])
        old_test = blocks.unique_blocks(pixels[cut:], labels[cut:], training, 20, 30, old_rng) + cut
        used = hashes(pixels[np.r_[old_train.flatten(), old_test.flatten()]])
        require(len(used) == 18800, "Earlier CIFAR sampling changed")
        train = blocks.unique_blocks(pixels[:cut], labels[:cut], used, count, 64, rng)
        held = cut + blocks.unique_blocks(pixels[cut:], labels[cut:], training | used, count, 30, rng)
        return pixels, labels, train, held

    pixels, labels, train, old_test = blocks.data(name, download)
    if name == "qmnist":
        _, _, construction = splits.new_data(name, download)
        used = hashes(pixels[np.r_[construction.flatten(), train.flatten(), old_test.flatten()]])
        for part in (True, False):
            used.update(hashes(p1.images("mnist", train=part).data))
        # Exclude the additional QMNIST blocks from the delayed-anchor experiment.
        delayed = blocks.unique_blocks(pixels, labels, used, 18, 104, np.random.default_rng(91300))
        used.update(hashes(pixels[delayed.flatten()]))
        held = blocks.unique_blocks(pixels, labels, used, count, 18, rng)
        return pixels, labels, train[:count], held

    extra = USPS(CACHE, train=False, download=download)
    raw = torch.as_tensor(extra.data).float()
    test = F.interpolate(raw[:, None], size=(28, 28), mode="bilinear", align_corners=False)[:, 0].round().byte()
    truth = torch.as_tensor(extra.targets).long()
    held = blocks.unique_blocks(test, truth, hashes(pixels), count, 20, rng)
    return torch.cat([pixels, test]), torch.cat([labels, truth]), train, held + len(pixels)


def pools(download=False):
    seen = set()
    for j, (name, count) in enumerate(COUNTS.items()):
        pixels, labels, train, test = sample(name, np.random.default_rng(62600 + j), download)
        require(len(train) == len(test) == count, "Block count")
        for block, (ids, held) in enumerate(zip(train, test, strict=True)):
            current = hashes(pixels[np.r_[ids, held]])
            require(len(current) == 640 + TEST[name] and not seen.intersection(current), "Pixel overlap")
            seen.update(current)
            for part in (ids[:80], ids, held):
                require(torch.all(labels[part].bincount(minlength=10) == len(part)//10), "Class counts")
            yield name, block, 626000 + 100*j + block, pixels, labels, ids, held
