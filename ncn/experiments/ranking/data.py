"""Balanced disjoint train/test blocks for three additional ten-class tasks."""
import hashlib
import tarfile
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from shared.datasets import CACHE
from ncn.experiments.feedback.blocks import unique_blocks
from ncn.experiments.construction.run import p1, require

COUNTS = {"optdigits": 5, "pendigits": 10, "cifar10": 20}
UCI = "https://archive.ics.uci.edu/static/public/"
FILES = {
    "optdigits": ("optdigits.zip", UCI + "80/optical+recognition+of+handwritten+digits.zip",
                  "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0"),
    "pendigits": ("pendigits.zip", UCI + "81/pen+based+recognition+of+handwritten+digits.zip",
                  "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64"),
    "cifar10": ("cifar-10-binary.tar.gz", "https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz",
                "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"),
}


def archive(name, download):
    filename, url, expected = FILES[name]
    path = CACHE / filename
    if download and not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        with tmp.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == expected, "Download checksum mismatch")
        tmp.replace(path)
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == expected, f"Check {filename}")
    return path


def resize(images):
    resized = F.interpolate(images[:, None], (28, 28), mode="bilinear", align_corners=False)
    return resized[:, 0].round().byte()


def draw(coords):
    points = coords.reshape(8, 2).copy()
    points[:, 1] = 100 - points[:, 1]
    image = Image.new("L", (112, 112))
    ImageDraw.Draw(image).line((points + 6).flatten().tolist(), fill=255, width=8, joint="curve")
    return np.asarray(image.resize((28, 28), Image.Resampling.BOX))


def dataset(name, download):
    path = archive(name, download)
    if name == "cifar10":
        parts = []
        with tarfile.open(path) as f:
            for entry in f:
                if entry.name.endswith(".bin"):
                    row = np.frombuffer(f.extractfile(entry).read(), dtype=np.uint8).reshape(-1, 3073)
                    rgb = torch.from_numpy(row[:, 1:].copy()).view(-1, 3, 32, 32).float()
                    gray = .299 * rgb[:, 0] + .587 * rgb[:, 1] + .114 * rgb[:, 2]
                    parts.append((entry.name, resize(gray), torch.tensor(row[:, 0], dtype=torch.long)))
        require(len(parts) == 6, "CIFAR file count")
        _, images, labels = zip(*sorted(parts))
        return torch.cat(images), torch.cat(labels), 50000

    with zipfile.ZipFile(path) as z:
        train, test = [np.loadtxt(z.open(name + suffix), delimiter=",", dtype=int) for suffix in (".tra", ".tes")]
    rows = np.concatenate([train, test])
    if name == "optdigits":
        pixels = resize(torch.tensor(rows[:, :-1], dtype=torch.float32).reshape(-1, 8, 8) * (255 / 16))
    else:
        pixels = torch.from_numpy(np.stack([draw(row) for row in rows[:, :-1]]))
    return pixels, torch.tensor(rows[:, -1], dtype=torch.long), len(train)


def pools(download=False):
    seen = set()
    for j, (name, count) in enumerate(COUNTS.items()):
        pixels, labels, cut = dataset(name, download)
        rng = np.random.default_rng(52200 + j)
        train = unique_blocks(pixels[:cut], labels[:cut], seen, count, 64, rng)
        seen.update(p1.digest(im) for im in pixels[:cut].numpy())
        held = cut + unique_blocks(pixels[cut:], labels[cut:], seen, count, 30, rng)
        seen.update(p1.digest(im) for im in pixels[cut:].numpy())
        for i, (ids, test) in enumerate(zip(train, held, strict=True)):
            for part in (ids[:80], ids, test):
                require(torch.all(labels[part].bincount(minlength=10) == len(part) // 10), "Unbalanced")
            yield name, i, 522000 + 100*j + i, pixels, labels, ids, test
