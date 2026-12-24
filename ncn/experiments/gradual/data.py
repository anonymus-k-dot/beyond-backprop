"""Verified, balanced image blocks from sources outside earlier NCN studies."""
import gzip
import hashlib
from io import BytesIO
from pathlib import PurePosixPath
import struct
import urllib.request
import zipfile

import numpy as np
from PIL import Image
import torch

from shared.datasets import CACHE
from ncn.experiments.construction.run import p1, require
from ncn.experiments.feedback.blocks import unique_blocks
from ncn.experiments.ranking.data import resize

COUNTS = {"notmnist": 15, "eurosat": 15, "svhn": 15}
LETTERS = "https://raw.githubusercontent.com/davidflanagan/notMNIST-to-MNIST/master/"
STANFORD = "https://ufldl.stanford.edu/housenumbers/"
FILES = {
    "notmnist-train-images-idx3-ubyte.gz": (LETTERS + "train-images-idx3-ubyte.gz",
                                            "b9c6d64d7d36c6e0f2205e1580820d1c39c2936928070d34a60ec03b16d6a778"),
    "notmnist-train-labels-idx1-ubyte.gz": (LETTERS + "train-labels-idx1-ubyte.gz",
                                            "0db4c4ec5d019838a57f8c9dd764ada7dc3c73e6ccc93032c538c5845f332545"),
    "notmnist-t10k-images-idx3-ubyte.gz": (LETTERS + "t10k-images-idx3-ubyte.gz",
                                           "70ae9e06201f2827e5b0a3781a3169d735dd2efc69996b9eeaee7f10ed4044d7"),
    "notmnist-t10k-labels-idx1-ubyte.gz": (LETTERS + "t10k-labels-idx1-ubyte.gz",
                                           "1fa03836e01c862542f8eb83463bb951bebec6fcb3efa28dad748c6b38a9021b"),
    "EuroSAT_RGB.zip": ("https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip",
                        "f46e308c4d50d4bf32fedad2d3d62f3b"),
    "train_32x32.mat": (STANFORD + "train_32x32.mat", "e26dedcc434d2e4c54c9b2d4a06d8373"),
    "test_32x32.mat": (STANFORD + "test_32x32.mat", "eb5a983be6a315427106f1b164d9cef3"),
}


def archive(name, download):
    url, expected = FILES[name]
    path = CACHE / name

    def verify(source):
        with source.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256" if len(expected) == 64 else "md5").hexdigest()
        require(digest == expected, f"Dataset checksum mismatch for {source}")

    if download and not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, temp)
        verify(temp)
        temp.replace(path)
    else:
        verify(path)
    return path


def letters(split, download):
    prefix = "notmnist-" + split
    with gzip.open(archive(prefix + "-images-idx3-ubyte.gz", download)) as f:
        magic, count, h, w = struct.unpack(">4I", f.read(16))
        require((magic, h, w) == (2051, 28, 28), "Image header")
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(count, h, w)
    with gzip.open(archive(prefix + "-labels-idx1-ubyte.gz", download)) as f:
        require(struct.unpack(">2I", f.read(8)) == (2049, count), "Label header")
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return torch.from_numpy(images.copy()), torch.tensor(labels, dtype=torch.long)


def landscape(download):
    with zipfile.ZipFile(archive("EuroSAT_RGB.zip", download)) as z:
        paths = sorted(p for p in z.namelist() if p.lower().endswith(".jpg") and not p.startswith("__MACOSX"))
        groups = [PurePosixPath(p).parent.name for p in paths]
        classes = sorted(set(groups))
        require(len(paths) == 27000 and len(classes) == 10, "EuroSAT inventory")
        images = np.empty((len(paths), 28, 28), dtype=np.uint8)
        for i, path in enumerate(paths):
            with Image.open(BytesIO(z.read(path))) as im:
                images[i] = im.convert("L").resize((28, 28), Image.Resampling.BILINEAR)
    return torch.from_numpy(images), torch.tensor([classes.index(g) for g in groups])


def numbers(split, download):
    from scipy.io import loadmat

    values = loadmat(archive(split + "_32x32.mat", download), variable_names=["X", "y"])
    labels = torch.tensor(values["y"].flatten(), dtype=torch.long) % 10
    pixels = torch.from_numpy(values["X"]).permute(3, 2, 0, 1)
    parts = []
    for rgb in pixels.split(2048):
        r, g, b = rgb.float().unbind(1)
        parts.append(resize(.299*r + .587*g + .114*b))
    return torch.cat(parts), labels


def pools(name, download=False):
    j = list(COUNTS).index(name)
    count = COUNTS[name]
    rng = np.random.default_rng(73500 + j)
    if name == "eurosat":
        x, y = landscape(download)
        ids = unique_blocks(x, y, set(), count, 114, rng)
        train, test = ids[:, :640], ids[:, 640:]
    else:
        loader = letters if name == "notmnist" else numbers
        x, y = loader("train", download)
        a, b = loader("t10k" if name == "notmnist" else "test", download)
        train = unique_blocks(x, y, set(), count, 64, rng)
        excluded = {p1.digest(im) for im in x.numpy()}
        test = len(x) + unique_blocks(a, b, excluded, count, 50, rng)
        x, y = torch.cat([x, a]), torch.cat([y, b])
    seen = set()
    for i, (ids, held) in enumerate(zip(train, test, strict=True)):
        for part in (ids[:80], ids, held):
            require(torch.all(y[part].bincount(minlength=10) == len(part)//10), "Unbalanced labels")
        keys = {p1.digest(im) for im in x[np.r_[ids, held]].numpy()}
        require(len(keys) == 1140 and seen.isdisjoint(keys), "Pixel overlap within task")
        seen.update(keys)
        yield i, 735000 + 100*j + i, x, y, ids, held
