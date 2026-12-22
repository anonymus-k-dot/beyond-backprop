"""Local image cache and deterministic MNIST split for MLP comparisons."""
from pathlib import Path

import torch

CACHE = Path(__file__).parent / "cache"


def images(name, *, train=True, download=False):
    """Return the torchvision dataset with original uint8 images and labels."""
    from torchvision.datasets import FashionMNIST, KMNIST, MNIST

    datasets = {"mnist": MNIST, "fashion": FashionMNIST, "kmnist": KMNIST}
    return datasets[name](CACHE, train=train, download=download)


def load_mnist(device=None):
    """50k training, 10k validation and official 10k test examples for PCTK."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    def prepare(train):
        data = images("mnist", train=train, download=True)
        x = (data.data.flatten(1).float() / 255 - 0.1307) / 0.3081
        return torch.cat([x, torch.ones(len(x), 1)], 1), data.targets

    x, y = prepare(True)
    xt, yt = prepare(False)
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
    tr, va = order[:50000], order[50000:]
    parts = dict(Xtr=x[tr], ytr=y[tr], Xva=x[va], yva=y[va], Xte=xt, yte=yt)
    return {key: value.to(device) for key, value in parts.items()}
