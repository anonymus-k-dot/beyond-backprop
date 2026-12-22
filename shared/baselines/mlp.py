"""Single-layer 784 -> H -> 10 ReLU network with a constant bias column."""
import math

import torch
import torch.nn.functional as Fn

DEV = "cuda" if torch.cuda.is_available() else "cpu"
D, C = 784, 10


def init_params(H, gen):
    """PyTorch nn.Linear default init: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weights and bias."""
    b1, b2 = 1 / math.sqrt(D), 1 / math.sqrt(H)
    W1 = (torch.rand(H, D + 1, device=DEV, generator=gen) * 2 - 1) * b1
    W2 = (torch.rand(C, H + 1, device=DEV, generator=gen) * 2 - 1) * b2
    return W1, W2


def init_std(fan_in):
    return 1 / math.sqrt(3 * fan_in)  # std of U(-1/sqrt(fan_in), 1/sqrt(fan_in))


def aug(h):
    return torch.cat([h, torch.ones(h.shape[0], 1, device=h.device, dtype=h.dtype)], 1)


def forward(W1, W2, X):
    a = X @ W1.T
    h = torch.relu(a)
    z = aug(h) @ W2.T
    return a, h, z


@torch.no_grad()
def evaluate(W1, W2, X, y, chunk=5000):
    correct, loss = 0, 0.0
    for i in range(0, len(X), chunk):
        z = forward(W1, W2, X[i:i + chunk])[2]
        correct += (z.argmax(1) == y[i:i + chunk]).sum().item()
        loss += Fn.cross_entropy(z, y[i:i + chunk], reduction="sum").item()
    return correct / len(X), loss / len(X)


class Sampler:
    """Epoch-wise shuffled minibatches without replacement from the 50k training split.
    Every method draws its training data only through this object."""

    def __init__(self, n, gen):
        self.n, self.gen, self.ptr, self.perm = n, gen, n, None
        self.examples = 0

    def __call__(self, B):
        if self.ptr + B > self.n:
            self.perm = torch.randperm(self.n, device=DEV, generator=self.gen)
            self.ptr = 0
        idx = self.perm[self.ptr:self.ptr + B]
        self.ptr += B
        self.examples += B
        return idx
