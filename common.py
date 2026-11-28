"""Shared infrastructure: data, model, evaluation, cost accounting, timed run loop.

Model: 1-hidden-layer ReLU MLP, 784 -> H -> 10, with biases folded into the weight
matrices (inputs carry a constant-1 column). W1 is H x 785, W2 is 10 x (H+1).

Cost unit: one "forward-equivalent" (FE) = the multiply-adds of one example through
the full network, F = 784*H + H*10.  Every method reports its training MACs; FE = MACs/F.
"""
import json
import math
import os
import time

import torch
import torch.nn.functional as Fn

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = os.path.dirname(os.path.abspath(__file__))
D, C = 784, 10


def load_mnist(device=DEV):
    """50k train / 10k validation (split from official train) / 10k official test."""
    cache = os.path.join(ROOT, "data", "mnist_split.pt")
    if not os.path.exists(cache):
        import torchvision
        tr = torchvision.datasets.MNIST(os.path.join(ROOT, "data"), train=True, download=True)
        te = torchvision.datasets.MNIST(os.path.join(ROOT, "data"), train=False, download=True)
        def prep(ds):
            x = ds.data.reshape(-1, D).float() / 255.0
            x = (x - 0.1307) / 0.3081
            return torch.cat([x, torch.ones(len(x), 1)], 1), ds.targets.clone()
        xtr, ytr = prep(tr)
        xte, yte = prep(te)
        perm = torch.randperm(60000, generator=torch.Generator().manual_seed(0))  # fixed split
        tri, vai = perm[:50000], perm[50000:]
        torch.save(dict(Xtr=xtr[tri], ytr=ytr[tri], Xva=xtr[vai], yva=ytr[vai], Xte=xte, yte=yte), cache)
    d = torch.load(cache)
    return {k: v.to(device) for k, v in d.items()}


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


def run(method, data, budget_s, eval_every_s, out_path=None, max_fe=None, meta=None, geo=False):
    """Train `method` for `budget_s` seconds of training wall-clock (evaluation time excluded,
    CUDA synchronised at every timing check). Logs val/test accuracy and train loss.
    geo=True adds log-spaced evaluation points (0.1 s, x1.25 ...) so early progress is resolved."""
    H = method.W1.shape[0]
    F = D * H + H * C
    sub = slice(0, 10000)  # fixed 10k subset of train for monitoring train loss/acc
    log = dict(meta=meta or {}, curve=[])

    def record(t):
        W1, W2 = method.params()
        va, vl = evaluate(W1, W2, data["Xva"], data["yva"])
        te, tl = evaluate(W1, W2, data["Xte"], data["yte"])
        tra, trl = evaluate(W1, W2, data["Xtr"][sub], data["ytr"][sub])
        log["curve"].append(dict(t=t, fe=method.macs / F, macs=method.macs, steps=method.steps,
                                 decisions=method.decisions, accepted=float(method.accepted),
                                 examples=method.sampler.examples,
                                 val_acc=va, val_loss=vl, test_acc=te, test_loss=tl,
                                 train_acc=tra, train_loss=trl))

    if DEV == "cuda":
        torch.cuda.synchronize()
    record(0.0)
    t_train, next_eval = 0.0, (0.1 if geo else eval_every_s)
    next_lin = eval_every_s
    while t_train < budget_s and (max_fe is None or method.macs / F < max_fe):
        method.progress = t_train / budget_s if max_fe is None else max(t_train / budget_s, method.macs / F / max_fe)
        t0 = time.perf_counter()
        method.step()
        if DEV == "cuda":
            torch.cuda.synchronize()
        t_train += time.perf_counter() - t0
        if t_train >= next_eval:
            record(t_train)
            while next_lin <= t_train:
                next_lin += eval_every_s
            next_eval = min(t_train * 1.25, next_lin) if geo else next_lin
            if not math.isfinite(log["curve"][-1]["train_loss"]):
                break
    if log["curve"][-1]["t"] != t_train:
        record(t_train)
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(log, f)
    return log
