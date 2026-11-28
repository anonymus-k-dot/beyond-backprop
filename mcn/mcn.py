"""Moment-Compiled Networks (MCN): write every weight of a standard ReLU MLP in closed form
from data moments. No gradients, no loss iterations, no backprop, no random search.

Derivation (short version; see README.md for the full one):
  * Readout. With hidden features fixed, the best squared-error readout is ridge regression,
    which depends on the data only through Phi^T Phi and Phi^T Y (streaming, exactly mergeable).
  * Hidden directions. Whiten the inputs, z = P (x - mu). For the residual r(z) the network still
    has to explain, Stein's lemma (exact for Gaussian z, approximate otherwise) gives
        order 1:  E[r(z) z]            = E[grad r]       -> where r slopes
        order 2:  E[r(z) (z z^T - I)]  = E[Hessian r]    -> where r curves
    A ReLU unit relu(u.z - q) only acts along u, so new neurons point along the leading
    eigenvectors of these residual moments.
  * Local moments (v2). Global moments only see the AVERAGE slope/curvature of the residual,
    and opposite curvatures in different parts of input space cancel. So the moments are also
    computed inside regions of input space (k-means cells or label cells), each region gets
    neurons in proportion to its residual energy, and hinge knots sit at that region's quantiles.
  * Boosting in weight space. Fit readout -> residual -> moments -> new neurons -> refit.
    Neurons are written once and never changed.

The output is an ordinary 784 -> H -> 10 ReLU MLP in the exact parameter format used by
../common.py (W1: H x 785, W2: 10 x (H+1)), so it is evaluated by the same code as backprop.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import C, D  # noqa: E402


class Cost:
    """Counts multiply-adds of every training computation (same accounting as methods.py)."""

    def __init__(self):
        self.macs = 0

    def mm(self, a, b):
        self.macs += a.shape[0] * a.shape[1] * b.shape[1]
        return a @ b


def whiten(X, k, eps_rel, cost):
    """PCA-whitening from the first two moments. Returns mu (d), P (k x d), Z = P (X - mu)."""
    n = X.shape[0]
    mu = X.mean(0)
    Xc = X - mu
    S = cost.mm(Xc.T, Xc) / n
    evals, evecs = torch.linalg.eigh(S.double())
    evals, evecs = evals.flip(0)[:k], evecs.flip(1)[:, :k]
    evecs = evecs * torch.sign(evecs.gather(0, evecs.abs().argmax(0, keepdim=True)))  # pin signs
    P = (evecs / torch.sqrt(evals + eps_rel * evals[0])).T.float()   # k x d
    return mu, P, cost.mm(Xc, P.T)


def kmeans(Z, G, iters, gen, cost):
    """Plain Lloyd iterations (no gradients) to define regions of input space."""
    C0 = Z[torch.randperm(Z.shape[0], device=Z.device, generator=gen)[:G]].clone()
    for _ in range(iters):
        d = (Z * Z).sum(1, keepdim=True) - 2 * cost.mm(Z, C0.T) + (C0 * C0).sum(1)[None]
        a = d.argmin(1)
        cnt = torch.bincount(a, minlength=G).clamp_min(1).float()
        C0 = torch.zeros_like(C0).index_add_(0, a, Z) / cnt[:, None]
    return a


def top_eig(S, q):
    evals, evecs = torch.linalg.eigh(S.double())
    U = evecs.flip(1)[:, :q]
    s = torch.sign(U.gather(0, U.abs().argmax(0, keepdim=True)))   # pin eigenvector sign
    return (U * s).float(), evals.flip(0)[:q].float()


def global_dirs(Z, R, q, order, prev, cost):
    """Top-q shared directions from the residual's global Stein moments (order 1 or 2)."""
    n, k = Z.shape
    if order == 1:
        G1 = cost.mm(Z.T, R) / n
        S = G1 @ G1.T
    else:
        S = torch.zeros(k, k, device=Z.device, dtype=torch.float64)
        for c in range(R.shape[1]):
            Mc = cost.mm(Z.T, Z * R[:, c:c + 1]) / n - R[:, c].mean() * torch.eye(k, device=Z.device)
            S += (Mc @ Mc).double()
    if prev is not None and prev.shape[1] > 0:
        Pr = torch.eye(k, device=Z.device, dtype=torch.float64) - prev.double() @ prev.double().T
        S = Pr @ S.double() @ Pr
    return top_eig(S, q)[0], None


def local_dirs(Z, R, region, nreg, q, order, cost, min_n=30):
    """Directions from Stein moments computed INSIDE each region (centred locally).
    Regions get directions in proportion to their residual energy; returns the directions and,
    for each one, the index set of its region (used to place its hinge knots locally)."""
    n, k = Z.shape
    stats = []
    for g in range(nreg):
        idx = (region == g).nonzero().squeeze(1)
        if idx.numel() < min_n:
            continue
        Zc = Z[idx] - Z[idx].mean(0)
        Rc = R[idx] - R[idx].mean(0)
        stats.append((idx, Zc, Rc, (Rc * Rc).sum().item()))
    tot = sum(s[3] for s in stats)
    # largest-remainder allocation of q directions across regions by residual energy
    raw = [q * s[3] / tot for s in stats]
    quota = [int(r) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - quota[i], reverse=True)[: q - sum(quota)]:
        quota[i] += 1
    dirs, owners = [], []
    for (idx, Zc, Rc, _), qg in zip(stats, quota):
        if qg == 0:
            continue
        ng = idx.numel()
        if order == 1:
            G1 = cost.mm(Zc.T, Rc) / ng                     # k x C, local E[grad r]
            U = top_eig(G1 @ G1.T, min(qg, C - 1))[0]     # residual rows sum to 0: rank <= C-1
            if qg > U.shape[1]:                              # more quota than rank: add curvature
                U = torch.cat([U, _local_curv(Zc, Rc, qg - U.shape[1], U, cost)], 1)
        else:
            U = _local_curv(Zc, Rc, qg, None, cost)
        dirs.append(U)
        owners += [idx] * U.shape[1]
    return torch.cat(dirs, 1), owners


def _local_curv(Zc, Rc, q, prev, cost):
    ng, k = Zc.shape
    S = torch.zeros(k, k, device=Zc.device, dtype=torch.float64)
    for c in range(Rc.shape[1]):
        Mc = cost.mm(Zc.T, Zc * Rc[:, c:c + 1]) / ng
        S += (Mc @ Mc).double()
    if prev is not None:
        Pr = torch.eye(k, device=Zc.device, dtype=torch.float64) - prev.double() @ prev.double().T
        S = Pr @ S @ Pr
    return top_eig(S, q)[0]


def hinges(Z, U, K, owners, cost):
    """K hinge units per direction, knots at quantiles of t = z.u (over the direction's own
    region if it has one). Lower-half knots open left, upper-half knots open right."""
    T = cost.mm(Z, U)                                        # n x p
    levels = (torch.arange(K, device=Z.device, dtype=Z.dtype) + 0.5) / K
    sign = torch.where(levels < 0.5, -1.0, 1.0).to(Z.dtype)
    sub = slice(None, None, max(1, T.shape[0] // 20000))
    if owners is None:
        Q = torch.quantile(T[sub], levels, dim=0).T            # p x K
    else:
        Q = torch.stack([torch.quantile(T[idx, j], levels) for j, idx in enumerate(owners)])
    F = torch.relu(sign[None, None, :] * (T[:, :, None] - Q[None])).reshape(T.shape[0], -1)
    return F, sign, Q


def build(X, y, H, k=64, eps_rel=0.1, K=1, p=64, lam=1e-3, local=None, order=1, kiters=10,
          random_dirs=False, seed=0):
    """Compile a 784 -> H -> 10 ReLU MLP. X: n x 785 (constant-1 last column, as in common.py).
    local: None (global moments, v1) | "label" | "kmeans:G"  (local moments, v2).
    random_dirs=True replaces derived directions with random ones (ablation = strong ELM)."""
    cost = Cost()
    dev = X.device
    Xr = X[:, :D]
    n = Xr.shape[0]
    Y = torch.nn.functional.one_hot(y, C).float() - 1.0 / C
    gen = torch.Generator(device=dev).manual_seed(seed)
    mu, P, Z = whiten(Xr, k, eps_rel, cost)

    region, nreg = None, 0
    if local == "label":
        region, nreg = y, C
    elif local is not None and local.startswith("kmeans"):
        nreg = int(local.split(":")[1])
        region = kmeans(Z, nreg, kiters, gen, cost)

    Phi = torch.empty(n, H + 1, device=dev)                  # preallocated feature matrix
    Phi[:, 0] = 1.0                                          # bias column first
    G = torch.zeros(H + 1, H + 1, device=dev, dtype=torch.float64)
    B = torch.zeros(H + 1, C, device=dev, dtype=torch.float64)
    G[0, 0] = 1.0
    B[0] = Y.mean(0).double()
    m = 0                                                    # hidden units written so far
    Wz_rows, sq = [], []                                     # z-space unit weights and s*q
    used = torch.zeros(k, 0, device=dev)
    R = Y - Y.mean(0)
    rnd = 0
    while m < H:
        q = min(C if rnd == 0 else p, math.ceil((H - m) / K))
        owners = None
        if random_dirs:
            U = torch.randn(k, q, device=dev, generator=gen)
            U = U / U.norm(dim=0, keepdim=True)
        elif rnd == 0 or local is None:
            U, _ = global_dirs(Z, R, q, 1 if rnd == 0 else 2, used if rnd > 0 else None, cost)
        else:
            U, owners = local_dirs(Z, R, region, nreg, q, order, cost)
        F, sign, Q = hinges(Z, U, K, owners, cost)
        take = min(F.shape[1], H - m)
        F = F[:, :take]
        Phi[:, 1 + m:1 + m + take] = F
        # incremental sufficient statistics: only the new rows/cols of the Gram matrix
        cross = cost.mm(F.T, Phi[:, :1 + m + take]).double() / n
        G[1 + m:1 + m + take, :1 + m + take] = cross
        G[:1 + m + take, 1 + m:1 + m + take] = cross.T
        B[1 + m:1 + m + take] = cost.mm(F.T, Y).double() / n
        for j in range(take):
            d, i = divmod(j, K)
            Wz_rows.append(U[:, d] * sign[i])
            sq.append((sign[i] * Q[d, i]).item())
        m += take
        used = torch.cat([used, U], 1)
        reg = torch.full((1 + m,), lam, device=dev, dtype=torch.float64)
        reg[0] = 0.0
        A = torch.linalg.solve(G[:1 + m, :1 + m] + torch.diag(reg), B[:1 + m]).float()
        R = Y - cost.mm(Phi[:, :1 + m], A)
        rnd += 1

    # Assemble the plain MLP: h = relu(s (u.P(x - mu)) - s q)  ->  W1 row = [s P^T u, bias]
    W = torch.stack(Wz_rows) @ P                             # H x 784
    b = -(W @ mu) - torch.tensor(sq, device=dev)
    W1 = torch.cat([W, b[:, None]], 1)                       # H x 785
    W2 = torch.cat([A[1:].T, A[:1].T], 1)                    # 10 x (H+1)
    return W1, W2, cost.macs
