"""Split-data experiment.

The training set is split across M clients (machines). Two splits:
  iid    random equal shards
  patho  McMahan et al. 2017 "pathological non-IID": sort by label, 2M shards, 2 per client,
         so almost every client only ever sees 2 digit classes.

MCN-fed: the same compiler as mcn.py, but every access to data is a SUM over clients
(sufficient statistics), so the server never sees an example. Quantile knots come from
merged histograms (counts are sums too). Claim: the model is the same for every split.

FedAvg: federated backprop (McMahan et al. 2017), full participation, plain SGD, same
784 -> H -> 10 MLP, all clients simulated in parallel with batched matmuls.

Communication is counted as floats summed over all clients (upload and download).
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import C, D, DEV, aug, evaluate, init_params, load_mnist  # noqa: E402


def split(y, M, kind, seed):
    n = len(y)
    g = torch.Generator().manual_seed(seed)
    if kind == "iid":
        return list(torch.randperm(n, generator=g).to(DEV).chunk(M))
    noise = torch.rand(n, generator=g).to(DEV)
    order = torch.argsort(y.float() + 0.5 * noise)          # by label, random within label
    shards = order.chunk(2 * M)
    a = torch.randperm(2 * M, generator=g)
    return [torch.cat([shards[a[2 * i]], shards[a[2 * i + 1]]]) for i in range(M)]


# ----------------------------------------------------------------------------- MCN-fed
class Link:
    """Simulated network: gather() sums client messages, counting rounds and floats."""

    def __init__(self, M):
        self.M, self.rounds, self.up, self.down = M, 0, 0, 0

    def gather(self, clients, fn):
        self.rounds += 1
        total = {}
        for cl in clients:
            for key, v in fn(cl).items():
                self.up += v.numel()
                total[key] = total[key] + v if key in total else v.clone()
        return total

    def broadcast(self, *tensors):
        self.down += self.M * sum(t.numel() for t in tensors)


def top_eig(S, q):
    evals, evecs = torch.linalg.eigh(S.double())
    U = evecs.flip(1)[:, :q]
    # eigenvectors are only defined up to sign; pin it (largest-magnitude entry positive) so that
    # rounding-level differences between splits cannot flip a neuron
    s = torch.sign(U.gather(0, U.abs().argmax(0, keepdim=True)))
    return (U * s).float()


def hist_quantiles(counts, edges, levels):
    """Quantiles from a merged histogram (linear interpolation inside the bin)."""
    cdf = counts.cumsum(0) / counts.sum()
    out = []
    for lv in levels:
        b = int(torch.searchsorted(cdf, torch.tensor(lv, device=cdf.device, dtype=cdf.dtype)))
        prev = cdf[b - 1] if b > 0 else 0.0
        frac = (lv - prev) / max(float(cdf[b] - prev), 1e-12)
        out.append(float(edges[b] + frac * (edges[b + 1] - edges[b])))
    return out


def mcn_fed(data, parts, H, k=64, eps_rel=0.3, K=1, p=64, lam=1e-3, local="label", nb=4096, tr=12.0):
    X, y = data["Xtr"], data["ytr"]
    clients = [dict(X=X[idx, :D], y=y[idx], Y=Fn.one_hot(y[idx], C).float() - 1.0 / C) for idx in parts]
    link = Link(len(clients))
    # 1) whitening from summed first/second moments (+ label mean for the initial residual)
    s = link.gather(clients, lambda c: dict(n=torch.tensor([len(c["X"])], device=DEV, dtype=torch.float64),
                                            Sx=c["X"].sum(0).double(), Sxx=(c["X"].T @ c["X"]).double(),
                                            Sy=c["Y"].sum(0).double()))
    n = s["n"].item()
    mu = s["Sx"] / n
    Sig = s["Sxx"] / n - torch.outer(mu, mu)
    evals, evecs = torch.linalg.eigh(Sig)
    evals, evecs = evals.flip(0)[:k], evecs.flip(1)[:, :k]
    evecs = evecs * torch.sign(evecs.gather(0, evecs.abs().argmax(0, keepdim=True)))  # pin signs
    P = (evecs / torch.sqrt(evals + eps_rel * evals[0])).T.float()
    mu = mu.float()
    ybar = (s["Sy"] / n).float()
    link.broadcast(mu, P)
    for c in clients:
        c["Z"] = (c["X"] - mu) @ P.T
        c["R"] = c["Y"] - ybar
        c["Phi"] = torch.ones(len(c["X"]), H + 1, device=DEV)
    G = torch.zeros(H + 1, H + 1, device=DEV, dtype=torch.float64)
    B = torch.zeros(H + 1, C, device=DEV, dtype=torch.float64)
    G[0, 0], B[0] = 1.0, s["Sy"] / n
    edges = torch.linspace(-tr, tr, nb + 1, device=DEV)
    levels = [(i + 0.5) / K for i in range(K)]
    sign = [(-1.0 if lv < 0.5 else 1.0) for lv in levels]
    m, rnd, rows, sq = 0, 0, [], []
    used = torch.zeros(k, 0, device=DEV)
    while m < H:
        q = min(C - 1 if rnd == 0 else p, math.ceil((H - m) / K))
        # 2) directions from summed residual moments
        if rnd == 0:
            st = link.gather(clients, lambda c: dict(G1=(c["Z"].T @ c["R"]).double()))
            G1 = st["G1"] / n
            U, owners = top_eig(G1 @ G1.T, q), [None] * q
        elif local is None:
            def msg(c):
                out = {f"M{j}": (c["Z"].T @ (c["Z"] * c["R"][:, j:j + 1])).double() for j in range(C)}
                out["Sr"] = c["R"].sum(0).double()
                return out
            st = link.gather(clients, msg)
            S = torch.zeros(k, k, device=DEV, dtype=torch.float64)
            for j in range(C):
                Mj = st[f"M{j}"] / n - (st["Sr"][j] / n) * torch.eye(k, device=DEV, dtype=torch.float64)
                S += Mj @ Mj
            Pr = torch.eye(k, device=DEV, dtype=torch.float64) - used.double() @ used.double().T
            U, owners = top_eig(Pr @ S @ Pr, q), [None] * q
        else:  # local moments inside label regions, from raw per-region sums
            def msg(c):
                out = {}
                for g in c["y"].unique().tolist():
                    msk = c["y"] == g
                    Zg, Rg = c["Z"][msk], c["R"][msk]
                    out[f"n{g}"] = torch.tensor([float(msk.sum())], device=DEV, dtype=torch.float64)
                    out[f"z{g}"] = Zg.sum(0).double()
                    out[f"zz{g}"] = (Zg.T @ Zg).double()
                    out[f"r{g}"] = Rg.sum(0).double()
                    out[f"rr{g}"] = (Rg * Rg).sum(0).double()
                    out[f"zr{g}"] = (Zg.T @ Rg).double()
                    out[f"zzr{g}"] = torch.stack([(Zg.T @ (Zg * Rg[:, j:j + 1])).double() for j in range(C)])
                return out
            st = link.gather(clients, msg)
            regs = []
            for g in range(C):
                ng = st[f"n{g}"].item()
                muz, rbar = st[f"z{g}"] / ng, st[f"r{g}"] / ng
                Bm = st[f"zz{g}"] - ng * torch.outer(muz, muz)
                S = torch.zeros(k, k, device=DEV, dtype=torch.float64)
                for j in range(C):
                    zr = st[f"zr{g}"][:, j]
                    A_ = st[f"zzr{g}"][j] - torch.outer(muz, zr) - torch.outer(zr, muz) + st[f"r{g}"][j] * torch.outer(muz, muz)
                    Mj = (A_ - rbar[j] * Bm) / ng
                    S += Mj @ Mj
                energy = (st[f"rr{g}"] - ng * rbar * rbar).sum().item()
                regs.append((g, S, energy))
            tot = sum(r[2] for r in regs)
            raw = [q * r[2] / tot for r in regs]
            quota = [int(v) for v in raw]
            for i in sorted(range(len(raw)), key=lambda i: raw[i] - quota[i], reverse=True)[: q - sum(quota)]:
                quota[i] += 1
            Us, owners = [], []
            for (g, S, _), qg in zip(regs, quota):
                if qg:
                    Us.append(top_eig(S, qg))
                    owners += [g] * qg
            U = torch.cat(Us, 1)
        link.broadcast(U)
        # 3) hinge knots from merged histograms of t = z.u (within the direction's region)
        def hmsg(c):
            T = c["Z"] @ U
            hs = []
            for j, g in enumerate(owners):
                t = T[:, j] if g is None else T[c["y"] == g, j]
                hs.append(torch.histc(t.clamp(-tr, tr), bins=nb, min=-tr, max=tr).double())
            return dict(h=torch.stack(hs))
        hist = link.gather(clients, hmsg)["h"]
        Q = torch.tensor([hist_quantiles(hist[j], edges.double(), levels) for j in range(U.shape[1])], device=DEV)
        link.broadcast(Q)
        take = min(U.shape[1] * K, H - m)
        sgn = torch.tensor(sign, device=DEV)
        # 4) readout from summed Gram cross-terms
        def fmsg(c):
            T = c["Z"] @ U
            F = torch.relu(sgn[None, None, :] * (T[:, :, None] - Q[None])).reshape(len(T), -1)[:, :take]
            c["Phi"][:, 1 + m:1 + m + take] = F
            return dict(cross=(F.T @ c["Phi"][:, :1 + m + take]).double(), FY=(F.T @ c["Y"]).double())
        st = link.gather(clients, fmsg)
        G[1 + m:1 + m + take, :1 + m + take] = st["cross"] / n
        G[:1 + m + take, 1 + m:1 + m + take] = (st["cross"] / n).T
        B[1 + m:1 + m + take] = st["FY"] / n
        for j in range(take):
            d, i = divmod(j, K)
            rows.append(U[:, d] * sign[i])
            sq.append(sign[i] * Q[d, i].item())
        m += take
        used = torch.cat([used, U], 1)
        reg = torch.full((1 + m,), lam, device=DEV, dtype=torch.float64)
        reg[0] = 0.0
        A = torch.linalg.solve(G[:1 + m, :1 + m] + torch.diag(reg), B[:1 + m]).float()
        link.broadcast(A)
        for c in clients:
            c["R"] = c["Y"] - c["Phi"][:, :1 + m] @ A
        rnd += 1
    W = torch.stack(rows) @ P
    b = -(W @ mu) - torch.tensor(sq, device=DEV)
    return torch.cat([W, b[:, None]], 1), torch.cat([A[1:].T, A[:1].T], 1), link


# ----------------------------------------------------------------------------- FedAvg
def fedavg(data, parts, H, rounds, E, Bsz, lr, seed, eval_at):
    gen = torch.Generator(device=DEV).manual_seed(seed)
    M, ni = len(parts), len(parts[0])
    Xc = torch.stack([data["Xtr"][idx] for idx in parts])     # M x ni x 785
    yc = torch.stack([data["ytr"][idx] for idx in parts])
    W1, W2 = init_params(H, gen)
    P_ = W1.numel() + W2.numel()
    curve = []
    for r in range(1, rounds + 1):
        w1 = W1.expand(M, -1, -1).clone().requires_grad_()
        w2 = W2.expand(M, -1, -1).clone().requires_grad_()
        for _ in range(E):
            perm = torch.argsort(torch.rand(M, ni, device=DEV, generator=gen), 1)
            for s0 in range(0, ni - Bsz + 1, Bsz):
                bi = perm[:, s0:s0 + Bsz]
                xb = torch.gather(Xc, 1, bi[:, :, None].expand(-1, -1, Xc.shape[2]))
                yb = torch.gather(yc, 1, bi)
                h = torch.relu(torch.bmm(xb, w1.transpose(1, 2)))
                z = torch.bmm(torch.cat([h, torch.ones(M, Bsz, 1, device=DEV)], 2), w2.transpose(1, 2))
                loss = Fn.cross_entropy(z.reshape(-1, C), yb.reshape(-1), reduction="sum") / Bsz
                g1, g2 = torch.autograd.grad(loss, [w1, w2])
                with torch.no_grad():
                    w1 -= lr * g1
                    w2 -= lr * g2
        W1, W2 = w1.detach().mean(0), w2.detach().mean(0)      # equal client sizes
        if r in eval_at:
            va = evaluate(W1, W2, data["Xva"], data["yva"])[0]
            te = evaluate(W1, W2, data["Xte"], data["yte"])[0]
            curve.append(dict(round=r, val=va, test=te, up=r * M * P_, down=r * M * P_))
            if not math.isfinite(evaluate(W1, W2, data["Xva"][:1000], data["yva"][:1000])[1]):
                break
    return curve


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="mcn", choices=["mcn", "fedavg"])
    ap.add_argument("--H", type=int, default=256)
    ap.add_argument("--M", type=int, default=100)
    ap.add_argument("--hp", default="{}")
    ap.add_argument("--splits", default="patho,iid")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    data = load_mnist()
    os.makedirs("out", exist_ok=True)
    if a.part == "mcn":
        hp = json.loads(a.hp)
        res, Ws = {}, {}
        for kind, M in [("central", 1), ("iid", a.M), ("patho", a.M)]:
            parts = split(data["ytr"], M, "iid" if kind == "central" else kind, 0)
            if kind == "patho":
                ncls = [len(data["ytr"][idx].unique()) for idx in parts]
                print(f"patho split: classes per client min={min(ncls)} max={max(ncls)} mean={sum(ncls) / len(ncls):.2f}")
            torch.cuda.synchronize(); t0 = time.perf_counter()
            W1, W2, link = mcn_fed(data, parts, a.H, **hp)
            torch.cuda.synchronize(); dt = time.perf_counter() - t0
            va = evaluate(W1, W2, data["Xva"], data["yva"])[0]
            te = evaluate(W1, W2, data["Xte"], data["yte"])[0]
            Ws[kind] = (W1, W2)
            res[kind] = dict(M=M, val=va, test=te, rounds=link.rounds, up=link.up, down=link.down, sim_time=dt)
            print(f"MCN {kind:7s} M={M:3d} val={va:.4f} test={te:.4f} comm_rounds={link.rounds} "
                  f"upload={link.up * 4 / 1e6:.1f}MB download={link.down * 4 / 1e6:.1f}MB", flush=True)
        for kind in ["iid", "patho"]:
            d1 = (Ws[kind][0] - Ws["central"][0]).abs().max().item()
            d2 = (Ws[kind][1] - Ws["central"][1]).abs().max().item()
            scale = Ws["central"][0].abs().max().item()
            print(f"max |W1({kind}) - W1(central)| = {d1:.2e} (max |W1| = {scale:.2e});  max |W2 diff| = {d2:.2e}")
            res[kind]["max_dW1"], res[kind]["max_dW2"] = d1, d2
        json.dump(dict(hp=hp, H=a.H, res=res), open(f"out/fed_mcn_H{a.H}.json", "w"), indent=1)
    else:
        grid = json.loads(a.hp) if a.hp != "{}" else dict(E=[1, 5], lr=[0.05, 0.1, 0.2], B=[50])
        eval_at = set([1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 100, 150, 200])
        out = []
        for kind in a.splits.split(","):
            parts = split(data["ytr"], a.M, kind, 0)
            for E in grid["E"]:
                for lr in grid["lr"]:
                    for Bsz in grid["B"]:
                        t0 = time.perf_counter()
                        curve = fedavg(data, parts, a.H, 200, E, Bsz, lr, 0, eval_at)
                        out.append(dict(split=kind, E=E, lr=lr, B=Bsz, curve=curve))
                        pts = " ".join(f"r{c['round']}:{c['val']:.3f}" for c in curve if c["round"] in (8, 16, 32, 64, 200))
                        print(f"FedAvg {kind:5s} E={E} lr={lr} B={Bsz} val@ {pts}  ({time.perf_counter() - t0:.0f}s)", flush=True)
        json.dump(out, open(f"out/fed_fedavg_H{a.H}{a.tag}.json", "w"), indent=1)
