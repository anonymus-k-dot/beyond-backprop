"""Accuracy vs hidden width H for Stein-compiled vs random-direction networks (val + test)."""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import C, D, evaluate, load_mnist  # noqa: E402
from mcn import build  # noqa: E402

data = load_mnist()
hp = json.loads(sys.argv[1]) if len(sys.argv) > 1 else dict(k=64, eps_rel=0.1, K=1, p=64, lam=1e-3)
Hs = [int(h) for h in sys.argv[2].split(",")] if len(sys.argv) > 2 else [10, 74, 138, 256, 512, 1024, 2048, 4096]
build(data["Xtr"], data["ytr"], 64, **hp)  # warm-up
for H in Hs:
    out = []
    for rnd in [False, True]:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        W1, W2, macs = build(data["Xtr"], data["ytr"], H, random_dirs=rnd, **hp)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        tr = evaluate(W1, W2, data["Xtr"][:10000], data["ytr"][:10000])[0]
        va = evaluate(W1, W2, data["Xva"], data["yva"])[0]
        te = evaluate(W1, W2, data["Xte"], data["yte"])[0]
        out.append(f"{'rand' if rnd else 'stein'} tr={tr:.4f} va={va:.4f} te={te:.4f} FE={macs / (D * H + H * C):.2g} {dt:.2f}s")
    print(f"H={H:5d} | " + " | ".join(out), flush=True)
