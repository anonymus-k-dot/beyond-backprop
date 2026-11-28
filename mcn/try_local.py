"""Validation-only comparison of global (v1) vs local (v2) moments at a given width."""
import itertools
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import C, D, evaluate, load_mnist  # noqa: E402
from mcn import build  # noqa: E402

data = load_mnist()
H = int(sys.argv[1]) if len(sys.argv) > 1 else 256
grid = json.loads(sys.argv[2]) if len(sys.argv) > 2 else dict(
    local=[None, "label", "kmeans:16", "kmeans:64", "kmeans:256"], order=[1, 2], K=[1, 2], p=[32, 64, 128])
build(data["Xtr"], data["ytr"], 32)  # warm-up
rows = []
for vals in itertools.product(*grid.values()):
    hp = dict(zip(grid, vals))
    if hp.get("local") is None and hp.get("order", 1) == 2:
        continue  # order only matters for local
    torch.cuda.synchronize(); t0 = time.perf_counter()
    W1, W2, macs = build(data["Xtr"], data["ytr"], H, **hp)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    tr = evaluate(W1, W2, data["Xtr"][:10000], data["ytr"][:10000])[0]
    va = evaluate(W1, W2, data["Xva"], data["yva"])[0]
    rows.append(dict(hp=hp, val=va, train=tr, fe=macs / (D * H + H * C), t=dt))
    print(f"val={va:.4f} train={tr:.4f} FE={rows[-1]['fe']:.2g} t={dt:.2f}s {hp}", flush=True)
rows.sort(key=lambda r: -r["val"])
print("TOP:")
for r in rows[:6]:
    print(f"  val={r['val']:.4f} train={r['train']:.4f} FE={r['fe']:.2g} t={r['t']:.2f}s {r['hp']}")
os.makedirs("out", exist_ok=True)
json.dump(rows, open(f"out/local_H{H}.json", "w"), indent=1)
