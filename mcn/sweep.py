"""Validation-only hyperparameter sweep (test set is never looked at here)."""
import itertools
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import evaluate, load_mnist  # noqa: E402
from mcn import build  # noqa: E402

data = load_mnist()
H = int(sys.argv[1]) if len(sys.argv) > 1 else 256
mode = sys.argv[2] if len(sys.argv) > 2 else "stein"
grid = dict(k=[64, 128, 256], eps_rel=[1e-3, 1e-2, 1e-1], K=[1, 2, 4], p=[16, 32, 64], lam=[1e-5, 1e-4, 1e-3])
if mode == "random":
    grid["p"] = [64]  # p is irrelevant for random directions except round size
rows = []
for vals in itertools.product(*grid.values()):
    hp = dict(zip(grid, vals))
    W1, W2, macs = build(data["Xtr"], data["ytr"], H, random_dirs=(mode == "random"), **hp)
    va = evaluate(W1, W2, data["Xva"], data["yva"])[0]
    rows.append(dict(hp=hp, val=va))
rows.sort(key=lambda r: -r["val"])
for r in rows[:8]:
    print(f"{r['val']:.4f} {r['hp']}")
os.makedirs("out", exist_ok=True)
json.dump(rows, open(f"out/sweep_{mode}_H{H}.json", "w"), indent=1)
