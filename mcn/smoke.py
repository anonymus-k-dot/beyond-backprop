import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import C, D, evaluate, load_mnist  # noqa: E402
from mcn import build  # noqa: E402

data = load_mnist()
H = int(sys.argv[1]) if len(sys.argv) > 1 else 256
for rnd in [False, True]:
    for _ in range(2):  # first call warms up CUDA
        torch.cuda.synchronize(); t0 = time.perf_counter()
        W1, W2, macs = build(data["Xtr"], data["ytr"], H, random_dirs=rnd)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
    va = evaluate(W1, W2, data["Xva"], data["yva"])[0]
    te = evaluate(W1, W2, data["Xte"], data["yte"])[0]
    tr = evaluate(W1, W2, data["Xtr"], data["ytr"])[0]
    F = D * H + H * C
    print(f"{'random' if rnd else 'stein '} H={H} shape={tuple(W1.shape)},{tuple(W2.shape)} "
          f"train={tr:.4f} val={va:.4f} test={te:.4f} FE={macs / F:.3g} time={dt:.3f}s")
