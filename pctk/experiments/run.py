"""Run one timed MNIST comparison and optionally save its learning curve."""
import argparse
import json
from pathlib import Path

import torch

from shared.baselines.mlp import DEV
from shared.baselines.trials import BP, TK, TKSeq
from shared.datasets import load_mnist
from shared.evaluation.timed import run
from pctk import PCTK

METHODS = dict(BP=BP, TK=TK, TKSeq=TKSeq, PCTK=PCTK)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True, choices=list(METHODS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--H", type=int, default=256)
    p.add_argument("--budget", type=float, default=60, help="training wall-clock seconds")
    p.add_argument("--max_fe", type=float, default=None, help="optional cap in forward-equivalents")
    p.add_argument("--eval_every", type=float, default=5)
    p.add_argument("--preset", action="store_true", help="use the saved MNIST hyperparameters")
    p.add_argument("--hp", type=str, default="{}", help='JSON dict of method hyperparameters')
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--geo", action="store_true", help="log-spaced extra evaluation points")
    a = p.parse_args()

    hp = {}
    if a.preset:
        hp = json.loads(Path(__file__).with_name("presets.json").read_text())[a.method]
    hp.update(json.loads(a.hp))
    torch.manual_seed(a.seed)
    data = load_mnist()
    # GPU warm-up on a throwaway instance (different seed) so one-off CUDA/cuBLAS/autograd
    # start-up cost is not charged to the timed run. The real run's state is untouched.
    w = METHODS[a.method](data, a.H, a.seed + 10**6, **hp)
    for _ in range(3):
        w.step()
    del w
    if DEV == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    m = METHODS[a.method](data, a.H, a.seed, **hp)
    meta = dict(method=a.method, seed=a.seed, H=a.H, budget=a.budget, hp=hp, device=DEV,
                gpu=torch.cuda.get_device_name() if DEV == "cuda" else None)
    log = run(m, data, a.budget, a.eval_every, a.out, a.max_fe, meta, geo=a.geo)
    c = log["curve"][-1]
    b = max(log["curve"], key=lambda x: x["val_acc"])
    print(f"{a.method} seed={a.seed} hp={hp} t={c['t']:.1f}s FE={c['fe']:.3g} steps={c['steps']} "
          f"dec={c['decisions']} acc_rate={float(c['accepted'])/max(c['decisions'],1):.3f} "
          f"train_loss={c['train_loss']:.4f} val={c['val_acc']:.4f} test={c['test_acc']:.4f} | "
          f"best-val checkpoint t={b['t']:.1f}s val={b['val_acc']:.4f} test={b['test_acc']:.4f}")


if __name__ == "__main__":
    main()
