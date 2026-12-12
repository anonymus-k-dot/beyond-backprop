"""Hyperparameter tuning: identical protocol for every method.
32 configurations per method, each trained once (tuning seed 100, never used for final runs)
for the same training wall-clock budget as the final runs (30 s), selected on VALIDATION
accuracy at the best-validation checkpoint (early stopping; evaluations every budget/15 s).
The test set is not looked at here.

TKSeq and PCTK use the identical stage-1 grid. Every method gets the same weight-penalty
options (wd = 0 or 1e-3; for BP this is SGD weight_decay, for the trial-and-keep methods it
is the same (wd/2)|W|^2 term added to the objective each keep/reject decision compares).

Two stages, same rule for every method:
  stage 1  the 32-configuration grid below.
  stage 2  every numeric hyperparameter whose stage-1 optimum lay at the END of its range
           is extended by one or two further values beyond that end (same geometric
           progression; TK's k is capped by the 257-weight rows of W2). The extended
           hyperparameters are crossed with each other; all others are held at their
           stage-1 optimum. Decided from validation results only.
  The final choice is the best over the union of both stages.
  Stage-1 optima that triggered stage 2:
    BP     B=512 (top), wd=1e-3 (top)            -> B {512, 2048} x wd {1e-3, 1e-2}
    TK     sigma=2 (top), k=64 (top), B=2048 (top) -> sigma {2,4,8} x k {64,256} x B {2048,8192}
    TKSeq  sigma=0.5 (top), B=16384 (bottom)     -> sigma {0.5,1,2} x B {4096,16384}
    PCTK   B=16384 (bottom)                      -> B {4096, 8192, 16384}
  (wd=0 and the decay on/off switch are natural ends, not grid edges.)

  python -m pctk.tune --method PCTK [--budget 30]
"""
import argparse
import itertools
import json
import os
import subprocess
import sys

WD = [0.0, 1e-3]
GRIDS = {   # each method: list of grids (stage 1, stage 2); the configurations are their union
    "BP":    [dict(lr=[0.01, 0.03, 0.1, 0.3], B=[128, 512], decay=[False, True], wd=WD),
              dict(lr=[0.1], B=[512, 2048], decay=[True], wd=[1e-3, 1e-2])],
    "TK":    [dict(sigma=[0.5, 2.0], k=[4, 64], B=[256, 2048], decay=[False, True], wd=WD),
              dict(sigma=[2.0, 4.0, 8.0], k=[64, 256], B=[2048, 8192], decay=[False], wd=[0.0])],
    "TKSeq": [dict(sigma=[0.05, 0.1, 0.2, 0.5], B=[16384, 50000], decay=[False, True], wd=WD),
              dict(sigma=[0.5, 1.0, 2.0], B=[4096, 16384], decay=[False], wd=[0.0])],
    "PCTK":  [dict(sigma=[0.05, 0.1, 0.2, 0.5], B=[16384, 50000], decay=[False, True], wd=WD),
              dict(sigma=[0.1], B=[4096, 8192, 16384], decay=[False], wd=[0.0])],
}

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def configs(method):
    out, seen = [], set()
    for g in GRIDS[method]:
        for v in itertools.product(*g.values()):
            hp = dict(zip(g, v))
            if tag(hp) not in seen:
                seen.add(tag(hp))
                out.append(hp)
    return out


def tag(hp):
    return "_".join(f"{k}{v}" for k, v in hp.items())


def score(path):
    """Validation accuracy at the best-validation checkpoint."""
    return max(x["val_acc"] for x in json.load(open(path))["curve"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--method", required=True)
    p.add_argument("--budget", type=float, default=30)
    p.add_argument("--seed", type=int, default=100)
    a = p.parse_args()
    outdir = os.path.join(ROOT, "results", "tune", a.method)
    best = None
    for hp in configs(a.method):
        out = os.path.join(outdir, tag(hp) + ".json")
        if not os.path.exists(out):
            subprocess.run([sys.executable, "-m", "pctk.run", "--method", a.method,
                            "--seed", str(a.seed), "--budget", str(a.budget),
                            "--eval_every", str(a.budget / 15),
                            "--hp", json.dumps(hp), "--out", out], cwd=ROOT, check=True)
        s = score(out)
        print(f"{a.method} {hp} val={s:.4f}", flush=True)
        if best is None or s > best[0]:
            best = (s, hp)
    print("BEST", a.method, best, flush=True)
    with open(os.path.join(outdir, "best.json"), "w") as f:
        json.dump(dict(val=best[0], hp=best[1]), f)
