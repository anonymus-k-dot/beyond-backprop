"""Final controlled runs with the hyperparameters selected by tune.py (validation only).

  python -m pctk.final --exp main  --methods BP TK TKSeq PCTK --seeds 0 1 2 3 4
  python -m pctk.final --exp ablate_anti  --methods TKSeq PCTK --seeds 0 1 2 --override '{"anti": true}'
  python -m pctk.final --exp ablate_merge --methods PCTK --seeds 0 1 2 --override '{"merge_check": true}'
  python -m pctk.final --exp ablate_nowd  --methods BP TKSeq PCTK --seeds 0 1 2 --override '{"wd": 0.0}'
  python -m pctk.final --exp ablate_smallB --methods PCTK --seeds 0 1 2 --override '{"B": 4096}'

Budget is 30 s of training wall-clock by default (all methods have levelled off by then;
the headline numbers use the best-validation checkpoint). Seeds 0..4 are disjoint from the
tuning seed (100). Each run is executed alone on the machine (sequentially) so that
wall-clock numbers are not contaminated by other jobs.
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser()
p.add_argument("--exp", required=True)
p.add_argument("--methods", nargs="+", required=True)
p.add_argument("--seeds", nargs="+", type=int, required=True)
p.add_argument("--budget", type=float, default=30)
p.add_argument("--override", default="{}", help="JSON dict merged over the tuned hyperparameters")
a = p.parse_args()

for seed in a.seeds:                      # seed-major order spreads any thermal drift evenly
    for m in a.methods:
        hp = json.load(open(os.path.join(ROOT, "results", "tune", m, "best.json")))["hp"]
        hp.update(json.loads(a.override))
        out = os.path.join(ROOT, "results", a.exp, m, f"seed{seed}.json")
        if os.path.exists(out):
            continue
        subprocess.run([sys.executable, "-m", "pctk.run", "--method", m, "--seed", str(seed),
                        "--budget", str(a.budget), "--eval_every", str(max(1, a.budget / 30)), "--geo",
                        "--hp", json.dumps(hp), "--out", out], cwd=ROOT, check=True)
