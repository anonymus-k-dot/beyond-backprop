"""Training time excludes evaluation. FE counts the MACs of one MLP forward pass."""
import json
import math
import os
import time

import torch

from shared.baselines.mlp import C, D, DEV, evaluate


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
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(log, f)
    return log
