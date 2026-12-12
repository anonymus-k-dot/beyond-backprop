"""Aggregate final runs into tables and figures.

  python -m pctk.analyze [--dir results/main] [--tag main]

Reads <dir>/<METHOD>/seed<k>.json, writes <dir>/summary.md, <dir>/summary.json and
figures/<tag>_*.png.  Time/FE-to-target = first evaluation point at which TEST accuracy
>= target (evaluation points are log-spaced, so this is an upper bound within ~25%).
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORDER = ["BP", "TK", "TKSeq", "PCTK"]
LABEL = {"BP": "Backprop (SGD)", "TK": "Trial-and-keep (baseline)",
         "TKSeq": "Cached sequential TK", "PCTK": "PCTK (proposed)"}
COLOR = {"BP": "#2a78d6", "TK": "#eb6834", "TKSeq": "#1baf7a", "PCTK": "#eda100"}
TARGETS = [0.90, 0.95, 0.97, 0.98]


def load(d):
    runs = {}
    for m in ORDER + sorted({os.path.basename(p) for p in glob.glob(os.path.join(d, "*"))
                             if os.path.isdir(p)} - set(ORDER)):
        fs = sorted(glob.glob(os.path.join(d, m, "seed*.json")))
        if fs:
            runs[m] = [json.load(open(f)) for f in fs]
    return runs


def first_cross(curve, key, target, field):
    for c in curve:
        if c[key] >= target:
            return c[field]
    return None


def fmt_med(xs, scale=1.0, unit=""):
    ok = [x for x in xs if x is not None]
    if not ok:
        return "never"
    s = f"{np.median(ok) * scale:.3g}{unit}"
    return s if len(ok) == len(xs) else s + f" ({len(ok)}/{len(xs)})"


def summarize(runs):
    rows = {}
    for m, rs in runs.items():
        last = [r["curve"][-1] for r in rs]
        row = dict(
            n=len(rs), hp=rs[0]["meta"]["hp"],
            test=[c["test_acc"] for c in last], val=[c["val_acc"] for c in last],
            train_acc=[c["train_acc"] for c in last], train_loss=[c["train_loss"] for c in last],
            test_loss=[c["test_loss"] for c in last],
            # early-stopping checkpoint chosen on VALIDATION accuracy (no test-set peeking)
            es_test=[max(r["curve"], key=lambda x: x["val_acc"])["test_acc"] for r in rs],
            es_val=[max(x["val_acc"] for x in r["curve"]) for r in rs],
            es_time=[max(r["curve"], key=lambda x: x["val_acc"])["t"] for r in rs],
            time=[c["t"] for c in last], fe=[c["fe"] for c in last],
            examples=[c["examples"] for c in last], steps=[c["steps"] for c in last],
            decisions=[c["decisions"] for c in last],
            acc_rate=[c["accepted"] / c["decisions"] if c["decisions"] else None for c in last],
        )
        for t in TARGETS:
            row[f"t@{t}"] = [first_cross(r["curve"], "test_acc", t, "t") for r in rs]
            row[f"fe@{t}"] = [first_cross(r["curve"], "test_acc", t, "fe") for r in rs]
            row[f"ex@{t}"] = [first_cross(r["curve"], "test_acc", t, "examples") for r in rs]
        rows[m] = row
    return rows


def ms(x, pct=True):
    x = np.array(x, float)
    return f"{100 * x.mean():.2f} ± {100 * x.std(ddof=1):.2f}" if pct else f"{x.mean():.3g} ± {x.std(ddof=1):.2g}"


def table(rows):
    L = []
    L.append("Headline = test accuracy at the best-validation checkpoint (early stopping on validation).")
    L.append("")
    L.append("| Method | hyperparameters | n | **test acc % at best-val checkpoint** | best val acc % | "
             "checkpoint time (s) | final test acc % | final val acc % | "
             "train acc % | train loss | test loss | train FE | examples processed | decisions | keep rate |")
    L.append("|" + "---|" * 15)
    for m, r in rows.items():
        keep = "-" if r["acc_rate"][0] is None else f"{np.mean(r['acc_rate']):.3f}"
        L.append(f"| {LABEL.get(m, m)} | `{json.dumps(r['hp'])}` | {r['n']} | **{ms(r['es_test'])}** | "
                 f"{ms(r['es_val'])} | {np.median(r['es_time']):.3g} | {ms(r['test'])} | {ms(r['val'])} | "
                 f"{ms(r['train_acc'])} | {ms(r['train_loss'], False)} | "
                 f"{ms(r['test_loss'], False)} | {np.mean(r['fe']):.3g} | {np.mean(r['examples']):.3g} | "
                 f"{np.mean(r['decisions']):.3g} | {keep} |")
    L.append("")
    L.append("Median cost to first reach a TEST-accuracy target (in parentheses: seeds that reached it, if not all).")
    L.append("")
    L.append("| Method | " + " | ".join(f"time to {int(100*t)}%" for t in TARGETS) + " | " +
             " | ".join(f"FE to {int(100*t)}%" for t in TARGETS) + " | " +
             " | ".join(f"examples to {int(100*t)}%" for t in TARGETS) + " |")
    L.append("|" + "---|" * (1 + 3 * len(TARGETS)))
    for m, r in rows.items():
        L.append(f"| {LABEL.get(m, m)} | " +
                 " | ".join(fmt_med(r[f't@{t}'], 1, ' s') for t in TARGETS) + " | " +
                 " | ".join(fmt_med(r[f'fe@{t}']) for t in TARGETS) + " | " +
                 " | ".join(fmt_med(r[f'ex@{t}']) for t in TARGETS) + " |")
    return "\n".join(L)


def tests(rows):
    L = []
    ms_ = [m for m in ORDER if m in rows] + sorted(set(rows) - set(ORDER))
    for key, name in [("es_test", "test accuracy at the best-validation checkpoint"),
                      ("test", "final test accuracy")]:
        L += ["", f"Welch t-tests on {name} (two-sided):", ""]
        for i, a in enumerate(ms_):
            for b in ms_[i + 1:]:
                t, p = stats.ttest_ind(rows[a][key], rows[b][key], equal_var=False)
                d = 100 * (np.mean(rows[a][key]) - np.mean(rows[b][key]))
                L.append(f"- {a} vs {b}: diff = {d:+.2f} pts, t = {t:.2f}, p = {p:.2g}")
    return "\n".join(L)


def plots(runs, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    for xkey, xlabel, fname in [("t", "training wall-clock (s), log scale", "acc_vs_time"),
                                ("fe", "training compute (forward-pass equivalents), log scale", "acc_vs_fe"),
                                ("examples", "training examples processed, log scale", "acc_vs_examples")]:
        fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=140)
        for m, rs in runs.items():
            xs = [np.array([c[xkey] for c in r["curve"]][1:], float) for r in rs]
            ys = [np.array([c["test_acc"] for c in r["curve"]][1:]) for r in rs]
            lo = max(x[0] for x in xs)
            hi = min(x[-1] for x in xs)
            grid = np.geomspace(lo, hi, 200)
            Y = np.array([np.interp(grid, x, y) for x, y in zip(xs, ys)])
            col = COLOR.get(m, "#888888")
            ax.fill_between(grid, 100 * Y.min(0), 100 * Y.max(0), color=col, alpha=0.18, lw=0)
            ax.plot(grid, 100 * Y.mean(0), color=col, lw=2)
            ax.annotate(LABEL.get(m, m), (grid[-1], 100 * Y.mean(0)[-1]), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8, color="#333333")
        ax.set_xscale("log")
        ax.set_ylim(70, 99)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("test accuracy (%)")
        ax.grid(True, which="major", color="#e6e6e6", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"MNIST test accuracy: mean over seeds (line), min–max (band)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "figures", f"{tag}_{fname}.png"), bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=os.path.join(ROOT, "results", "main"))
    p.add_argument("--tag", default="main")
    p.add_argument("--noplot", action="store_true")
    a = p.parse_args()
    runs = load(a.dir)
    rows = summarize(runs)
    md = table(rows) + "\n" + tests(rows) + "\n"
    print(md)
    open(os.path.join(a.dir, "summary.md"), "w", encoding="utf-8").write(md)
    json.dump(rows, open(os.path.join(a.dir, "summary.json"), "w"), indent=1)
    if not a.noplot:
        plots(runs, a.tag)
