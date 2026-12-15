"""Recompute the manuscript's paired comparisons from archived records, offline.

Run python -m benchmarks.paper_analysis from the repository root.
Optionally pass --figure scratch/patch_gaps.png to regenerate the figure.
"""
import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from statistics import mean, median, stdev


ROOT = Path(__file__).resolve().parents[1]
NAMES = {"fashion": "Fashion-MNIST", "mnist": "MNIST", "kmnist": "KMNIST"}
BUDGETS = (80, 640)


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf8"))


def digest(indices):
    return hashlib.sha256(struct.pack(f"<{len(indices)}q", *indices)).hexdigest()


def accuracy(metric):
    return 100 * metric["correct"] / metric["total"]


def fixed_width():
    print("MNIST, test % at first best validation, sample SD, median seconds and FE to test targets")
    for method in ("TK", "TKSeq", "PCTK", "BP"):
        runs = [read(f"results/main/{method}/seed{i}.json") for i in range(5)]
        curves = [r["curve"] for r in runs]
        scores = [100 * max(c, key=lambda p: p["val_acc"])["test_acc"] for c in curves]
        print(f"{method:6s} {mean(scores):.3f} +/- {stdev(scores):.3f}", end="")
        for target in (.95, .97):
            hits = [next((p for p in c if p["test_acc"] >= target), None) for c in curves]
            found = [p for p in hits if p is not None]
            print(f"  {target:.0%} {len(found)}/5", end="")
            if found:
                print(f" {median(p['t'] for p in found):.4f}s {median(p['fe'] for p in found):.0f} FE", end="")
        print()
    # Two identical inputs with opposite binary labels (equal logit gaps).
    print("PCTK example, mean cross-entropy for baseline, one edit, two edits")
    print([round(math.log(2 * math.cosh(gap / 2)), 5) for gap in (-2, .5, 3)])
    mcn = read("mcn/out/fed_mcn_H256.json")["res"]
    trials = [r for suffix in ("", "_ext", "_ext2")
              for r in read(f"mcn/out/fed_fedavg_H256{suffix}.json")]
    for split in ("patho", "iid"):
        count = mcn[split]["up"]
        print(f"{split} MCN at 16 rounds {mcn[split]['test']:.2%}, {count} elements, "
              f"{count * 8 / 1e6:.3f} MB at 8 bytes each")
        for n in (16, 24, 200):
            rows = [p for r in trials if r["split"] == split for p in r["curve"] if p["round"] == n]
            best = max(rows, key=lambda p: p["val"])
            print(f"  FedAvg {n} rounds, {len(rows)} configs, {best['test']:.2%}, "
                  f"{best['up'] * 4 / 1e6:.3f} MB at 4 bytes each")


def patch_classifiers():
    for path, field in (("patch_duel", "adaptive"), ("crossed_patches", "mode")):
        data = read(f"results/{path}/benchmark.json")
        print(f"{path} MNIST accuracy (%)")
        for mode in sorted({r[field] for r in data["runs"]}):
            rows = [r for r in data["runs"] if r[field] == mode]
            if len(rows) != 3 or {r["seed"] for r in rows} != {0, 1, 2}:
                raise ValueError(f"Unexpected seeds for {path}, {mode}")
            print(f"  {field}={mode}: {100 * mean(r['te_correct'] for r in rows) / data['sizes']['te']:.2f}")


def first_birth():
    audit = read("results/ncn/audit.json")["first_birth"]
    held = read("results/ncn/first_transfer/results.json")["runs"]
    keys = {(ds, i, n // 10) for ds in ("mnist", "fashion") for i in range(3) for n in BUDGETS}
    for rows in (audit, held):
        if len(rows) != 12 or {(r["dataset"], r["seed"], r["per_class"]) for r in rows} != keys:
            raise ValueError("Unexpected first-birth conditions")
    for mode in ("noise", "synth", "shuffle"):
        print(f"{mode} MSE {mean(r[mode]['target_mse'] for r in audit):.4f}, "
              f"best gain {mean(r[mode]['best_ridge_gain'] for r in audit):.5f}")
        for n in BUDGETS:
            pairs = [(r[mode], r["baseline"]) for r in held if 10 * r["per_class"] == n]
            errors = [b["test_error"] - a["test_error"] for a, b in pairs]
            change = mean(accuracy(a) - accuracy(b) for a, b in pairs)
            print(f"  {n} labels, accuracy change {change:+.2f} pp,"
                  f" error reduction {mean(errors):+.5f}, {sum(x > 0 for x in errors)}/6 lower error")


def local_pairs():
    """Verify matched pools against the P39 index manifests before joining budgets."""
    runs = read("results/ncn/local/results.json")["runs"]
    indexed = {(r["dataset"], r["seed"], r["labels"]): r for r in runs}
    if len(runs) != 48 or len(indexed) != len(runs):
        raise ValueError("Missing or duplicate P40 records")
    pairs = {}
    for name in NAMES:
        split = read(f"results/ncn/hybrid/{name}_indices.json")
        test, pools = split["evaluation"], split["training"]
        train = {idx for pool in pools.values() for idx in pool}
        if len(pools) != 8 or len(train) != 8 * 640 or len(set(test)) != len(test):
            raise ValueError(f"Unexpected split sizes or overlapping pools for {name}")
        if split["source"] == "training-complement" and train.intersection(test):
            raise ValueError(f"Overlapping training and evaluation rows for {name}")
        for seed, pool in pools.items():
            pair = {}
            for n in BUDGETS:
                row = indexed[name, int(seed), n]
                if (len(pool) != 640 or row["train_hash"] != digest(pool[:n])
                        or row["evaluation_hash"] != digest(test)):
                    raise ValueError(f"Split mismatch at {name}, {seed}, {n}")
                m = row["metrics"]
                for mode in ("matched", "shuffled", "ridge", "independent"):
                    if m[mode]["total"] != len(test) or not 0 <= m[mode]["correct"] <= len(test):
                        raise ValueError(f"Invalid count for {name}, {seed}, {n}, {mode}")
                pair[n] = m
            pairs[name, int(seed)] = pair
    return pairs


def gap(m, control):
    return accuracy(m["matched"]) - accuracy(m[control])


def compare(pairs):
    for name in (*NAMES, "overall"):
        selected = [p for (ds, _), p in pairs.items() if name in (ds, "overall")]
        for n in (*BUDGETS, None):
            rows = [p[b] for p in selected for b in BUDGETS if n is None or b == n]
            print(f"{name} {n or 'pooled'} ({len(rows)} comparisons)")
            print("  " + ", ".join(f"{k} {mean(accuracy(m[k]) for m in rows):.2f}%"
                                  for k in ("matched", "shuffled", "ridge", "independent")))
            for mode in ("shuffled", "ridge"):
                acc = [gap(m, mode) for m in rows]
                err = [m[mode]["test_error"] - m["matched"]["test_error"] for m in rows]
                print(f"  vs {mode}: mean {mean(acc):+.4f} pp, median {median(acc):+.4f} pp,"
                      f" {sum(x > 0 for x in acc)} wins, score error reduction {mean(err):+.5f},"
                      f" {sum(x > 0 for x in err)} lower")
        changes = [gap(p[640], "ridge") - gap(p[80], "ridge") for p in selected]
        print(f"  change in relative accuracy: {mean(changes):+.4f} pp,"
              f" range [{min(changes):+.4f}, {max(changes):+.4f}],"
              f" {sum(v < 0 for v in changes)}/{len(changes)} decreased")


def draw(pairs, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.65), sharey=True)
    colors = {"shuffled": "#007569", "ridge": "#A73712"}
    for ax, (ds, title) in zip(axes, NAMES.items()):
        ax.set_title(title, fontsize=12, weight="bold", pad=8)
        ax.axhline(0, color="#536775", lw=1)
        for control, color in colors.items():
            vals = [[gap(p[n], control) for n in BUDGETS] for (k, _), p in pairs.items() if k == ds]
            for line in vals:
                ax.plot([0, 1], line, "o-", lw=.95, color=color, alpha=.38, markersize=3.6)
            ax.plot([0, 1], list(map(mean, zip(*vals))), "D-", color=color, lw=2.3, markersize=6)
        ax.set(xlim=(-.2, 1.2), ylim=(-12, 10), yticks=range(-12, 9, 4))
        ax.set_xticks([0, 1], ["80 labels", "640 labels"])
        ax.grid(axis="y", linewidth=.55, color="#D1DADE")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=10)
    axes[0].set_ylabel("NCN accuracy minus control (pp)", fontsize=11)
    handles = [Line2D([], [], color=c, marker="D", lw=2) for c in colors.values()]
    fig.legend(handles, ["Versus shuffled requests", "Versus direct ridge"],
               frameon=False, loc="lower center", ncol=2, fontsize=11)
    fig.subplots_adjust(left=.105, right=.985, top=.875, bottom=.235, wspace=.2)
    fig.savefig(output, dpi=280)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, help="optional output image (requires matplotlib)")
    args = parser.parse_args()
    fixed_width()
    patch_classifiers()
    first_birth()
    data = local_pairs()
    compare(data)
    if args.figure:
        draw(data, args.figure)
