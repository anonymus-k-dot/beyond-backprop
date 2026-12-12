"""Measure how the training-selected first NCN feature transfers to test images."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from benchmarks.ncn_audit import first_birth
import matplotlib.pyplot as plt
from benchmarks import ncn_benchmark as bench


ARMS = ("noise", "synth", "shuffle")
SETTINGS = [("fashion", 8), ("fashion", 64), ("mnist", 8), ("mnist", 64)]


def deltas(row, arm):
    base, trial = row["baseline"], row[arm]
    return (trial["best_ridge_gain"], base["test_error"] - trial["test_error"],
            100 * (trial["correct"] - base["correct"]) / base["total"])


def plot(rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.8), sharey=True)
    colors = ("#52657c", "#00766c", "#ba581c")
    labels = ("Random displacement", "Residual synthesis", "Shuffled requests")
    titles = ("Training ridge gain", "Test error reduction", "Test accuracy change")
    units = ("Objective units", "Squared error per image", "Percentage points")
    for metric, ax in enumerate(axes):
        ax.axvline(0, color="#798695", lw=1, zorder=0)
        for group, (dataset, budget) in enumerate(SETTINGS):
            subset = [r for r in rows if r["dataset"] == dataset and r["per_class"] == budget]
            for i, arm in enumerate(ARMS):
                values = [deltas(r, arm)[metric] for r in subset]
                y = 3 - group + (1-i)*.21
                ax.scatter(values, [y]*len(values), s=23, color=colors[i], alpha=.35, linewidths=0)
                ax.scatter(mean(values), y, marker="D", s=40, color=colors[i],
                           label=labels[i] if group == 0 else None, edgecolors="white", linewidths=.6)
        ax.set_title(titles[metric], fontsize=12, fontweight="bold", color="#17293e", pad=13)
        ax.set_xlabel(units[metric], fontsize=10, labelpad=10)
        ax.set_yticks([3, 2, 1, 0], ["Fashion · 80", "Fashion · 640", "MNIST · 80", "MNIST · 640"])
        ax.set_ylim(-.5, 3.5)
        ax.locator_params(axis="x", nbins=4)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#364960", labelsize=10)
        for y in (.5, 1.5, 2.5):
            ax.axhline(y, color="#dce3e9", lw=.9, zorder=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(left=.112, right=.98, top=.86, bottom=.24, wspace=.18)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main(out):
    reference = json.loads((bench.OUT / "audit.json").read_text())["first_birth"]
    rows = []
    for dataset in ("fashion", "mnist"):
        train, test = bench.data(dataset)
        pools = bench.pools(train.targets)
        evaluation = (test.data.cuda().float()/255, test.targets.cuda())
        for old in reference:
            if old["dataset"] != dataset:
                continue
            seed, budget = old["seed"], old["per_class"]
            idx = pools[seed, :budget].flatten()
            row = first_birth(train.data[idx].cuda().float()/255, train.targets[idx].cuda(), seed, evaluation)
            if abs(row["relative_weight_change_on_shuffle"] - old["relative_weight_change_on_shuffle"]) > 1e-9:
                raise ValueError("Incoming weight intervention differs from the archived run")
            for arm in ARMS:
                for key, value in old[arm].items():
                    if abs(row[arm][key] - value) > 1e-9:
                        raise ValueError(f"First-round mismatch for {dataset} {seed} {budget} {arm} {key}")
            rows.append(dict(dataset=dataset, seed=seed, per_class=budget, **row))
    summary = {}
    for arm in ARMS:
        train_gain, error_drop, accuracy = zip(*(deltas(r, arm) for r in rows))
        summary[arm] = dict(train_gain=mean(train_gain), test_error_reduction=mean(error_drop),
                            accuracy_gain_pp=mean(accuracy), lower_test_error=sum(d > 0 for d in error_drop),
                            higher_accuracy=sum(d > 0 for d in accuracy))
    out.mkdir(exist_ok=True, parents=True)
    result = dict(gpu=torch.cuda.get_device_name(), torch_version=torch.__version__, summary=summary, runs=rows)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plot(rows, out / "first_transfer.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=bench.OUT / "first_transfer")
    main(parser.parse_args().out)
