"""Plot paired effects and feature diversity. Matplotlib is optional."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze import load, OUT


def plot(folder):
    dev, _, validation, fixed = load(folder)
    ink, green, gray, orange = "#172e3a", "#007566", "#52677b", "#ab4b17"
    plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#b9c8cd"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.4, 1]})
    fig.subplots_adjust(left=.16, right=.96, top=.71, bottom=.26, wspace=.52)
    fig.text(.045, .91, "A stable anchor broadens features, with a smaller accuracy gain on new data",
             fontsize=15, weight="bold")
    fig.text(.045, .84, "NCN with current errors for ranking in every condition", color="#486371")
    for axis, title in [(left, "Change vs. current at cap 128 (pp)"), (right, "Diversity at 128 features")]:
        axis.set_title(title, loc="left", weight="bold", fontsize=12, pad=10)
        axis.tick_params(length=0, pad=6)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dfe6eb")
    left.axvline(0, color=ink, lw=1)
    methods = ["frozen", "anchor", "probe"]
    labels = ["Freeze both", "Freeze anchor", "Freeze probe"]
    left.set_yticks([0, 1, 2], labels)
    left.set_ylim(2.48, -.48)
    for s, offset, color, name in [(dev, -.12, orange, "Development"), (validation, .12, green, "Validation")]:
        for i, m in enumerate(methods):
            v, low, high = s.difference(m, "current")
            left.errorbar(v, i + offset, xerr=[[v-low], [high-v]], fmt="o", color=color, lw=2, capsize=4,
                          label=name if i == 0 else None)
    left.legend(loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False, ncol=2, fontsize=10)
    right.set_yticks(np.arange(4), ["Current", *labels])
    right.set_ylim(3.5, -.5)
    right.set_xticks([0, 3, 6, 9, 12])
    right.set_xlim(0, 13)
    for i, method in enumerate(["current", *methods]):
        value = fixed.mean(method, "participation")
        right.barh(i, value, height=.5, color=green if method in ("anchor", "frozen") else gray)
        right.text(value + .2, i, f"{value:.2f}", va="center", fontsize=10)
    right.set_xlabel("Validation participation ratio", labelpad=8)
    fig.text(.045, .035, "Whiskers show descriptive 95% paired intervals. Higher participation means that more "
             "directions share the variation in responses.", fontsize=10, color="#486371")
    fig.savefig(folder / "effects.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    plot(parser.parse_args().folder)
