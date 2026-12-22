"""Optional figure for the primary report. Requires matplotlib."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze import load, matrix
from .run import CAPS, RESULTS


def plot(folder):
    rows = load(folder)
    colors = dict(ncn="#00695f", frozen="#a44073", shuffled="#c35809", random="#566a85", ridge="#373749")
    labels = dict(ncn="NCN", frozen="Frozen errors", shuffled="Shuffled errors",
                  random="Random directions", ridge="Direct ridge")
    curves = {m: np.array([matrix(rows, m, cap).mean() for cap in CAPS]) for m in colors}
    ink = "#182934"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#b4c1c8"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.3), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.065, right=.96, top=.73, bottom=.21, wspace=.25)
    fig.text(.064, .92, "How much does error feedback help?", fontsize=19, weight="bold")
    fig.text(.065, .855, "Mean held-out performance across three datasets and two label budgets", color="#486371")
    x = np.arange(len(CAPS))
    for ax, ticks, title in [(left, x, "Accuracy (%)"), (right, x[4:], "NCN advantage (percentage points)")]:
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        ax.grid(axis="y", color="#dfe6eb")
        ax.axvline(6, color="#a1aeb5", ls=":", lw=1.6)
        ax.set_xticks(ticks, [str(CAPS[i]) for i in ticks])
        ax.set_xlabel("Growth cap in rounds", labelpad=8)
        ax.tick_params(length=0, pad=6)
    left.set_ylim(34, 79)
    left.set_yticks([40, 50, 60, 70])
    for method, color in colors.items():
        left.plot(x, curves[method], color=color, label=labels[method], lw=2.4,
                  ls="--" if method in ("frozen", "ridge") else "-",
                  marker=None if method == "ridge" else "o", ms=4)
    right.axhline(0, color=ink, lw=1)
    right.set_ylim(-2, 7.5)
    right.set_yticks([-2, 0, 2, 4, 6])
    for method in ("shuffled", "frozen"):
        delta = curves["ncn"] - curves[method]
        right.plot(x[4:], delta[4:], color=colors[method], lw=2.4, marker="o", ms=5,
                   ls="--" if method == "frozen" else "-")
        for i in (6, 8):
            offset = (14, 10) if i == 6 and method == "shuffled" else (0, 9)
            right.annotate(f"{delta[i]:+.2f}", (i, delta[i]), xytext=offset, textcoords="offset points",
                           ha="center", color=colors[method], fontsize=10, weight="bold")
    fig.legend(*left.get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
    fig.savefig(folder / "growth.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS)
    plot(parser.parse_args().folder)
