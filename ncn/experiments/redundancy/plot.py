"""Render the fresh-block comparison with optional Matplotlib."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analyze import load, values
from .run import RESULTS, WIDTHS


def plot(folder):
    rows = load(folder)
    ink = "#172e3a"
    colors = {"ncn": "#00695f", "shuffled": "#bd510c", "diverse": "#a44175",
              "switch": "#3456a6", "covariance": "#63578a"}
    names = {"ncn": "NCN", "shuffled": "Shuffled", "diverse": "Diversity penalty",
             "switch": "Switch after 32", "covariance": "Input covariance"}
    plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#b9c8cd"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=.06, right=.965, wspace=.52, top=.72, bottom=.22)
    fig.text(.06, .91, "NCN gains less as it adds similar features", fontsize=19, weight="bold")
    fig.text(.06, .84, "36 fresh blocks across MNIST, Fashion-MNIST and KMNIST, each at 80 and 640 labels",
             color="#486371")
    for axis, title in [(left, "Held-out accuracy (%)"), (right, "Late features with a close match (%)")]:
        axis.set_title(title, loc="left", weight="bold", fontsize=12, pad=10)
        axis.tick_params(length=0, pad=6)
        axis.set_axisbelow(True)
    left.grid(axis="y", color="#dfe6eb")
    left.set_xticks(WIDTHS)
    left.set_xlim(10, 134)
    left.set_ylim(62, 71)
    left.set_xlabel("Learned features", labelpad=7)
    for method in ("ncn", "shuffled", "switch"):
        widths = WIDTHS[1:] if method == "switch" else WIDTHS
        y = [values(rows, method, width=w).mean() for w in widths]
        left.plot(widths, y, lw=2.6, color=colors[method], marker="o", ms=5,
                  label=names[method], ls="--" if method == "switch" else "-")
    left.legend(loc="lower right", frameon=False, fontsize=10)
    ys = np.arange(len(colors))
    right.set_yticks(ys, [names[m] for m in colors])
    right.set_xlim(0, 40)
    right.set_xticks([0, 10, 20, 30, 40])
    right.grid(axis="x", color="#dfe6eb")
    for i, m in enumerate(colors):
        rate = values(rows, m, "high", "late").mean()
        right.barh(i, rate, color=colors[m], height=.52)
        right.text(rate + .8, i, f"{rate:.1f}%", va="center", fontsize=10)
    right.invert_yaxis()
    fig.text(.06, .035, "A close match means an absolute held-out correlation of at least 0.95 with an earlier "
             "feature. Late features are numbers 33 to 128.", fontsize=10, color="#486371")
    fig.savefig(folder / "redundancy.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=RESULTS)
    plot(parser.parse_args().folder)
