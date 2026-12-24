"""Optional visualization of the paired growth trajectories."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .analyze import CAPS, OUT, effect, load


def plot(folder):
    p, _ = load(folder)
    ink, teal, orange, muted = "#142f3b", "#007766", "#b74d16", "#455f73"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#bcc8cb"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    fig.subplots_adjust(left=.095, right=.97, top=.70, bottom=.30, wspace=.12)
    fig.text(.045, .89, "How long does the advantage of gradual rotation last?", fontsize=17, weight="bold")
    fig.text(.045, .805, "Held-out accuracy difference in percentage points   /   Gradual minus immediate rotation",
             color=muted, fontsize=11)
    for ax, n in zip(axes, (80, 640)):
        ax.set_title(f"{n} training examples", loc="left", pad=10, fontsize=12, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dae4ea")
        ax.axhline(0, color=ink, lw=1)
        ax.set_xticks(np.arange(len(CAPS)), CAPS)
        ax.set_xlabel("Rounds allowed or neurons retained", labelpad=8)
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.tick_params(length=0, pad=6)
        for track, offset, color, label in (("normal", -.055, teal, "Ordinary growth, three seeds"),
                                            ("fixed", .055, orange, "Forced width, first seed")):
            values = np.array([effect(p, n, c, track)[0] for c in CAPS])
            v, lo, hi = values.T
            axis_x = np.arange(len(CAPS)) + offset
            ax.errorbar(axis_x, v, yerr=[v-lo, hi-v], fmt="o-" if track == "normal" else "s--",
                        color=color, lw=1.8, markersize=5, capsize=3, label=label)
        ax.margins(x=.09, y=.10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .09),
               frameon=False, ncol=2)
    fig.text(.045, .04, "Positive values favor gradual rotation. Whiskers show paired 95% intervals across "
             "45 blocks from notMNIST, EuroSAT and SVHN.", color=muted)
    fig.savefig(folder / "growth.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    plot(parser.parse_args().folder)
