"""Optional comparison figure generated from the locked measurements."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analyze import CAPS, OUT, load, mean


def plot(folder):
    data = load(folder)
    ink = "#172e3a"
    colors = {"original": "#52677b", "rotated": "#006a60", "mispaired": "#b04d08"}
    labels = {"original": "Original NCN", "rotated": "Rotated NCN", "mispaired": "Rotated, mispaired errors"}
    plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#b9c8cd"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=.06, right=.96, top=.73, bottom=.25, wspace=.52)
    fig.text(.06, .91, "Rotation reduces repeated features and improves accuracy", fontsize=18, weight="bold")
    fig.text(.06, .84, "30 held-out blocks across QMNIST, Fashion-MNIST and KMNIST, averaged equally by dataset",
             color="#486371")
    for axis, title in [(left, "Held-out accuracy with pruning (%)"), (right, "Late features with a close match (%)")]:
        axis.set_title(title, loc="left", weight="bold", fontsize=12, pad=10)
        axis.tick_params(length=0, pad=6)
        axis.set_axisbelow(True)
    left.grid(axis="y", color="#dfe6eb")
    left.set_xticks(range(len(CAPS)), CAPS)
    left.set_ylim(66, 75)
    left.set_xlabel("Allowed growth rounds", labelpad=7)
    for m in colors:
        left.plot(range(len(CAPS)), [mean(data, m, cap=w) for w in CAPS], lw=2.6, color=colors[m],
                  marker="o", ms=5, label=labels[m], ls="--" if m == "mispaired" else "-")
    left.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="white", fontsize=9.5)
    right.set_yticks([0, 1], [labels["original"], labels["rotated"]])
    right.set_xlim(0, 40)
    right.set_xticks([0, 10, 20, 30, 40])
    right.grid(axis="x", color="#dfe6eb")
    for i, m in enumerate(("original", "rotated")):
        rate = mean(data, m, "high", track="fixed") * 100
        right.barh(i, rate, color=colors[m], height=.42)
        right.text(rate + .8, i, f"{rate:.2f}%", va="center", fontsize=10)
    right.set_ylim(1.5, -.5)
    right.set_xlabel("Exactly 128 features, no pruning", labelpad=7)
    fig.text(.06, .055, "A close match means a feature added after the first 32 has absolute held-out correlation "
             "of at least 0.95 with an earlier feature.", fontsize=10, color="#486371")
    fig.savefig(folder / "comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    plot(parser.parse_args().folder)
