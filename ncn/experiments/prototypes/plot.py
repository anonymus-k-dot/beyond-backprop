"""Plot validation effects with optional Matplotlib."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analyze import load, OUT


def plot(folder):
    p = load(folder)
    ink, green, orange, muted = "#142f3b", "#007766", "#b74d16", "#456072"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#bcc8cb"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.2))
    fig.subplots_adjust(left=.17, right=.96, top=.69, bottom=.24, wspace=.48)
    fig.text(.04, .89, "Do adjusted prototypes improve NCN?", fontsize=18, weight="bold")
    fig.text(.04, .80, "Accuracy difference in percentage points   /   640 labels   /   Three seeds per block",
             fontsize=11, color=muted)
    for axis, title in [(left, "Adjusted prototypes minus prior method"), (right, "Gain over the fixed label bank")]:
        axis.set_title(title, loc="left", pad=12, weight="bold", fontsize=11)
        axis.tick_params(length=0, pad=7)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dfe6eb")
        axis.axvline(0, color=ink, lw=1)
    left.set_yticks(range(5), ["Fixed label bank", "Label rotation", "Images only", "Current errors", "Frozen errors"])
    left.set_ylim(4.49, -.49)
    right.set_yticks(range(3), ["CIFAR-10", "QMNIST", "USPS"])
    right.set_ylim(2.5, -.5)
    for cap, off, color in [(32, -.14, green), (128, .14, orange)]:
        for i, m in enumerate(("bank", "labels", "images", "current", "frozen")):
            (v, low, high), _, _ = p.compare("adjust", m, cap=cap)
            left.errorbar(v, i+off, xerr=[[v-low], [high-v]], fmt="o", color=color, lw=2, capsize=3,
                          label=f"{cap} rounds" if i == 0 else None)
        for i, (a, b) in enumerate(zip(p.groups("adjust", cap=cap), p.groups("bank", cap=cap))):
            value = (a-b).mean()
            right.barh(i+off, value, height=.24, color=color)
            right.text(value, i+off, f" {value:+.2f} ", ha="left" if value >= 0 else "right", va="center", fontsize=9)
    right.margins(x=.25)
    fig.legend(loc="lower center", bbox_to_anchor=(.50, .085), frameon=False, ncol=2)
    fig.text(.04, .04, "Whiskers show descriptive 95% paired intervals. Positive values favor adjusted prototypes. "
             "See the tables for decision bounds.", color=muted)
    fig.savefig(folder / "comparison.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    plot(parser.parse_args().folder)
