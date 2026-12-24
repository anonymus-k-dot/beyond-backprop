"""Optional figure of the two interventions. Requires Matplotlib."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analyze import OUT, load


def plot(folder):
    panel, _, _ = load(folder, "new")
    ink, teal, orange, muted = "#142f3b", "#007766", "#b74d16", "#456072"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#b9c8cd"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    fig.subplots_adjust(left=.16, right=.97, top=.69, bottom=.26, wspace=.70)
    fig.text(.035, .89, "Where do prediction errors help NCN?", fontsize=18, weight="bold")
    fig.text(.035, .80, "Paired accuracy changes in percentage points   /   640 labels   /   Three new tasks",
             fontsize=11, color=muted)
    for ax, title in [(left, "Change the proposals · cap 128"), (right, "Change the ranking · width 128")]:
        ax.set_title(title, loc="left", pad=10, weight="bold")
        ax.set_ylim(2.55, -.55)
        ax.tick_params(length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dfe6eb")
        ax.axvline(0, color=ink, lw=1)
    left.set_yticks(range(3), ["Label rotation", "Fixed label bank", "Images only"])
    left.axvline(-.5, color=muted, lw=1, ls="--")
    for j, m in enumerate(("labels", "bank", "images")):
        for baseline, offset, color in [("current", -.12, teal), ("frozen", .12, orange)]:
            (v, lo, hi), _, _ = panel.compare(m, baseline)
            left.errorbar(v, j+offset, xerr=[[v-lo], [hi-v]], fmt="o", color=color, lw=2, capsize=4,
                          label=f"vs. {baseline}" if j == 0 else None)
    left.legend(loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False, ncol=2)
    right.set_yticks(range(3), ["Label bank\nvs. initial", "Label bank\nvs. random", "Images only\nvs. random"])
    for j, control in enumerate(("bank_initial", "bank_random", "images_random")):
        (v, lo, hi), _, _ = panel.compare(control.split("_")[0], control, track="fixed")
        right.errorbar(v, j, xerr=[[v-lo], [hi-v]], fmt="o", color=teal, lw=2, capsize=4)
    right.set_xlabel("Gain from current-error ranking", labelpad=9)
    fig.text(.035, .036, "Whiskers show descriptive 95% intervals. The dashed line marks the half-point tolerance. "
             "See the tables for adjusted bounds.", color=muted)
    fig.savefig(folder / "ranking.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    plot(parser.parse_args().folder)
