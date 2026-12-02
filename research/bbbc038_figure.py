"""Plot the paired BBBC038 effects and the spread across source projects."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


def load(folder, name):
    with (folder / name).open(encoding="utf8", newline="") as f:
        return [row for row in csv.DictReader(f)
                if row["cohort"] == "verified_independent_fluorescence" and row["arm"] == "R-C"]


def draw(root):
    stages = ["stage1", "stage2"]
    summary = [load(root / "analysis" / stage, "effects.csv") for stage in stages]
    projects = [load(root / "analysis" / stage, "source_projects.csv") for stage in stages]
    metrics = [("merge_rate", "Touching pairs merged", "Lower is better"),
               ("separation_rate", "Both nuclei recovered", "Higher is better"),
               ("isolated_split_rate", "Isolated nuclei split", "Lower is better")]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.75))
    for ax, (metric, title, direction) in zip(axes, metrics):
        ax.axvline(0, ls="--", lw=1, c="#666666", zorder=0)
        for i, (table, groups) in enumerate(zip(summary, projects)):
            row, = [r for r in table if r["metric"] == metric]
            points = sorted(100 * float(r["estimate"]) for r in groups if r["metric"] == metric)
            y = 1 - i
            jitter = np.sin(np.arange(len(points)) * 2.4) * 0.085
            ax.scatter(points, y + jitter, s=24, color="#a4aebb", linewidths=0, zorder=1)
            lo, mid, hi = [100 * float(row[k]) for k in ("cluster_lo95", "estimate", "cluster_hi95")]
            ax.plot([lo, hi], [y, y], lw=2.8, color="#17416b", solid_capstyle="butt", zorder=2)
            ax.scatter([mid], [y], marker="D", s=37, color="#17416b", zorder=3)
        ax.set(ylim=(-0.53, 1.61), yticks=[1, 0], yticklabels=["Stage 1", "Stage 2"])
        ax.set_title(f"{title}\n{direction}", fontsize=11, loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.tick_params(length=3, labelsize=9)
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#888888")
    fig.suptitle("How the new decoder changed nucleus separation on BBBC038", x=0.06, ha="left",
                 fontsize=16, weight="semibold")
    fig.supxlabel("New decoder minus boundary-GAN baseline (percentage points)", fontsize=10, y=0.17)
    legend = [Line2D([], [], marker="o", linestyle="", color="#a4aebb", label="Individual source project"),
              Line2D([], [], marker="D", lw=2.8, color="#17416b", label="Project mean and 95% interval")]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.34, top=0.70, wspace=0.37)
    fig.savefig(root / "effects.png", dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/contact_refinement/bbbc038"))
    draw(parser.parse_args().root)
