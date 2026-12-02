"""Plot the prespecified Bilkent comparison using the published result tables."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def figure(scores, out):
    endpoints = [
        ("merge_rate", "Touching pairs merged", "Lower favors adaptation"),
        ("separation_rate", "Both nuclei recovered", "Higher favors adaptation"),
        ("isolated_split_rate", "Isolated nuclei split", "Lower favors adaptation"),
    ]
    effects = {r["metric"]: r for r in read(scores / "paired.csv")}
    by_line = {
        (r["metric"], r["group"]): r
        for r in read(scores / "groups.csv")
        if r["arm"] == "W-C" and r["repeat"] == "mean"
    }
    fig, ax = plt.subplots(figsize=(8.7, 3.8), layout="constrained")
    colors = ["#126b72", "#923e1e"]
    for i, (key, name, _) in enumerate(endpoints):
        r = effects[key]
        x = 100 * float(r["estimate"])
        ax.plot(
            [100 * float(r["fixed_line_lo95"]), 100 * float(r["fixed_line_hi95"])],
            [i, i],
            color="#536b79",
            linewidth=2,
            label="95% within-line field interval" if i == 0 else None,
        )
        ax.scatter(
            x, i, s=68, color="#1c3445", marker="D", zorder=4, label="Equal-line mean" if i == 0 else None
        )
        for j, (line, delta, marker) in enumerate([("HepG2", -0.16, "o"), ("Huh7", 0.16, "s")]):
            ax.scatter(
                100 * float(by_line[key, line]["estimate"]),
                i + delta,
                s=39,
                marker=marker,
                facecolors="white",
                edgecolors=colors[j],
                linewidth=1.5,
                zorder=3,
                label=line if i == 0 else None,
            )
    ax.axvline(0, color="#808988", linewidth=0.9, linestyle="--")
    ax.set_yticks(range(3), [f"{name}\n{direction}" for _, name, direction in endpoints])
    ax.set_ylim(2.6, -0.65)
    ax.set_xlabel("Adapted renderer minus boundary GAN (percentage points)")
    ax.set_title("External effects by cell line", loc="left", weight="bold")
    ax.grid(axis="y", color="#e2e6e5", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.23), ncol=4, frameon=False, fontsize=8.4)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=Path("results/fresh_comparison"))
    parser.add_argument("--out", type=Path, default=Path("results/weak_transfer/effects.png"))
    args = parser.parse_args()
    figure(args.scores, args.out)
