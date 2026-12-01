"""Render the Kromp comparison from its immutable summary tables."""

import argparse
import csv
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


INK = "#20323e"
TEAL = "#007b7b"
SECONDARY = "#a1542a"
ARM = {"M": "Contact matching", "C": "Boundary GAN", "B": "Binary GAN", "S": "Contour sharpening"}


def _read(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as handle:
        return [r for r in csv.DictReader(handle) if r["metric"] == "merge_rate"]


def _percentage(row, key):
    value = row.get(key)
    return 100 * float(value) if value not in ("", None) else None


def _style(ax):
    ax.axvline(0, color="#586773", lw=0.9, zorder=1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.grid(axis="y", color="#dce3e6", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.ticklabel_format(axis="x", useOffset=False, style="plain")


def _point(ax, row, y, color, compact, adjusted):
    point = _percentage(row, "estimate")
    if point is None:
        ax.text(0.02, y, "No eligible fields", va="center", transform=ax.get_yaxis_transform(), fontsize=8)
        return
    if adjusted and row["lo98333"]:
        lo, hi = (_percentage(row, key) for key in ("lo98333", "hi98333"))
        ax.plot([lo, hi], [y, y], color=color, lw=0.9, zorder=3)
        ax.vlines([lo, hi], y - 0.044, y + 0.044, color=color, lw=0.8, zorder=3)
    if row["lo95"]:
        lo, hi = (_percentage(row, key) for key in ("lo95", "hi95"))
        ax.plot([lo, hi], [y, y], color=color, lw=3.0, solid_capstyle="round", zorder=3)
    ax.plot(point, y, marker="D" if compact else "o", markersize=5.5,
            markerfacecolor="white" if compact else color, markeredgecolor=color, lw=0, zorder=4)


def _merge_effects(root, output):
    fig, (rates, effects) = plt.subplots(1, 2, figsize=(11.6, 4.55), gridspec_kw={"width_ratios": [1, 1.12]})
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.253, top=0.76, wspace=0.52)
    conditions, controls = list(ARM), ["C", "B", "S"]
    for compact, schedule in enumerate(("long", "compact")):
        results = {r["arm"]: r for r in _read(root / schedule, "summary.csv")}
        contrasts = {r["comparator"]: r for r in _read(root / schedule, "paired.csv")}
        if set(results) != set(conditions) or set(contrasts) != set(controls):
            raise ValueError(f"Incomplete merge-rate comparison in {schedule}")
        color, displacement = (SECONDARY, 0.12) if compact else (TEAL, -0.12)
        for i, arm in enumerate(conditions):
            _point(rates, results[arm], i + displacement, color, compact, False)
        for i, arm in enumerate(controls):
            _point(effects, contrasts[arm], i + displacement, color, compact, adjusted=not compact)
    rates.set_title("Touching pairs merged", color=INK)
    rates.set_yticks(range(4), [ARM[k] for k in conditions])
    rates.set_ylim(3.56, -0.56)
    rates.set_xlabel("Merge rate (%)")
    rates.set_xlim(left=0)
    effects.set_title("Contact matching minus comparator", color=INK)
    effects.set_yticks(range(3), [ARM[k] for k in controls])
    effects.set_ylim(2.52, -0.52)
    effects.set_xlabel("Difference in merge rate (percentage points)")
    for ax in (rates, effects):
        _style(ax)
    legend = [Line2D([], [], marker="o", color=TEAL, lw=0, label="Long schedule (primary)"),
              Line2D([], [], marker="D", color=SECONDARY, markerfacecolor="white", lw=0,
                     label="Compact schedule (secondary)"),
              Line2D([], [], color=INK, lw=3, label="95% group interval"),
              Line2D([], [], color=INK, lw=0.9, marker="|", label="98.33% primary contrast interval")]
    fig.legend(handles=legend, loc="lower center", frameon=False, ncol=4, fontsize=9,
               bbox_to_anchor=(0.51, 0.01), handlelength=1.3, columnspacing=1.7)
    fig.suptitle("Nucleus merges on the published Kromp test fields", y=0.965, fontsize=15,
                 weight="bold", color=INK)
    fig.savefig(output / "merge_effects.png", dpi=240, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def _group_label(name, eligible, total):
    kind, _, label = name.partition(" / ")
    if not label:
        label = kind
    if kind == "specimen":
        label = label.removesuffix(" (single source patient in publication)")
    label = label.replace("_", " ").replace("cellline", "cell line")
    wrapped = textwrap.fill(label, width=42, break_long_words=False)
    qualifier = "single specimen" if kind == "specimen" else "source proxy"
    return f"{wrapped}\n{qualifier} · {eligible}/{total} fields eligible"


def _group_effects(root, output):
    rows = [r for r in _read(root / "long", "groups.csv") if (r["arm"], r["comparator"]) == ("M", "C")]
    names = sorted({r["group"] for r in rows})
    if not names or len(rows) != 4 * len(names):
        raise ValueError("Each source group must include three repeat estimates and their mean")
    by_key = {(r["group"], r["repeat"]): r for r in rows}
    labels = [_group_label(n, by_key[n, "mean"]["eligible_fields"], by_key[n, "mean"]["fields"]) for n in names]
    heights = np.array([0.42 + 0.17 * (1 + label.count("\n")) for label in labels])
    positions = np.cumsum(heights) - 0.5 * heights
    height = max(3.7, 2.1 + heights.sum())
    fig, ax = plt.subplots(figsize=(9.1, height))
    fig.subplots_adjust(left=0.43, right=0.97, bottom=1.0 / height, top=1 - 0.83 / height)
    markers = ("^", "s", "D")
    shades = ("#516775", "#778a97", "#a4afb7")
    for name, y in zip(names, positions):
        for rep, offset in enumerate((-0.18, -0.075, 0.14), 1):
            row = by_key[name, str(rep)]
            value = _percentage(row, "estimate")
            if value is not None:
                ax.plot(value, y + offset, marker=markers[rep - 1], ms=5.7, lw=0,
                        markerfacecolor="white", markeredgecolor=shades[rep - 1], markeredgewidth=1.2, zorder=3)
        value = _percentage(by_key[name, "mean"], "estimate")
        if value is None:
            ax.text(0.02, y, "No eligible fields", va="center", color=INK, fontsize=9, transform=ax.get_yaxis_transform())
        else:
            ax.plot(value, y, marker="o", color=TEAL, ms=7, markeredgecolor="white", lw=0, zorder=4)
    _style(ax)
    ax.set_yticks(positions, labels, fontsize=9)
    ax.set_ylim(heights.sum(), 0.0)
    ax.set_xlabel("Contact matching minus boundary GAN (percentage points)")
    handles = [Line2D([], [], linestyle="", marker="o", color=TEAL, label="Three-repeat mean")]
    handles.extend(Line2D([], [], ls="", marker=mark, color=shade, markerfacecolor="white",
                          label=f"Repeat {i}") for i, (mark, shade) in enumerate(zip(markers, shades), 1))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.55, 0.02), fontsize=9, handletextpad=0.35)
    fig.suptitle("Long-schedule merge differences by source group", color=INK, fontsize=14, weight="bold",
                 y=1 - 0.10 / height)
    fig.savefig(output / "group_effects.png", dpi=240, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def make_figures(root, output=None):
    root = Path(root)
    output = Path(output) if output else root / "figures"
    output.mkdir(parents=True, exist_ok=True)
    _merge_effects(root, output)
    _group_effects(root, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/kromp_comparison"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(make_figures(args.root, args.out))


if __name__ == "__main__":
    main()
