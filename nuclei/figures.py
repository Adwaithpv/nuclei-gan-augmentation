"""Static, reproducible figures for the nucleus segmentation study."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from .metrics import instance_overlaps
from .transforms import condition, targets


INK = "#182c3a"
TEAL = "#007d80"


def _finish(fig, output, name):
    fig.savefig(output / name, dpi=180, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)


def _learning_curve(output, rows):
    rows = sorted(rows, key=lambda r: r["budget"])
    budgets = [r["budget"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.45), constrained_layout=True)
    for ax, key, title in zip(axes, ("instance_f1", "count_mae"), ("Instance F1", "Count error (nuclei per field)")):
        values = [r[key] for r in rows]
        low, high = [r[key + "_lo"] for r in rows], [r[key + "_hi"] for r in rows]
        ax.fill_between(budgets, low, high, color=TEAL, alpha=0.12)
        ax.vlines(budgets, low, high, color=TEAL, lw=1.6)
        ax.plot(budgets, values, color=TEAL, marker="o", lw=2)
        ax.grid(axis="y", color="#d9e2e8", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(title=title, xlabel="Annotated training fields", xticks=budgets)
        if key == "instance_f1":
            ax.set_ylim(0, 1.03)
        else:
            ax.set_ylim(bottom=0)
    fig.suptitle("Conventional augmentation on validation fields", color=INK, weight="bold")
    _finish(fig, output, "learning_curve.png")


def _read_examples(run, category):
    examples = []
    for path in sorted((run["directory"] / "examples" / category).glob("*.npz")):
        with np.load(path, allow_pickle=False) as arrays:
            example = {k: arrays[k] for k in arrays.files}
        example["field_id"] = str(example["field_id"])
        examples.append(example)
    return examples


def _otsu(image):
    """Otsu on normalized floats, with a defined behavior for a flat rendering."""
    if image.max() == image.min():
        return np.zeros(image.shape, dtype=bool)
    hist, edges = np.histogram(image.clip(0, 1), bins=256, range=(0, 1))
    centers = (edges[:-1] + edges[1:]) / 2
    n_left = np.cumsum(hist)[:-1]
    n_right = hist.sum() - n_left
    sums = np.cumsum(hist * centers)
    valid = (n_left > 0) & (n_right > 0)
    if not valid.any():
        return image > 0.5 * (image.max() + image.min())
    score = np.full(255, -np.inf)
    score[valid] = n_left[valid] * n_right[valid] * (
        sums[:-1][valid] / n_left[valid] - (sums[-1] - sums[:-1][valid]) / n_right[valid]
    ) ** 2
    return image >= edges[1 + np.argmax(score)]


def _origin(run, panel, field_id, figure):
    return dict(figure=figure, panel=panel, field_id=field_id, phase=run["phase"],
                split=run["split"] if figure == "segmentation_failures.png" else "train",
                arm=run["arm"], budget=run["budget"], repeat=run["repeat"])


def _show(ax, img):
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _generation(output, run, examples):
    def count(ex):
        return len(np.unique(ex["mask"][ex["mask"] > 0]))

    sorted_examples = sorted(examples, key=lambda ex: (count(ex), ex["field_id"]))
    # The orchestrator stores at most five density- and area-stratified crops.
    positions = np.unique(np.linspace(0, len(examples) - 1, min(len(examples), 5)).round().astype(int))
    chosen = [sorted_examples[i] for i in positions]
    fig, axes = plt.subplots(len(chosen), 4, figsize=(8.8, 2.15 * len(chosen) + 0.75),
                             squeeze=False, constrained_layout=True)
    for ax, name in zip(axes[0], ("Conditioning", "Real fluorescence", "Generated", "Brightness check")):
        ax.set_title(name, color=INK)
    records = []
    for index, (ex, row) in enumerate(zip(chosen, axes), 1):
        ids, image, generated = ex["mask"], ex["image"], ex["generated"]
        foreground, boundary, distance = condition(ids, "binary" if run["arm"] == "B" else "boundary")
        # Intensity encodes interior distance; gold highlights the supplied boundaries in C/D.
        signal = foreground if run["arm"] == "B" else 0.38 * foreground + 0.62 * distance
        geometry = np.repeat(signal[:, :, None], 3, axis=2)
        geometry[boundary > 0] = [1.0, 0.74, 0.19]
        bright = _otsu(generated)
        discrepancy = np.repeat(generated.clip(0, 1)[:, :, None], 3, axis=2)
        for region, color in [(~bright & (foreground > 0), [0.05, 0.80, 0.91]),
                              (bright & (foreground == 0), [0.95, 0.25, 0.60])]:
            discrepancy[region] = 0.25 * discrepancy[region] + 0.75 * np.array(color)
        for ax, pic in zip(row, (geometry, image, generated, discrepancy)):
            _show(ax, pic)
        obj_areas = np.unique(ids[ids > 0], return_counts=True)[1]
        area = f"\n{np.median(obj_areas):.0f} px²" if len(obj_areas) else ""
        row[0].set_ylabel(f"Crop {index}\n{count(ex)} nuclei{area}", fontsize=9)
        records.append(_origin(run, f"crop {index}", ex["field_id"], "generation_quality.png"))
    fig.suptitle(f"Renderer checks · arm {run['arm']} · {run['budget']} training fields · repeat {run['repeat']}",
                 color=INK, weight="bold")
    _finish(fig, output, "generation_quality.png")
    return records


def _center(mask):
    return np.mean(np.nonzero(mask), axis=1)


def _crop_box(shape, center, span=104):
    h, w = shape
    y = int(np.clip(round(center[0]) - span // 2, 0, max(h - span, 0)))
    x = int(np.clip(round(center[1]) - span // 2, 0, max(w - span, 0)))
    return (slice(y, min(h, y + span)), slice(x, min(w, x + span)))


def _failure_cases(examples):
    chosen = {}
    density = -1
    miss_rank, split_rank = None, 0
    for ex in sorted(examples, key=lambda sample: sample["field_id"]):
        ref, pred = ex["reference"], ex["prediction"]
        ov = instance_overlaps(ref, pred)
        found, _ = ov.matches(0.5)
        missed = np.setdiff1d(np.arange(len(ov.reference_ids)), found)
        merges, splits = ov.errors()
        covered = np.bincount(ov.rows, weights=ov.intersections, minlength=len(ov.reference_ids))
        for idx in missed:
            # Prefer visibly absent objects over missed matches caused by a merge.
            rank = (-covered[idx] / ov.reference_areas[idx], ov.reference_areas[idx])
            if miss_rank is None or rank > miss_rank:
                obj = int(ov.reference_ids[idx])
                chosen["Missed"], miss_rank = (ex, _center(ref == obj), obj), rank
        if len(merges) and "Merge" not in chosen:
            obj = int(merges[0])
            chosen["Merge"] = (ex, _center(pred == obj), obj)
        for obj in splits:
            idx = np.searchsorted(ov.reference_ids, obj)
            pieces = (ov.rows == idx) & (2 * ov.intersections >= ov.predicted_areas[ov.columns])
            second_area = np.partition(ov.intersections[pieces], -2)[-2]
            if second_area > split_rank:
                chosen["Split"], split_rank = (ex, _center(ref == obj), int(obj)), second_area
        if len(ov.reference_ids):
            # Compact sparse IDs before asking ndimage for centroids.
            ids, compact = np.unique(ref, return_inverse=True)
            labels = compact.reshape(ref.shape)
            coordinates = ndi.center_of_mass(ref > 0, labels, np.flatnonzero(ids))
            coordinates = np.asarray(coordinates)
            counts = cKDTree(coordinates).query_ball_point(coordinates, r=45, return_length=True)
            dense = int(np.argmax(counts))
            if int(counts[dense]) > density:
                density = int(counts[dense])
                chosen["Crowded"] = (ex, coordinates[dense], None)
    return chosen


def _failures(output, run, examples):
    cases = _failure_cases(examples)
    fig, axes = plt.subplots(2, 4, figsize=(9.5, 5.2), constrained_layout=True)
    records = []
    for column, title in enumerate(("Missed", "Merge", "Split", "Crowded")):
        axes[0, column].set_title(title, color=INK)
        if title not in cases:
            for ax in axes[:, column]:
                ax.set_axis_off()
            axes[0, column].text(0.5, 0.5, "No example in\nsaved fields", ha="center", va="center",
                                 transform=axes[0, column].transAxes, fontsize=9)
            continue
        ex, center, obj = cases[title]
        box = _crop_box(ex["image"].shape, center, span=56 if title == "Split" else 104)
        image = ex["image"][box].clip(0, 1)
        for j, key in enumerate(("reference", "prediction")):
            labels = ex[key]
            edge = targets(labels)[1][box] > 0
            overlay = np.repeat(image[:, :, None], 3, axis=2)
            overlay[edge] = [0.17, 0.81, 0.76] if j == 0 else [0.99, 0.64, 0.27]
            focal_row = (title in ("Missed", "Split") and j == 0) or (title == "Merge" and j == 1)
            if focal_row:
                selected = (labels[box] == obj) & edge
                overlay[ndi.binary_dilation(selected)] = [1.0, 0.23, 0.47]
            _show(axes[j, column], overlay)
            if title == "Split" and j == 1:
                ov = instance_overlaps(ex["reference"], ex["prediction"])
                idx = np.searchsorted(ov.reference_ids, obj)
                pieces = (ov.rows == idx) & (2 * ov.intersections >= ov.predicted_areas[ov.columns])
                for piece in ov.predicted_ids[ov.columns[pieces]]:
                    visible = (labels[box] == piece) & (ex["reference"][box] == obj)
                    if visible.any():
                        y, x = _center(visible)
                        axes[j, column].plot(x, y, marker="+", color="#ff4282", markersize=7,
                                             markeredgewidth=1.5)
        records.append({**_origin(run, title, ex["field_id"], "segmentation_failures.png"),
                        "object_id": obj, "y_start": box[0].start, "y_stop": box[0].stop,
                        "x_start": box[1].start, "x_stop": box[1].stop})
    for j, title in enumerate(("Reference", "Prediction")):
        axes[j, 0].set_ylabel(title)
    fig.suptitle(f"Instance separation on test fields · arm {run['arm']} · "
                 f"{run['budget']} training fields · repeat {run['repeat']}", color=INK, weight="bold")
    _finish(fig, output, "segmentation_failures.png")
    return records


def generate_figures(output, runs, summary):
    output = Path(output)
    figures, records = [], []
    pilot = [r for r in summary if r["phase"] == "pilot" and r["arm"] == "A"]
    if pilot:
        _learning_curve(output, pilot)
        figures.append(("Baseline learning curve", "learning_curve.png",
                        "Points show conventional augmentation on real validation fields. "
                        "Shading and bars give field-bootstrap intervals."))
    main = sorted((r for r in runs if r["phase"] == "main"),
                  key=lambda r: (r["arm"] != "C", r["budget"], r["repeat"], r["arm"]))
    for kind in ("generation", "segmentation"):
        for run in main:
            examples = _read_examples(run, kind)
            if not examples:
                continue
            if kind == "generation":
                records.extend(_generation(output, run, examples))
                figures.append(("Generation quality", "generation_quality.png",
                                "Rows order saved training crops by intended nucleus count. Row labels give "
                                "the median visible nucleus area in square pixels. The first panel "
                                "shows supplied foreground, with gold boundaries and distance shading when available. "
                                "Cyan marks intended foreground below the generated crop’s Otsu threshold. "
                                "Pink marks bright pixels outside the intended foreground. "
                                "Real and rendered fluorescence use the same normalized intensity scale."))
            else:
                records.extend(_failures(output, run, examples))
                figures.append(("Segmentation failures", "segmentation_failures.png",
                                "Registered crops show reference outlines in teal and predictions in orange. "
                                "Pink identifies the selected missed or split reference, or merged prediction. "
                                "The missed panel favors the least covered unmatched reference. The split "
                                "panel magnifies the example with the largest second fragment and marks each "
                                "qualifying prediction with a pink cross. "
                                "The crowded example centers on the greatest number of reference centroids "
                                "within 45 pixels among the saved fields. Error panels illustrate cases "
                                "and do not estimate their frequency."))
            break
    return figures, records
