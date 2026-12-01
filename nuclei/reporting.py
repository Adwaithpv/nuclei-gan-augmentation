"""Build study tables, paired uncertainty estimates and a report from frozen evaluations."""

import csv
import hashlib
import json
import os
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from .metrics import aggregate_fields


ARM_NAMES = {"A": "Conventional", "B": "Binary GAN", "C": "Boundary GAN", "D": "Reconstruction"}
PRIMARY = ("instance_f1", "count_mae")
SECONDARY = ("instance_f1_75", "recall", "matched_area_mae_px", "merges_per_field",
             "splits_per_field", "pixel_dice", "pixel_iou")
COST_KEYS = ("renderer_seconds", "segmenter_seconds", "real_presentations",
             "synthetic_presentations", "training_steps", "generator_steps")


def _save_example(run_dir, category, field_id, **arrays):
    folder = Path(run_dir) / "examples" / category
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(str(field_id).encode()).hexdigest()[:20]
    converted = {}
    for name, value in arrays.items():
        arr = np.asarray(value)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"Expected a 2D {name} array")
        converted[name] = arr
    if len({a.shape for a in converted.values()}) != 1:
        raise ValueError("Example arrays must be aligned")
    path = folder / f"{key}.npz"
    np.savez_compressed(path, field_id=str(field_id), **converted)
    return path


def save_field_example(run_dir, field_id, image, reference, prediction):
    return _save_example(run_dir, "segmentation", field_id,
                         image=image, reference=reference, prediction=prediction)


def save_generation_example(run_dir, field_id, image, mask, generated):
    return _save_example(run_dir, "generation", field_id, image=image, mask=mask, generated=generated)


def _coordinates(run):
    return {k: run[k] for k in ("phase", "split", "budget", "arm", "repeat")}


def _read_runs(study):
    runs = []
    seen = set()
    for path in sorted(study.rglob("evaluation.json")):
        run = json.loads(path.read_text(encoding="utf-8-sig"))
        key = tuple(_coordinates(run).values())
        if key in seen:
            raise ValueError(f"Duplicate study run {key}")
        seen.add(key)
        if run["arm"] not in ARM_NAMES or (run["phase"], run["split"]) not in {
            ("main", "test"), ("pilot", "validation")
        }:
            raise ValueError(f"Unexpected arm or partition in {path}")
        rows = sorted(run["fields"], key=lambda row: row["field_id"])
        if not rows or len({r["field_id"] for r in rows}) != len(rows):
            raise ValueError(f"Missing or duplicated field IDs in {path}")
        run.update(fields=rows, directory=path.parent)
        runs.append(run)
    return sorted(runs, key=lambda r: tuple(_coordinates(r).values()))


def _field_units(run):
    return [(f["field_id"], f["n_true"], f["n_pixels"], f["true_pixels"]) for f in run["fields"]]


def _primary_samples(run, draws):
    # Each bootstrap sample uses whole fields including all objects and matching outcomes.
    rows = run["fields"]
    tp = np.array([row["tp"] for row in rows])[draws].sum(axis=1)
    denominator = np.array([row["n_true"] + row["n_pred"] for row in rows])[draws].sum(axis=1)
    f1 = np.divide(2 * tp, denominator, out=np.ones_like(tp, dtype=float), where=denominator != 0)
    count_mae = np.array([row["count_abs_error"] for row in rows])[draws].mean(axis=1)
    return np.stack([f1, count_mae], axis=1)


def _add_uncertainty(row, samples, per_repeat):
    for i, name in enumerate(PRIMARY):
        row[name] = float(per_repeat[:, i].mean())
        row[f"{name}_sd"] = float(per_repeat[:, i].std(ddof=1)) if len(per_repeat) > 1 else None
        low, high = np.quantile(samples[:, i], [0.025, 0.975])
        row[f"{name}_lo"], row[f"{name}_hi"] = float(low), float(high)


def _summaries(runs, bootstrap, seed):
    summary, contrasts, density, separate = [], [], [], []
    bands = ("low", "middle", "high")
    partitions = defaultdict(list)
    for run in runs:
        partitions[(run["phase"], run["split"])].append(run)
    for (phase, split), part in sorted(partitions.items()):
        template = _field_units(part[0])
        if any(_field_units(run) != template for run in part[1:]):
            raise ValueError(f"Runs in {phase}/{split} must use identical fields and reference labels")
        draws = np.random.default_rng(seed).integers(len(template), size=(bootstrap, len(template)))
        # Ties stay in the same stratum. Extent normalization also supports unequal field sizes.
        ref_density = np.array([x[1] * 1_000_000 / x[2] for x in template])
        cutoffs = np.quantile(ref_density, [1 / 3, 2 / 3])
        strata = np.searchsorted(cutoffs, ref_density, side="left")
        grouped = defaultdict(dict)
        for run in part:
            scores = aggregate_fields(run["fields"])
            costs = {k: run.get(k) for k in COST_KEYS}
            separate.append({**_coordinates(run), **scores, **costs,
                             "device": run.get("device"), "gpu": run.get("gpu")})
            grouped[(run["budget"], run["arm"])][run["repeat"]] = (
                _primary_samples(run, draws), np.array([scores[key] for key in PRIMARY]), scores
            )
            for i, band in enumerate(bands):
                rows = [f for f, stratum in zip(run["fields"], strata) if stratum == i]
                if rows:
                    density.append({**_coordinates(run), "density": band,
                                    "lower_tertile_nuclei_per_mpx": float(cutoffs[0]),
                                    "upper_tertile_nuclei_per_mpx": float(cutoffs[1]),
                                    **aggregate_fields(rows)})
        for (budget, arm), results in sorted(grouped.items()):
            samples, repeats, scores = zip(*results.values())
            meta = dict(phase=phase, split=split, budget=budget, arm=arm,
                        repeats=len(repeats), fields=len(template))
            _add_uncertainty(meta, np.mean(samples, axis=0), np.stack(repeats))
            for key in SECONDARY:
                defined = [s[key] for s in scores if s[key] is not None]
                meta[key] = float(np.mean(defined)) if defined else None
            summary.append(meta)
        for budget in sorted({r["budget"] for r in part}):
            for target, control in [("B", "A"), ("C", "A"), ("C", "B"), ("C", "D")]:
                a = grouped.get((budget, target), {})
                b = grouped.get((budget, control), {})
                paired = sorted(a.keys() & b.keys())
                if paired:
                    meta = dict(phase=phase, split=split, budget=budget, comparison=f"{target}-{control}",
                                repeats=len(paired), fields=len(template))
                    _add_uncertainty(meta, np.mean([a[k][0] - b[k][0] for k in paired], axis=0),
                                     np.stack([a[k][1] - b[k][1] for k in paired]))
                    contrasts.append(meta)
    return summary, contrasts, density, separate


def _write_csv(path, rows, default_header):
    header = list(dict.fromkeys(k for row in rows for k in row)) if rows else default_header
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def _format(x, digits=3):
    return "–" if x is None else f"{x:.{digits}f}"


def _interval(row, key, digits=3):
    return (f"{_format(row[key], digits)} "
            f"[{_format(row[key+'_lo'], digits)}, {_format(row[key+'_hi'], digits)}]")


def _matrix_count(config):
    if "main_budgets" in config and "repeats" in config:
        return config["repeats"] * (len(config["main_budgets"]) * 3
                                     + len(config.get("reconstruction_budgets", [])))
    return None


def _report_lines(runs, summary, contrasts, cost, config, bootstrap, seed, images):
    main = [r for r in runs if r["phase"] == "main"]
    pilot = [r for r in runs if r["phase"] == "pilot"]
    planned = _matrix_count(config)
    coverage = f"{len(main)} of {planned}" if planned else str(len(main))
    lines = [
        "# Boundary-conditioned augmentation for nucleus segmentation", "",
        "Does rendering an annotated nucleus layout improve segmentation and counting when labelled "
        "training fields are scarce? The primary outcomes are pooled instance F1 and mean absolute "
        "count error per complete field.", "",
        f"Completed main test evaluations total **{coverage}**. The validation pilot includes "
        f"**{len(pilot)}** completed runs. The study configuration is **{config.get('name', 'unspecified')}**.", "",
    ]
    for note in dict.fromkeys(r["note"] for r in runs if r.get("note")):
        lines.extend([str(note), ""])
    settings = config.get("training", {})
    settings_keys = ("crop_size", "batch_size", "width", "segmenter_steps", "renderer_steps",
                     "validate_every", "synthetic_fraction", "reconstruction_weight")
    if all(k in settings for k in settings_keys):
        lines.extend([
            f"Training used {settings['crop_size']} × {settings['crop_size']} crops, batches of "
            f"{settings['batch_size']} and U-Nets with base width {settings['width']}. Each segmenter "
            f"took {settings['segmenter_steps']} updates with validation every {settings['validate_every']} "
            f"updates and at the final step. Each renderer took {settings['renderer_steps']} updates "
            f"with L1 weight {settings['reconstruction_weight']:g}. The configured replacement fraction "
            f"was {settings['synthetic_fraction']:.0%} in the rendering arms.", "",
        ])
    lines.extend([
        "## Methods and controls", "",
        "BBBC039 contains Hoechst fluorescence fields from a single U2OS screen. Its published "
        "partitions separate source fields before cropping. Each budget limits the training fields "
        "available to both the renderer and segmenter. Labelled validation fields support checkpoint "
        "selection by highest pooled validation instance F1, retaining the earliest tie. "
        "[BBBC039v1](https://bbbc.broadinstitute.org/BBBC039)", "",
        "Each arm uses the same downstream foreground-and-boundary U-Net and watershed procedure. "
        "Arm A transforms paired real images and masks. B renders the transformed foreground mask. "
        "C adds per-instance boundaries and normalized interior distances. D fits the same rich-input "
        "renderer with reconstruction loss alone. Within a repeat, the renderer arms substitute "
        "frozen-generator output for selected training crops from the same fields. The conditional "
        "adversarial objective follows pix2pix. Tasnadi and colleagues previously studied synthetic "
        "paired microscopy samples for segmentation. [Isola et al.](https://arxiv.org/abs/1611.07004) · "
        "[Tasnadi et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC10545934/)", "",
        "Maximum-cardinality one-to-one matches use inclusive IoU thresholds of 0.50 and 0.75. "
        "F1 pools detections across fields within each repeat. Both masks empty yields F1 and pixel "
        "overlap of one. Area error averages absolute pixel-area differences among matched objects. "
        "A merge is one prediction covering at least half of each of two or more reference objects. "
        "A split is one reference covering at least half of each of two or more predictions. These "
        "diagnostics may overlap with unmatched detections. [Caicedo et al.](https://doi.org/10.1002/cyto.a.23863)", "",
        f"Values average the repeat-level estimates. Brackets give 95% percentile intervals from "
        f"{bootstrap:,} bootstrap draws of entire fields (seed {seed}). Each draw uses the same field IDs in every "
        "arm and repeat. Intervals describe field sampling conditional on the trained models. "
        "Between-repeat sample standard deviations are recorded in the tables when repeats permit.", "",
        "## Held-out outcomes", "",
    ])
    if main:
        lines.extend(["| Training fields | Arm | Repeats | Test fields | Instance F1 [95% CI] | Count MAE [95% CI] |",
                      "|---:|---|---:|---:|---:|---:|"])
        for row in summary:
            if row["phase"] == "main":
                lines.append(f"| {row['budget']} | {row['arm']} · {ARM_NAMES[row['arm']]} | "
                             f"{row['repeats']} | {row['fields']} | {_interval(row, 'instance_f1')} | "
                             f"{_interval(row, 'count_mae', 2)} |")
        lines.extend(["", "### Paired differences", "",
                      "Each row subtracts the second arm from the first on the same fields and repeats. "
                      "Higher F1 and lower count MAE favor the first arm.", "",
                      "| Training fields | Contrast | Paired repeats | Δ instance F1 [95% CI] | Δ count MAE [95% CI] |",
                      "|---:|---|---:|---:|---:|"])
        for row in contrasts:
            if row["phase"] == "main":
                lines.append(f"| {row['budget']} | {row['comparison']} | {row['repeats']} | "
                             f"{_interval(row, 'instance_f1')} | {_interval(row, 'count_mae', 2)} |")
        lines.append("")
        for row in contrasts:
            if row["phase"] == "main" and row["comparison"] == "C-A":
                lines.append(f"At {row['budget']} training fields, boundary-conditioned augmentation "
                             f"changed F1 by **{row['instance_f1']:+.3f}** and absolute count error by "
                             f"**{row['count_mae']:+.2f} nuclei per field** relative to conventional augmentation.")
                lines.append("")
            elif row["phase"] == "main" and row["comparison"] in {"C-B", "C-D"}:
                change = ("Adding explicit boundary and distance channels" if row["comparison"] == "C-B"
                          else "Adding adversarial loss to the boundary-conditioned renderer")
                lines.extend([f"{change} at {row['budget']} fields changed F1 by {row['instance_f1']:+.3f} "
                              f"and count MAE by {row['count_mae']:+.2f} nuclei per field.", ""])
        by_arm = {(r["budget"], r["arm"]): r for r in summary if r["phase"] == "main"}
        for budget in sorted({key[0] for key in by_arm}):
            if (budget, "A") in by_arm and (budget, "C") in by_arm:
                baseline, rich = by_arm[budget, "A"], by_arm[budget, "C"]
                lines.extend([
                    f"For the {budget}-field comparison, merges averaged {baseline['merges_per_field']:.2f} "
                    f"per field in A and {rich['merges_per_field']:.2f} in C. Splits averaged "
                    f"{baseline['splits_per_field']:.2f} and {rich['splits_per_field']:.2f}, respectively.", "",
                ])
    else:
        lines.extend(["Held-out performance has yet to be evaluated.", ""])
    lines.extend(["## Training cost and exposure", "",
                  "Wall-clock seconds sum over completed runs. Segmenter time includes checkpoint "
                  "selection. Crop presentations count samples used to train the segmenter.", "",
                  "| Phase | Arm | Runs | Renderer seconds | Segmenter seconds | Real crops | Rendered crops |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for (phase, arm), grouped in groupby(sorted(cost, key=lambda r: (r["phase"], r["arm"])),
                                         key=lambda r: (r["phase"], r["arm"])):
        members = list(grouped)
        totals = []
        for key in COST_KEYS[:4]:
            values = [r[key] for r in members]
            totals.append(_format(sum(values), 1 if "seconds" in key else 0) if all(
                v is not None for v in values) else "–")
        lines.append(f"| {phase} | {arm} | {len(members)} | " + " | ".join(totals) + " |")
    main_devices = defaultdict(set)
    for run in main:
        if run.get("device"):
            main_devices[run["repeat"]].add(str(run.get("gpu") or run["device"]).replace("cpu", "CPU"))
    if main_devices:
        settings = [f"repeat {repeat} on {', '.join(sorted(devices))}"
                    for repeat, devices in sorted(main_devices.items())]
        lines.extend(["", f"Main-study training used {', '.join(settings)}. "
                      "The per-run table records the device alongside each timing."])
    lines.extend(["", "## Figures", ""])
    for title, filename, caption in images:
        lines.extend([f"![{title}]({filename})", "", caption, ""])
    if not images:
        lines.extend(["Figures require pilot observations or saved example arrays.", ""])
    lines.extend([
        "## Interpretation limits", "",
        "Fields share one screen, stain and cell line. Counts and areas describe visible nuclei. "
        "Model training, annotation choices and screen-to-screen variability introduce uncertainty "
        "beyond the field bootstrap. Synthetic crops inherit their source field and intended label. "
        "Agreement of a brightness heuristic with that label provides a visual check only.", "",
        "The [per-run table](runs.csv) reports detection recall beside matched-object area error. "
        "The [density table](density.csv) groups real fields by annotated nuclei per megapixel. "
        "Cutoffs use the split's one-third and two-thirds quantiles, keeping equal densities together. "
        "The [field table](fields.csv) retains individual measurements. "
        "[Summary](results.csv) · [Paired differences](paired.csv) · [Figure examples](figure_examples.csv)", "",
    ])
    return lines


def build_report(study_dir, output_dir=None, *, bootstrap=1000, seed=2026):
    """Write CSVs, diagnostic figures and Markdown for completed evaluations only."""
    from .figures import generate_figures

    if not isinstance(bootstrap, int) or bootstrap < 1:
        raise ValueError("bootstrap must be a positive integer")
    study = Path(study_dir)
    runs = _read_runs(study)
    if not runs:
        raise ValueError(f"No completed evaluation.json files in {study}")
    output = Path(output_dir) if output_dir else study / "report"
    output.mkdir(parents=True, exist_ok=True)
    lock = study / "study.json"
    config = json.loads(lock.read_text(encoding="utf-8-sig"))["config"] if lock.exists() else {}
    summary, contrasts, density, separate = _summaries(runs, bootstrap, seed)
    fields = [{**_coordinates(run), **row} for run in runs for row in run["fields"]]
    for name, rows, fallback in [
        ("results", summary, ["phase", "arm", *PRIMARY]),
        ("paired", contrasts, ["phase", "comparison", "budget", *PRIMARY]),
        ("density", density, ["density", *PRIMARY]), ("runs", separate, ["arm", *PRIMARY]),
        ("fields", fields, ["arm", "field_id"]),
    ]:
        _write_csv(output / f"{name}.csv", rows, fallback)
    images, examples = generate_figures(output, runs, summary)
    _write_csv(output / "figure_examples.csv", examples, ["figure", "panel", "field_id"])
    lines = _report_lines(runs, summary, contrasts, separate, config, bootstrap, seed, images)
    review = study / "generation_review.md"
    if review.is_file():
        try:
            target = Path(os.path.relpath(review, output)).as_posix()
        except ValueError:
            # A report exported onto another drive needs a local copy for a relative link.
            target = review.name
            (output / target).write_bytes(review.read_bytes())
        lines.extend([f"[Visual review of the saved training crops](<{target}>)", ""])
    path = output / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
