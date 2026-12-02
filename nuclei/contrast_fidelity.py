"""Measure signed contact contrast on frozen renderer outputs and aligned fluorescence."""

import argparse
import csv
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np
import torch

from .contacts import merge_pair, pick_contact, summarize_contact
from .data import load_field as load_source
from .kromp_data import load_field as load_external, read_manifest
from .kromp_eval import _field_metadata, _intervals
from .study import digest, published_fields, read_json, write_json
from .training import load_renderer
from .transforms import condition


def frozen_models(studies):
    models = []
    diagnostics = []
    for schedule, folder in studies:
        lock = read_json(folder / "frozen.json")
        if digest(folder / "protocol.json") != lock["protocol_sha256"]:
            raise ValueError(f"Protocol hash mismatch for {folder}")
        for rep in (1, 2, 3):
            for arm in "BCSM":
                key = f"n10/r{rep}/{arm}/renderer.pt"
                if digest(folder / key) != lock["sha256"][key]:
                    raise ValueError(f"Renderer hash mismatch for {key}")
                models.append((schedule, rep, arm, load_renderer(folder / key)))
                record_key = f"n10/r{rep}/{arm}/training.json"
                if digest(folder / record_key) != lock["sha256"][record_key]:
                    raise ValueError(f"Training log hash mismatch for {record_key}")
                log = read_json(folder / record_key)
                diagnostics.append({"schedule": schedule, "repeat": rep, "arm": arm,
                                    "validation_f1": log["best_validation_f1"], "selected_step": log["best_step"],
                                    "renderer_steps": log["renderer_steps"],
                                    **{k: log["renderer_diagnostics"].get(k) for k in
                                       ("mean_l1", "mean_adversarial", "mean_auxiliary", "eligible_units",
                                        "eligible_crops", "positive_auxiliary_steps", "max_weight_difference_vs_C")}})
    return models, diagnostics


def _dump(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def paired_gap_errors(rows):
    """Pair renderers within field and repeat, then resample the prespecified source groups."""
    results = []
    for cohort, schedule in sorted({(r["cohort"], r["schedule"]) for r in rows}):
        errors = defaultdict(dict)
        for row in rows:
            if (row["cohort"], row["schedule"]) == (cohort, schedule):
                errors[row["group"], row["field_id"], row["repeat"]][row["arm"]] = row["gap_mae"]
        for control in "CBS":
            deltas = defaultdict(list)
            for (group, _, _), arms in errors.items():
                if set(arms) != set("BCSM"):
                    raise ValueError("Incomplete paired renderer observations")
                deltas[group].append(arms["M"] - arms[control])
            values = np.array([np.mean(deltas[group]) for group in sorted(deltas)])
            lo, hi, *_ = _intervals(values, 10000, 2713)
            results.append(dict(cohort=cohort, schedule=schedule, arm="M", comparator=control,
                                groups=len(values), fields=len({k[1] for k in errors}),
                                estimate=float(values.mean()), lo95=lo, hi95=hi))
    return results


def example_figure(path, image, contact, predictions, field):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ys, xs = np.where(contact.seam | contact.flank)
    window = tuple(slice(max(0, u.min() - 12), min(n, u.max() + 13)) for u, n in zip((ys, xs), image.shape))
    annotation = np.stack([image] * 3, axis=-1)
    annotation[contact.seam] = (1.0, 0.68, 0.15)
    annotation[contact.flank] = (0.0, 0.68, 0.69)
    fig, axes = plt.subplots(2, 3, figsize=(8.7, 5.9), constrained_layout=True)
    panels = [(image, "Microscope"), (annotation, "Seam (gold) and flanks (teal)"),
              (predictions["B"], "Binary GAN"), (predictions["C"], "Boundary GAN"),
              (predictions["S"], "Contour sharpening"), (predictions["M"], "Contrast matching")]
    for ax, (picture, title) in zip(axes.flat, panels):
        ax.imshow(picture[window], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"Matched native-pixel crops · fixed long-schedule repeat 1\n{field}", fontsize=11)
    fig.savefig(path, dpi=200)
    plt.close(fig)


@torch.inference_mode()
def measure(bbbc, kromp, compact, longer, output):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    models, diagnostics = frozen_models([("compact", compact), ("long", longer)])
    cohorts = [("BBBC039", [f for f in published_fields(bbbc) if f.split == "validation"], load_source),
               ("Kromp", [f for f in read_manifest(kromp) if f.split == "test"], load_external)]
    output.mkdir(parents=True, exist_ok=True)
    _dump(output / "training_diagnostics.csv", diagnostics)
    coverage, rows, summary = [], [], []
    references = {}
    for cohort, fields, loader in cohorts:
        example_saved = False
        label_hash = hashlib.sha256()
        objects = 0
        for f in sorted(fields, key=lambda field: field.id):
            image, labels = loader(f)
            # Hash the instance maps actually used; a raw TIFF hash alone cannot
            # distinguish two interpretations of its stored numeric values.
            label_hash.update(f.id.encode("utf-8") + b"\0")
            label_hash.update(np.asarray(labels.shape, dtype="<i8").tobytes())
            label_hash.update(np.asarray(labels, dtype="<i4").tobytes(order="C"))
            objects += int(np.count_nonzero(np.unique(labels)))
            crop_size = min(256, *image.shape)
            contact = pick_contact(labels, f.id, crop_size=crop_size)
            record = {"cohort": cohort, "field_id": f.id, "id_a": None, "id_b": None, "row": None,
                      "col": None, "crop_size": crop_size, "eligible_pairs": 0, "contact_length": None}
            coverage.append(record)
            if contact is None:
                continue
            record.update(id_a=contact.a, id_b=contact.b, row=contact.crop[0].start, col=contact.crop[1].start,
                          eligible_pairs=contact.n_eligible, contact_length=contact.length)
            image = image[contact.crop]
            labels = labels[contact.crop]
            merged_labels = merge_pair(labels, contact)
            maps = {mode: [torch.from_numpy(condition(m, mode))[None] for m in (labels, merged_labels)]
                    for mode in ("binary", "boundary")}
            if not torch.equal(*maps["binary"]):
                raise ValueError("Changing the pair IDs changed the binary foreground")
            real = summarize_contact(image, contact)["gap"]
            group = f.id if cohort == "BBBC039" else _field_metadata(f)["group"]
            examples = {}
            for schedule, rep, arm, model in models:
                x, y = maps[model.conditioning]
                intact = model(x)[0, 0].numpy()
                merged = model(y)[0, 0].numpy()
                if arm == "B" and not np.array_equal(intact, merged):
                    raise ValueError("Binary control produced different images for the same input")
                gap = summarize_contact(intact, contact)["gap"]
                merged_gap = summarize_contact(merged, contact)["gap"]
                rows.append({"cohort": cohort, "group": group, "field_id": f.id, "schedule": schedule, "repeat": rep, "arm": arm,
                             "real_gap": real, "intact_gap": gap, "merged_gap": merged_gap,
                             "response": gap - merged_gap, "gap_mae": abs(gap - real)})
                if not example_saved and schedule == "long" and rep == 1:
                    examples[arm] = intact
            if examples:
                example_figure(output / f"{cohort.lower()}_example.png", image, contact, examples, f.id)
                example_saved = True
        references[cohort] = {"fields": len(fields), "instances": objects,
                              "effective_labels_sha256": label_hash.hexdigest()}
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["cohort"], r["schedule"], r["arm"])].append(r)
    for (cohort, schedule, arm), values in sorted(grouped.items()):
        summary.append({"cohort": cohort, "schedule": schedule, "arm": arm,
                        "fields": len({r["field_id"] for r in values}), "fits": len({r["repeat"] for r in values}),
                        **{k: float(np.mean([r[k] for r in values])) for k in
                           ("real_gap", "intact_gap", "merged_gap", "response", "gap_mae")}})
    _dump(output / "coverage.csv", coverage)
    _dump(output / "measurements.csv", rows)
    _dump(output / "summary.csv", summary)
    _dump(output / "paired_errors.csv", paired_gap_errors(rows))
    write_json(output / "method.json", {
        "references": references,
        "reference_hash": "Field ID with NUL terminator, int64-LE shape, then row-major int32-LE labels, in sorted field order.",
        "sampling": "One mask-only seeded eligible pair per field; native square crop up to 256 pixels. "
                    "Choose the first eligible field by ID for each illustration and long-schedule repeat 1.",
        "weighting": "Marginal summaries weight fields and fitted repeats equally. Exploratory paired errors "
                     "weight fields equally within the Kromp specimen/proxy groups and give groups equal weight. "
                     "Each BBBC039 field is its own unit. Paired percentile intervals use 10000 resamples of "
                     "these units, seed 2713, conditional on three fitted repeats, without multiplicity adjustment.",
        "schedule_locks": [digest(compact / "frozen.json"), digest(longer / "frozen.json")],
    })
    print(f"Wrote {len(rows)} paired renderer measurements to {output}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bbbc", type=Path, default=Path("data/bbbc039"))
    cli.add_argument("--kromp", type=Path, default=Path("data/kromp"))
    cli.add_argument("--compact", type=Path, default=Path("results/contrast_study"))
    cli.add_argument("--long", type=Path, default=Path("results/contrast_study_long"))
    cli.add_argument("--out", type=Path, default=Path("results/kromp_comparison/fidelity"))
    args = cli.parse_args()
    measure(args.bbbc, args.kromp, args.compact, args.long, args.out)
