"""Measure fresh image contrast and reconcile pair-level segmentation by observed contrast."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage
import torch

from .contacts import _adjacent_pairs, _crop_slices, _regions, pick_contact, summarize_contact
from .fresh_data import load_field, read_manifest
from .kromp_eval import field_geometry
from .study import digest, read_json, write_json
from .training import load_renderer, render


def write_table(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def measurable_gaps(labels, image, crop_size):
    """Return signed real gaps for every pair meeting the original renderer's geometry rule."""
    ids, dense = np.unique(labels, return_inverse=True)
    dense = dense.reshape(labels.shape)
    if ids[0] != 0:
        dense += 1
        ids = np.r_[0, ids]
    boxes = ndimage.find_objects(dense)
    gaps = {}
    for a, b in _adjacent_pairs(dense, 8):
        box = tuple(
            slice(min(x.start, y.start), max(x.stop, y.stop)) for x, y in zip(boxes[a - 1], boxes[b - 1])
        )
        if _crop_slices(box, labels.shape, crop_size) is None:
            continue
        regions = _regions(dense[box], a, b, 8)
        if regions is None:
            continue
        seam_a, seam_b, flank_a, flank_b = regions[1]
        local = image[box]
        ma, mb, fa, fb = (local[m].mean(dtype=np.float64) for m in (seam_a, seam_b, flank_a, flank_b))
        gaps[int(ids[a]), int(ids[b])] = float((fa + fb - ma - mb) / 2)
    return gaps


def load_models(root):
    lock = read_json(root / "frozen.json")
    base = root / lock["comparator"]["root"]
    orig = read_json(base / "frozen.json")
    if digest(base / "frozen.json") != lock["comparator"]["frozen_sha256"]:
        raise ValueError("Comparator matrix checksum mismatch")
    models = {}
    for arm in ("W", "C", "M"):
        for rep in (1, 2, 3):
            key = f"n10/r{rep}/{arm}/renderer.pt"
            target, hashes = (root, lock["sha256"]) if arm == "W" else (base, orig["sha256"])
            if digest(target / key) != hashes[key]:
                raise ValueError(f"Renderer checksum mismatch at {target / key}")
            models[arm, rep] = load_renderer(target / key)
    return models


def example(path, image, contact, predictions, field_id):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    ys, xs = np.where(contact.seam | contact.flank)
    bounds = tuple(
        slice(max(0, int(axis.min()) - 12), min(n, int(axis.max()) + 13))
        for axis, n in zip((ys, xs), image.shape)
    )
    overlay = np.repeat(image[..., None], 3, axis=-1)
    overlay[contact.seam] = (1, 0.67, 0.10)
    overlay[contact.flank] = (0.02, 0.77, 0.73)
    panels = [
        (image, "Microscope"),
        (overlay, "Seam and flanks"),
        (predictions["C"], "Boundary GAN"),
        (predictions["M"], "Full target"),
        (predictions["W"], "28% target"),
    ]
    f, axes = plt.subplots(1, len(panels), figsize=(10, 2.5), layout="constrained")
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im[bounds], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
    f.suptitle(f"{field_id} · identical annotated contact · repeat 1", fontsize=12)
    f.savefig(path, dpi=200)
    plt.close(f)


def stratify(rows):
    """Average within field, then within line and finally across the lines and fixed fits."""
    counts = defaultdict(list)
    for r in rows:
        if r["stratum"] != "unmeasurable":
            counts[r["stratum"], r["group"], r["field_id"], r["repeat"]].append(r)
    out = []
    for stratum in ("weak", "stronger"):
        for arm in ("C", "W"):
            for metric in ("merge", "recovery"):
                values = defaultdict(list)
                fields = set()
                total = 0
                for (kind, group, field, _), items in counts.items():
                    if kind != stratum:
                        continue
                    item_values = [
                        r[arm + "_merged"] if metric == "merge" else r[arm + "_matches"] == 2 for r in items
                    ]
                    values[group].append(float(np.mean(item_values)))
                    fields.add(field)
                    total += len(items)
                group_means = [np.mean(v) for v in values.values()]
                out.append(
                    dict(
                        stratum=stratum,
                        arm=arm,
                        metric=metric,
                        groups=len(values),
                        fields=len(fields),
                        unique_pairs=total // 3,
                        rate=float(np.mean(group_means)) if group_means else None,
                    )
                )
    return out


@torch.inference_mode()
def run(data, study, scores, out):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    models = load_models(study)
    with (scores / "pairs.csv").open(encoding="utf-8", newline="") as h:
        predicted = defaultdict(dict)
        for row in csv.DictReader(h):
            idx = int(row["a"]), int(row["b"]), int(row["repeat"])
            field_rows = predicted[row["field_id"]]
            if idx in field_rows:
                raise ValueError("Repeated pair/fit")
            field_rows[idx] = {
                key: int(row[key]) for key in ("C_merged", "W_merged", "C_matches", "W_matches")
            }
    out.mkdir(parents=True, exist_ok=True)
    fits, pairs = [], []
    selected = [f for f in read_manifest(data) if f.split == "test"]
    if set(predicted) - {f.id for f in selected}:
        raise ValueError("Scores include an unexpected field")
    for field in sorted(selected, key=lambda f: f.id):
        image, labels = load_field(field)
        size = min(256, *labels.shape)
        gaps = measurable_gaps(labels, image, size)
        eligible = field_geometry(labels)[0]
        expected = {(int(a), int(b), r) for a, b in eligible for r in (1, 2, 3)}
        if set(predicted[field.id]) != expected:
            raise ValueError(f"Pair coverage disagreement for {field.id}")
        for (a, b, rep), status in predicted[field.id].items():
            gap = gaps.get((a, b))
            kind = "unmeasurable" if gap is None else ("weak" if abs(gap) <= 0.05 else "stronger")
            pairs.append(
                dict(
                    field_id=field.id,
                    group=field.group,
                    a=a,
                    b=b,
                    repeat=rep,
                    real_gap=gap,
                    stratum=kind,
                    **status,
                )
            )
        contact = pick_contact(labels, field.id, crop_size=size)
        if contact is None:
            continue
        crop = image[contact.crop]
        real = summarize_contact(crop, contact)["gap"]
        if not np.isclose(gaps[(contact.a, contact.b)], real, atol=1e-10):
            raise ValueError("Seeded contact and exhaustive measurement disagree")
        first = not fits
        panel = {}
        for (arm, rep), model in models.items():
            im = render(model, labels[contact.crop])
            gap = summarize_contact(im, contact)["gap"]
            fits.append(
                dict(
                    field_id=field.id,
                    group=field.group,
                    a=contact.a,
                    b=contact.b,
                    arm=arm,
                    repeat=rep,
                    real_gap=real,
                    rendered_gap=gap,
                    absolute_error=abs(gap - real),
                )
            )
            if first and rep == 1:
                panel[arm] = im
        if first:
            example(out / "contact.png", crop, contact, panel, field.id)
    write_table(
        out / "contacts.csv",
        ["field_id", "group", "a", "b", "arm", "repeat", "real_gap", "rendered_gap", "absolute_error"],
        fits,
    )
    write_table(
        out / "stratified_pairs.csv",
        [
            "field_id",
            "group",
            "a",
            "b",
            "repeat",
            "real_gap",
            "stratum",
            "C_merged",
            "W_merged",
            "C_matches",
            "W_matches",
        ],
        pairs,
    )
    strata = stratify(pairs)
    write_table(out / "strata.csv", list(strata[0]), strata)
    summary = []
    for arm in ("C", "M", "W"):
        subset = [r for r in fits if r["arm"] == arm]
        summary.append(
            dict(
                arm=arm,
                fields=len(subset) // 3,
                **{
                    k: float(np.mean([r[k] for r in subset])) if subset else None
                    for k in ("real_gap", "rendered_gap", "absolute_error")
                },
            )
        )
    write_table(out / "renderers.csv", list(summary[0]), summary)
    write_json(
        out / "method.json",
        dict(
            freeze=digest(study / "frozen.json"),
            pairs=digest(scores / "pairs.csv"),
            gap_cutoff=0.05,
            range_unit="normalized intensity",
            test_fields=len(selected),
            source_sha256=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/fresh"))
    parser.add_argument("--study", type=Path, default=Path("results/weak_study"))
    parser.add_argument("--scores", type=Path, default=Path("results/fresh_comparison"))
    parser.add_argument("--out", type=Path, default=Path("results/weak_transfer/diagnostics"))
    args = parser.parse_args()
    run(args.data, args.study, args.scores, args.out)
