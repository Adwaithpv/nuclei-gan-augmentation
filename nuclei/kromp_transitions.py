"""Describe what replaces a merge when the two frozen segmenters disagree on a pair."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import numpy as np
import torch
from skimage.segmentation import find_boundaries

from .kromp_data import load_field, read_manifest
from .kromp_eval import _load_models, _write_table, field_geometry
from .metrics import instance_overlaps
from .study import digest, read_json, write_json
from .training import predict_instances


def pair_status(labels, pred, pairs):
    overlap = instance_overlaps(labels, pred)
    match, _ = overlap.matches(0.5)
    detected = set(overlap.reference_ids[match])
    half = overlap.intersections * 2 >= overlap.reference_areas[overlap.rows]
    covers = defaultdict(set)
    for ref, pred_id in zip(overlap.reference_ids[overlap.rows[half]], overlap.columns[half]):
        covers[ref].add(pred_id)
    return [(bool(covers[a] & covers[b]), int(a in detected) + int(b in detected)) for a, b in pairs]


def image_panel(image, labels, pred, pair, window):
    rgb = np.repeat(image[window][..., None], 3, axis=-1)
    if pred is None:
        for mask, color in zip((labels[window] == p for p in pair), [(1, .69, .11), (.08, .86, .83)]):
            rgb[find_boundaries(mask, mode="inner", connectivity=1)] = color
        return rgb
    local = pred[window]
    # Mark predictions that overlap either reference anywhere, including across this crop's edges.
    ids = np.unique(pred[np.isin(labels, pair)])
    foreground = np.isin(local, ids[ids > 0])
    border = find_boundaries(local, mode="inner", connectivity=1)
    rgb[border & foreground] = (1, .36, .55)
    return rgb


def save_figure(path, examples):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(len(examples), 3, squeeze=False, figsize=(8.4, 3.0 * len(examples)),
                             constrained_layout=True)
    for axs, (record, pictures) in zip(axes, examples):
        for ax, title, picture in zip(axs, ("Annotated pair", "Boundary GAN", "Contrast matching"), pictures):
            ax.imshow(picture, interpolation="nearest")
            if title != "Annotated pair":
                arm = "C" if title == "Boundary GAN" else "M"
                state = "Merge" if record[arm + "_merged"] else "No merge"
                title += f"\n{state} · {record[arm + '_matches']}/2 matched"
            else:
                title += f"\nIDs {record['a']} and {record['b']}"
            ax.set_title(title, fontsize=10)
            ax.axis("off")
    fig.savefig(path, dpi=200)
    plt.close(fig)


@torch.inference_mode()
def audit(data, study, scored, out, device):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    evaluation = read_json(scored / "evaluation.json")
    if evaluation["schedule"] != "long" or evaluation["source_frozen_sha256"] != digest(study / "frozen.json"):
        raise ValueError("The scored table must come from this frozen primary schedule")
    if (evaluation["data_manifest_sha256"] != digest(data / "manifest.csv")
            or evaluation["data_provenance_sha256"] != digest(data / "provenance.json")):
        raise ValueError("The transition audit requires the same decoded source cohort as the primary scores")
    models, _ = _load_models(study, device)
    with (scored / "fields.csv").open(newline="", encoding="utf-8") as handle:
        expected = {(r["field_id"], int(r["repeat"]), r["arm"]): r for r in csv.DictReader(handle)}
    fields = sorted((f for f in read_manifest(data) if f.split == "test"), key=lambda f: f.id)
    totals = Counter()
    examples = {}
    for field in fields:
        image, ref = load_field(field)
        pairs, _, _ = field_geometry(ref)
        fitted = {}
        for arm, repeat, _, model, config in models:
            if arm in ("C", "M"):
                pred = predict_instances(model, image, config, device)
                status = pair_status(ref, pred, pairs)
                original = expected[field.id, repeat, arm]
                if ((len(status), sum(m for m, _ in status), sum(n == 2 for _, n in status))
                        != tuple(int(original[k]) for k in ("pairs", "merged", "separated"))):
                    raise ValueError(f"Panel inference differs from primary scores at {field.id}, {repeat}, {arm}")
                fitted[repeat, arm] = (pred if repeat == 1 else None, status)
        for rep in (1, 2, 3):
            for pair, (c, nc), (m, nm) in zip(pairs, fitted[rep, "C"][1], fitted[rep, "M"][1]):
                totals[c, m, nc, nm] += 1
                if rep == 1 and c != m and (c, m) not in examples:
                    ys, xs = np.where(np.isin(ref, pair))
                    window = tuple(slice(max(0, int(v.min()) - 10), min(size, int(v.max()) + 11))
                                   for v, size in zip((ys, xs), ref.shape))
                    record = dict(field=field.id, repeat=rep, a=int(pair[0]), b=int(pair[1]),
                                  C_merged=c, M_merged=m, C_matches=nc, M_matches=nm)
                    pictures = [image_panel(image, ref, p, pair, window) for p in
                                (None, fitted[rep, "C"][0], fitted[rep, "M"][0])]
                    examples[c, m] = record, pictures
    out.mkdir(parents=True, exist_ok=True)
    records = [dict(C_merged=c, M_merged=m, C_matches=nc, M_matches=nm, observations=count)
               for (c, m, nc, nm), count in sorted(totals.items())]
    _write_table(out / "transitions.csv", records)
    if examples:
        ordered = [examples[k] for k in sorted(examples, reverse=True)]
        _write_table(out / "examples.csv", [r for r, _ in ordered])
        save_figure(out / "disagreements.png", ordered)
    write_json(out / "method.json", {
        "weighting": "Descriptive counts across all eligible reference pair and repeat observations. "
                     "A pair contributes three times. These counts have no independent-observation interval.",
        "examples": "First discordant pair per direction in repeat 1, sorted by field and reference IDs. "
                    "Gold and teal outline the two references. Pink outlines intersecting predictions.",
        "compared_to": digest(scored / "fields.csv"), "source_freeze": evaluation["source_frozen_sha256"],
        "data_manifest_sha256": evaluation["data_manifest_sha256"],
    })
    print(f"Compared {sum(totals.values())} fitted pair outcomes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/kromp"))
    parser.add_argument("--study", type=Path, default=Path("results/contrast_study_long"))
    parser.add_argument("--scores", type=Path, default=Path("results/kromp_comparison/long"))
    parser.add_argument("--out", type=Path, default=Path("results/kromp_comparison/transitions"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    audit(args.data, args.study, args.scores, args.out, args.device)
