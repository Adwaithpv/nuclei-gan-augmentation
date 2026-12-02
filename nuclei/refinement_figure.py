"""Render and verify two outcome-selected examples from the frozen C-versus-R comparison."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch

from . import fresh_data, refinement_data
from .contact_refinement import probability_maps, refine_instances
from .kromp_transitions import image_panel
from .metrics import instance_overlaps
from .study import digest, read_json, write_json
from .training import TrainConfig, load_segmenter, separate_instances


SELECTION = ("Separately in each cohort, select a pair-repeat for which C merged the references and R "
             "did not merge them and matched both. Sort qualifying rows by field ID, then numeric repeat, "
             "then numeric reference IDs a and b, and take the first. This outcome-selected illustration "
             "shows two successes. Cohort estimates use all eligible pairs.")
ATTRIBUTIONS = {
    "external": {
        "dataset": "Aitslab_bioimaging1", "release": refinement_data.SOURCE,
        "creators": ["Malou Arvidsson", "Salma Kazemi Rashed", "Sonja Aits"],
        "terms": "Creative Commons Attribution 4.0 International",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "paper": refinement_data.PAPER,
        "changes": "Grayscale image cropped and percentile-normalized, with reference or model outlines overlaid.",
    },
    "bilkent": {
        "dataset": "NucleusSegData extended edition, Bilkent University", "release": fresh_data.SOURCE,
        "terms": "Research purposes only. The dataset authors request citation of their studies.",
        "citations": [
            "C.F. Koyuncu, R. Cetin-Atalay, C. Gunduz-Demir (2018). Object oriented segmentation of cell nuclei "
            "in fluorescence microscopy images. https://doi.org/10.1002/cyto.a.23594",
            "S. Arslan, T. Ersahin, R. Cetin-Atalay, C. Gunduz-Demir (2013). Attributed relational graphs "
            "for cell nucleus segmentation in fluorescence microscopy images. https://pubmed.ncbi.nlm.nih.gov/23549886/",
            "G.N. Gunesli, C. Sokmensuer, C. Gunduz-Demir (2020). AttentionBoost: Learning what to attend for "
            "gland segmentation in histopathological images by boosting fully convolutional networks. "
            "https://doi.org/10.1109/TMI.2020.3015198",
        ],
        "changes": "Blue nuclear channel cropped and percentile-normalized, with reference or model outlines overlaid.",
    },
}


def selected_pair(path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    retained = [r for r in rows if (r["C_merged"], r["R_merged"], r["R_matches"]) == ("1", "0", "2")]
    if not retained:
        raise ValueError(f"No C-only merge with two R matches in {path}")
    selected = min(retained, key=lambda r: (r["field_id"], int(r["repeat"]), int(r["a"]), int(r["b"])))
    return selected, len(retained), len(rows)


def pixel_evidence(reference, prediction, pair):
    """Measure full reference areas, contributing prediction areas, intersections and global IoU matches."""
    overlap = instance_overlaps(reference, prediction)
    rows, columns = overlap.matches(0.5)
    matches = dict(zip(overlap.reference_ids[rows], overlap.predicted_ids[columns]))
    refs, covers = [], []
    for ref_id in pair:
        region = reference == ref_id
        ref_area = int(np.count_nonzero(region))
        identifiers, intersection = np.unique(prediction[region], return_counts=True)
        contributions = []
        for number, n in zip(identifiers, intersection):
            if number == 0:
                continue
            pred_area = int(np.count_nonzero(prediction == number))
            contributions.append({"prediction_id": int(number), "prediction_pixels": pred_area, "intersection_pixels": int(n),
                                  "iou": float(n / (ref_area + pred_area - n))})
        partner = int(matches[ref_id]) if ref_id in matches else None
        refs.append({"reference_id": ref_id, "reference_pixels": ref_area, "overlaps": contributions,
                     "global_matched_prediction_id": partner})
        covers.append({o["prediction_id"] for o in contributions if 2 * o["intersection_pixels"] >= ref_area})
    merged_by = sorted(covers[0] & covers[1])
    return {"merged": bool(merged_by), "merged_by": merged_by, "matches": sum(r["global_matched_prediction_id"] is not None
            for r in refs), "references": refs}


def crop_window(reference, pair):
    y, x = np.nonzero(np.isin(reference, pair))
    # Square crop with at least 14 native pixels of context wherever the image permits.
    side = min(max(int(np.ptp(x)), int(np.ptp(y))) + 29, min(reference.shape))
    top = int(np.clip((int(y.min()) + int(y.max()) + 1 - side) // 2, 0, reference.shape[0] - side))
    left = int(np.clip((int(x.min()) + int(x.max()) + 1 - side) // 2, 0, reference.shape[1] - side))
    return np.s_[top:top+side, left:left+side]


@torch.inference_mode()
def replay(name, root, data, study, device, lock):
    scored = root / name
    evaluation = read_json(scored / "evaluation.json")
    if evaluation["freeze_sha256"] != digest(root / "freeze.json") or evaluation["cohort"] != name:
        raise ValueError("The scored dataset does not match the frozen comparison")
    if digest(data / "manifest.csv") != lock["cohorts"][name]["manifest_sha256"]:
        raise ValueError("Field manifest differs from the frozen cohort")
    row, qualifying, total = selected_pair(scored / "pairs.csv")
    loader = refinement_data if name == "external" else fresh_data
    field = next(f for f in loader.read_manifest(data) if f.id == row["field_id"] and f.split == "test")
    if (digest(field.image), digest(field.mask)) != (field.image_sha256, field.mask_sha256):
        raise ValueError(f"Field data changed: {field.id}")
    image, reference = loader.load_field(field)
    repeat = int(row["repeat"])
    key = f"n10/r{repeat}/C/segmenter.pt"
    model_path = study / key
    if digest(model_path) != lock["source_fit_sha256"][key]:
        raise ValueError("Checkpoint differs from the freeze")
    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    cfg = TrainConfig(**payload["config"])
    fg, boundary = probability_maps(load_segmenter(model_path, device), image, device)
    predictions = {"C": separate_instances(fg, boundary, cfg), "R": refine_instances(image, fg, boundary, cfg, lock["parameters"])}
    pair = (int(row["a"]), int(row["b"]))
    window = crop_window(reference, pair)
    record = {"cohort": name, "dataset": ATTRIBUTIONS[name]["dataset"], "field_id": field.id, "group": field.group,
              "repeat": repeat, "seed": int(payload["seed"]), "a": pair[0], "b": pair[1],
              "qualifying_pair_repeats": qualifying, "all_eligible_pair_repeats": total,
              "crop_yx_half_open": [[s.start, s.stop] for s in window], "pairs_sha256": digest(scored / "pairs.csv"),
              "image_sha256": field.image_sha256, "reference_sha256": field.mask_sha256,
              "checkpoint_sha256": lock["source_fit_sha256"][key], "pair_row": row}
    for arm, prediction in predictions.items():
        direct = pixel_evidence(reference, prediction, pair)
        if (int(direct["merged"]), direct["matches"]) != (int(row[arm+"_merged"]), int(row[arm+"_matches"])):
            raise ValueError(f"Pixel outcome disagrees with {name} pair row for {arm}")
        record[arm] = direct
    pictures = [np.repeat(image[window][..., None], 3, axis=2)]
    pictures += [image_panel(image, reference, p, pair, window) for p in (None, predictions["C"], predictions["R"])]
    return record, pictures


def save_figure(path, rows):
    fig, axes = plt.subplots(2, 4, figsize=(9.2, 5.95))
    fig.subplots_adjust(left=.024, right=.976, top=.815, bottom=.125, wspace=.055, hspace=.57)
    for i, ((record, pictures), axes_row) in enumerate(zip(rows, axes)):
        for j, (ax, picture) in enumerate(zip(axes_row, pictures)):
            ax.imshow(picture, interpolation="nearest")
            ax.set_axis_off()
            if i == 0:
                ax.set_title(("Microscope image", "Annotated pair", "C · Original watershed", "R · Refined watershed")[j],
                             fontsize=10, pad=6, color="#172f3b")
        bottom = axes_row[0].get_position().y0
        dataset = "Aitslab" if record["cohort"] == "external" else "Bilkent"
        id_text = f"{dataset}  ·  {record['field_id']}  ·  repeat {record['repeat']}  ·  reference IDs {record['a']} and {record['b']}"
        fig.text(.026, bottom - .017, id_text, fontsize=8.8, color="#172f3b", va="top")
    fig.text(.026, .955, "Two selected cases of contact recovery", fontsize=16, fontweight="bold", color="#172f3b")
    fig.text(.026, .913, "In both examples C merged two nuclei. R matched each nucleus to a distinct prediction.",
             fontsize=9.2, color="#364d59")
    fig.text(.026, .047, "Aitslab_bioimaging1  ·  Arvidsson, Kazemi Rashed & Aits (2022), CC BY 4.0.  "
             "Bilkent NucleusSegData extended  ·  research use only.", fontsize=8.2, color="#425760")
    fig.text(.026, .018, "Images cropped and intensity-normalized. Gold and teal mark the two reference outlines. Pink marks predictions overlapping the pair.",
             fontsize=8.2, color="#425760")
    fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def generate(root, bilkent, external, study, output, device):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    lock = read_json(root / "freeze.json")
    rows = [replay(n, root, data, study, device, lock) for n, data in (("external", external), ("bilkent", bilkent))]
    output.mkdir(parents=True, exist_ok=True)
    png = output / "examples.png"
    save_figure(png, rows)
    write_json(output / "examples.json", {"selection": SELECTION, "whole_field_verification": "All merge intersections and "
               "object areas were counted before cropping. Matched prediction IDs use maximum-cardinality, one-to-one "
               "full-field IoU >= 0.50 matching.", "freeze_sha256": digest(root / "freeze.json"), "device": device,
               "script_sha256": digest(__file__), "figure_sha256": digest(png), "sources": ATTRIBUTIONS,
               "examples": [r for r, _ in rows]})
    return png


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("results/contact_refinement"))
    cli.add_argument("--bilkent", type=Path, default=Path("data/fresh"))
    cli.add_argument("--external", type=Path, default=Path("data/refinement"))
    cli.add_argument("--study", type=Path, default=Path("results/contrast_study_long"))
    cli.add_argument("--out", type=Path, help="Figure and sidecar directory; defaults to --root")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = cli.parse_args()
    print(generate(args.root, args.bilkent, args.external, args.study, args.out or args.root, args.device))
