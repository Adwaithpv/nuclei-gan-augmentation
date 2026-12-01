"""Measure real validation contact separation by each frozen downstream segmenter."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .contact_audit import write_csv
from .contacts import pick_contact
from .data import load_field
from .metrics import instance_overlaps
from .study import digest, published_fields, read_json, run_matrix, write_json
from .training import TrainConfig, load_segmenter, predict_instances, separate_instances
from .transforms import targets


def classify_pair(pair_reference, prediction):
    """Score reference IDs 1 and 2 against complete predicted instances in field coordinates.

    Other reference objects are zeroed, but each prediction keeps its full area,
    including any pixels outside the two target nuclei.
    """
    overlaps = instance_overlaps(pair_reference, prediction)
    if not np.array_equal(overlaps.reference_ids, [1, 2]):
        raise ValueError("Expected exactly two reference objects labeled 1 and 2")
    matched, _ = overlaps.matches(0.5)
    merged_predictions, _ = overlaps.errors()
    return {"matched_nuclei": len(matched), "separated": int(len(matched) == 2),
            "merged": int(len(merged_predictions) > 0)}


def oracle_outcome(mask, pair_reference, config):
    """Apply the original full-field watershed to the ideal annotated probability maps."""
    foreground, boundary = targets(mask)
    return classify_pair(pair_reference, separate_instances(foreground, boundary, config))


def _segmenters(study, device):
    lock = read_json(study / "frozen.json")
    if digest(study / "study.json") != lock["study_sha256"]:
        raise ValueError("Frozen study configuration checksum mismatch")
    config = read_json(study / "study.json")["config"]
    models, hashes = [], {}
    for run in run_matrix(config, "main"):
        key = (run.path / "segmenter.pt").as_posix()
        hashes[key] = digest(study / key)
        if hashes[key] != lock["sha256"][key]:
            raise ValueError(f"Segmenter checksum mismatch for {key}")
        saved = torch.load(study / key, map_location="cpu", weights_only=True)
        options = TrainConfig(**saved["config"])
        if saved["arm"] != run.arm or saved["seed"] != config["base_seed"] + run.repeat - 1:
            raise ValueError(f"Segmenter run identity mismatch for {key}")
        models.append((run, saved["seed"], load_segmenter(study / key, device), options))
    return models, hashes


def summarize_outcomes(rows, draws=5000, seed=713):
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row["budget"], row["arm"]]
        key = (row["field_id"], row["repeat"])
        if key in group:
            raise ValueError("Duplicate field/repeat outcome")
        group[key] = [row["separated"], row["merged"]]
    if not groups:
        raise ValueError("No eligible contact outcomes")
    first = next(iter(groups.values()))
    fields = sorted({field for field, _ in first})
    repeats = sorted({repeat for _, repeat in first})
    keys = [(field, repeat) for field in fields for repeat in repeats]
    by_field, rates, contrasts = {}, [], []
    for (budget, arm), table in sorted(groups.items()):
        if set(table) != set(keys):
            raise ValueError("Unequal field/repeat panels")
        panel = np.array([table[key] for key in keys]).reshape(len(fields), len(repeats), 2)
        by_field[budget, arm] = panel.mean(axis=1)
        mean = panel.mean(axis=(0, 1))
        rates.append({"budget": budget, "arm": arm, "n_fields": len(fields), "n_repeats": len(repeats),
                      "n_measurements": len(keys), "separated_count": int(panel[:, :, 0].sum()),
                      "merged_count": int(panel[:, :, 1].sum()), "separated_rate": mean[0], "merged_rate": mean[1]})
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(fields), size=(draws, len(fields)))
    for budget in sorted({budget for budget, _ in groups}):
        delta = by_field[budget, "C"] - by_field[budget, "B"]
        low, high = np.percentile(delta[sampled].mean(axis=1), [2.5, 97.5], axis=0)
        for i, measure in enumerate(("separated", "merged")):
            contrasts.append({"budget": budget, "contrast": "C-B", "outcome": measure, "n_fields": len(fields),
                              "n_repeats": len(repeats), "difference": float(delta[:, i].mean()),
                              "low": float(low[i]), "high": float(high[i])})
    return rates, contrasts


@torch.inference_mode()
def run_outcomes(data, study, output, device):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    models, hashes = _segmenters(study, device)
    oracle_config = models[0][3]
    if any(options != oracle_config for _, _, _, options in models):
        raise ValueError("This oracle requires the same saved configuration across checkpoints")
    fields = sorted((f for f in published_fields(data) if f.split == "validation"), key=lambda f: f.id)
    rows, oracle_rows = [], []
    for field in fields:
        image, mask = load_field(field)
        contact = pick_contact(mask, field.id)
        if contact is None:
            continue
        pair = (mask == contact.a).astype(np.uint8) + 2 * (mask == contact.b).astype(np.uint8)
        oracle_rows.append({"field_id": field.id, "id_a": contact.a, "id_b": contact.b,
                            **oracle_outcome(mask, pair, oracle_config)})
        for run, seed, model, options in models:
            prediction = predict_instances(model, image, options, device)
            rows.append({"split": field.split, "field_id": field.id, "id_a": contact.a, "id_b": contact.b,
                         "budget": run.budget, "repeat": run.repeat, "seed": seed, "arm": run.arm,
                         **classify_pair(pair, prediction)})
    rates, contrasts = summarize_outcomes(rows)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "field_outcomes.csv", rows)
    write_csv(output / "oracle.csv", oracle_rows)
    write_csv(output / "arm_rates.csv", rates)
    write_csv(output / "paired_differences.csv", contrasts)
    write_json(output / "outcomes.json", {
        "split": "validation", "considered_fields": len(fields), "eligible_fields": len({r["field_id"] for r in rows}),
        "n_segmenters": len(models), "field_run_rows": len(rows), "inference_device": device,
        "torch": str(torch.__version__), "segmenter_sha256": hashes, "selection_seed": 2026,
        "bootstrap_seed": 713, "bootstrap_draws": 5000,
        "selection": "One eligible contact per real validation field, shared with the renderer audit.",
        "separated": "Two distinct complete predicted instances can match the two annotated objects at inclusive IoU 0.5. Maximum-cardinality matching uses the two selected references only.",
        "merged": "At least one complete prediction covers at least half the area of each selected reference. A failed separation can also be a missed or poorly delineated nucleus.",
        "uncertainty": "C minus B within each field and repeat, averaged across repeats and resampled by field. Percentile intervals are conditional on the fitted checkpoints.",
        "interpretation": "Exploratory descriptive results. Validation fields helped select segmenter checkpoints. These observations cannot establish that renderer contact contrast mediates downstream differences.",
    })
    print(f"Scored {len(rows)} validation-field/checkpoint pairs in {output}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/bbbc039"))
    cli.add_argument("--study", type=Path, default=Path("results/bbbc039"))
    cli.add_argument("--out", type=Path, default=Path("results/contact_outcomes"))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    run_outcomes(args.data, args.study, args.out, args.device)


if __name__ == "__main__":
    main()
