"""Replay frozen W, C and M on the geometry-selected BBBC039 validation contacts."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .contact_audit import write_csv
from .contacts import pick_contact, summarize_contact
from .data import load_field
from .study import digest, published_fields, read_json, write_json
from .training import load_renderer
from .transforms import condition
from .weak_training import GAP_SCALE


def load_models(study):
    frozen = read_json(study / "frozen.json")
    base = study / frozen["comparator"]["root"]
    if digest(base / "frozen.json") != frozen["comparator"]["frozen_sha256"]:
        raise ValueError("Referenced long-schedule freeze differs")
    long_hashes = read_json(base / "frozen.json")["sha256"]
    models = []
    hashes = {}
    for arm in ("W", "C", "M"):
        root = study if arm == "W" else base
        for repeat in (1, 2, 3):
            key = f"n10/r{repeat}/{arm}/renderer.pt"
            expected = frozen["sha256"][key] if arm == "W" else long_hashes[key]
            hashes[key] = digest(root / key)
            if hashes[key] != expected or (arm == "C" and expected != frozen["comparator"]["sha256"][key]):
                raise ValueError(f"Renderer checksum differs for {arm}, repeat {repeat}")
            models.append((arm, repeat, load_renderer(root / key)))
    return models, hashes


@torch.inference_mode()
def run(data, study, out):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    models, hashes = load_models(study)
    fields = sorted((f for f in published_fields(data) if f.split == "validation"), key=lambda f: f.id)
    rows = []
    for field in fields:
        image, mask = load_field(field)
        contact = pick_contact(mask, field.id)
        if contact is None:
            continue
        maps = torch.from_numpy(condition(mask[contact.crop]))[None]
        real_gap = summarize_contact(image[contact.crop], contact)["gap"]
        target_gap = GAP_SCALE * real_gap
        for arm, repeat, model in models:
            rendered = model(maps)[0, 0].numpy()
            gap = summarize_contact(rendered, contact)["gap"]
            rows.append({"field_id": field.id, "id_a": contact.a, "id_b": contact.b, "arm": arm,
                         "repeat": repeat, "real_gap": real_gap, "attenuated_target": target_gap,
                         "rendered_gap": gap, "abs_error_attenuated": abs(gap - target_gap),
                         "abs_error_observed": abs(gap - real_gap)})
    if not rows:
        raise ValueError("No eligible validation pairs")
    stats = []
    scores = ("real_gap", "attenuated_target", "rendered_gap", "abs_error_attenuated", "abs_error_observed")
    for arm in ("W", "C", "M"):
        for repeat in (1, 2, 3, "mean"):
            selected = [r for r in rows if r["arm"] == arm and (repeat == "mean" or r["repeat"] == repeat)]
            stats.append({"arm": arm, "repeat": repeat, "fields": len({r["field_id"] for r in selected}),
                          **{k: float(np.mean([r[k] for r in selected])) for k in scores}})
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "measurements.csv", rows)
    write_csv(out / "summary.csv", stats)
    write_json(out / "method.json", {"split": "BBBC039 validation", "fields_considered": len(fields),
               "fields_scored": len({r["field_id"] for r in rows}), "target_scale": GAP_SCALE, "row_count": len(rows),
               "selection_seed": 2026, "device": "cpu", "renderer_sha256": hashes,
               "weighting": "One mask-selected contact per eligible source field. All fields and fitted repeats receive equal weight.",
               "errors": "Both MAEs use intact renderings. The attenuated target is 0.28 times the observed same-contact gap; the observed target is the original measured gap."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/bbbc039"))
    parser.add_argument("--study", type=Path, default=Path("results/weak_study"))
    parser.add_argument("--out", type=Path, default=Path("results/weak_transfer/source_fidelity"))
    args = parser.parse_args()
    run(args.data, args.study, args.out)


if __name__ == "__main__":
    main()
