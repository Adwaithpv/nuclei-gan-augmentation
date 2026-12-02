"""Compare texture-and-scale synthetic augmentation against C using the original decoder."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import fresh_eval
from .kromp_eval import _write_table, field_counts, field_geometry
from .kromp_transitions import pair_status
from .refinement_eval import _cohort_inputs, _dataset, _load_fits
from .study import digest, lock_record, read_json, write_json
from .training import load_segmenter, predict_instances


@torch.inference_mode()
def run(args):
    frozen = read_json(args.study / "frozen.json")
    protocol = read_json(args.study / "protocol.json")
    if (frozen["protocol_sha256"] != digest(args.study / "protocol.json")
            or protocol["source_sha256"] != digest(Path(__file__).with_name("texture_scale.py"))):
        raise ValueError("Augmentation training source or protocol differs from the freeze.")
    if digest(args.base / "frozen.json") != protocol["comparator"]["frozen_sha256"]:
        raise ValueError("Wrong boundary-GAN comparator.")
    for relative, expected in frozen["sha256"].items():
        if digest(args.study / relative) != expected:
            raise ValueError(f"Changed augmentation fit at {relative}.")
    for relative, expected in protocol["comparator"]["sha256"].items():
        if digest(args.base / relative) != expected:
            raise ValueError(f"Changed comparator at {relative}.")
    cohorts = {}
    inventory = {}
    for name, data, cohort in (("external", args.external, args.external_cohort),
                               ("bilkent", args.bilkent, args.bilkent_cohort)):
        cohorts[name], fields, census = _cohort_inputs(name, data, cohort)
        inventory[name] = (fields, census)
    lock_record(args.out / "inputs.json", {
        "study_sha256": digest(args.study / "frozen.json"), "cohorts": cohorts, "device": args.device,
        "source_sha256": {m: digest(Path(__file__).with_name(m)) for m in
                          ("texture_scale_eval.py", "refinement_eval.py", "refinement_data.py", "fresh_data.py",
                           "fresh_eval.py", "kromp_eval.py", "kromp_transitions.py", "training.py", "metrics.py")},
        "endpoint": "Secondary T minus C, both with the original watershed. Paired group bootstrap, 10000 draws, seed 2713.",
    })
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    baseline = _load_fits(args.base, args.device)
    models = {r: load_segmenter(args.study / f"r{r}" / "segmenter.pt", args.device) for r in baseline}
    for name, (fields, census) in inventory.items():
        rows, pairs = [], []
        for field in fields:
            image, reference = _dataset(name).load_field(field)
            geometry = field_geometry(reference)
            ref_counts = (np.count_nonzero(np.unique(reference)), len(geometry[0]), len(geometry[1]))
            if ref_counts != tuple(int(census[field.id][k]) for k in ("nuclei", "pairs", "isolated")):
                raise ValueError(f"Incorrect source geometry in {field.id}")
            for repeat, (comparator, cfg, seed) in baseline.items():
                meta = {"field_id": field.id, "group": field.group, "repeat": repeat, "seed": seed}
                states = {}
                for arm, model in (("C", comparator), ("T", models[repeat])):
                    pred = predict_instances(model, image, cfg, args.device)
                    rows.append({**meta, "arm": arm, **field_counts(reference, pred, geometry)})
                    states[arm] = pair_status(reference, pred, geometry[0])
                for (a,b), (cm,cn), (tm,tn) in zip(geometry[0], states["C"], states["T"], strict=True):
                    pairs.append({**meta, "a": int(a), "b": int(b), "C_merged": int(cm), "C_matches": cn,
                                  "T_merged": int(tm), "T_matches": tn})
        # Use the historical paired estimator unchanged; restore this experiment's arm names on export.
        panel = [{**r, "arm": "W" if r["arm"] == "T" else "C"} for r in rows]
        tables, decision = fresh_eval.summarize(panel)
        for records in tables.values():
            for row in records:
                row["arm"] = row["arm"].replace("W", "T")
                for key in list(row):
                    if key.startswith("fixed_line_"):
                        row[key.replace("fixed_line_", "within_group_")] = row.pop(key)
        tables.update({"fields.csv": rows, "pairs.csv": pairs})
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        for filename, records in tables.items():
            _write_table(folder / filename, records)
        decision["scope"] = ("Conditional on the three fits; the paired group resampling units are Aitslab plates."
                             if name == "external" else "Retrospective transfer to two previously evaluated Bilkent lines.")
        write_json(folder / "decision.json", decision)
        print(f"{name}: {len(fields)} fields and {len(pairs)} pair/fit outcomes", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", type=Path, default=Path("results/texture_scale"))
    cli.add_argument("--base", type=Path, default=Path("results/contrast_study_long"))
    cli.add_argument("--out", type=Path, default=Path("results/texture_scale/scores"))
    cli.add_argument("--bilkent", type=Path, default=Path("data/fresh"))
    cli.add_argument("--bilkent-cohort", type=Path, default=Path("results/weak_transfer/cohort"))
    cli.add_argument("--external", type=Path, default=Path("data/refinement"))
    cli.add_argument("--external-cohort", type=Path, default=Path("results/contact_refinement/cohort"))
    cli.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    run(cli.parse_args())
