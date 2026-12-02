"""Secondary calibration of the original watershed on the refinement development fields."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
from pathlib import Path

from filelock import FileLock
import torch

from . import calibrate_refinement, fresh_data, fresh_eval, refinement_eval
from .contact_refinement import probability_maps, refine_instances
from .kromp_eval import _write_table, field_counts, field_geometry
from .study import digest, lock_record, read_json
from .training import separate_instances


def grid():
    return [dict(foreground_threshold=fg, boundary_threshold=boundary, min_area=area)
            for fg, boundary, area in product((.35, .50, .65), (.25, .40, .50, .65), (8, 12))]


def _inputs(args):
    calibration = read_json(args.refinement / "calibration.json")
    source = read_json(args.refinement / "calibration_protocol.json")
    if digest(args.refinement / "calibration_protocol.json") != calibration["protocol_sha256"]:
        raise ValueError("Refinement calibration source protocol changed")
    checkpoint_hashes = {name: digest(args.study / name) for name in calibration["checkpoint_sha256"]}
    frozen = read_json(args.study / "frozen.json")
    if (checkpoint_hashes != calibration["checkpoint_sha256"] or
            any(sha != frozen["sha256"][k] for k, sha in checkpoint_hashes.items()) or
            digest(args.study / "frozen.json") != source["original_frozen_sha256"] or
            digest(args.study / "protocol.json") != frozen["protocol_sha256"]):
        raise ValueError("Selected fit changed")
    return calibration, source, checkpoint_hashes


def _dev_scores(job):
    f, image, truth, geometry, repeat, fg, boundary, cfg = job
    rows = []
    for index, params in enumerate(grid()):
        labels = separate_instances(fg, boundary, replace(cfg, **params))
        counts = field_counts(truth, labels, geometry)
        row = {"field_id": f, "repeat": repeat, "candidate": index, **counts}
        rows.append(row)
        if all(getattr(cfg, name) == v for name, v in params.items()):
            rows.append({**row, "candidate": -1})
    return rows


def calibrate(args):
    _, source, checkpoints = _inputs(args)
    fields = sorted((f for f in fresh_data.read_manifest(args.bilkent) if f.split == "train"), key=lambda f: f.id)
    if len(fields) != 25 or {f.id: {"image": digest(f.image), "mask": digest(f.mask)} for f in fields} != source["development_fields"]:
        raise ValueError("Development inputs differ from the original R calibration")
    source_files = ("threshold_control.py", "contact_refinement.py", "training.py", "calibrate_refinement.py",
                    "fresh_data.py", "fresh_eval.py", "refinement_eval.py", "kromp_eval.py", "metrics.py")
    protocol = {
        "role": "Secondary legacy decoder threshold calibration",
        "candidates": grid(), "selection": source["selection"], "weighting": source["weighting"],
        "baseline": "Unchanged C (foreground 0.5, boundary 0.5, minimum area 12).",
        "calibration_split": "All 25 published Bilkent training fields only. Equal fields, same three fixed fits.",
        "external_analysis": "Apply the fixed setting to each complete Aitslab and Bilkent test field once per fit. "
                             "Compare H minus original C and R minus H. Equal fields per eligible group, equal groups "
                             "and fixed fits; pair plates or cell lines across arms for 10000 bootstrap draws (seed 2713).",
        "development_fields": source["development_fields"], "checkpoint_sha256": checkpoints,
        "refinement_calibration_sha256": digest(args.refinement / "calibration.json"),
        "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in source_files},
    }
    lock_record(args.out / "protocol.json", protocol)
    fits = refinement_eval._load_fits(args.study, args.device)
    jobs = []
    for f in fields:
        image, truth = fresh_data.load_field(f)
        geometry = field_geometry(truth)
        for rep, (model, cfg, _) in fits.items():
            fg, boundary = probability_maps(model, image, args.device)
            jobs.append((f.id, image, truth, geometry, rep, fg, boundary, cfg))
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(_dev_scores, jobs), 1):
            rows.extend(result)
            if i % 15 == 0:
                print(f"Scored {i}/{len(jobs)} development maps", flush=True)
    chosen, original, table = calibrate_refinement.summarize(rows, grid())
    loo, held = [], []
    for f in fields:
        pick, _, _ = calibrate_refinement.summarize([r for r in rows if r["field_id"] != f.id], grid())
        loo.append({"field_id": f.id, "candidate": pick["candidate"], **grid()[pick["candidate"]]})
        held.extend(r for r in rows if r["field_id"] == f.id and r["candidate"] == pick["candidate"])
    _write_table(args.out / "calibration_fields.csv", rows)
    _write_table(args.out / "calibration_candidates.csv", table)
    _write_table(args.out / "calibration_crossfit.csv", loo)
    lock_record(args.out / "frozen.json", {
        "parameters": grid()[chosen["candidate"]], "candidate": chosen, "baseline": original,
        "crossfit": calibrate_refinement._average(held), "checkpoint_sha256": checkpoints,
        "protocol_sha256": digest(args.out / "protocol.json"), "development_fields": len(fields),
        "calibration_records_sha256": {f: digest(args.out / f) for f in
                                       ("calibration_fields.csv", "calibration_candidates.csv", "calibration_crossfit.csv")},
        "heldout_fields_used_for_selection": 0,
    })
    print(f"Frozen threshold setting {chosen['candidate']}", flush=True)


def _tables(rows, cohort):
    summaries, contrasts, decisions = [], [], {}
    for new, old in (("H", "C"), ("R", "H")):
        labels = {new: "W", old: "C"}
        pair = [{**r, "arm": labels[r["arm"]]} for r in rows if r["arm"] in labels]
        tables, decision = fresh_eval.summarize(pair, 10000, 2713)
        for row in tables["summary.csv"]:
            arm = new if row["arm"] == "W" else old
            if old != "H" or arm == new:
                summaries.append({**row, "arm": arm})
        contrast = new + "-" + old
        contrasts.extend({**r, "arm": contrast} for r in tables["paired.csv"])
        decisions[contrast] = decision["strict_intersection"]
    for row in summaries + contrasts:
        for key in list(row):
            if key.startswith("fixed_line_"):
                row[key.replace("fixed_line_", "within_group_")] = row.pop(key)
    return summaries, contrasts, {"cohort": cohort, "paired_unit": "plate" if cohort == "external" else "cell line",
                                  "strict_intersection": decisions}


def evaluate(args):
    calibration, _, checkpoints = _inputs(args)
    freeze = read_json(args.out / "frozen.json")
    protocol = read_json(args.out / "protocol.json")
    if (digest(args.out / "protocol.json") != freeze["protocol_sha256"] or checkpoints != freeze["checkpoint_sha256"]
            or any(digest(Path(__file__).with_name(k)) != v for k, v in protocol["source_sha256"].items())
            or digest(args.refinement / "calibration.json") != protocol["refinement_calibration_sha256"]
            or any(digest(args.out / k) != v for k, v in freeze["calibration_records_sha256"].items())):
        raise ValueError("Changed calibration or scoring source")
    inventory, cohorts = {}, {}
    for name, data, audit in (("external", args.external, args.refinement / "cohort"),
                              ("bilkent", args.bilkent, args.bilkent_cohort)):
        cohorts[name], fields, census = refinement_eval._cohort_inputs(name, data, audit)
        inventory[name] = fields, census
    lock_record(args.out / "evaluation_lock.json",
                {"calibration_sha256": digest(args.out / "frozen.json"), "cohorts": cohorts,
                 "device": args.device, "parameters": freeze["parameters"],
                 "refinement_parameters": calibration["parameters"]})
    fits = refinement_eval._load_fits(args.study, args.device)
    for name, (fields, census) in inventory.items():
        rows = []
        for f in fields:
            image, truth = refinement_eval._dataset(name).load_field(f)
            geometry = field_geometry(truth)
            if (len(geometry[0]), len(geometry[1]), geometry[2]) != tuple(int(census[f.id][k]) for k in ("pairs", "isolated", "visible")):
                raise ValueError(f"Reference panel differs for {f.id}")
            for rep, (model, cfg, seed) in fits.items():
                fg, boundary = probability_maps(model, image, args.device)
                metadata = dict(field_id=f.id, group=f.group, repeat=rep, seed=seed)
                for arm, prediction in (
                    ("C", separate_instances(fg, boundary, cfg)),
                    ("H", separate_instances(fg, boundary, replace(cfg, **freeze["parameters"]))),
                    ("R", refine_instances(image, fg, boundary, cfg, calibration["parameters"])),
                ):
                    rows.append({**metadata, "arm": arm, **field_counts(truth, prediction, geometry)})
        summary, paired, decisions = _tables(rows, name)
        folder = args.out / name
        folder.mkdir(exist_ok=True)
        for filename, records in (("fields.csv", rows), ("summary.csv", summary), ("paired.csv", paired)):
            _write_table(folder / filename, records)
        lock_record(folder / "evaluation.json", {**decisions, "fields": len(fields), "repeats": len(fits),
                    "evaluation_lock_sha256": digest(args.out / "evaluation_lock.json"),
                    "tables_sha256": {f: digest(folder / f) for f in ("fields.csv", "summary.csv", "paired.csv")}})
        print(f"Scored {name} on {len(fields)} fields", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "evaluate"))
    parser.add_argument("--refinement", type=Path, default=Path("results/contact_refinement"))
    parser.add_argument("--out", type=Path, default=Path("results/contact_refinement/threshold_control"))
    parser.add_argument("--study", type=Path, default=Path("results/contrast_study_long"))
    parser.add_argument("--bilkent", type=Path, default=Path("data/fresh"))
    parser.add_argument("--external", type=Path, default=Path("data/refinement"))
    parser.add_argument("--bilkent-cohort", type=Path, default=Path("results/weak_transfer/cohort"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with FileLock(str(args.out / ".run.lock"), timeout=0):
        (calibrate if args.phase == "calibrate" else evaluate)(args)


if __name__ == "__main__":
    main()
