"""Freeze and compare two postprocessors of the same C-model maps on external test fields."""

import argparse
import csv
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import fresh_eval
from .kromp_eval import REPEATS, _write_table, field_counts, field_geometry
from .kromp_transitions import pair_status
from .study import digest, hardware, lock_record, read_json, write_json
from .training import TrainConfig, load_segmenter, separate_instances


ARMS = ("C", "R")
PAIR_COLUMNS = ("field_id", "group", "repeat", "a", "b", "C_merged", "R_merged", "C_matches", "R_matches")
DEPENDENCIES = ("refinement_eval.py", "contact_refinement.py", "refinement_data.py", "fresh_data.py",
                "fresh_eval.py", "kromp_eval.py", "kromp_transitions.py", "training.py", "models.py",
                "transforms.py", "data.py", "metrics.py", "study.py")
BOOTSTRAP, BOOTSTRAP_SEED = 10000, 2713


def _read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _dataset(name):
    if name == "external":
        from . import refinement_data
        return refinement_data
    if name == "bilkent":
        from . import fresh_data
        return fresh_data
    raise ValueError(f"Unknown cohort {name}")


def _cohort_inputs(name, data, cohort):
    definition = read_json(cohort / "cohort.json")
    inputs = {}
    for key, path in (("manifest_sha256", data / "manifest.csv"), ("provenance_sha256", data / "provenance.json"),
                      ("fields_csv_sha256", cohort / "fields.csv")):
        inputs[key] = digest(path)
        if definition[key] != inputs[key]:
            raise ValueError(f"Cohort lock mismatch at {path}")
    if read_json(cohort / "overlap.json")["flagged_pairs"] != 0:
        raise ValueError(f"Unresolved overlap flags for {name}")
    inputs.update(cohort_sha256=digest(cohort / "cohort.json"), overlap_sha256=digest(cohort / "overlap.json"))
    census = [r for r in _read_rows(cohort / "fields.csv") if r["split"] == "test"]
    fields = sorted((f for f in _dataset(name).read_manifest(data) if f.split == "test"), key=lambda f: f.id)
    ids = [f.id for f in fields]
    if not fields or len(set(ids)) != len(fields) or sorted(r["field_id"] for r in census) != ids:
        raise ValueError(f"Field coverage differs from source in {name}")
    by_id = {r["field_id"]: r for r in census}
    for f in fields:
        if not f.group or f.group != by_id[f.id]["group"]:
            raise ValueError(f"Undocumented group in {f.id}")
        if (f.image_sha256, f.mask_sha256) != (digest(f.image), digest(f.mask)):
            raise ValueError(f"Source byte mismatch at {name}/{f.id}")
    inputs["field_groups"] = {f.id: f.group for f in fields}
    return inputs, fields, by_id


def _input_snapshot(args):
    trained = read_json(args.study / "frozen.json")
    params = read_json(args.calibration)
    models = {}
    for rep in REPEATS:
        prefix = f"n10/r{rep}/C"
        for filename in ("segmenter.pt", "selection.json"):
            relative = f"{prefix}/{filename}"
            models[relative] = digest(args.study / relative)
            if models[relative] != trained["sha256"][relative]:
                raise ValueError(f"Frozen C fit differs at {relative}")
        model = f"{prefix}/segmenter.pt"
        if models[model] != params["checkpoint_sha256"][model]:
            raise ValueError(f"Refinement calibration used different C maps in repeat {rep}")
    training_protocol = digest(args.study / "protocol.json")
    if trained["protocol_sha256"] != training_protocol or not isinstance(params["parameters"], dict):
        raise ValueError("Missing calibration parameters or changed source-training protocol")
    cohorts = {}
    inventory = {}
    for name, data, cohort in (("bilkent", args.bilkent, args.bilkent_cohort),
                               ("external", args.external, args.external_cohort)):
        cohorts[name], fields, census = _cohort_inputs(name, data, cohort)
        inventory[name] = (fields, census)
    snapshot = {
        "protocol_sha256": hashlib.sha256(args.protocol.read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
        "study_sha256": digest(args.study / "frozen.json"),
        "training_protocol_sha256": training_protocol, "source_fit_sha256": models,
        "calibration_sha256": digest(args.calibration), "parameters": params["parameters"],
        "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in DEPENDENCIES},
        "cohorts": cohorts, "prior_bilkent_scores_sha256": digest(args.prior_bilkent),
        "arms": {"C": "Original watershed", "R": "Frozen calibrated contact refinement on the same maps"},
        "primary": "external", "retrospective": "bilkent", "device": args.device,
        "bootstrap_draws": BOOTSTRAP, "bootstrap_seed": BOOTSTRAP_SEED, "fixed_repeats": list(REPEATS),
        "strict_intersection": "Upper merge bound < 0, lower separated-pair bound > 0, "
                               "upper isolated-split bound <= 0; all use paired 95% group-bootstrap intervals.",
    }
    return snapshot, inventory


def freeze(args):
    snapshot, _ = _input_snapshot(args)
    lock_record(args.out / "freeze.json", snapshot)
    return args.out / "freeze.json"


def _paired_statistics(rows, cohort, bootstrap=BOOTSTRAP, seed=BOOTSTRAP_SEED, scope=None):
    if {r["arm"] for r in rows} != set(ARMS):
        raise ValueError("Expected original C and refined R")
    # Reuse the exact historical estimator. Its second-arm label is fixed in the
    # released, hash-locked Bilkent code. Restore the current arm name on export.
    historical = [{**r, "arm": "W" if r["arm"] == "R" else "C"} for r in rows]
    tables, decision = fresh_eval.summarize(historical, bootstrap, seed)
    for records in tables.values():
        for row in records:
            row["arm"] = row["arm"].replace("W", "R")
            for key in list(row):
                if key.startswith("fixed_line_"):
                    row[key.replace("fixed_line_", "within_group_")] = row.pop(key)
    if scope is None:
        scope = {"external": "Primary external screen. Acquisition plates are the resampling units. "
                             "The fields sample a single screen, and the fits are fixed.",
                 "bilkent": "Retrospective Bilkent evaluation. The two observed cell lines give discrete "
                            "conditional intervals."}[cohort]
    decision["scope"] = scope + (" An endpoint with fewer than two eligible groups has no primary interval. "
                                  "The sensitivity interval keeps observed groups fixed and resamples fields "
                                  "within each group, conditional on field independence within that group.")
    return tables, decision


def _transition_names(row):
    return {k.replace("w_only", "r_only").replace("_w", "_r"): v for k, v in row.items()}


def _score_maps(image, ref, geometry, fg, boundary, cfg, params):
    from .contact_refinement import refine_instances

    original = separate_instances(fg, boundary, cfg)
    refined = refine_instances(image, fg, boundary, cfg, params)
    outcomes, contacts = {}, {}
    for arm, labels in (("C", original), ("R", refined)):
        if labels.shape != ref.shape or labels.dtype.kind not in "iu" or labels.min() < 0:
            raise ValueError(f"Invalid {arm} instance raster")
        outcomes[arm] = field_counts(ref, labels, geometry)
        contacts[arm] = pair_status(ref, labels, geometry[0])
        if (sum(x for x, _ in contacts[arm]), sum(y == 2 for _, y in contacts[arm])) != (
                outcomes[arm]["merged"], outcomes[arm]["separated"]):
            raise ValueError(f"Unreconciled {arm} pair outcomes")
    return outcomes, contacts


def _load_fits(study, device):
    fits = {}
    baseline = read_json(study / "protocol.json")
    for rep in REPEATS:
        folder = study / f"n10/r{rep}/C"
        selection = read_json(folder / "selection.json")
        path = folder / "segmenter.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if ((payload["arm"], selection["arm"], selection["repeat"], selection["budget"],
             payload["seed"], payload["config"]) != ("C", "C", rep, 10, selection["seed"], baseline["config"])):
            raise ValueError(f"Wrong segmentation source in repeat {rep}")
        fits[rep] = (load_segmenter(path, device), TrainConfig(**payload["config"]), int(payload["seed"]))
    return fits


def verify_bilkent_baseline(rows, published):
    prior = [r for r in _read_rows(published) if r["arm"] == "C"]
    current = [r for r in rows if r["arm"] == "C"]
    expected = {(r["field_id"], int(r["repeat"])): r for r in prior}
    measured = {(r["field_id"], r["repeat"]): r for r in current}
    if len(prior) != len(expected) or len(current) != len(measured) or expected.keys() != measured.keys():
        raise ValueError("Released and replayed Bilkent C field inventories differ")
    for key, actual in measured.items():
        if any(str(actual[k]) != value for k, value in expected[key].items()):
            raise ValueError(f"Bilkent C baseline differs from its released field-level scores at {key}")
    return len(measured)


@torch.inference_mode()
def score_cohort(name, fields, census, load_field, fits, parameters, device, output, lock_path, role,
                 scope=None, prior=None):
    """Score a pre-locked set of fields using one forward pass for each paired comparison."""
    from .contact_refinement import probability_maps

    start = perf_counter()
    rows, pairs, changes = [], [], []
    for f in fields:
        image, ref = load_field(f)
        geometry = field_geometry(ref)
        observed = {"pairs": len(geometry[0]), "isolated": len(geometry[1]), "visible": geometry[2],
                    "nuclei": np.count_nonzero(np.unique(ref))}
        if any(int(census[f.id][k]) != n for k, n in observed.items()):
            raise ValueError(f"Reference geometry differs from the frozen census at {f.id}")
        for rep, (model, cfg, seed) in fits.items():
            meta = {"field_id": f.id, "group": f.group, "repeat": rep, "seed": seed}
            fg, boundary = probability_maps(model, image, device)
            counts, states = _score_maps(image, ref, geometry, fg, boundary, cfg, parameters)
            for arm in ARMS:
                rows.append({**meta, "arm": arm, **counts[arm]})
            change = fresh_eval.transitions(states["C"], states["R"])
            changes.append({**meta, **change})
            for (a, b), (c, c_match), (r, r_match) in zip(geometry[0], states["C"], states["R"], strict=True):
                pairs.append({"field_id": f.id, "group": f.group, "repeat": rep, "a": int(a), "b": int(b),
                              "C_merged": int(c), "R_merged": int(r), "C_matches": c_match, "R_matches": r_match})
        print(f"Scored three paired maps on {name}/{f.id}", flush=True)
    baseline = verify_bilkent_baseline(rows, prior) if prior is not None else None
    tables, decision = _paired_statistics(rows, name, scope=scope)
    pool_input = [{**r, "arm": "W" if r["arm"] == "R" else "C"} for r in rows]
    pooled = [{**r, "arm": r["arm"].replace("W", "R")} for r in fresh_eval._pooled_counts(pool_input)]
    tables.update({"fields.csv": rows, "pooled_counts.csv": pooled,
                   "group_sizes.csv": fresh_eval._coverage([r for r in rows if r["arm"] == "C" and r["repeat"] == 1]),
                   "transitions.csv": [_transition_names(r) for r in changes],
                   "transition_totals.csv": [_transition_names(r) for r in fresh_eval._transition_totals(changes)]})
    folder = output
    folder.mkdir(parents=True, exist_ok=True)
    for filename, records in tables.items():
        _write_table(folder / filename, records)
    with (folder / "pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    write_json(folder / "decision.json", decision)
    write_json(folder / "evaluation.json", {
        "cohort": name, "role": role,
        "freeze_sha256": digest(lock_path), "run_seconds": perf_counter() - start,
        "runtime": hardware(device), "fields": len(fields), "fits": len(fits),
        "paired_field_fits": len(rows) // 2, "pair_repeats": len(pairs), "released_C_rows_reproduced": baseline,
        "endpoints": "All nonborder positive-ID pairs sharing a 4-connected edge. One prediction covering "
                     "at least half of each reference defines a merge. Recovery requires distinct global "
                     "IoU >= 0.50 matches. Isolated splits use all fully visible, noncontacting references.",
        "estimand": "Equal fields within each eligible group, equal groups and three paired frozen repeats. "
                    "Pooled-count and equal-field estimates and fixed-group field bootstrap are sensitivities.",
    })
    return output


@torch.inference_mode()
def evaluate(args):
    lock_path = args.out / "freeze.json"
    if not lock_path.is_file():
        raise ValueError("Freeze both cohorts, calibration and scoring inputs before prediction")
    snapshot, inventory = _input_snapshot(args)
    if read_json(lock_path) != snapshot:
        raise ValueError("Current evaluation inputs differ from the pre-scoring freeze")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    fits = _load_fits(args.study, args.device)
    for name in (("external", "bilkent") if args.dataset == "both" else (args.dataset,)):
        fields, census = inventory[name]
        score_cohort(name, fields, census, _dataset(name).load_field, fits, snapshot["parameters"], args.device,
                     args.out / name, lock_path, "primary" if name == "external" else "retrospective secondary",
                     prior=args.prior_bilkent if name == "bilkent" else None)
    return args.out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "evaluate"))
    parser.add_argument("--out", type=Path, default=Path("results/contact_refinement"))
    parser.add_argument("--study", type=Path, default=Path("results/contrast_study_long"))
    parser.add_argument("--calibration", type=Path, default=Path("results/contact_refinement/calibration.json"))
    parser.add_argument("--protocol", type=Path, default=Path("research/contact_refinement_protocol.md"))
    parser.add_argument("--external", type=Path, default=Path("data/refinement"))
    parser.add_argument("--external-cohort", type=Path, default=Path("results/contact_refinement/cohort"))
    parser.add_argument("--bilkent", type=Path, default=Path("data/fresh"))
    parser.add_argument("--bilkent-cohort", type=Path, default=Path("results/weak_transfer/cohort"))
    parser.add_argument("--prior-bilkent", type=Path, default=Path("results/fresh_comparison/fields.csv"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dataset", choices=("external", "bilkent", "both"), default="both")
    args = parser.parse_args()
    print(freeze(args) if args.phase == "freeze" else evaluate(args))


if __name__ == "__main__":
    main()
