"""Freeze and score both postprocessors on every officially labeled field in one BBBC038 stage."""

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from nuclei.contact_refinement import probability_maps, refine_instances
from nuclei.fresh_eval import transitions
from nuclei.kromp_eval import field_counts, field_geometry
from nuclei.kromp_transitions import pair_status
from nuclei.metrics import instance_overlaps
from nuclei.refinement_eval import PAIR_COLUMNS, _load_fits, _transition_names
from nuclei.study import digest, hardware, lock_record, read_json, write_json
from nuclei.training import separate_instances


ISOLATED_COLUMNS = ("field_id", "group", "repeat", "reference_id", "C_split", "R_split")


def _pixel_hash(array, dtype):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()


def _write(path, records, columns=None):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns if columns is not None else list(records[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def _group(f):
    return getattr(f, "group", None) or getattr(f, "source_project", None) or "unmapped"


def _official_counts(solution, stage):
    counts = Counter()
    usage = "Public" if stage == "stage1" else "Private"
    with solution.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["Usage"] == "Ignored":
                continue
            if row["Usage"] != usage or not row["EncodedPixels"].strip():
                raise ValueError(f"Unexpected {stage} solution row for {row['ImageId']}")
            counts[row["ImageId"]] += 1
    return counts


def _freeze_inputs(args):
    from research import bbbc038_provenance as source

    original = read_json(args.primary / "freeze.json")
    calibration = read_json(args.primary / "calibration.json")
    if (original["calibration_sha256"] != digest(args.primary / "calibration.json")
            or original["parameters"] != calibration["parameters"]
            or original["study_sha256"] != digest(args.study / "frozen.json")
            or original["training_protocol_sha256"] != digest(args.study / "protocol.json")):
        raise ValueError("Calibration and original source models must match the published primary freeze")
    for key, checksum in original["source_fit_sha256"].items():
        if digest(args.study / key) != checksum:
            raise ValueError(f"Changed C fit at {key}")
    package = Path(field_counts.__code__.co_filename).parent
    for name, checksum in original["source_sha256"].items():
        if digest(package / name) != checksum:
            raise ValueError(f"Changed primary implementation at {name}")
    fields = sorted(source.read_manifest(args.data), key=lambda f: f.id)
    if (not fields or len({f.id for f in fields}) != len(fields) or
            any(f.split != "test" or f.stage != args.stage for f in fields)):
        raise ValueError("Expected a unique official test field roster")
    archive_name, solution_name, _, expected_size = source.FILES[args.stage]
    archive_hash = digest(args.solution.parent / archive_name)
    solution_hash = digest(args.solution)
    if archive_hash != source.ARCHIVES[archive_name] or solution_hash != source.ARCHIVES[solution_name]:
        raise ValueError(f"Official image archive or solution changed for {args.stage}")
    official = _official_counts(args.solution, args.stage)
    if len(fields) != expected_size or {f.id for f in fields} != official.keys():
        raise ValueError(f"{args.stage} requires all {expected_size} unique nonignored solution IDs")
    manifest_hash = digest(args.data / "manifest.csv")
    cohort = read_json(args.provenance / "cohort.json")
    if (cohort["stage"] != args.stage or cohort["manifest_sha256"] != manifest_hash
            or manifest_hash != digest(args.provenance / "manifest.csv")
            or cohort["fields_csv_sha256"] != digest(args.provenance / "fields.csv")):
        raise ValueError("Source evidence and loaded image roster disagree")
    originals = {}
    for f in fields:
        if (digest(f.image), digest(f.mask)) != (f.image_sha256, f.mask_sha256):
            raise ValueError(f"Changed stage input at {f.id}")
        originals[f.id] = {"image_sha256": f.image_sha256, "mask_sha256": f.mask_sha256, "group": _group(f),
                           "official_rle_rows": official[f.id]}
    design = {"stage": args.stage, "field_inputs": originals, "roster_size": len(fields),
              "roster_rule": "Every official field in this stage with released nonempty instance RLE. "
                             "Per-field scores precede any subset or source-group statistical analysis.",
              "primary_freeze_sha256": digest(args.primary / "freeze.json"),
              "data_source_sha256": digest(Path(source.__file__)), "evaluation_source_sha256": digest(Path(__file__)),
              "source_manifest_sha256": manifest_hash,
              "native_manifest_sha256": digest(args.data / "native_fields.csv"),
              "native_census_sha256": digest(args.data / "native_stats.csv"),
              "official_image_archive_sha256": archive_hash, "official_solution_sha256": solution_hash,
              "source_cohort_sha256": digest(args.provenance / "cohort.json"),
              "study_protocol_sha256": hashlib.sha256(args.protocol.read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
              "parameters": calibration["parameters"], "source_fit_sha256": original["source_fit_sha256"],
              "calibration_sha256": original["calibration_sha256"], "device": original["device"],
              "fixed_repeats": original["fixed_repeats"], "bootstrap_draws": original["bootstrap_draws"],
              "bootstrap_seed": original["bootstrap_seed"],
              "processing": "Native resolution, source loader grayscale conversion and BBBC039 normalization, "
                            "same original C probability maps for both decoders, unchanged thresholds and parameters."}
    return design, fields


def _records(ref, geometry, predictions, meta):
    """Record field outcomes, individual contact fates, and every eligible isolated nucleus."""
    outcomes, state, split = [], {}, {}
    isolated = geometry[1]
    for arm in ("C", "R"):
        labels = predictions[arm]
        if labels.shape != ref.shape or labels.dtype.kind not in "ui" or labels.min() < 0:
            raise ValueError(f"Invalid {arm} output")
        counts = field_counts(ref, labels, geometry)
        state[arm] = pair_status(ref, labels, geometry[0])
        split[arm] = set(int(x) for x in instance_overlaps(ref, labels).errors()[1])
        if (sum(m for m, _ in state[arm]), sum(n == 2 for _, n in state[arm]),
                sum(n in split[arm] for n in isolated)) != (
                    counts["merged"], counts["separated"], counts["isolated_split"]):
            raise ValueError(f"Instance accounting mismatch at {meta['field_id']}/{arm}")
        outcomes.append({**meta, "arm": arm, **counts, "prediction_labels_sha256": _pixel_hash(labels, "<i4")})
    common = {k: meta[k] for k in ("field_id", "group", "repeat")}
    pair_rows = [{**common, "a": int(a), "b": int(b), "C_merged": int(cm), "R_merged": int(rm),
                  "C_matches": cn, "R_matches": rn}
                 for (a, b), (cm, cn), (rm, rn) in zip(geometry[0], state["C"], state["R"], strict=True)]
    isolated_rows = [{**common, "reference_id": int(n), "C_split": int(n in split["C"]),
                      "R_split": int(n in split["R"])} for n in isolated]
    return outcomes, pair_rows, isolated_rows, {**meta, **_transition_names(transitions(state["C"], state["R"]))}


@torch.inference_mode()
def run(args):
    from research import bbbc038_provenance as source

    design, fields = _freeze_inputs(args)
    lock_path = args.out / "freeze.json"
    if args.phase == "freeze":
        lock_record(lock_path, design)
        return lock_path
    if not lock_path.is_file() or read_json(lock_path) != design:
        raise ValueError("Freeze this stage's complete labeled roster and source/model inputs before scoring")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = design["device"]
    models = _load_fits(args.study, device)
    all_fields, all_pairs, all_isolated, all_transitions, census = [], [], [], [], []
    start = perf_counter()
    for f in fields:
        image, ref = source.load_field(f)
        if image.shape != ref.shape or image.ndim != 2 or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError(f"Invalid normalized grayscale input at {f.id}")
        geometry = field_geometry(ref)
        objects = int(np.count_nonzero(np.unique(ref)))
        if objects != design["field_inputs"][f.id]["official_rle_rows"]:
            raise ValueError(f"Decoded object count differs from official nonignored solution rows at {f.id}")
        common = {"field_id": f.id, "group": _group(f)}
        census.append({**common, "height": ref.shape[0], "width": ref.shape[1], "nuclei": objects,
                       "visible": geometry[2], "pairs": len(geometry[0]), "isolated": len(geometry[1]),
                       "input_pixels_sha256": _pixel_hash(image, "<f4"), "reference_labels_sha256": _pixel_hash(ref, "<i4")})
        for rep, (model, cfg, seed) in models.items():
            fg, boundary = probability_maps(model, image, device)
            predictions = {"C": separate_instances(fg, boundary, cfg),
                           "R": refine_instances(image, fg, boundary, cfg, design["parameters"])}
            results, pairs, isolated, changes = _records(ref, geometry, predictions, {**common, "seed": seed, "repeat": rep})
            all_fields.extend(results)
            all_pairs.extend(pairs)
            all_isolated.extend(isolated)
            all_transitions.append(changes)
    tables = {"fields.csv": (all_fields, None), "census.csv": (census, None),
              "transitions.csv": (all_transitions, None), "pairs.csv": (all_pairs, PAIR_COLUMNS),
              "isolated.csv": (all_isolated, ISOLATED_COLUMNS)}
    for name, (records, columns) in tables.items():
        _write(args.out / name, records, columns)
    write_json(args.out / "evaluation.json", {
        "stage": args.stage, "scope": "Complete labeled roster. Eligibility and statistical units are reviewed separately.",
        "freeze_sha256": digest(lock_path), "output_sha256": {name: digest(args.out / name) for name in tables},
        "fields": len(fields), "paired_fits": len(all_transitions), "pair_repeats": len(all_pairs),
        "isolated_repeats": len(all_isolated), "runtime": hardware(device), "elapsed_seconds": perf_counter() - start,
        "pixel_hash": "SHA-256 of row-major native field pixels, little-endian float32 for image; int32 for labels.",
    })
    return args.out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "evaluate"))
    cli.add_argument("--stage", choices=("stage1", "stage2"), default="stage1")
    cli.add_argument("--data", type=Path)
    cli.add_argument("--solution", type=Path)
    cli.add_argument("--provenance", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--primary", type=Path, default=Path("results/contact_refinement"))
    cli.add_argument("--study", type=Path, default=Path("results/contrast_study_long"))
    cli.add_argument("--protocol", type=Path, default=Path("research/bbbc038_protocol.md"))
    args = cli.parse_args()
    stage_path = Path() if args.stage == "stage1" else Path("stage2")
    suffix = "" if args.stage == "stage1" else "_stage2"
    args.data = args.data or Path("data/external/bbbc038") / stage_path
    archives = (args.data if args.stage == "stage1" else args.data.parent) / "archives"
    args.solution = args.solution or archives / ("stage1_solution.csv" if args.stage == "stage1" else "stage2_solution_final.csv")
    args.provenance = args.provenance or Path("results/bbbc038_provenance") / stage_path
    args.out = args.out or (args.primary / "bbbc038" / ("all_labeled" + suffix))
    print(run(args))


if __name__ == "__main__":
    main()
