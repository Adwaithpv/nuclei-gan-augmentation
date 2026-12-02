"""Calibrate the frozen boundary-GAN postprocessor on Bilkent's labeled training split."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from .contact_refinement import _variants, candidates, probability_maps
from .fresh_data import load_field, read_manifest
from .kromp_eval import ENDPOINTS, _write_table, field_counts, field_geometry
from .study import digest, lock_record, read_json
from .training import TrainConfig, load_segmenter, separate_instances


def _evaluate(item, grid):
    field, repeat, image, truth, geometry, foreground, boundary, config = item
    predictions = _variants(image, foreground, boundary, config, grid)
    baseline = separate_instances(foreground, boundary, config)
    rows = []
    for i, result in enumerate(_prepend(baseline, predictions)):
        counts = field_counts(truth, result, geometry)
        rows.append({"candidate": i - 1, "field_id": field, "repeat": repeat, **counts})
    return rows


def _prepend(baseline, predictions):
    yield baseline
    for _, labels in predictions:
        yield labels


def _average(rows):
    # Each eligible field appears once per repeat; all fits use the exact same fields.
    return {name: float(np.mean([r[a] / r[b] for r in rows if r[b]]))
            for name, (a, b) in ENDPOINTS.items()}


def summarize(rows, grid):
    groups = defaultdict(list)
    for row in rows:
        groups[row["candidate"]].append(row)
    ref = _average(groups.pop(-1))
    decisions = []
    for i, group in sorted(groups.items()):
        rates = _average(group)
        gains = (ref["merge_rate"] - rates["merge_rate"], rates["separation_rate"] - ref["separation_rate"],
                 ref["isolated_split_rate"] - rates["isolated_split_rate"])
        decisions.append({"candidate": i, **grid[i], **rates, "merge_reduction": gains[0],
                          "recovery_gain": gains[1], "split_reduction": gains[2],
                          "meets_joint_rule": gains[0] > 0 and gains[1] > 0 and gains[2] >= 0})
    def rank(r):
        return (r["meets_joint_rule"], min(r["merge_reduction"], r["recovery_gain"]),
                r["split_reduction"], r["instance_f1"], -r["candidate"])
    return max(decisions, key=rank), ref, decisions


def run(data, study, out, device, workers):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    grid = candidates()
    frozen = read_json(study / "frozen.json")
    if frozen["protocol_sha256"] != digest(study / "protocol.json"):
        raise ValueError("Long-schedule comparator lock differs")
    fields = sorted((f for f in read_manifest(data) if f.split == "train"), key=lambda f: f.id)
    if len(fields) != 25 or len(set(f.id for f in fields)) != 25:
        raise ValueError("Expected the 25 unique published Bilkent training fields")
    files = {}
    jobs = []
    weights = []
    checkpoints = {}
    for repeat in (1, 2, 3):
        key = f"n10/r{repeat}/C/segmenter.pt"
        checkpoints[key] = digest(study / key)
        if frozen["sha256"][key] != checkpoints[key]:
            raise ValueError(f"Comparator hash differs for {key}")
        saved = torch.load(study / key, map_location="cpu", weights_only=True)
        if saved["arm"] != "C" or saved["seed"] != 3970 + repeat:
            raise ValueError(f"Unexpected fit identity in {key}")
        weights.append((repeat, load_segmenter(study / key, device), TrainConfig(**saved["config"])))
    for field in fields:
        if digest(field.image) != field.image_sha256 or digest(field.mask) != field.mask_sha256:
            raise ValueError(f"Development data changed for {field.id}")
        files[field.id] = {"image": field.image_sha256, "mask": field.mask_sha256}
    protocol = {
        "version": 1, "dataset": "Bilkent NucleusSegData Extended", "partition": "TrainingSet only",
        "development_fields": files, "original_frozen_sha256": digest(study / "frozen.json"),
        "checkpoint_sha256": checkpoints, "candidates": grid,
        "selection": "First favor strict reduction in merges, strict increase in separation, and nonincreasing isolated splits versus original C. Then maximize the lesser of merge reduction and separation increase, then split reduction, field-mean instance F1 and earliest grid index.",
        "weighting": "Each eligible training field and each fixed source fit has equal weight. Leave-one-field-out calibration repeats the identical parameter selection using the remaining 24 fields.",
        "implementation_sha256": {p: digest(Path(__file__).with_name(p)) for p in
                                  ("contact_refinement.py", "calibrate_refinement.py", "fresh_data.py", "kromp_eval.py", "metrics.py", "training.py")},
    }
    lock_record(out / "calibration_protocol.json", protocol)
    print("Computing native maps on 25 labeled development fields", flush=True)
    for field in fields:
        image, truth = load_field(field)
        geometry = field_geometry(truth)
        for repeat, model, cfg in weights:
            fg, boundary = probability_maps(model, image, device)
            jobs.append((field.id, repeat, image, truth, geometry, fg, boundary, cfg))
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, values in enumerate(pool.map(lambda data: _evaluate(data, grid), jobs), 1):
            rows.extend(values)
            if i % 15 == 0:
                print(f"Scored {i}/{len(jobs)} development field/fit maps", flush=True)
    chosen, baseline, results = summarize(rows, grid)
    loo = []
    selected_rows = []
    for f in fields:
        best, _, _ = summarize([r for r in rows if r["field_id"] != f.id], grid)
        evaluation = [r for r in rows if r["field_id"] == f.id and r["candidate"] == best["candidate"]]
        loo.append({"field_id": f.id, "candidate": best["candidate"], **grid[best["candidate"]]})
        selected_rows.extend(evaluation)
    _write_table(out / "calibration_fields.csv", rows)
    _write_table(out / "calibration_candidates.csv", results)
    _write_table(out / "calibration_crossfit.csv", loo)
    lock_record(out / "calibration.json", {
        "parameters": grid[chosen["candidate"]], "chosen": chosen, "baseline": baseline, "crossfit": _average(selected_rows),
        "checkpoint_sha256": checkpoints, "segmentation_config": asdict(weights[0][2]),
        "protocol_sha256": digest(out / "calibration_protocol.json"),
        "records_sha256": {f: digest(out / f) for f in ("calibration_fields.csv", "calibration_candidates.csv", "calibration_crossfit.csv")},
        "torch": str(torch.__version__), "map_device": device, "fields": len(fields), "repeats": len(weights),
        "candidate_count": len(grid), "split": "training", "heldout_fields_scored": 0,
    })
    print(f"Frozen candidate {chosen['candidate']} in {out}", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/fresh"))
    cli.add_argument("--study", type=Path, default=Path("results/contrast_study_long"))
    cli.add_argument("--out", type=Path, default=Path("results/contact_refinement"))
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out / ".training.lock"), timeout=0):
        run(args.data, args.study, args.out, args.device, args.workers)


if __name__ == "__main__":
    main()
