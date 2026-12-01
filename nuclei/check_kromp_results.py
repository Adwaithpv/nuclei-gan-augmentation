"""Independent audit of both frozen Kromp comparisons, including a pixel-count replay."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from math import isclose
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .kromp_data import ARCHIVE_SHA256, load_field, read_manifest
from .study import write_json


ARMS = ("B", "C", "S", "M")
REPEATS = (1, 2, 3)
ENDPOINTS = {"merge_rate": ("merged", "pairs"), "separation_rate": ("separated", "pairs"),
             "count_mae": ("count_abs_error", "one"), "isolated_split_rate": ("isolated_split", "isolated"),
             "instance_f1": ("twice_tp", "true_plus_pred")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    path = Path(path)
    # The study lock defines JSON digests over UTF-8 text with canonical LF.
    # Archives, code, CSVs, images and model checkpoints are all hashed as raw bytes.
    if path.suffix == ".json":
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_number(actual, expected, where):
    if expected is None:
        require(actual in (None, ""), f"Expected undefined value at {where}")
    else:
        require(actual not in (None, "") and isclose(float(actual), expected, abs_tol=1e-12, rel_tol=1e-12),
                f"Mismatch at {where}: stored {actual}, computed {expected}")


def source_inventory(root, overlap):
    """Compare extracted files and split labels directly with the original repository ZIP."""
    archive = root / "archives" / "dataset.zip"
    inventory = read_manifest(root)
    provenance = read_json(root / "provenance.json")
    require(sha(archive) == provenance["archive_sha256"] == ARCHIVE_SHA256, "Kromp archive hash mismatch")
    require(sha(root / "manifest.csv") == provenance["manifest_sha256"], "Kromp manifest hash mismatch")
    with ZipFile(archive) as z:
        info = z.read("image_description.csv").decode("utf-8-sig")
        official = {r["Image_Name"]: r for r in csv.DictReader(io.StringIO(info), delimiter=";")}
        require(len(inventory) == 79 and set(official) == {f.id for f in inventory}, "Kromp field inventory")
        for field in inventory:
            row = official[field.id]
            require((field.split, field.diagnosis, field.preparation) ==
                    (row["Train-/Testset split"], row["Diagnosis"], row["Preparation"]), f"Metadata at {field.id}")
            tissue = row["Preparation"] == "tissue section"
            require(bool(field.group) == tissue and (not tissue or row["Diagnosis"] in field.group),
                    f"Specimen identifier unsupported for {field.id}")
            for path, folder, expected in ((field.image, "rawimages", field.image_sha256),
                                           (field.mask, "groundtruth", field.mask_sha256)):
                member = f"{folder}/{field.id}.tif"
                require(path == root / member and hashlib.sha256(z.read(member)).hexdigest() == expected == sha(path),
                        f"TIFF provenance at {member}")
    require(Counter(f.split for f in inventory) == {"train": 42, "test": 37}, "Official Kromp partition")
    screen = read_json(overlap / "overlap.json")
    require(screen["compared_pairs"]["cross_dataset"] == 200 * 79 and
            screen["compared_pairs"]["kromp_cross_split"] == 42 * 37 and
            screen["flagged_pairs"] == len(rows(overlap / "flags.csv")), "Overlap screen coverage")
    return {f.id: f for f in inventory if f.split == "test"}


def check_training(study, schedule, bbbc, base):
    lock = read_json(study / "frozen.json")
    protocol = read_json(study / "protocol.json")
    require(sha(study / "protocol.json") == lock["protocol_sha256"] and protocol["schedule"] == schedule,
            "Training protocol hash or schedule mismatch")
    require(sha(base / "study.json") == protocol["base_study"], "Original BBBC039 study differs")
    for name, checksum in protocol["source_sha256"].items():
        require(sha(Path(__file__).with_name(name)) == checksum, f"Training code differs at {name}")
    config = protocol["config"]
    n_render, n_segment = (800, 1000) if schedule == "long" else (160, 200)
    require((protocol["budget"], protocol["arms"], protocol["repeats"], protocol["device"],
             config["renderer_steps"], config["segmenter_steps"], config["validate_every"]) ==
            (10, list(ARMS), list(REPEATS), "cuda", n_render, n_segment, n_segment // 2), "Unexpected training matrix")
    support = rows(bbbc / "manifest.csv")
    fixed = rows(Path(__file__).with_name("bbbc039_splits.csv"))
    require([(r["id"], r["split"]) for r in support] == [(r["id"], r["split"]) for r in fixed],
            "BBBC039 split disagrees with published split")
    allowed = sorted(r["id"] for r in fixed if r["split"] == "train")
    val = [r["id"] for r in fixed if r["split"] == "validation"]
    verified = {}
    for rep in REPEATS:
        seed = 3970 + rep
        ids = [allowed[i] for i in np.random.default_rng(seed).permutation(len(allowed))[:10]]
        baseline = read_json(base / "main" / "n10" / f"r{rep}" / "A" / "selection.json")
        require(ids == baseline["train_ids"] and val == baseline["validation_ids"], "Original training access differs")
        for arm in ARMS:
            prefix = f"n10/r{rep}/{arm}"
            for name in ("selection.json", "segmenter.pt", "renderer.pt", "training.json"):
                key = f"{prefix}/{name}"
                verified[key] = sha(study / key)
                require(verified[key] == lock["sha256"][key], f"Training checksum at {key}")
            choice = read_json(study / prefix / "selection.json")
            training = read_json(study / prefix / "training.json")
            require((choice["seed"], choice["arm"], choice["schedule"], choice["train_ids"], choice["validation_ids"])
                    == (seed, arm, schedule, ids, val), f"Label access or identity at {prefix}")
            for name in ("segmenter.pt", "renderer.pt"):
                require(training["checkpoint_sha256"][name] == verified[f"{prefix}/{name}"], f"Saved {prefix}/{name}")
            h = training["validation_history"]
            require([x["step"] for x in h] == [n_segment // 2, n_segment] and
                    training["best_step"] == max(h, key=lambda x: x["instance_f1"])["step"], f"Checkpoint choice {prefix}")
            require((training["device"], training["renderer_steps"], training["segmenter_steps"],
                     training["synthetic_presentations"], training["real_presentations"]) ==
                    ("cuda", n_render, n_segment, n_segment, n_segment), f"Training budget {prefix}")
    require(set(verified) == set(lock["sha256"]), "Unexpected files in training lock")
    return {k: v for k, v in verified.items() if k.endswith("segmenter.pt")}


def direct_merge_counts(reference, prediction):
    """Dilate each complete reference separately and count shared predicted IDs by pixel."""
    frame_ids = set(np.concatenate([reference[0], reference[-1], reference[:, 0], reference[:, -1]]))
    pairs, majority = set(), {}
    for ident, box in enumerate(ndi.find_objects(reference), start=1):
        if box is None or ident in frame_ids:
            continue
        padded = tuple(slice(max(0, a.start - 1), min(b, a.stop + 1)) for a, b in zip(box, reference.shape))
        labels = reference[padded]
        obj = labels == ident
        neighbors = set(np.unique(labels[ndi.binary_dilation(obj) & ~obj]))
        pairs.update((ident, int(other)) for other in neighbors if other > ident and other not in frame_ids)
        counts = Counter(prediction[padded][obj].tolist())
        pixels = int(obj.sum())
        majority[ident] = {p for p, n in counts.items() if p and 2 * n >= pixels}
    return len(pairs), sum(bool(majority[a] & majority[b]) for a, b in pairs)


def raw_panel(path, fields):
    obs = {}
    geometry = {}
    for r in rows(path):
        f, rep, arm = r["field_id"], int(r["repeat"]), r["arm"]
        require(f in fields and rep in REPEATS and arm in ARMS and int(r["seed"]) == 3970 + rep, f"Unexpected fit {f}")
        field = fields[f]
        group = ("specimen / " + field.group if field.group else "proxy / " + field.diagnosis + " / " + field.preparation)
        require(r["group"] == group and (r["diagnosis"], r["preparation"]) == (field.diagnosis, field.preparation),
                f"Undocumented cohort group for {f}")
        key = (arm, rep, f)
        require(key not in obs, f"Duplicate evaluation row {key}")
        x = {k: int(r[k]) for k in ("pairs", "merged", "separated", "one_matched", "neither_matched",
                                     "visible", "isolated", "isolated_split", "n_true", "n_pred", "tp",
                                     "twice_tp", "true_plus_pred", "count_abs_error", "one")}
        require(min(x.values()) >= 0 and x["merged"] <= x["pairs"] and x["isolated_split"] <= x["isolated"] and
                x["isolated"] <= x["visible"] <= x["n_true"] and x["tp"] <= min(x["n_true"], x["n_pred"]) and
                x["separated"] + x["one_matched"] + x["neither_matched"] == x["pairs"] and
                x["count_abs_error"] == abs(x["n_true"] - x["n_pred"]) and x["one"] == 1 and
                x["twice_tp"] == 2 * x["tp"] and x["true_plus_pred"] == x["n_true"] + x["n_pred"], f"Raw counts {key}")
        ref = tuple(x[k] for k in ("pairs", "visible", "isolated", "n_true"))
        require(geometry.setdefault(f, ref) == ref, f"Field denominators differ for {f}")
        obs[key] = dict(x, group=group)
    require(set(obs) == {(a, r, f) for a in ARMS for r in REPEATS for f in fields}, "Incomplete evaluation panel")
    return obs


def recompute(obs, metric, arm, repeats=REPEATS):
    """Field → source group → repeat arithmetic; pooled sensitivity uses raw totals per fit."""
    top, bottom = ENDPOINTS[metric]
    grouped = defaultdict(list)
    all_rates = []
    pooled = []
    for rep in repeats:
        group_fields = defaultdict(list)
        numer, denom = 0, 0
        for (a, r, _), values in obs.items():
            if (a, r) != (arm, rep):
                continue
            n, d = values[top], values[bottom]
            numer += n
            denom += d
            if d or metric == "instance_f1":
                value = n / d if d else 1.0
                all_rates.append(value)
                group_fields[values["group"]].append(value)
        for group, values in group_fields.items():
            grouped[group].append(fmean(values))
        if denom or metric == "instance_f1":
            pooled.append(numer / denom if denom else 1.0)
    return ({key: fmean(vals) for key, vals in grouped.items()},
            fmean(all_rates) if all_rates else None, fmean(pooled) if pooled else None)


def verify_tables(dest, obs):
    checked, effects = 0, {}
    sheet = rows(dest / "summary.csv") + rows(dest / "paired.csv")
    profiles = {(metric, a): recompute(obs, metric, a) for metric in ENDPOINTS for a in ARMS}
    expected = {(m, a, "") for m in ENDPOINTS for a in ARMS} | {(m, "M", a) for m in ENDPOINTS for a in "BCS"}
    require(len(sheet) == len(expected) and {(r["metric"], r["arm"], r["comparator"]) for r in sheet} == expected,
            "Missing or duplicated endpoint table rows")
    for r in sheet:
        metric, arm, comp = r["metric"], r["arm"], r["comparator"]
        groups, equal_fields, pooled = profiles[metric, arm]
        if comp:
            other, other_fields, other_pooled = profiles[metric, comp]
            require(groups.keys() == other.keys(), "Different eligibility by arm")
            groups = {k: v - other[k] for k, v in groups.items()}
            if groups:
                equal_fields -= other_fields
                pooled -= other_pooled
        reason = f"{r['metric']} {arm}-{comp}"
        values = np.array([groups[k] for k in sorted(groups)])
        effect = fmean(values) if len(values) else None
        for name, value in (("estimate", effect), ("equal_field", equal_fields), ("pooled", pooled),
                            ("eligible_groups", len(groups))):
            check_number(r[name], value, f"{reason}/{name}")
        example_rows = [v for (a, rep, _), v in obs.items() if a == arm and rep == 1]
        denom = ENDPOINTS[metric][1]
        for k, v in (("fields", len(example_rows)), ("groups", len({v["group"] for v in example_rows})),
                     ("repeats", len(REPEATS)),
                     ("eligible_fields", sum(v[denom] > 0 or metric == "instance_f1" for v in example_rows))):
            check_number(r[k], v, f"{reason}/{k}")
        if len(values) > 1:
            # Reproduce percentile draws over the published sorted group order, independent of table builder.
            draws = np.random.default_rng(2713).choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
            leave_out = [fmean(np.delete(values, i)) for i in range(len(values))]
            limits = {"lo95": np.percentile(draws, 2.5), "hi95": np.percentile(draws, 97.5),
                      "loo_min": min(leave_out), "loo_max": max(leave_out)}
            if comp and metric == "merge_rate":
                limits.update(lo98333=np.percentile(draws, 2.5/3), hi98333=np.percentile(draws, 100-2.5/3))
            for k in ("lo95", "hi95", "loo_min", "loo_max", "lo98333", "hi98333"):
                check_number(r[k], limits.get(k), f"{reason}/{k}")
        else:
            for k in ("lo95", "hi95", "loo_min", "loo_max", "lo98333", "hi98333"):
                check_number(r[k], None, f"{reason}/{k}")
        checked += 1
        if metric == "merge_rate":
            effects[arm + ("-" + comp if comp else "")] = {
                "group_weighted": effect, "pair_pooled": pooled,
                "direction": ("equal" if effect == 0 else "fewer merges for M" if effect < 0 else "more merges for M")
                if comp and effect is not None else None,
            }
    return {"table_rows_checked": checked, "merge_rate": effects}


def check_directions(dest, panel):
    """Verify report signs separately for each fitted repeat and source-level summary."""
    for table in ("seeds.csv", "groups.csv"):
        original = rows(dest / table)
        ref_groups = {v["group"] for v in panel.values()}
        merge_contrasts = [row for row in original if row["metric"] == "merge_rate" and row["comparator"]]
        expected = {(comp, str(rep), "") for comp in "BCS" for rep in REPEATS}
        if table == "groups.csv":
            expected = {(comp, rep, g) for comp in "BCS" for rep in ("1", "2", "3", "mean") for g in ref_groups}
        keys = {(row["comparator"], row["repeat"], row.get("group", "")) for row in merge_contrasts}
        require(len(merge_contrasts) == len(expected) and keys == expected, f"Missing direction strata in {table}")
        for row in merge_contrasts:
            reps = REPEATS if row["repeat"] == "mean" else [int(row["repeat"])]
            left = recompute(panel, "merge_rate", "M", reps)[0]
            right = recompute(panel, "merge_rate", row["comparator"], reps)[0]
            groups = [row["group"]] if "group" in row else list(left)
            values = [left[group] - right[group] for group in groups if group in left]
            delta = fmean(values) if values else None
            check_number(row["estimate"], delta, table)
            delta = float(row["estimate"]) if delta is not None else None
            direction = "" if delta is None else ("M lower" if delta < 0 else "M higher" if delta > 0 else "equal")
            require(row["direction"] == direction, f"Direction disagreement at {table}, {row}")


def check_coverage_and_oracle(dest, panel, fields):
    baseline = {f: panel["B", 1, f] for f in fields}
    group_rows = rows(dest / "group_sizes.csv")
    groups = {row["group"] for row in baseline.values()}
    require(len(group_rows) == len(groups) and {r["group"] for r in group_rows} == groups, "Source-group coverage")
    for r in group_rows:
        members = [v for v in baseline.values() if v["group"] == r["group"]]
        totals = {k: sum(v[k] for v in members) for k in ("pairs", "visible", "isolated", "n_true")}
        totals.update(fields=len(members), fields_with_pairs=sum(v["pairs"] > 0 for v in members),
                      fields_with_isolated=sum(v["isolated"] > 0 for v in members))
        for key, value in totals.items():
            check_number(r[key], value, f"group_sizes/{r['group']}/{key}")
    oracle = rows(dest / "oracle_fields.csv")
    require(len(oracle) == len(fields) and {v["field_id"] for v in oracle} == fields.keys(), "Oracle coverage")
    clean = {}
    for row in oracle:
        field = row["field_id"]
        for key in ("group", "pairs", "visible", "isolated", "n_true"):
            require(str(baseline[field][key]) == row[key], f"Oracle baseline mismatch for {field}")
        clean["oracle", 1, field] = {**{k: int(row[k]) for pair in ENDPOINTS.values() for k in pair},
                                      "group": row["group"]}
    for row in rows(dest / "oracle_summary.csv"):
        groups, field_est, pooled = recompute(clean, row["metric"], "oracle", repeats=[1])
        for key, estimate in (("estimate", fmean(groups.values()) if groups else None), ("equal_field", field_est),
                              ("pooled", pooled), ("eligible_groups", len(groups))):
            check_number(row[key], estimate, f"oracle_summary/{row['metric']}/{key}")


def pixel_replay(study, fields, obs, device):
    import torch
    from .training import TrainConfig, load_segmenter, predict_instances

    # A zero-pair field cannot check a merge decision. Order the eligible fields
    # by dimensions and filename, independently of any predicted outcomes.
    sizes = []
    for f in fields.values():
        with Image.open(f.image) as im:
            sizes.append((im.width * im.height, f.id))
    for _, ident in sorted(sizes):
        field = fields[ident]
        image, ref = load_field(field)
        pairs, _ = direct_merge_counts(ref, np.zeros_like(ref))
        if pairs:
            break
    else:
        raise ValueError("No complete touching pair available for pixel replay")
    cfg = TrainConfig(**read_json(study / "protocol.json")["config"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    results = {}
    for arm in ARMS:
        model = load_segmenter(study / f"n10/r1/{arm}/segmenter.pt", device)
        predicted = predict_instances(model, image, cfg, device)
        pairs, merged = direct_merge_counts(ref, predicted)
        row = obs[arm, 1, field.id]
        require((pairs, merged) == (row["pairs"], row["merged"]), f"Independent pixel counts at {field.id}, arm {arm}")
        results[arm] = {"eligible": pairs, "merged": merged}
    return {"field_id": field.id, "repeat": 1, "device": device, "counts": results,
            "selection": "Smallest image area with an eligible complete pair; resolve ties by field ID."}


def run(data, bbbc, base, compact, long, output):
    fields = source_inventory(data, output / "cohort")
    report = {"cohort_fields": 79, "test_fields": len(fields), "schedules": {}}
    previous_ref = None
    for schedule, study in (("long", long), ("compact", compact)):
        dest = output / schedule
        hashes = check_training(study, schedule, bbbc, base)
        metadata = read_json(dest / "evaluation.json")
        require(metadata["segmenter_sha256"] == hashes and metadata["source_frozen_sha256"] == sha(study / "frozen.json")
                and metadata["data_manifest_sha256"] == sha(data / "manifest.csv")
                and metadata["data_provenance_sha256"] == sha(data / "provenance.json"), "Evaluation provenance mismatch")
        require(metadata["analysis_source_sha256"] == sha(Path(__file__).with_name("kromp_eval.py"))
                and metadata["data_loader_sha256"] == sha(Path(__file__).with_name("kromp_data.py")),
                "External evaluation code differs from the version recorded at scoring")
        require((metadata["bootstrap_seed"], metadata["bootstrap_draws"], metadata["fields"], metadata["checkpoints"]) ==
                (2713, 10000, len(fields), len(hashes)), "External evaluation matrix or bootstrap settings differ")
        panel = raw_panel(dest / "fields.csv", fields)
        ref = {f: tuple(panel["M", 1, f][k] for k in ("pairs", "visible", "isolated", "n_true")) for f in fields}
        if previous_ref is not None:
            require(ref == previous_ref, "Schedules used different reference geometry")
        previous_ref = ref
        results = verify_tables(dest, panel)
        check_directions(dest, panel)
        check_coverage_and_oracle(dest, panel, fields)
        results.update(fits=len(hashes), field_fit_rows=len(panel), fields_csv_sha256=sha(dest / "fields.csv"))
        results["verified_segmenter_sha256"] = hashes
        report["schedules"][schedule] = results
        if schedule == "long":
            report["pixel_replay"] = pixel_replay(study, fields, panel, metadata["runtime"]["device"])
    report["source_sha256"] = sha(__file__)
    write_json(output / "audit.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/kromp"))
    parser.add_argument("--bbbc", type=Path, default=Path("data/bbbc039"))
    parser.add_argument("--base", type=Path, default=Path("results/bbbc039"))
    parser.add_argument("--compact", type=Path, default=Path("results/contrast_study"))
    parser.add_argument("--long", type=Path, default=Path("results/contrast_study_long"))
    parser.add_argument("--output", type=Path, default=Path("results/kromp_comparison"))
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
