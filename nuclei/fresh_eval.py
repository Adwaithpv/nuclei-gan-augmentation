"""Score the frozen weak-contact and boundary-GAN fits on one independent cohort."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .kromp_eval import (
    ENDPOINTS, REPEATS, _field_rates, _group_means, _intervals, _mean, _write_table,
    field_counts, field_geometry, oracle_summary,
)
from .kromp_transitions import pair_status
from .study import digest, hardware, read_json, write_json
from .training import TrainConfig, load_segmenter, predict_instances, separate_instances
from .transforms import targets


PAIR_COLUMNS = ("field_id", "group", "repeat", "a", "b", "C_merged", "W_merged", "C_matches", "W_matches")


def transitions(comparator, method):
    """Count what happens to both members when W and C disagree on a merge."""
    if len(comparator) != len(method):
        raise ValueError("Pair status lists must describe identical reference pairs")
    totals = dict.fromkeys(("c_only_both_w", "c_only_one_w", "c_only_neither_w",
                            "w_only_both_c", "w_only_one_c", "w_only_neither_c",
                            "both_merge", "neither_merge"), 0)
    names = ("neither", "one", "both")
    for (c_merge, c_matches), (w_merge, w_matches) in zip(comparator, method):
        if c_merge == w_merge:
            key = "both_merge" if c_merge else "neither_merge"
        elif c_merge:
            key = f"c_only_{names[w_matches]}_w"
        else:
            key = f"w_only_{names[c_matches]}_c"
        totals[key] += 1
    return {"pairs": len(comparator),
            "c_only_merges": sum(v for k, v in totals.items() if k.startswith("c_only")),
            "w_only_merges": sum(v for k, v in totals.items() if k.startswith("w_only")), **totals}


def _decision(bounds, exploratory=False):
    checks = {}
    for name, tail, limit, inclusive in (
        ("merge_rate", "hi95", 0, False), ("separation_rate", "lo95", 0, False),
        ("isolated_split_rate", "hi95", 0.01 if exploratory else 0, True),
    ):
        value = bounds[name][tail]
        if value is None:
            met = None
        elif tail == "lo95":
            met = bool(value > limit)
        else:
            met = bool(value <= limit if inclusive else value < limit)
        checks[name] = {"bound": tail, "value": value, "threshold": limit, "met": met,
                        "eligible_groups": bounds[name]["eligible_groups"]}
    verdicts = [check["met"] for check in checks.values()]
    status = "inconclusive_missing_interval" if None in verdicts else ("met" if all(verdicts) else "not_demonstrated")
    return {"status": status, "criteria": checks}


def _fixed_strata_interval(rates, groups, draws, seed):
    """Keep the observed lines fixed; sample fields within each line, pairing fits and arms."""
    rng = np.random.default_rng(seed)
    line_samples = []
    for indices in groups:
        valid = indices[np.isfinite(rates[0, indices])]
        if len(valid):
            field_means = rates[:, valid].mean(axis=0)
            picks = rng.integers(len(valid), size=(draws, len(valid)))
            line_samples.append(field_means[picks].mean(axis=1))
    if not line_samples:
        return None, None
    lo, hi = np.quantile(np.mean(line_samples, axis=0), [0.025, 0.975])
    return float(lo), float(hi)


def summarize(rows, bootstrap=10000, seed=2713):
    """Paired differences of equal-weight groups, with fixed, equally weighted repeat fits."""
    if not rows or type(bootstrap) is not int or bootstrap < 1:
        raise ValueError("Require observations and a positive bootstrap count")
    table = {(r["arm"], r["repeat"], r["field_id"]): r for r in rows}
    fields = sorted({r["field_id"] for r in rows})
    expected = {(arm, rep, f) for arm in ("C", "W") for rep in REPEATS for f in fields}
    if set(table) != expected or len(table) != len(rows):
        raise ValueError("Duplicate or missing field/arm/repeat row")
    for arm, rep, field in expected:
        anchor = table["C", 1, field]
        obs = table[arm, rep, field]
        if any(anchor[k] != obs[k] for k in ("group", "n_true", "pairs", "isolated", "visible")):
            raise ValueError(f"Reference panel mismatch in {field}")
    field_groups = np.array([table["C", 1, f]["group"] for f in fields])
    if not all(isinstance(label, str) and label.strip() for label in field_groups):
        raise ValueError("Each acquisition must have a documented dependency group")
    groups = sorted(set(field_groups))
    indices = [np.flatnonzero(field_groups == group) for group in groups]
    summary, paired, by_group, by_seed = [], [], [], []
    for name, (n, d) in ENDPOINTS.items():
        panels = {}
        for arm in ("C", "W"):
            num, denom = (np.array([[table[arm, rep, f][key] for f in fields] for rep in REPEATS], float)
                          for key in (n, d))
            rates = _field_rates(num, denom, name)
            panels[arm] = (_group_means(rates, indices), rates, _field_rates(num.sum(1), denom.sum(1), name))
        panels["W-C"] = tuple(a - b for a, b in zip(panels["W"], panels["C"]))
        for arm, (grouped, rates, pooled) in panels.items():
            fixed = grouped.mean(axis=0)
            lo, hi, _, _, loo_min, loo_max = _intervals(fixed, bootstrap, seed)
            within_lo, within_hi = _fixed_strata_interval(rates, indices, bootstrap, seed)
            eligible_groups = int(np.isfinite(fixed).sum())
            fields_used = int(np.isfinite(rates[0]).sum())
            meta = {"arm": arm, "metric": name}
            overview = {**meta, "estimate": _mean(fixed), "lo95": lo, "hi95": hi,
                        "fixed_line_lo95": within_lo, "fixed_line_hi95": within_hi,
                        "fields": len(fields), "eligible_fields": fields_used, "zero_denominator_fields": len(fields) - fields_used,
                        "groups": len(groups), "eligible_groups": eligible_groups,
                        "groups_without_eligible_fields": len(groups) - eligible_groups, "repeats": len(REPEATS),
                        "loo_min": loo_min, "loo_max": loo_max,
                        "equal_field": _mean(rates), "pooled": _mean(pooled)}
            if arm == "W-C":
                for key in ("estimate", "lo95", "hi95", "fixed_line_lo95", "fixed_line_hi95"):
                    value = overview[key]
                    overview[key + "_pp"] = (100 * value if name.endswith("_rate") and value is not None else None)
            (paired if arm == "W-C" else summary).append(overview)
            for i, rep in enumerate(REPEATS):
                by_seed.append({**meta, "repeat": rep, "estimate": _mean(grouped[i]),
                                "equal_field": _mean(rates[i]), "pooled": _mean(pooled[i])})
            for j, group in enumerate(groups):
                group_meta = {**meta, "group": str(group), "fields": len(indices[j]),
                              "eligible_fields": int(np.isfinite(rates[0, indices[j]]).sum())}
                for i, rep in enumerate(REPEATS):
                    by_group.append({**group_meta, "repeat": str(rep), "estimate": _mean(grouped[i:i+1, j])})
                other = np.delete(fixed, j) if np.isfinite(fixed[j]) else fixed
                by_group.append({**group_meta, "repeat": "mean", "estimate": _mean(grouped[:, j])})
                # Report every leave-one-group-out estimate, even when a group's endpoint is undefined.
                by_group.append({**group_meta, "repeat": "all_except_group", "estimate": _mean(other)})
    effects = {r["metric"]: r for r in paired}
    decision = {
        "strict_intersection": _decision(effects), "exploratory_plus_one_percentage_point": _decision(effects, True),
        "scope": "Two cell-line strata supply at most two group effects. Primary intervals have discrete support "
                 "and describe these lines and fixed training fits. Fewer than two eligible lines leaves a primary "
                 "interval undefined. The sensitivity analysis fixes the observed lines and resamples whole fields "
                 "within each line, assuming the fields are independent within line.",
    }
    return {"summary.csv": summary, "paired.csv": paired, "groups.csv": by_group, "seeds.csv": by_seed}, decision


def _model_pairs(study, device):
    study = Path(study)
    weak_lock = read_json(study / "frozen.json")
    if weak_lock["protocol_sha256"] != digest(study / "protocol.json"):
        raise ValueError("New training protocol checksum mismatch")
    protocol = read_json(study / "protocol.json")
    comparison = weak_lock["comparator"]
    if protocol["comparator"] != comparison or protocol["target_gap_scale"] != 0.28:
        raise ValueError("Frozen intervention or comparator disagrees with training protocol")
    source = (study / comparison["root"]).resolve()
    if digest(source / "frozen.json") != comparison["frozen_sha256"]:
        raise ValueError("Long-schedule comparator freeze has changed")
    control_lock = read_json(source / "frozen.json")
    models, hashes = {}, {}
    for rep in REPEATS:
        settings, selections = {}, {}
        for arm, root, file_hashes in (("C", source, comparison["sha256"]), ("W", study, weak_lock["sha256"])):
            prefix = f"n10/r{rep}/{arm}"
            for part in ("selection.json", "segmenter.pt"):
                key = f"{prefix}/{part}"
                signature = digest(root / key)
                if signature != file_hashes[key] or (arm == "C" and signature != control_lock["sha256"][key]):
                    raise ValueError(f"Frozen fit changed at {key}")
                hashes[key] = signature
            selections[arm] = read_json(root / prefix / "selection.json")
            path = root / prefix / "segmenter.pt"
            payload = torch.load(path, map_location="cpu", weights_only=True)
            selection = selections[arm]
            if (payload["arm"], payload["seed"], selection["repeat"], selection["budget"]) != (arm, selection["seed"], rep, 10):
                raise ValueError(f"Checkpoint metadata mismatch for {arm} repeat {rep}")
            if payload["config"] != protocol["config"] or payload["seed"] != protocol["seeds"][rep - 1]:
                raise ValueError(f"Checkpoint settings or seed differ from the frozen protocol at {path}")
            settings[arm] = TrainConfig(**payload["config"])
            models[rep, arm] = (load_segmenter(path, device), settings[arm], int(selection["seed"]))
        if settings["C"] != settings["W"] or any(selections["C"][key] != selections["W"][key]
                                                 for key in ("train_ids", "validation_ids", "seed")):
            raise ValueError(f"Unmatched training protocol in repeat {rep}")
    if len({cfg for _, cfg, _ in models.values()}) != 1:
        raise ValueError("Frozen segmentation settings disagree")
    return models, hashes


def _score_arrays(image, reference, models, device, metadata, geometry=None):
    """Use original, unmodified instance labels for contact definitions and every endpoint."""
    geometry = field_geometry(reference) if geometry is None else geometry
    ideal = separate_instances(*targets(reference), models[1, "C"][1])
    oracle = {**metadata, **field_counts(reference, ideal, geometry)}
    fields, paired, pairs = [], [], []
    for rep in REPEATS:
        status = {}
        for arm in ("C", "W"):
            model, cfg, seed = models[rep, arm]
            prediction = predict_instances(model, image, cfg, device)
            counts = field_counts(reference, prediction, geometry)
            status[arm] = pair_status(reference, prediction, geometry[0])
            if (sum(m for m, _ in status[arm]), sum(n == 2 for _, n in status[arm])) != (counts["merged"], counts["separated"]):
                raise ValueError("Contact accounting mismatch")
            fields.append({**metadata, "arm": arm, "repeat": rep, "seed": seed, **counts})
        paired.append({**metadata, "repeat": rep, "seed": seed, **transitions(status["C"], status["W"])})
        for (a, b), (c_merge, c_matches), (w_merge, w_matches) in zip(geometry[0], status["C"], status["W"]):
            pairs.append({"field_id": metadata["field_id"], "group": metadata["group"], "repeat": rep,
                          "a": int(a), "b": int(b), "C_merged": int(c_merge), "W_merged": int(w_merge),
                          "C_matches": c_matches, "W_matches": w_matches})
    return fields, paired, pairs, oracle


def _coverage(oracle):
    records = []
    for label in sorted({r["group"] for r in oracle}) + ["ALL"]:
        rg = [r for r in oracle if label == "ALL" or r["group"] == label]
        records.append({"group": label, "fields": len(rg),
                        "fields_without_pairs": sum(r["pairs"] == 0 for r in rg),
                        "fields_without_isolated": sum(r["isolated"] == 0 for r in rg),
                        **{key: sum(r[key] for r in rg) for key in ("pairs", "isolated", "visible", "n_true")}})
    return records


def _transition_totals(records):
    output = []
    for label in sorted({r["group"] for r in records}) + ["ALL"]:
        for rep in (*REPEATS, "all"):
            eligible = [r for r in records if (label == "ALL" or r["group"] == label)
                        and (rep == "all" or r["repeat"] == rep)]
            output.append({"group": label, "repeat": rep, "field_fits": len(eligible),
                           **{key: sum(r[key] for r in eligible) for key in transitions([], [])}})
    return output


def _pooled_counts(rows):
    numeric = ("pairs", "merged", "separated", "one_matched", "neither_matched", "isolated", "isolated_split",
               "n_true", "n_pred", "tp", "count_abs_error")
    output = []
    for group in sorted({r["group"] for r in rows}) + ["ALL"]:
        for arm in ("C", "W"):
            subset = [r for r in rows if r["arm"] == arm and (group == "ALL" or r["group"] == group)]
            for repeat in (*REPEATS, "all"):
                selected = [r for r in subset if repeat == "all" or r["repeat"] == repeat]
                output.append({"group": group, "arm": arm, "repeat": repeat, "field_fits": len(selected),
                               **{k: sum(r[k] for r in selected) for k in numeric}})
    return output


@torch.inference_mode()
def evaluate(data, weak, output, device="cpu", bootstrap=10000, seed=2713, cohort="results/weak_transfer/cohort"):
    from .fresh_data import read_manifest, load_field

    start = perf_counter()
    data, weak, output, cohort = Path(data), Path(weak), Path(output), Path(cohort)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    locked = read_json(cohort / "cohort.json")
    for key, path in (("manifest_sha256", data / "manifest.csv"), ("provenance_sha256", data / "provenance.json"),
                      ("fields_csv_sha256", cohort / "fields.csv")):
        if digest(path) != locked[key]:
            raise ValueError(f"External cohort checksum mismatch at {path}")
    if read_json(cohort / "overlap.json")["flagged_pairs"] != 0:
        raise ValueError("The screened external cohort has unresolved duplicate flags")
    with (cohort / "fields.csv").open(encoding="utf-8", newline="") as census_file:
        census = {r["field_id"]: r for r in csv.DictReader(census_file) if r["split"] == "test"}
    models, hashes = _model_pairs(weak, device)
    fields = sorted((f for f in read_manifest(data) if f.split == "test"), key=lambda f: f.id)
    sizes = {group: sum(f.group == group for f in fields) for group in {f.group for f in fields}}
    if sizes != {"Huh7": 11, "HepG2": 25} or {f.id for f in fields} != set(census):
        raise ValueError(f"Bilkent extended official test cohort differs from the fixed design: {sizes}")
    rows, transitions_by_fit, pair_records, oracle = [], [], [], []
    for f in fields:
        if digest(f.image) != f.image_sha256 or digest(f.mask) != f.mask_sha256:
            raise ValueError(f"Fresh source field checksum mismatch at {f.id}")
        image, reference = load_field(f)
        geometry = field_geometry(reference)
        expected = census[f.id]
        if (f.group, len(geometry[0]), len(geometry[1]), geometry[2]) != (
            expected["group"], int(expected["pairs"]), int(expected["isolated"]), int(expected["visible"])
        ):
            raise ValueError(f"Geometry differs from the pre-scoring contact census at {f.id}")
        scores, changes, pairs, ideal = _score_arrays(image, reference, models, device,
                                                     {"field_id": f.id, "group": f.group}, geometry)
        rows.extend(scores)
        transitions_by_fit.extend(changes)
        pair_records.extend(pairs)
        oracle.append(ideal)
        print(f"Scored {f.id} against 6 frozen fits", flush=True)
    tables, decision = summarize(rows, bootstrap, seed)
    output.mkdir(parents=True, exist_ok=True)
    tables.update({"fields.csv": rows, "pooled_counts.csv": _pooled_counts(rows), "transitions.csv": transitions_by_fit,
                   "transition_totals.csv": _transition_totals(transitions_by_fit), "group_sizes.csv": _coverage(oracle),
                   "oracle_fields.csv": oracle, "oracle_summary.csv": oracle_summary(oracle)})
    for name, records in tables.items():
        _write_table(output / name, records)
    # Keep the schema when the new annotation convention yields zero touching pairs.
    with (output / "pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PAIR_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(pair_records)
    write_json(output / "decision.json", decision)
    write_json(output / "evaluation.json", {
        "cohort": "Bilkent NucleusSegData extended", "split": "official test", "scale": "native pixels",
        "group_definition": "Two cell lines from source metadata. Specimen and acquisition IDs unavailable.",
        "group_sizes": sizes, "repeats": list(REPEATS), "device": hardware(device), "fit_count": len(models),
        "input_manifest_sha256": digest(data / "manifest.csv"), "data_loader_sha256": digest(Path(__file__).with_name("fresh_data.py")),
        "cohort_sha256": digest(cohort / "cohort.json"), "overlap_sha256": digest(cohort / "overlap.json"),
        "source_sha256": digest(Path(__file__)), "freeze_sha256": digest(weak / "frozen.json"), "fit_sha256": hashes,
        "bootstrap_draws": bootstrap, "bootstrap_seed": seed, "elapsed_seconds": perf_counter() - start,
        "endpoints": "All fully visible original-ID pairs sharing a horizontal or vertical pixel edge. "
                     "Joint coverage at half of each reference area defines a merge. Recovery requires "
                     "two globally distinct IoU>=0.5 matches. Count MAE and F1 use full-field annotations.",
        "estimand": "Within-field fractions, equal eligible fields per line, equal eligible lines and fixed repeats. "
                    "A line without eligible fields is omitted for that endpoint. Report its missing denominator.",
        "units": "Rate columns are proportions; columns ending in _pp are percentage-point differences. "
                 "Count MAE is measured in nuclei per field. F1 is unitless.",
        "discordances": "Transition counts are descriptive field-pair and fit observations. Each reference "
                        "pair is scored once per repeat. C-only counts describe W matches; W-only counts describe C matches.",
    })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/fresh"))
    parser.add_argument("--study", type=Path, default=Path("results/weak_study"))
    parser.add_argument("--out", type=Path, default=Path("results/fresh_comparison"))
    parser.add_argument("--cohort", type=Path, default=Path("results/weak_transfer/cohort"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    print(evaluate(args.data, args.study, args.out, args.device, cohort=args.cohort))


if __name__ == "__main__":
    main()
