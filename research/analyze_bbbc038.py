"""Independently reconcile BBBC038 contact records and calculate paired transfer effects."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

from nuclei.study import digest, lock_record, read_json


METRICS = {
    "merge_rate": ("merged", "pairs"), "separation_rate": ("separated", "pairs"),
    "isolated_split_rate": ("isolated_split", "isolated"),
    "count_mae": ("count_abs_error", "one"), "instance_f1": ("twice_tp", "true_plus_pred"),
}
REPEATS = (1, 2, 3)
ARMS = ("C", "R")
DRAWS, SEED = 10000, 2713


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference_geometry(mask):
    """Derive 4-contact pairs and genuinely isolated IDs directly from an integer raster."""
    require(mask.ndim == 2 and mask.dtype.kind in "iu" and mask.min() >= 0, "Invalid native reference raster")
    visible = set(map(int, np.unique(mask))) - {0}
    for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1]):
        visible.difference_update(map(int, np.unique(edge)))
    touching = set()
    for left, right in ((mask[:-1], mask[1:]), (mask[:, :-1], mask[:, 1:])):
        contact = (left > 0) & (right > 0) & (left != right)
        neighbors = np.unique(np.column_stack((left[contact], right[contact])), axis=0)
        touching.update((min(int(a), int(b)), max(int(a), int(b))) for a, b in neighbors)
    pairs = {p for p in touching if p[0] in visible and p[1] in visible}
    isolated = visible - {n for p in touching for n in p}
    return pairs, isolated, len(visible), int(np.count_nonzero(np.unique(mask)))


def reconcile(scores, source_geometry):
    fields = read_csv(scores / "fields.csv")
    lookup = {(r["field_id"], int(r["repeat"]), r["arm"]): r for r in fields}
    require(len(lookup) == len(fields) and set(lookup) == set(product(source_geometry, REPEATS, ARMS)),
            "Incomplete or duplicated field/repeat/arm predictions")
    pair_states, split_states = defaultdict(dict), defaultdict(dict)
    totals = Counter()
    for r in read_csv(scores / "pairs.csv"):
        field, rep, pair = r["field_id"], int(r["repeat"]), (int(r["a"]), int(r["b"]))
        require(field in source_geometry and rep in REPEATS and pair in source_geometry[field][0], "Unrecognized reference pair")
        require(pair not in pair_states[field, rep], "Duplicate pair/repeat")
        states = tuple((int(r[a + "_merged"]), int(r[a + "_matches"])) for a in ARMS)
        require(all(m in (0, 1) and k in (0, 1, 2) for m, k in states), "Invalid pair state")
        pair_states[field, rep][pair] = states
    for r in read_csv(scores / "isolated.csv"):
        field, rep, obj = r["field_id"], int(r["repeat"]), int(r["reference_id"])
        require(field in source_geometry and rep in REPEATS and obj in source_geometry[field][1], "Unrecognized isolated object")
        require(obj not in split_states[field, rep], "Duplicate isolated object/repeat")
        split = tuple(int(r[a + "_split"]) for a in ARMS)
        require(all(s in (0, 1) for s in split), "Invalid split state")
        split_states[field, rep][obj] = split
    for field, (pairs, isolated, visible, n_true) in source_geometry.items():
        for rep in REPEATS:
            states, splits = pair_states[field, rep], split_states[field, rep]
            require(set(states) == pairs and set(splits) == isolated, f"Reference-object inventory changed for {field}/{rep}")
            for i, arm in enumerate(ARMS):
                r = lookup[field, rep, arm]
                require(int(r["seed"]) == 3970 + rep, f"Wrong fit identity for {field}/{rep}/{arm}")
                n_pred, tp = int(r["n_pred"]), int(r["tp"])
                require(0 <= tp <= min(n_true, n_pred), "Invalid global IoU matching count")
                counts = Counter(v[i][1] for v in states.values())
                expected = dict(pairs=len(pairs), isolated=len(isolated), n_true=n_true, visible=visible,
                                merged=sum(v[i][0] for v in states.values()), separated=counts[2],
                                one_matched=counts[1], neither_matched=counts[0], isolated_split=sum(v[i] for v in splits.values()),
                                one=1, count_abs_error=abs(n_true - n_pred), twice_tp=2 * tp, true_plus_pred=n_true + n_pred)
                for k, x in expected.items():
                    require(int(r[k]) == x, f"Mismatch in {field}/{rep}/{arm}/{k}")
            totals.update(dict(pair_repeats=len(pairs), isolated_repeats=len(isolated)))
    return lookup, dict(fields=len(source_geometry), observations=len(fields), **totals)


def percentile(draws):
    return tuple(map(float, np.quantile(draws, [.025, .975])))


def bootstrap(values):
    if len(values) < 2:
        return None, None
    samples = np.random.default_rng(SEED).choice(values, (DRAWS, len(values)))
    return percentile(samples.mean(axis=1))


def ratios(records, numerator, denominator, metric):
    n = np.array([[int(row[numerator]) for row in record] for record in records])
    d = np.array([[int(row[denominator]) for row in record] for record in records])
    # When a field is empty in both rasters the historical convention assigns F1=1.
    empty = 1. if metric == "instance_f1" else np.nan
    return (np.divide(n, d, out=np.full(n.shape, empty), where=d > 0), n, d)


def status(metrics, low, high):
    bounds = [metrics["merge_rate"][high], metrics["separation_rate"][low], metrics["isolated_split_rate"][high]]
    if any(v is None for v in bounds):
        return "unresolved_missing_interval"
    return "met" if bounds[0] < 0 and bounds[1] > 0 and bounds[2] <= 0 else "not_demonstrated"


def summarize(cohort, members, lookup):
    """members maps reference-only eligible field IDs to authenticated experiment IDs or None."""
    ids = sorted(members)
    require(set(ids) <= {k[0] for k in lookup}, "Missing enrolled field")
    output, clusters, per_fit, pooled_records = [], [], [], []
    for metric, (numer, denom) in METRICS.items():
        meta = {"cohort": cohort, "metric": metric}
        arrays = {}
        for arm in ARMS:
            records = [[lookup[f, rep, arm] for f in ids] for rep in REPEATS]
            arrays[arm] = ratios(records, numer, denom, metric)
        c, cn, cd = arrays["C"]
        r, rn, rd = arrays["R"]
        use = np.isfinite(c[0])
        require(all(np.array_equal(np.isfinite(v), use) for v in np.concatenate((c, r))), "Endpoint panels differ")
        picked = [f for f, allowed in zip(ids, use) if allowed]
        eligible = len(picked)
        groups_known = bool(picked) and all(members[f] for f in picked)
        unit = ("named_source_family" if cohort == "named_source_families" else "source_project") if groups_known else "field_conditional"
        experiments = sorted({members[f] for f in picked if members[f]})
        subsets = {g: np.array([i for i, f in enumerate(picked) if members[f] == g]) for g in experiments}
        for arm, values in (("C", c[:, use]), ("R", r[:, use]), ("R-C", r[:, use] - c[:, use])):
            effects = values.mean(axis=0) if eligible else np.array([])
            by_experiment = {group: float(effects[ix].mean()) for group, ix in subsets.items()}
            primary = float(np.mean(list(by_experiment.values()))) if groups_known else None
            field_mean = float(effects.mean()) if eligible else None
            field_lo, field_hi = bootstrap(effects)
            group_lo, group_hi = bootstrap(list(by_experiment.values())) if groups_known else (None, None)
            within_lo, within_hi = None, None
            if groups_known and eligible >= 2:
                rng = np.random.default_rng(SEED)
                within = [rng.choice(effects[ix], (DRAWS, len(ix))).mean(axis=1) for ix in subsets.values()]
                within_lo, within_hi = percentile(np.mean(within, axis=0))
            pooled = []
            for j, rep in enumerate(REPEATS):
                terms = {}
                for base, n, d in (("C", cn, cd), ("R", rn, rd)):
                    top, bottom = int(n[j].sum()), int(d[j].sum())
                    terms[base] = top / bottom if bottom else (1.0 if metric == "instance_f1" and ids else None)
                    if arm == base:
                        pooled_records.append({**meta, "arm": arm, "repeat": rep, "numerator": top, "denominator": bottom})
                pooled.append(terms[arm] if arm in ARMS else (
                    terms["R"] - terms["C"] if None not in terms.values() else None))
                field_repeat = float(values[j].mean()) if eligible else None
                group_repeat = float(np.mean([values[j, ix].mean() for ix in subsets.values()])) if groups_known else None
                per_fit.append({**meta, "arm": arm, "repeat": rep, "field_estimate": field_repeat,
                                "source_project_estimate": group_repeat, "pooled_estimate": pooled[-1]})
            for group, est in by_experiment.items():
                others = [e for g, e in by_experiment.items() if g != group]
                clusters.append({**meta, "arm": arm, "source_project": group, "eligible_fields": len(subsets[group]),
                                 "estimate": est, "leave_out_this_project": float(np.mean(others)) if groups_known and others else None})
            output.append({**meta, "arm": arm, "estimand": unit, "enrolled_fields": len(ids), "eligible_fields": eligible,
                           "eligible_fields_with_project": sum(len(ix) for ix in subsets.values()),
                           "represented_projects": len(experiments), "estimate": primary if groups_known else field_mean,
                           "cluster_lo95": group_lo, "cluster_hi95": group_hi, "equal_field": field_mean,
                           "field_conditional_lo95": field_lo, "field_conditional_hi95": field_hi,
                           "within_project_lo95": within_lo, "within_project_hi95": within_hi,
                           "pooled": float(np.mean(pooled)) if pooled and None not in pooled else None})
    endpoints = {r["metric"]: r for r in output if r["arm"] == "R-C"}
    decision = {"cohort": cohort, "fields": len(ids), "between_source_projects": status(endpoints, "cluster_lo95", "cluster_hi95"),
                "conditional_on_independent_fields": status(endpoints, "field_conditional_lo95", "field_conditional_hi95")}
    return output, clusters, per_fit, pooled_records, decision


def transitions(scores, cohort, members):
    """Pooled, paired fates of contacts at which the two methods disagree on a merge."""
    counts = {i: Counter() for i in REPEATS}
    for r in read_csv(scores / "pairs.csv"):
        if r["field_id"] not in members:
            continue
        rep = int(r["repeat"])
        cm, rm = int(r["C_merged"]), int(r["R_merged"])
        counts[rep]["pair_repeats"] += 1
        if cm == rm:
            counts[rep]["both_merged" if cm else "neither_merged"] += 1
        elif cm:
            counts[rep]["avoided"] += 1
            counts[rep][f"avoided_{int(r['R_matches'])}_matches"] += 1
        else:
            counts[rep]["new"] += 1
            counts[rep][f"new_previously_{int(r['C_matches'])}_matches"] += 1
    out = []
    for rep, counter in [*counts.items(), ("pooled_three_fixed_fits", sum(counts.values(), Counter()))]:
        out.append({"cohort": cohort, "repeat": rep, **{k: int(counter[k]) for k in
                    ("pair_repeats", "both_merged", "neither_merged", "avoided", "avoided_0_matches", "avoided_1_matches",
                     "avoided_2_matches", "new", "new_previously_0_matches", "new_previously_1_matches", "new_previously_2_matches")},
                    "recovered_fraction_of_avoided": counter["avoided_2_matches"] / counter["avoided"] if counter["avoided"] else None})
    return out


def _snapshot(args, protocol):
    """Independent verification of prediction-free roster and locked model/evaluation inputs."""
    from research import bbbc038_provenance as source

    scores, study, primary = args.scores, args.study, args.primary
    lock = read_json(scores / "freeze.json")
    original = read_json(primary / "freeze.json")
    calibration = read_json(primary / "calibration.json")
    require(lock["stage"] == args.stage and lock["primary_freeze_sha256"] == digest(primary / "freeze.json"),
            "Incorrect stage or original R freeze")
    require(lock["parameters"] == original["parameters"] == calibration["parameters"] and
            lock["calibration_sha256"] == original["calibration_sha256"] == digest(primary / "calibration.json"),
            "Refinement calibration changed")
    require(lock["fixed_repeats"] == list(REPEATS) and lock["bootstrap_draws"] == DRAWS and
            lock["bootstrap_seed"] == SEED and lock["source_fit_sha256"] == original["source_fit_sha256"],
            "Different fits or inferential design")
    require(original["study_sha256"] == digest(study / "frozen.json") and
            original["training_protocol_sha256"] == digest(study / "protocol.json"), "Frozen training source changed")
    for path, expected in original["source_fit_sha256"].items():
        require(digest(study / path) == expected, f"Changed original checkpoint/selection: {path}")
    for path, expected in original["source_sha256"].items():
        require(digest(Path("nuclei") / path) == expected, f"Changed frozen C/R implementation: {path}")
    for path, expected in ((args.data / "manifest.csv", lock["source_manifest_sha256"]),
                           (args.provenance / "cohort.json", lock["source_cohort_sha256"]),
                           (Path(source.__file__), lock["data_source_sha256"]),
                           (Path(__file__).with_name("evaluate_bbbc038.py"), lock["evaluation_source_sha256"])):
        require(digest(path) == expected, f"Changed scoring data or code: {path}")
    roster = [{"field_id": r["id"], **r} for r in read_csv(args.roster)]
    require(len(roster) == len({r["field_id"] for r in roster}) == lock["roster_size"] and
            {r["field_id"] for r in roster} == set(lock["field_inputs"]), "Adjudication misses labeled fields")
    adjudicated = read_json(args.provenance / "cohort.json")
    for key, file in (("fields_csv_sha256","fields.csv"), ("projects_sha256","projects.csv"),
                      ("provenance_sha256","provenance.json"), ("overlap_sha256","overlap.json")):
        require(adjudicated[key] == digest(args.provenance / file), f"Changed source adjudication: {file}")
    require(adjudicated["manifest_sha256"] == digest(args.data / "manifest.csv") and
            adjudicated["stage"] == args.stage and adjudicated["fields"] == len(roster), "Wrong source-stage manifest")
    return {
        "stage": args.stage, "scope": "Primary" if args.stage == "stage1" else "Separate replication",
        "research_protocol_sha256": digest(protocol), "analysis_plan_sha256": digest(args.out.parent / "plan.md"),
        "reference_adjudication_sha256": digest(args.roster), "score_freeze_sha256": digest(scores / "freeze.json"),
        "cohort_sha256": digest(args.provenance / "cohort.json"), "adjudicated_manifest_sha256": digest(args.data / "manifest.csv"),
        "original_r_freeze_sha256": digest(primary / "freeze.json"), "analysis_source_sha256": digest(Path(__file__)),
    }, roster


def _source_census(args):
    from research import bbbc038_provenance as source

    geometries = {}
    frozen = read_json(args.scores / "freeze.json")["field_inputs"]
    reported = {r["field_id"]: r for r in read_csv(args.scores / "census.csv")}
    for f in source.read_manifest(args.data):
        image, mask = source.load_field(f)
        recorded = reported[f.id]
        for path, tag in ((f.image, "image_sha256"), (f.mask, "mask_sha256")):
            require(digest(path) == frozen[f.id][tag], f"Image/mask artifact changed: {f.id}")
        h = hashlib.sha256(np.ascontiguousarray(mask, dtype="<i4").tobytes()).hexdigest()
        x = hashlib.sha256(np.ascontiguousarray(image, dtype="<f4").tobytes()).hexdigest()
        require(recorded["input_pixels_sha256"] == x and recorded["reference_labels_sha256"] == h,
                f"Normalized image or raw reference IDs differ in {f.id}")
        require(tuple(map(int, (recorded["height"], recorded["width"]))) == mask.shape, "Changed image shape")
        geom = reference_geometry(mask)
        require(tuple(map(int, (recorded[k] for k in ("pairs", "isolated", "visible", "nuclei"))))
                == (len(geom[0]), len(geom[1]), geom[2], geom[3]), f"Scorer geometry differs: {f.id}")
        geometries[f.id] = geom
    require(set(geometries) == set(reported) == set(frozen), "Incomplete geometry audit")
    return geometries


def pixel_states(reference, prediction, geometry):
    """Compute outcomes directly from pixel intersections, independent of nuclei.metrics."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    ref_ids, ref_counts = np.unique(reference[reference > 0], return_counts=True)
    pred_ids, pred_counts = np.unique(prediction[prediction > 0], return_counts=True)
    shared = (reference > 0) & (prediction > 0)
    overlap, pixels = np.unique(np.column_stack((reference[shared], prediction[shared])), axis=0, return_counts=True)
    row = np.searchsorted(ref_ids, overlap[:, 0])
    col = np.searchsorted(pred_ids, overlap[:, 1])
    passing = 2 * pixels >= ref_counts[row] + pred_counts[col] - pixels
    graph = csr_matrix((np.ones(int(passing.sum()), np.int8), (row[passing], col[passing])),
                       shape=(len(ref_ids), len(pred_ids)))
    assigned = maximum_bipartite_matching(graph, perm_type="column") if passing.any() else np.full(len(ref_ids), -1)
    matches = set(ref_ids[assigned >= 0].tolist())
    cover = defaultdict(set)
    for ref, pred in overlap[2 * pixels >= ref_counts[row]]:
        cover[int(ref)].add(int(pred))
    pieces = Counter(map(int, overlap[2 * pixels >= pred_counts[col], 0]))
    pairs, isolated, _, _ = geometry
    states = {(a, b): (int(bool(cover[a] & cover[b])), int(a in matches) + int(b in matches)) for a, b in pairs}
    return states, {n: int(pieces[n] >= 2) for n in isolated}, len(matches)


def verify_example_predictions(args, primary_members, geometry, lookup):
    from nuclei.contact_refinement import probability_maps, refine_instances
    from nuclei.refinement_eval import _load_fits
    from nuclei.training import separate_instances
    from research import bbbc038_provenance as source
    import torch

    first = {}
    for fid in sorted(primary_members):
        first.setdefault(primary_members[fid], fid)
    ids = set(first.values())
    if not ids:
        return {"fields": [], "repeat": 1, "verified_rasters": 0}
    design = read_json(args.scores / "freeze.json")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, config, _ = _load_fits(args.study, design["device"])[1]
    pairs, isolated = defaultdict(dict), defaultdict(dict)
    for row in read_csv(args.scores / "pairs.csv"):
        if row["field_id"] in ids and row["repeat"] == "1":
            for arm in ARMS:
                pairs[row["field_id"], arm][int(row["a"]), int(row["b"])] = (int(row[arm + "_merged"]), int(row[arm + "_matches"]))
    for row in read_csv(args.scores / "isolated.csv"):
        if row["field_id"] in ids and row["repeat"] == "1":
            for arm in ARMS:
                isolated[row["field_id"], arm][int(row["reference_id"])] = int(row[arm + "_split"])
    for field in source.read_manifest(args.data):
        if field.id not in ids:
            continue
        image, ref = source.load_field(field)
        fg, bd = probability_maps(model, image, design["device"])
        for arm, prediction in (("C", separate_instances(fg, bd, config)),
                                ("R", refine_instances(image, fg, bd, config, design["parameters"]))):
            original = lookup[field.id, 1, arm]
            checksum = hashlib.sha256(np.ascontiguousarray(prediction, dtype="<i4").tobytes()).hexdigest()
            require(original["prediction_labels_sha256"] == checksum, "Prediction raster failed replay")
            p, s, tp = pixel_states(ref, prediction, geometry[field.id])
            require(p == pairs[field.id, arm] and s == isolated[field.id, arm] and tp == int(original["tp"]),
                    "Raw overlap audit disagreed with the recorded outcomes")
    return {"fields": sorted(ids), "repeat": 1, "verified_rasters": len(ids) * 2}


def analyze(args, strata):
    evaluation = read_json(args.scores / "evaluation.json")
    require(evaluation["freeze_sha256"] == digest(args.scores / "freeze.json"), "Scored a different freeze")
    for p, h in evaluation["output_sha256"].items():
        require(digest(args.scores / p) == h, f"Changed score table: {p}")
    geom = _source_census(args)
    adjudicated = read_json(args.provenance / "cohort.json")
    primary_ids = strata["verified_independent_fluorescence"]
    for tag, members in (("reference_totals", geom), ("strict_reference_totals", primary_ids)):
        actual = {"nuclei": sum(geom[f][3] for f in members), "visible": sum(geom[f][2] for f in members),
                  "pairs": sum(len(geom[f][0]) for f in members), "isolated": sum(len(geom[f][1]) for f in members)}
        require(actual == adjudicated[tag], f"Independent census differs: {tag}")
    lookup, audit = reconcile(args.scores, geom)
    require(audit["pair_repeats"] == evaluation["pair_repeats"] and audit["isolated_repeats"] == evaluation["isolated_repeats"]
            and audit["observations"] == 2 * evaluation["paired_fits"], "Evaluation accounting differs")
    audit["independent_pixel_outcome_audit"] = verify_example_predictions(args, strata["verified_independent_fluorescence"], geom, lookup)
    combined = defaultdict(list)
    decisions = []
    for cohort, members in strata.items():
        effects, groups, seeds, raw, decision = summarize(cohort, members, lookup)
        decision.update(eligible_contact_fields=sum(bool(geom[f][0]) for f in members),
                        unique_contact_pairs=sum(len(geom[f][0]) for f in members),
                        unique_isolated_nuclei=sum(len(geom[f][1]) for f in members))
        decisions.append(decision)
        for k, records in (("effects", effects), ("source_projects", groups), ("fixed_fits", seeds), ("pooled_counts", raw),
                           ("transitions", transitions(args.scores, cohort, members))):
            combined[k].extend(records)
    for name, table in combined.items():
        fields = list(table[0]) if table else ("cohort", "metric", "arm", "source_project", "eligible_fields", "estimate",
                                              "leave_out_this_project")
        save_csv(args.out / (name + ".csv"), fields, table)
    lock_record(args.out / "analysis.json", {"stage": args.stage, "decisions": decisions, "reconciled": audit,
                "analysis_freeze_sha256": digest(args.out / "freeze.json"),
                "scoring_record_sha256": digest(args.scores / "evaluation.json"),
                "output_sha256": {name + ".csv": digest(args.out / (name + ".csv")) for name in combined}})


def stage1_projects(workbook):
    """Read all *official* stage 1 test projects, even when individual field IDs are unresolved."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(workbook) as z:
        strings = ["".join(e.text or "" for e in s.iterfind(".//m:t", ns))
                   for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        table = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        projects = {}
        for row in table.iterfind(".//m:row", ns):
            cells = {}
            for cell in row:
                column = cell.attrib["r"].rstrip("0123456789")
                value = cell.findtext("m:v", "", ns)
                cells[column] = strings[int(value)] if cell.get("t") == "s" else value
            if row.get("r") == "1":
                require((cells["B"], cells["C"], cells["F"]) == ("project_id", "image_set", "num_images"), "Wrong workbook table")
            # The paper calls the Kaggle stage 1 test partition “validation”.
            if cells.get("C") == "validation":
                require(cells["B"] not in projects, "Duplicate challenge validation project")
                projects[cells["B"]] = int(cells["F"])
    require(sum(projects.values()) == 65, "Incomplete 65-field validation-project inventory")
    return projects


def assign_strata(stage, roster, stage1_inventory, crop_edges):
    primary = {}
    unresolved = defaultdict(dict)
    novel = {}
    for row in roster:
        require(row["eligible"] in {"0", "1"} and row["stage"] == stage, "Invalid cohort adjudication")
        fid = row["field_id"]
        project = row["source_project"]
        if row["eligible"] == "1":
            require(project.strip() and row["grouping_level"].strip(), f"Eligible field lacks project provenance: {fid}")
            primary[fid] = project
            if stage == "stage2":
                shared = project in stage1_inventory
                require((row["project_shared_across_stages"] == "1") == shared, f"Project overlap disagreement: {project}")
                if not shared:
                    novel[fid] = project
        elif "unresolved" in row["stratum"].lower() or row["stratum"] == "count_discrepant_fluorescence":
            unresolved[row["stratum"]][fid] = None
    cohorts = {"verified_independent_fluorescence": primary}
    family_by_project = {p: "p_17Fraunhofer_family" for p in
                         ("p_17Fraunhofer_carp", "p_17Fraunhofer_koi", "p_17Fraunhofer_sturgeon", "p_17Fraunhofer_trout")}
    family_by_project.update({p: "p_16ure_family" for p in ("p_16ure_human", "p_16ure_pig")})
    cohorts["named_source_families"] = {f: family_by_project.get(p, p) for f, p in primary.items()}
    if stage == "stage2":
        cohorts["verified_projects_absent_from_stage1_test"] = novel
        omitted = {end for _, end in crop_edges}
        cohorts["verified_one_field_per_overlap"] = {f: p for f, p in primary.items() if f not in omitted}
        moscow = {r["field_id"]: r["source_project"] for r in roster if r["source_project"] == "p_17Moscow"}
        require(len(moscow) == 16 and not set(moscow) & set(primary), "Unexpected expanded Moscow sensitivity membership")
        cohorts["verified_plus_source_supported_moscow"] = {**primary, **moscow}
    for label, members in sorted(unresolved.items()):
        cohorts["descriptive_" + label] = members
    return cohorts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "analyze"))
    parser.add_argument("--stage", choices=("stage1", "stage2"), required=True)
    parser.add_argument("--primary", type=Path, default=Path("results/contact_refinement"))
    parser.add_argument("--study", type=Path, default=Path("results/contrast_study_long"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--roster", type=Path)
    parser.add_argument("--workbook", type=Path, default=Path("data/external/bbbc038/archives/metadata.xlsx"))
    parser.add_argument("--crop-audit", type=Path, default=Path("results/bbbc038_provenance/crop_audit.json"))
    args = parser.parse_args()
    tail = Path("stage2") if args.stage == "stage2" else Path()
    args.data = args.data or (Path("data/external/bbbc038") / tail)
    args.roster = args.roster or (args.data / "manifest.csv")
    args.provenance = args.provenance or (Path("results/bbbc038_provenance") / tail)
    args.scores = args.scores or args.primary / "bbbc038" / ("all_labeled" if args.stage == "stage1" else "all_labeled_stage2")
    args.out = args.out or args.primary / "bbbc038" / "analysis" / args.stage
    args.out.mkdir(parents=True, exist_ok=True)
    design, roster = _snapshot(args, Path("research/bbbc038_protocol.md"))
    projects = stage1_projects(args.workbook)
    crop_edges = sorted(set(tuple(sorted((r["query_id"], r["found_id"]))) for r in read_json(args.crop_audit)["flags"]
                        if (r["query_group"], r["found_group"]) == ("stage2", "stage2")))
    strata = assign_strata(args.stage, roster, projects, crop_edges)
    group = {r["field_id"]: r["source_project"] for r in roster}
    overlap = [{"lexical_first": a, "lexical_last": b, "first_project": group[a], "last_project": group[b]}
               for a, b in crop_edges] if args.stage == "stage2" else []
    design.update(stage1_published_projects=projects, stage1_project_workbook_sha256=digest(args.workbook),
                  crop_audit_sha256=digest(args.crop_audit), overlapping_crop_pairs=overlap,
                  reference_stratum_rows=dict(Counter(r["stratum"] for r in roster)), analysis_cohorts=strata)
    path = args.out / "freeze.json"
    if args.phase == "freeze":
        lock_record(path, design)
        print(f"Locked {args.stage} reference-only subcohorts", {name: len(ids) for name, ids in strata.items()})
    else:
        require(read_json(path) == design, "Cohorts or locked inputs changed before analysis")
        analyze(args, strata)
        print(f"Reconciled {args.stage}: {args.out}")


if __name__ == "__main__":
    main()
