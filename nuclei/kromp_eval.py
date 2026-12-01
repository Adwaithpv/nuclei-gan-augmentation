"""Field-paired evaluation of frozen U2OS segmenters on the official Kromp test split."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .metrics import instance_overlaps
from .study import digest, hardware, read_json, write_json
from .training import TrainConfig, load_segmenter, predict_instances, separate_instances
from .transforms import targets


ARMS = ("B", "C", "S", "M")
REPEATS = (1, 2, 3)
# Raw numerator and denominator of each field endpoint; pooled F1 uses 2TP/(ntrue+npred).
ENDPOINTS = {
    "merge_rate": ("merged", "pairs"),
    "separation_rate": ("separated", "pairs"),
    "isolated_split_rate": ("isolated_split", "isolated"),
    "count_mae": ("count_abs_error", "one"),
    "instance_f1": ("twice_tp", "true_plus_pred"),
}


def field_geometry(reference):
    """Find unique contacting ID pairs and fully visible, truly isolated references."""
    mask = np.asarray(reference)
    if mask.ndim != 2 or not mask.size or mask.dtype.kind not in "ui" or mask.min() < 0:
        raise ValueError("Expected a nonempty 2D nonnegative integer instance mask")
    edges = []
    for a, b in [(mask[1:], mask[:-1]), (mask[:, 1:], mask[:, :-1])]:
        touching = (a != b) & (a > 0) & (b > 0)
        edges.append(np.sort(np.column_stack((a[touching], b[touching])), axis=1))
    all_pairs = np.unique(np.concatenate(edges), axis=0)
    border = np.unique(np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1])))
    pairs = all_pairs[~np.isin(all_pairs, border).any(axis=1)]
    visible = np.setdiff1d(np.unique(mask[mask > 0]), border)
    isolated = np.setdiff1d(visible, all_pairs.ravel())
    return pairs, isolated, len(visible)


def field_counts(reference, prediction, geometry=None):
    """Use whole-object areas and a global, one-to-one IoU matching at inclusive 0.50."""
    pairs, isolated, visible = field_geometry(reference) if geometry is None else geometry
    overlaps = instance_overlaps(reference, prediction)
    matched, _ = overlaps.matches(0.5)
    matched_ids = set(overlaps.reference_ids[matched])
    substantial = 2 * overlaps.intersections >= overlaps.reference_areas[overlaps.rows]
    covers = defaultdict(set)
    for row, column in zip(overlaps.rows[substantial], overlaps.columns[substantial]):
        covers[overlaps.reference_ids[row]].add(column)
    merged = sum(bool(covers[a] & covers[b]) for a, b in pairs)
    matched_per_pair = [(a in matched_ids) + (b in matched_ids) for a, b in pairs]
    _, split_ids = overlaps.errors()
    n_true, n_pred = len(overlaps.reference_ids), len(overlaps.predicted_ids)
    return {"pairs": len(pairs), "merged": int(merged), "separated": matched_per_pair.count(2),
            "one_matched": matched_per_pair.count(1), "neither_matched": matched_per_pair.count(0),
            "visible": visible, "isolated": len(isolated),
            "isolated_split": len(np.intersect1d(isolated, split_ids)),
            "n_true": n_true, "n_pred": n_pred, "count_abs_error": abs(n_true - n_pred),
            "tp": len(matched), "twice_tp": 2 * len(matched), "true_plus_pred": n_true + n_pred, "one": 1}


def _write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _mean(array):
    finite = array[np.isfinite(array)]
    return float(finite.mean()) if len(finite) else None


def _field_rates(numer, denom, metric):
    empty = 1.0 if metric == "instance_f1" else np.nan
    return np.divide(numer, denom, out=np.full(numer.shape, empty), where=denom > 0)


def _group_means(values, slices):
    # Eligibility is fixed by reference geometry for every arm and repeat.
    rows = []
    for indices in slices:
        allowed = indices[np.isfinite(values[0, indices])]
        rows.append(values[:, allowed].mean(axis=1) if len(allowed) else np.full(len(values), np.nan))
    return np.array(rows).T


def _intervals(values, bootstrap, seed):
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return (None,) * 6
    draws = np.random.default_rng(seed).integers(len(values), size=(bootstrap, len(values)))
    estimates = values[draws].mean(axis=1)
    lo, hi, lo_adjusted, hi_adjusted = np.quantile(estimates, [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3])
    leave_one_out = (values.sum() - values) / (len(values) - 1)
    return lo, hi, lo_adjusted, hi_adjusted, float(leave_one_out.min()), float(leave_one_out.max())


def _direction(delta, comparator):
    if not comparator or delta is None:
        return None
    return "M higher" if delta > 0 else "M lower" if delta < 0 else "equal"


def summarize(rows, bootstrap=10000, seed=2713):
    """Average fields inside groups, groups equally, and the three frozen fits equally."""
    if type(bootstrap) is not int or bootstrap < 1 or not rows:
        raise ValueError("At least one field and a positive bootstrap count are required")
    table = {(r["arm"], int(r["repeat"]), r["field_id"]): r for r in rows}
    fields = sorted({r["field_id"] for r in rows})
    expected = {(arm, rep, f) for arm in ARMS for rep in REPEATS for f in fields}
    if set(table) != expected or len(table) != len(rows):
        raise ValueError("Missing or duplicate field/arm/repeat observation")
    labels = [table["M", 1, f]["group"] for f in fields]
    groups = sorted(set(labels))
    for arm, rep, f in expected:
        first, obs = table["M", 1, f], table[arm, rep, f]
        if any(first[k] != obs[k] for k in ("group", "pairs", "isolated", "n_true", "visible")):
            raise ValueError(f"Field group or reference geometry differs for {f}")
    idx = [np.flatnonzero(np.array(labels) == g) for g in groups]
    summaries, comparisons, strata, per_seed = [], [], [], []
    for metric, (numer_key, denom_key) in ENDPOINTS.items():
        groups_by_arm, rates_by_arm, pooled_by_arm = {}, {}, {}
        for arm in ARMS:
            numer = np.array([[table[arm, rep, f][numer_key] for f in fields] for rep in REPEATS], float)
            denom = np.array([[table[arm, rep, f][denom_key] for f in fields] for rep in REPEATS], float)
            rates = _field_rates(numer, denom, metric)
            grouped = _group_means(rates, idx)
            pooled = _field_rates(numer.sum(axis=1), denom.sum(axis=1), metric)
            groups_by_arm[arm], rates_by_arm[arm], pooled_by_arm[arm] = grouped, rates, pooled
        panels = [(arm, "", groups_by_arm[arm], rates_by_arm[arm], pooled_by_arm[arm]) for arm in ARMS]
        for comparator in ("C", "B", "S"):
            panels.append(("M", comparator, groups_by_arm["M"] - groups_by_arm[comparator],
                           rates_by_arm["M"] - rates_by_arm[comparator],
                           pooled_by_arm["M"] - pooled_by_arm[comparator]))
        for arm, comparator, grouped, rates, pooled in panels:
            across_fits = grouped.mean(axis=0)
            estimate = _mean(across_fits)
            lo, hi, adj_lo, adj_hi, loo_min, loo_max = _intervals(across_fits, bootstrap, seed)
            meta = {"metric": metric, "arm": arm, "comparator": comparator}
            overview = {
                **meta, "estimate": estimate, "lo95": lo, "hi95": hi,
                "lo98333": adj_lo if comparator and metric == "merge_rate" else None,
                "hi98333": adj_hi if comparator and metric == "merge_rate" else None,
                "loo_min": loo_min, "loo_max": loo_max, "fields": len(fields),
                "eligible_fields": int(np.isfinite(rates[0]).sum()),
                "groups": len(groups), "eligible_groups": int(np.isfinite(across_fits).sum()),
                "repeats": len(REPEATS), "equal_field": _mean(rates), "pooled": _mean(pooled),
            }
            (comparisons if comparator else summaries).append(overview)
            for i, rep in enumerate(REPEATS):
                value = _mean(grouped[i])
                per_seed.append({**meta, "repeat": rep, "estimate": value, "direction": _direction(value, comparator),
                                 "equal_field": _mean(rates[i]), "pooled": _mean(pooled[i])})
            for j, group in enumerate(groups):
                gmeta = {**meta, "group": group, "fields": len(idx[j]),
                         "eligible_fields": int(np.isfinite(rates[0, idx[j]]).sum())}
                for i, rep in enumerate(REPEATS):
                    value = _mean(grouped[i:i+1, j])
                    strata.append({**gmeta, "repeat": str(rep), "estimate": value, "direction": _direction(value, comparator)})
                value = _mean(grouped[:, j])
                strata.append({**gmeta, "repeat": "mean", "estimate": value, "direction": _direction(value, comparator)})
    return {"summary.csv": summaries, "paired.csv": comparisons, "groups.csv": strata, "seeds.csv": per_seed}


def oracle_summary(rows):
    groups = sorted({r["group"] for r in rows})
    indices = [np.flatnonzero([r["group"] == g for r in rows]) for g in groups]
    output = []
    for metric, (n, d) in ENDPOINTS.items():
        numer, denom = (np.array([r[key] for r in rows], float) for key in (n, d))
        rates = _field_rates(numer, denom, metric)
        grouped = _group_means(rates[None], indices)
        output.append({"metric": metric, "eligible_groups": int(np.isfinite(grouped).sum()),
                       "eligible_fields": int(np.isfinite(rates).sum()), "estimate": _mean(grouped),
                       "equal_field": _mean(rates), "pooled": _mean(_field_rates(numer.sum(keepdims=True),
                                                                                 denom.sum(keepdims=True), metric))})
    return output


def _field_metadata(field):
    if field.group:
        group, kind = str(field.group), "documented single specimen"
    else:
        origin = (field.diagnosis or "unresolved", field.preparation or "unresolved")
        group, kind = " / ".join(origin), "diagnosis and preparation proxy"
    return {"field_id": field.id, "group": ("specimen / " if field.group else "proxy / ") + group,
            "group_type": kind, "diagnosis": field.diagnosis, "preparation": field.preparation}


def _load_models(study, device):
    lock = read_json(study / "frozen.json")
    if digest(study / "protocol.json") != lock["protocol_sha256"]:
        raise ValueError("Frozen training protocol checksum mismatch")
    protocol = read_json(study / "protocol.json")
    if (protocol["arms"], protocol["repeats"], protocol["budget"]) != (list(ARMS), list(REPEATS), 10):
        raise ValueError("Frozen matrix differs from the protocol")
    models, hashes = [], {}
    for rep in REPEATS:
        for arm in ARMS:
            key = f"n10/r{rep}/{arm}/segmenter.pt"
            path = study / key
            hashes[key] = digest(path)
            if hashes[key] != lock["sha256"][key]:
                raise ValueError(f"Frozen checkpoint mismatch at {key}")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            selection_key = f"n10/r{rep}/{arm}/selection.json"
            if digest(study / selection_key) != lock["sha256"][selection_key]:
                raise ValueError(f"Frozen fit selection mismatch at {selection_key}")
            selected = read_json(study / selection_key)
            if (payload["arm"], payload["seed"], payload["config"]) != (arm, selected["seed"], protocol["config"]):
                raise ValueError(f"Arm, seed, or settings mismatch at {key}")
            cfg = TrainConfig(**payload["config"])
            models.append((arm, rep, int(payload["seed"]), load_segmenter(path, device), cfg))
    if len({repr(m[-1]) for m in models}) != 1:
        raise ValueError("Unequal segmenter settings within the external matrix")
    return models, hashes


@torch.inference_mode()
def evaluate(data, study, output, device="cpu", bootstrap=10000, seed=2713):
    from .kromp_data import load_field, read_manifest

    start = perf_counter()
    data, study, output = Path(data), Path(study), Path(output)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    models, hashes = _load_models(study, device)
    fields = sorted((f for f in read_manifest(data) if f.split == "test"), key=lambda f: f.id)
    if not fields or len({f.id for f in fields}) != len(fields):
        raise ValueError("An official test split with unique field IDs is required")
    rows, oracle = [], []
    for f in fields:
        if digest(f.image) != f.image_sha256 or digest(f.mask) != f.mask_sha256:
            raise ValueError(f"External source checksum mismatch for {f.id}")
        image, reference = load_field(f)
        geom = field_geometry(reference)
        metadata = _field_metadata(f)
        foreground, boundary = targets(reference)
        ideal = separate_instances(foreground, boundary, models[0][-1])
        oracle.append({**metadata, **field_counts(reference, ideal, geom)})
        for arm, repeat, fit_seed, model, config in models:
            prediction = predict_instances(model, image, config, device)
            counts = field_counts(reference, prediction, geom)
            rows.append({**metadata, "arm": arm, "repeat": repeat, "seed": fit_seed, **counts})
        print(f"Scored all 12 frozen fits on {f.id}", flush=True)
    tables = summarize(rows, bootstrap, seed)
    output.mkdir(parents=True, exist_ok=True)
    _write_table(output / "fields.csv", rows)
    _write_table(output / "oracle_fields.csv", oracle)
    _write_table(output / "oracle_summary.csv", oracle_summary(oracle))
    coverage = []
    for group in sorted({r["group"] for r in oracle}):
        members = [r for r in oracle if r["group"] == group]
        coverage.append({"group": group, "group_type": members[0]["group_type"], "fields": len(members),
                         "fields_with_pairs": sum(r["pairs"] > 0 for r in members),
                         "fields_with_isolated": sum(r["isolated"] > 0 for r in members),
                         **{k: sum(r[k] for r in members) for k in ("pairs", "isolated", "visible", "n_true")}})
    _write_table(output / "group_sizes.csv", coverage)
    for name, values in tables.items():
        _write_table(output / name, values)
    write_json(output / "evaluation.json", {
        "split": "test", "scale": "native pixels", "fields": len(fields), "checkpoints": len(models),
        "bootstrap_draws": bootstrap, "bootstrap_seed": seed, "source_frozen_sha256": digest(study / "frozen.json"),
        "schedule": read_json(study / "protocol.json")["schedule"],
        "analysis_source_sha256": digest(Path(__file__)), "data_loader_sha256": digest(Path(__file__).with_name("kromp_data.py")),
        "data_manifest_sha256": digest(data / "manifest.csv"), "data_provenance_sha256": digest(data / "provenance.json"),
        "segmenter_sha256": hashes, "runtime": hardware(device), "elapsed_seconds": perf_counter() - start,
        "primary": "Merged touching pairs divided by all eligible fully visible touching reference pairs per field.",
        "group_assignment": "Single-specimen provenance where available, otherwise diagnosis and preparation "
                            "pooled across modalities as a conservative source proxy. Unverified biological independence.",
        "aggregation": "Equal fields within source groups, equal eligible groups, equal frozen repeats. "
                       "Group bootstrap intervals conditional on these fits. Blank entries indicate undefined denominators or intervals.",
        "contrasts": "M minus comparator. Lower merge, isolated split and count error favor M. "
                     "Familywise 98.333% marginal intervals adjust the three primary-endpoint comparisons.",
    })
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data/kromp"))
    cli.add_argument("--study", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = cli.parse_args()
    print(evaluate(args.data, args.study, args.out, args.device))


if __name__ == "__main__":
    main()
