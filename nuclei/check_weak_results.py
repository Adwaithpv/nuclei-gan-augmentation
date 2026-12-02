"""Independently check the Bilkent cohort, pair-level outcomes, estimates and four pixel replays."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import hashlib
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .check_kromp_results import ENDPOINTS, check_number, read_json, recompute, require, rows, sha
from .fresh_data import ARCHIVE_NAME, FOLDERS, SHA256, load_field, read_manifest
from .study import write_json


def reference_objects(mask):
    """Extract each object's immediate four-connected neighbors directly from its pixel footprint."""
    border_ids = set(np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]]))
    complete, isolated, pairs = {}, set(), set()
    for ident, bbox in enumerate(ndi.find_objects(mask), 1):
        if bbox is None or ident in border_ids:
            continue
        region = tuple(slice(max(s.start - 1, 0), min(n, s.stop + 1)) for s, n in zip(bbox, mask.shape))
        patch = mask[region]
        footprint = patch == ident
        neighbors = set(np.unique(patch[ndi.binary_dilation(footprint) & ~footprint])) - {0}
        complete[ident] = (region, footprint)
        if not neighbors:
            isolated.add(ident)
        pairs.update((ident, int(n)) for n in neighbors if n > ident and n not in border_ids)
    return complete, isolated, pairs


def pixel_counts(mask, predicted):
    complete, isolated, pairs = reference_objects(mask)
    ids, sizes = np.unique(predicted, return_counts=True)
    pred_size = dict(zip(ids.tolist(), sizes.tolist()))
    majority, split = {}, 0
    for i, (region, footprint) in complete.items():
        overlaps = Counter(predicted[region][footprint].tolist())
        area = int(footprint.sum())
        majority[i] = {k for k, hits in overlaps.items() if k and hits * 2 >= area}
        if i in isolated and sum(2 * n >= pred_size[k] for k, n in overlaps.items() if k) >= 2:
            split += 1
    merged = {pair for pair in pairs if majority[pair[0]] & majority[pair[1]]}
    return {"pairs": len(pairs), "merged": len(merged), "isolated": len(isolated), "isolated_split": split}, merged


def check_sources(data, cohort):
    archive = data / "archives" / ARCHIVE_NAME
    manifest = data / "manifest.csv"
    lock = read_json(cohort / "cohort.json")
    require(sha(archive) == SHA256 == lock["archive_sha256"], "Wrong official Bilkent archive")
    require(sha(manifest) == sha(cohort / "manifest.csv") == lock["manifest_sha256"], "Field manifest mismatch")
    require(sha(cohort / "fields.csv") == lock["fields_csv_sha256"], "Eligibility inventory differs from freeze")
    overlap = read_json(cohort / "overlap.json")
    require(overlap["flagged_pairs"] == len(rows(cohort / "flags.csv")) == 0 and
            sum(overlap["compared_pairs"].values()) == 61 * (79 + 200) + 61 * 60 // 2, "Overlap audit coverage")
    fields = read_manifest(data)
    test, expected_pairs, ref_counts = {}, {}, {}
    inventory_rows = rows(cohort / "fields.csv")
    inventory = {r["field_id"]: r for r in inventory_rows}
    require(len(fields) == len(inventory) == len(inventory_rows) == 61, "Duplicate or missing inventory")
    with ZipFile(archive) as src:
        for f in fields:
            folder = next(k for k, spec in FOLDERS.items() if spec == (f.split, f.group))
            path = f"NucleusSegDataExtended/{folder}/{f.id}"
            jpg, gold = src.read(path + ".jpg"), src.read(path + ".gold")
            require(sha(f.mask) == f.mask_sha256 and sha(f.image) == f.image_sha256 and
                    hashlib.sha256(jpg).hexdigest() == f.source_jpeg_sha256 and
                    hashlib.sha256(gold).hexdigest() == f.source_gold_sha256, f"Provenance of {f.id}")
            if f.split != "test":
                continue
            test[f.id] = f
            # Decode the source independently of the loader's .gold parser.
            source_mask = np.loadtxt(BytesIO(gold), dtype=np.int32, skiprows=1)
            with Image.open(BytesIO(jpg)) as src_image, Image.open(f.image) as image, Image.open(f.mask) as mask:
                require(np.array_equal(np.asarray(src_image)[..., 2], np.asarray(image)), f"Blue channel of {f.id}")
                require(np.array_equal(source_mask, np.asarray(mask)), f"Label raster of {f.id}")
            complete, isolated, pairs = reference_objects(source_mask)
            ref_counts[f.id] = dict(n_true=len(set(np.unique(source_mask)) - {0}), pairs=len(pairs),
                                    visible=len(complete), isolated=len(isolated))
            for k, n in ref_counts[f.id].items():
                require(n == int(inventory[f.id]["nuclei" if k == "n_true" else k]), f"Reference count {f.id}/{k}")
            expected_pairs[f.id] = pairs
    totals = Counter()
    for value in ref_counts.values():
        totals.update(value)
    require(Counter(f.group for f in test.values()) == {"Huh7": 11, "HepG2": 25} and
            totals["n_true"] == 2203 and totals["pairs"] == 715, "Original split or reference cohort differs")
    return test, expected_pairs, ref_counts, totals


def check_fits(study, evaluation):
    lock = read_json(study / "frozen.json")
    protocol = read_json(study / "protocol.json")
    require(sha(study / "frozen.json") == evaluation["freeze_sha256"] and
            sha(study / "protocol.json") == lock["protocol_sha256"] and protocol["target_gap_scale"] == .28,
            "Unexpected training freeze or intervention")
    source = (study / lock["comparator"]["root"]).resolve()
    original = read_json(source / "frozen.json")
    require(sha(source / "frozen.json") == lock["comparator"]["frozen_sha256"] and
            lock["comparator"] == protocol["comparator"], "Comparison freeze mismatch")
    roots = {"C": source, "W": study}
    source_split = rows(Path(__file__).with_name("bbbc039_splits.csv"))
    train = sorted(r["id"] for r in source_split if r["split"] == "train")
    val = [r["id"] for r in source_split if r["split"] == "validation"]
    for arm, root in roots.items():
        checksums = lock["comparator"]["sha256"] if arm == "C" else lock["sha256"]
        for rep in (1, 2, 3):
            first = f"n10/r{rep}/{arm}/"
            for n in ("segmenter.pt", "renderer.pt", "training.json", "selection.json"):
                p = first + n
                require(sha(root / p) == checksums[p] and (arm != "C" or checksums[p] == original["sha256"][p]),
                        f"Frozen {arm} input differs at {p}")
                if n in ("segmenter.pt", "selection.json"):
                    require(checksums[p] == evaluation["fit_sha256"][p], f"Evaluation provenance at {p}")
            selected = read_json(root / first / "selection.json")
            ids = [train[i] for i in np.random.default_rng(3970 + rep).permutation(len(train))[:10]]
            require(selected["seed"] == 3970 + rep and selected["train_ids"] == ids and selected["validation_ids"] == val,
                    f"BBBC039 field access differs at {first}")
    return roots


def check_rows(scored, fields, ref_counts, expected_pairs):
    observations = {}
    for row in rows(scored / "fields.csv"):
        f, rep, arm = row["field_id"], int(row["repeat"]), row["arm"]
        key = (arm, rep, f)
        require(key not in observations and fields[f].group == row["group"] and int(row["seed"]) == 3970 + rep,
                f"Invalid field observation {key}")
        v = {k:int(n) for k, n in row.items() if k not in ("field_id", "arm", "repeat", "group", "seed")}
        require(all(v[k] == n for k, n in ref_counts[f].items()), f"Changed reference denominator at {key}")
        require(v["count_abs_error"] == abs(v["n_true"] - v["n_pred"]) and v["isolated_split"] <= v["isolated"]
                and v["twice_tp"] == 2*v["tp"] and v["true_plus_pred"] == v["n_true"]+v["n_pred"],
                f"Invalid arithmetic {key}")
        observations[key] = dict(v, group=row["group"])
    require(set(observations) == {(a,r,f) for a in "CW" for r in (1,2,3) for f in fields}, "Incomplete field panel")
    pair_status, counts = {}, defaultdict(Counter)
    for r in rows(scored / "pairs.csv"):
        f, rep, a, b = r["field_id"], int(r["repeat"]), int(r["a"]), int(r["b"])
        key = (f, rep, a, b)
        require(key not in pair_status and r["group"] == fields[f].group, f"Duplicate pair or stratum at {key}")
        pair_status[key] = {}
        for arm in "CW":
            merged, matches = int(r[arm + "_merged"]), int(r[arm + "_matches"])
            require(merged in (0,1) and matches in (0,1,2), f"Invalid pair status {key}/{arm}")
            pair_status[key][arm] = merged
            counts[arm,rep,f].update({"pairs":1,"merged":merged,
                                      ("neither_matched", "one_matched", "separated")[matches]:1})
    require(set(pair_status) == {(f,rep,a,b) for f in fields for rep in (1,2,3) for a,b in expected_pairs[f]},
            "Pair status table differs from direct source mask geometry")
    for key, v in observations.items():
        require(all(v[k] == counts[key][k] for k in ("pairs","merged","separated","one_matched","neither_matched")),
                f"Pair-level and field-level observations disagree at {key}")
    return observations, pair_status


def check_statistics(scored, panel):
    sheet = rows(scored / "summary.csv") + rows(scored / "paired.csv")
    require(len(sheet) == 15 and {(r["arm"],r["metric"]) for r in sheet} ==
            {(a,m) for a in ["C","W","W-C"] for m in ENDPOINTS}, "Incomplete endpoint tables")
    results = {}
    for row in sheet:
        arm, metric = row["arm"], row["metric"]
        a = "W" if arm == "W-C" else arm
        groups, uniform, pooled = recompute(panel, metric, a)
        if arm == "W-C":
            other, other_uniform, other_pooled = recompute(panel, metric, "C")
            uniform -= other_uniform
            pooled -= other_pooled
            groups = {g: v - other[g] for g, v in groups.items()}
        values = [groups[g] for g in sorted(groups)]
        value = fmean(values)
        # Only two equally weighted source strata. Each extreme has probability 1/4
        # in the resampling distribution, so both nominal 95% limits are exact extrema.
        require(len(values) == 2, "Expected two eligible cell lines")
        numbers = dict(estimate=value, equal_field=uniform, pooled=pooled, lo95=min(values), hi95=max(values),
                       loo_min=min(values), loo_max=max(values))
        rng = np.random.default_rng(2713)
        draws = []
        for group in sorted(groups):
            per_field = []
            for f in sorted({f for (_, _, f), obs in panel.items() if obs["group"] == group}):
                profiles = {k: recompute({key: obs for key,obs in panel.items() if key[2] == f}, metric, k)[0]
                            for k in ("C","W")}
                if group in profiles[a]:
                    v = profiles[a][group] - (profiles["C"][group] if arm == "W-C" else 0)
                    per_field.append(v)
            draws.append(rng.choice(per_field, size=(10000, len(per_field)), replace=True).mean(axis=1))
        lo, hi = np.percentile(np.mean(draws, axis=0), (2.5,97.5))
        numbers.update(fixed_line_lo95=lo,fixed_line_hi95=hi)
        for name, n in numbers.items():
            check_number(row[name], n, f"{arm}/{metric}/{name}")
        if arm == "W-C":
            results[metric] = dict(numbers, lines=groups)
    dec = read_json(scored / "decision.json")
    for name, split_limit in (("strict_intersection", 0), ("exploratory_plus_one_percentage_point", .01)):
        conditions = {"merge_rate": results["merge_rate"]["hi95"] < 0,
                      "separation_rate": results["separation_rate"]["lo95"] > 0,
                      "isolated_split_rate": results["isolated_split_rate"]["hi95"] <= split_limit}
        require(all(dec[name]["criteria"][m]["met"] == yes for m,yes in conditions.items()) and
                dec[name]["status"] == ("met" if all(conditions.values()) else "not_demonstrated"),
                f"Decision inconsistent with independently computed bounds at {name}")
    return results


def replays(fields, roots, panel, pairs, device):
    import torch
    from .training import TrainConfig, load_segmenter, predict_instances

    torch.set_num_threads(min(4,torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    selected = [min(f.id for f in fields.values() if f.group == group) for group in sorted({f.group for f in fields.values()})]
    results = []
    for ident in selected:
        image, mask = load_field(fields[ident])
        for arm, root in roots.items():
            segmenter = load_segmenter(root / f"n10/r1/{arm}/segmenter.pt", device)
            options = TrainConfig(**read_json(root / "protocol.json")["config"])
            predicted = predict_instances(segmenter, image, options, device)
            counts, merged = pixel_counts(mask, predicted)
            require(all(panel[arm,1,ident][k] == v for k,v in counts.items()), f"Raw pixel replay {ident}/{arm}")
            stored = {(a,b) for (f,rep,a,b),v in pairs.items() if f == ident and rep == 1 and v[arm]}
            require(stored == merged, f"Pair identities disagree in pixel replay {ident}/{arm}")
            results.append(dict(field_id=ident, group=fields[ident].group, arm=arm, repeat=1, **counts))
    return results


def run(data, study, scored, output):
    fields, eligible, counts, totals = check_sources(data, output / "cohort")
    evaluation = read_json(scored / "evaluation.json")
    require(evaluation["input_manifest_sha256"] == sha(data / "manifest.csv") and
            evaluation["data_loader_sha256"] == sha(Path(__file__).with_name("fresh_data.py")) and
            evaluation["source_sha256"] == sha(Path(__file__).with_name("fresh_eval.py")), "Scoring inputs differ")
    roots = check_fits(study, evaluation)
    panel, pairs = check_rows(scored, fields, counts, eligible)
    stats = check_statistics(scored, panel)
    result = {"archive_sha256": SHA256, "manifest_sha256": sha(data / "manifest.csv"),
              "score_sha256": {name:sha(scored/name) for name in ("fields.csv","pairs.csv","summary.csv","paired.csv","decision.json")},
              "source_sha256": sha(__file__), "frozen_sha256": sha(study / "frozen.json"),
              "fields":len(fields), "fields_by_cell_line":dict(Counter(f.group for f in fields.values())),
              "reference":dict(totals), "field_fit_rows":len(panel),"pair_fit_rows":len(pairs),
              "W_minus_C":stats, "direct_pixel_replays":replays(fields, roots, panel, pairs, evaluation["device"]["device"])}
    write_json(output / "audit.json", result)
    return output / "audit.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/fresh"))
    parser.add_argument("--study", type=Path, default=Path("results/weak_study"))
    parser.add_argument("--scored", type=Path, default=Path("results/fresh_comparison"))
    parser.add_argument("--output", type=Path, default=Path("results/weak_transfer"))
    print(run(**vars(parser.parse_args())))
