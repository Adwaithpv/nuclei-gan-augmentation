"""Post-hoc Kromp stress test of the frozen Bilkent-trained refinement."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import kromp_data
from .check_kromp_results import source_inventory
from .check_refinement_eval import audit
from .kromp_eval import ENDPOINTS, REPEATS, _field_metadata, _write_table
from .refinement_eval import _load_fits, _read_rows, score_cohort
from .study import digest, lock_record, read_json, write_json


SCOPE = ("Post-hoc Kromp stress test. Groups follow the previously published single-specimen labels "
         "and diagnosis/preparation proxies. Neither biological independence nor source representativeness "
         "is established. All intervals condition on the three frozen fits.")


def _snapshot(args):
    primary = read_json(args.primary / "freeze.json")
    calibration = read_json(args.primary / "calibration.json")
    scores = args.published / "long"
    previous = read_json(scores / "evaluation.json")
    if (primary["parameters"] != calibration["parameters"] or
            primary["calibration_sha256"] != digest(args.primary / "calibration.json") or
            primary["study_sha256"] != previous["source_frozen_sha256"] or
            primary["study_sha256"] != digest(args.study / "frozen.json")):
        raise ValueError("The stress test requires the original refinement and the same frozen C fits")
    for key, saved in primary["source_fit_sha256"].items():
        if digest(args.study / key) != saved or (key.endswith(".pt") and previous["segmenter_sha256"][key] != saved):
            raise ValueError(f"Published and frozen C fits differ at {key}")
    for name, saved in primary["source_sha256"].items():
        if digest(Path(__file__).with_name(name)) != saved:
            raise ValueError(f"Primary scoring dependency differs at {name}")
    if (previous["data_manifest_sha256"] != digest(args.data / "manifest.csv")
            or previous["data_provenance_sha256"] != digest(args.data / "provenance.json")
            or previous["data_loader_sha256"] != digest(Path(kromp_data.__file__))):
        raise ValueError("Kromp inputs differ from the corrected publication")
    fields, changed = source_inventory(args.data, args.published / "cohort")
    published_audit = read_json(args.published / "audit.json")
    if (changed != published_audit["changed_label_fields"]
            or published_audit["schedules"]["long"]["fields_csv_sha256"] != digest(scores / "fields.csv")):
        raise ValueError("Corrected label identities or published comparison scores differ")
    cohort = [replace(f, group=_field_metadata(f)["group"]) for f in sorted(fields.values(), key=lambda f: f.id)]
    original = _read_rows(scores / "oracle_fields.csv")
    census = {r["field_id"]: {**r, "nuclei": int(r["n_true"])} for r in original}
    if (len(census) != len(original) or {f.id: f.group for f in cohort} != {k: r["group"] for k, r in census.items()}):
        raise ValueError("Kromp official test cohort and published group assignments disagree")
    snapshot = {
        "role": "Post-hoc retrospective stress test, specified after the Aitslab primary outcome",
        "primary_freeze_sha256": digest(args.primary / "freeze.json"), "scope": SCOPE,
        "calibration_sha256": primary["calibration_sha256"], "parameters": primary["parameters"],
        "study_sha256": primary["study_sha256"], "source_fit_sha256": primary["source_fit_sha256"],
        "data_manifest_sha256": previous["data_manifest_sha256"], "data_provenance_sha256": previous["data_provenance_sha256"],
        "identity_audit_sha256": digest(args.data / "identity_audit.json"),
        "published_audit_sha256": digest(args.published / "audit.json"), "published_fields_sha256": digest(scores / "fields.csv"),
        "published_oracle_sha256": digest(scores / "oracle_fields.csv"), "source_sha256": digest(Path(__file__)),
        "group_assignments": {f.id: f.group for f in cohort}, "device": primary["device"],
        **{key: primary[key] for key in ("fixed_repeats", "bootstrap_draws", "bootstrap_seed", "strict_intersection")},
        "within_group": "Per-group descriptive paired field bootstrap, fixed training fits, blank interval for "
                        "fewer than two eligible fields. Plate or patient population effects cannot be inferred.",
    }
    return snapshot, cohort, census


def group_intervals(rows, bootstrap, seed):
    fields = {(r["field_id"], int(r["repeat"]), r["arm"]): r for r in rows}
    groups = defaultdict(set)
    for r in rows:
        groups[r["group"]].add(r["field_id"])
    result = []
    for metric, (numer, denom) in ENDPOINTS.items():
        for group, members in sorted(groups.items()):
            field_effects = []
            for fid in sorted(members):
                effects = []
                for rep in REPEATS:
                    paired = []
                    for arm in ("C", "R"):
                        row = fields[fid, rep, arm]
                        n = int(row[denom])
                        if n:
                            paired.append(int(row[numer]) / n)
                        elif metric == "instance_f1":
                            paired.append(1.0)
                    if len(paired) == 2:
                        effects.append(paired[1] - paired[0])
                if effects:
                    field_effects.append(np.mean(effects))
            n = len(field_effects)
            lo = hi = None
            if n >= 2:
                rng = np.random.default_rng(seed)
                draws = rng.choice(field_effects, size=(bootstrap, n)).mean(axis=1)
                lo, hi = np.quantile(draws, [0.025, 0.975])
            result.append(dict(metric=metric, group=group, contrast="R-C", fields=len(members),
                               eligible_fields=n, estimate=np.mean(field_effects) if n else None,
                               field_bootstrap_lo95=lo, field_bootstrap_hi95=hi))
    return result


def run(args):
    snapshot, fields, census = _snapshot(args)
    lock = args.out / "freeze.json"
    if args.phase == "freeze":
        lock_record(lock, snapshot)
        return lock
    if not lock.exists() or read_json(lock) != snapshot:
        raise ValueError("The current retrospective inputs must match their own pre-inference freeze")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = snapshot["device"]
    score_cohort("kromp", fields, census, kromp_data.load_field, _load_fits(args.study, device),
                 snapshot["parameters"], device, args.out, lock, "post-hoc retrospective", scope=SCOPE)
    measured = _read_rows(args.out / "fields.csv")
    prior = {(r["field_id"], r["repeat"]): r for r in _read_rows(args.published / "long" / "fields.csv") if r["arm"] == "C"}
    verified = set()
    for row in measured:
        if row["arm"] == "C":
            key = (row["field_id"], row["repeat"])
            if key in verified or any(prior[key][k] != v for k, v in row.items()):
                raise ValueError(f"Frozen C counts differ from the corrected original publication at {key}")
            verified.add(key)
    if len(verified) != 111 or verified != prior.keys():
        raise ValueError("Incomplete C score replay")
    metadata = read_json(args.out / "evaluation.json")
    write_json(args.out / "evaluation.json", {**metadata, "released_C_rows_reproduced": len(verified)})
    _write_table(args.out / "within_group_effects.csv", group_intervals(measured, snapshot["bootstrap_draws"],
                                                                        snapshot["bootstrap_seed"]))
    audit(args.out, lock, args.out / "audit.json")
    return args.out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "evaluate"))
    p.add_argument("--primary", type=Path, default=Path("results/contact_refinement"))
    p.add_argument("--out", type=Path, default=Path("results/contact_refinement/kromp"))
    p.add_argument("--study", type=Path, default=Path("results/contrast_study_long"))
    p.add_argument("--published", type=Path, default=Path("results/kromp_comparison"))
    p.add_argument("--data", type=Path, default=Path("data/kromp"))
    print(run(p.parse_args()))
