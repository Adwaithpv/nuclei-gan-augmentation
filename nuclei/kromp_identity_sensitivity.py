"""Rescore the primary contrast after omitting fields with discrepant source geometry."""

import argparse
import csv
from pathlib import Path

from .kromp_eval import _write_table, summarize
from .study import digest, read_json


def compare(scores: Path, cohort: Path, out: Path):
    evaluation = read_json(scores / "evaluation.json")
    audit = read_json(cohort / "identity_audit.json")
    if evaluation["schedule"] != "long":
        raise ValueError("The identity sensitivity uses the primary long schedule.")
    manifest_hash = digest(cohort / "manifest.csv")
    if evaluation["data_manifest_sha256"] != manifest_hash or audit["manifest_sha256"] != manifest_hash:
        raise ValueError("The scores and the source identity audit must use the same corrected Kromp manifest.")
    if digest(cohort / "audit_fields.csv") != audit["audit_fields_sha256"]:
        raise ValueError("The field audit differs from the recorded identity audit.")
    with (cohort / "audit_fields.csv").open(encoding="utf-8", newline="") as handle:
        expected = {r["field_id"]: int(r["decoded_ids"]) for r in csv.DictReader(handle) if r["split"] == "test"}
    with (scores / "fields.csv").open(encoding="utf-8", newline="") as handle:
        observations = list(csv.DictReader(handle))
    field_ids = {r["field_id"] for r in observations}
    if field_ids != expected.keys() or any(int(r["n_true"]) != expected[r["field_id"]] for r in observations):
        raise ValueError("The field counts must agree with the source-checked reference masks.")

    # The first two fields have pixels on both sides of the TIFF/SVG footprint difference.
    # The Wilms field also has value collisions and constitutes a group of its own.
    footprint_fields = {"normal_40", "otherspecimen_1"}
    wilms = {"otherspecimen_3"}
    if not (footprint_fields | wilms) <= field_ids:
        raise ValueError("The audited fields are missing from the scores.")
    estimates = []
    for omit in (set(), footprint_fields, wilms, footprint_fields | wilms):
        subset = [r for r in observations if r["field_id"] not in omit]
        tables = summarize(subset, evaluation["bootstrap_draws"], evaluation["bootstrap_seed"])
        for row in tables["paired.csv"]:
            if row["comparator"] == "C":
                estimates.append({"omitted_fields": ",".join(sorted(omit)), **row})
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_table(out, estimates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=Path("results/kromp_comparison/long"))
    parser.add_argument("--cohort", type=Path, default=Path("results/kromp_comparison/cohort"))
    parser.add_argument("--out", type=Path, default=Path("results/kromp_comparison/identity_sensitivity.csv"))
    args = parser.parse_args()
    compare(args.scores, args.cohort, args.out)
