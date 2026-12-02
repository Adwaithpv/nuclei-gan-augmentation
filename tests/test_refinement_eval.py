import csv
from types import SimpleNamespace

import pytest

from nuclei import refinement_eval as analysis
from nuclei.check_refinement_eval import audit
from nuclei.study import digest, write_json


def test_equal_plate_estimate_excludes_only_fields_without_endpoint_support():
    rows = []
    for rep in analysis.REPEATS:
        for arm in analysis.ARMS:
            for field, group, pairs in [("a", "P1", 2), ("b", "P1", 4), ("c", "P2", 10), ("d", "P3", 0)]:
                merged = pairs if arm == "C" else (pairs // 2 if group == "P1" else 0)
                rows.append(dict(field_id=field, group=group, arm=arm, repeat=rep, pairs=pairs,
                                 merged=merged, separated=pairs-merged, isolated=20, isolated_split=0,
                                 n_true=30, visible=28, twice_tp=20, true_plus_pred=61,
                                 count_abs_error=1, one=1))
    tables, decision = analysis._paired_statistics(rows, "external", bootstrap=1000)
    row = next(r for r in tables["paired.csv"] if r["metric"] == "merge_rate")
    assert row["arm"] == "R-C"
    assert (row["estimate"], row["lo95"], row["hi95"]) == (-.75, -1., -.5)
    assert row["eligible_fields"] == 3 and row["zero_denominator_fields"] == 1
    assert row["eligible_groups"] == 2 and row["groups_without_eligible_fields"] == 1
    assert row["pooled"] == pytest.approx(-13/16) and row["equal_field"] == pytest.approx(-2/3)
    assert (row["within_group_lo95"], row["within_group_hi95"]) == (-.75, -.75)
    assert decision["strict_intersection"]["status"] == "met"
    assert "plates" in decision["scope"] and "W" not in {r["arm"] for r in tables["summary.csv"]}


def test_bilkent_replay_requires_an_exact_comparator_row_for_every_prior_field_fit(tmp_path):
    path = tmp_path / "prior.csv"
    row = dict(field_id="original", repeat=1, arm="C", pairs=3, separated=1, isolated_split=2)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
        writer.writerow({**row, "arm": "W", "separated": 0})
    assert analysis.verify_bilkent_baseline([row, {**row, "arm": "R"}], path) == 1
    with pytest.raises(ValueError, match="field-level scores"):
        analysis.verify_bilkent_baseline([{**row, "isolated_split": 0}], path)
    with pytest.raises(ValueError, match="inventories"):
        analysis.verify_bilkent_baseline([row, row], path)


def test_prediction_requires_an_existing_exact_prescoring_freeze(tmp_path, monkeypatch):
    args = SimpleNamespace(out=tmp_path)
    with pytest.raises(ValueError, match="before prediction"):
        analysis.evaluate(args)
    write_json(tmp_path / "freeze.json", {"cohort": "old"})
    monkeypatch.setattr(analysis, "_input_snapshot", lambda a: ({"cohort": "changed"}, {}))
    with pytest.raises(ValueError, match="pre-scoring freeze"):
        analysis.evaluate(args)


def test_refinement_transition_columns_retain_the_comparator_for_harmful_merges():
    base = analysis.fresh_eval.transitions([(True, 0), (False, 2)], [(False, 2), (True, 0)])
    named = analysis._transition_names(base)
    assert named["c_only_both_r"] == named["r_only_both_c"] == 1
    assert named["c_only_merges"] == named["r_only_merges"] == 1


def test_independent_audit_reconciles_counts_intervals_and_the_joint_decision(tmp_path):
    fields, pairs, changes = [], [], []
    for rep in analysis.REPEATS:
        for fid in ("a", "b"):
            common = dict(field_id=fid, group=fid, repeat=rep)
            pairs.append(dict(**common, a=3, b=5, C_merged=1, C_matches=0, R_merged=0, R_matches=2))
            transition = analysis.fresh_eval.transitions([(True, 0)], [(False, 2)])
            changes.append({**common, **analysis._transition_names(transition)})
            for arm in analysis.ARMS:
                method = int(arm == "R")
                fields.append(dict(**common, arm=arm, pairs=1, merged=1-method, separated=method,
                                   neither_matched=1-method, one_matched=0, n_true=3, visible=3,
                                   isolated=1, isolated_split=0, true_plus_pred=6, twice_tp=2+4*method,
                                   one=1, count_abs_error=0))
    tables, decision = analysis._paired_statistics(fields, "external", bootstrap=100)
    for file, records in (("paired.csv", tables["paired.csv"]), ("fields.csv", fields),
                          ("transitions.csv", changes), ("pairs.csv", pairs)):
        analysis._write_table(tmp_path / file, records)
    lock = tmp_path / "freeze.json"
    write_json(lock, dict(fixed_repeats=[1, 2, 3], bootstrap_draws=100, bootstrap_seed=2713))
    write_json(tmp_path / "evaluation.json", {"freeze_sha256": digest(lock)})
    write_json(tmp_path / "decision.json", decision)
    assert audit(tmp_path, lock, tmp_path / "audit.json")["strict_decision"] == "met"
    pairs[0]["R_matches"] = 1
    analysis._write_table(tmp_path / "pairs.csv", pairs)
    with pytest.raises(ValueError, match="Pair marginals"):
        audit(tmp_path, lock, tmp_path / "audit.json")
