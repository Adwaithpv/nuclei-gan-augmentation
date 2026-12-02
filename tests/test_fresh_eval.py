import pytest

from nuclei.fresh_eval import REPEATS, _coverage, _transition_totals, summarize, transitions


def _panel(extra_split=0):
    rows = []
    for rep in REPEATS:
        for arm in ("C", "W"):
            for field, group, pairs in [("a", "Huh7", 10), ("b", "Huh7", 20), ("c", "HepG2", 4)]:
                merged = pairs if arm == "C" else (0 if field == "c" else pairs // 2)
                rows.append({"arm": arm, "repeat": rep, "field_id": field, "group": group,
                             "pairs": pairs, "merged": merged, "separated": pairs - merged, "isolated": 200,
                             "isolated_split": 1 + (extra_split if arm == "W" else 0),
                             "n_true": 250, "visible": 210, "tp": 150, "twice_tp": 300,
                             "true_plus_pred": 500, "one": 1, "count_abs_error": 0})
    return rows


def test_two_line_interval_and_exploratory_noninferiority():
    tables, decision = summarize(_panel(extra_split=1), bootstrap=1000)
    merged = next(r for r in tables["paired.csv"] if r["metric"] == "merge_rate")
    assert merged["estimate"] == pytest.approx(-0.75)
    assert (merged["lo95"], merged["hi95"]) == (-1.0, -0.5)
    assert (merged["fixed_line_lo95"], merged["fixed_line_hi95"]) == (-0.75, -0.75)
    assert merged["equal_field"] == pytest.approx(-2 / 3)
    assert merged["pooled"] == pytest.approx(-19 / 34)
    assert decision["strict_intersection"]["status"] == "not_demonstrated"
    assert decision["exploratory_plus_one_percentage_point"]["status"] == "met"
    criteria = decision["strict_intersection"]["criteria"]
    assert criteria["merge_rate"]["met"] and criteria["separation_rate"]["met"]
    assert not criteria["isolated_split_rate"]["met"]
    # Equality at the strict zero split margin is explicitly allowed.
    assert summarize(_panel(), bootstrap=500)[1]["strict_intersection"]["status"] == "met"


def test_missing_denominator_one_group_or_repeated_row_prevents_joint_claim():
    rows = _panel()
    for r in rows:
        if r["group"] == "Huh7":
            r.update(isolated=0, isolated_split=0)
    tables, decision = summarize(rows, bootstrap=100)
    split = next(r for r in tables["paired.csv"] if r["metric"] == "isolated_split_rate")
    assert (split["eligible_fields"], split["zero_denominator_fields"], split["eligible_groups"]) == (1, 2, 1)
    assert split["lo95"] is split["hi95"] is None
    assert decision["strict_intersection"]["status"] == "inconclusive_missing_interval"
    assert decision["exploratory_plus_one_percentage_point"]["status"] == "inconclusive_missing_interval"
    with pytest.raises(ValueError, match="Duplicate or missing"):
        summarize(rows + rows[:1])


def test_pair_transition_accounting_and_zero_denominators():
    c = [(True, 1), (True, 0), (True, 0), (False, 2), (True, 0), (False, 2)]
    w = [(False, 2), (False, 0), (False, 1), (True, 0), (True, 1), (False, 2)]
    obs = transitions(c, w)
    assert (obs["pairs"], obs["c_only_merges"], obs["w_only_merges"]) == (6, 3, 1)
    assert (obs["c_only_both_w"], obs["c_only_one_w"], obs["c_only_neither_w"]) == (1, 1, 1)
    assert (obs["w_only_both_c"], obs["both_merge"], obs["neither_merge"]) == (1, 1, 1)
    with pytest.raises(ValueError, match="identical"):
        transitions(c, w[:1])
    paired = [{"group": "G", "repeat": r, **obs} for r in REPEATS]
    totals = _transition_totals(paired)[-1]
    assert totals["pairs"] == 18 and totals["c_only_both_w"] == 3
    oracle = [{"group": "G", "pairs": 0, "isolated": 3, "n_true": 3, "visible": 3}]
    assert _coverage(oracle)[-1]["fields_without_pairs"] == 1
