from nuclei.kromp_eval import REPEATS
from nuclei.refinement_kromp import group_intervals


def test_signed_field_bootstrap_stays_within_each_source_group_and_uses_defined_fields():
    rows = []
    cases = [("g1", "a", 2, 2), ("g1", "b", 2, 0), ("g2", "c", 1, 1), ("g2", "d", 0, 0)]
    for rep in REPEATS:
        for group, fid, pairs, change in cases:
            for arm in ("C", "R"):
                merged = pairs - (change if arm == "R" else 0)
                rows.append(dict(field_id=fid, group=group, arm=arm, repeat=rep, pairs=pairs,
                                 merged=merged, separated=pairs-merged, isolated=2, isolated_split=0,
                                 twice_tp=4, true_plus_pred=6, count_abs_error=0, one=1))
    result = {r["group"]: r for r in group_intervals(rows, 1000, 2713) if r["metric"] == "merge_rate"}
    assert result["g1"]["estimate"] == -.5
    assert (result["g1"]["field_bootstrap_lo95"], result["g1"]["field_bootstrap_hi95"]) == (-1.0, 0.0)
    assert result["g2"]["estimate"] == -1.0 and result["g2"]["eligible_fields"] == 1
    assert result["g2"]["field_bootstrap_lo95"] is result["g2"]["field_bootstrap_hi95"] is None
