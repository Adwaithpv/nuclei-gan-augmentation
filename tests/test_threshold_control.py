import numpy as np
import pytest

from nuclei.kromp_eval import field_geometry
from nuclei.threshold_control import _dev_scores, _tables, grid
from nuclei.training import TrainConfig


def test_legacy_grid_contains_one_exact_baseline_in_each_development_panel():
    cfg = TrainConfig()
    truth = np.zeros((24, 24), np.int32)
    truth[3:9, 3:9], truth[3:9, 9:15] = 1, 2
    fg = (truth > 0).astype(np.float32)
    bd = np.zeros_like(fg)
    bd[3:9, 8:10] = .45
    rows = _dev_scores(("development", fg, truth, field_geometry(truth), 1, fg, bd, cfg))
    candidates = grid()
    assert len(candidates) == len({tuple(r.values()) for r in candidates}) == 24
    baseline = [i for i, p in enumerate(candidates) if all(getattr(cfg, k) == v for k, v in p.items())]
    assert len(baseline) == 1
    rows = {r["candidate"]: r for r in rows}
    assert len(rows) == 25
    assert {**rows[baseline[0]], "candidate": -1} == rows[-1]


def test_group_contrasts_keep_threshold_arm_and_direction():
    rows = []
    for group in ("A", "B"):
        for repeat in (1, 2, 3):
            for arm, merges in (("C", 9), ("H", 7), ("R", 3)):
                rows.append(dict(arm=arm, field_id=group, group=group, repeat=repeat,
                                 merged=merges, separated=10-merges, pairs=10, isolated=5, isolated_split=0,
                                 count_abs_error=0, one=1, twice_tp=20, true_plus_pred=20, n_true=10, visible=10))
    summary, paired, decisions = _tables(rows, "external")
    assert {(r["arm"], r["metric"]) for r in summary if r["metric"] == "merge_rate"} == {
        ("C", "merge_rate"), ("H", "merge_rate"), ("R", "merge_rate")}
    effects = {r["arm"]: r for r in paired if r["metric"] == "merge_rate"}
    assert effects["H-C"]["estimate"] == pytest.approx(-.2)
    assert effects["R-H"]["estimate"] == pytest.approx(-.4)
    assert decisions["strict_intersection"]["R-H"]["status"] == "met"
