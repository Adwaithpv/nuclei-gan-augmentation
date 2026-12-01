import numpy as np
import pytest

from nuclei.check_kromp_results import direct_merge_counts, recompute


def test_direct_pixel_counting_checks_each_half_and_excludes_border_and_diagonal_neighbors():
    mask = np.zeros((8, 9), dtype=np.int32)
    mask[2:4, 2:4] = 7
    mask[2:4, 4:6] = 12
    mask[4, 6] = 31  # touches 12 diagonally
    mask[0:2, 2] = 5  # touches 7 and the frame
    pred = np.zeros_like(mask)
    pred[2, 2:6] = 91  # exactly half of 7 and 12
    assert direct_merge_counts(mask, pred) == (1, 1)
    pred[2, 5] = 0
    assert direct_merge_counts(mask, pred) == (1, 0)


def test_group_field_and_pair_weighting_have_distinct_denominators():
    panel = {}
    for rep in (1, 2, 3):
        for field, (group, pairs, merged) in enumerate([("g1", 10, 1), ("g1", 1, 1), ("g2", 5, 0), ("g3", 0, 0)]):
            panel["M", rep, field] = dict(group=group, pairs=pairs, merged=merged)
    groups, fieldwise, pooled = recompute(panel, "merge_rate", "M")
    assert groups == {"g1": 0.55, "g2": 0.0}
    assert fieldwise == pytest.approx(1.1 / 3)
    assert pooled == pytest.approx(2 / 16)
