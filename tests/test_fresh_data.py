import numpy as np
import pytest

from nuclei.fresh_data import census, decode_gold, prepare
from nuclei.check_weak_results import pixel_counts


def test_bilkent_gold_preserves_touching_ids_and_counts_only_full_objects():
    data = b"4 6\n0 0 0 0 0 0\n0 14 14 38 9 9\n0 14 14 38 9 9\n0 0 0 0 0 0\n"
    mask = decode_gold(data)
    assert mask.dtype == np.uint16
    assert set(np.unique(mask)) == {0, 9, 14, 38}
    assert census(mask) == {"nuclei": 3, "visible": 2, "pairs_all": 2, "pairs": 1, "isolated": 0}


def test_gap_and_diagonal_do_not_create_shared_edge():
    mask = np.zeros((8, 9), dtype=np.uint16)
    mask[2, 2] = 11
    mask[3, 3] = 12
    mask[3, 5] = 13
    assert census(mask)["pairs"] == 0 and census(mask)["isolated"] == 3
    with pytest.raises(ValueError):
        decode_gold(b"2 3\n1 0 0")
    with pytest.raises(ValueError):
        decode_gold(b"1 1\n-9")


def test_rejects_missing_offline_archive(tmp_path):
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(tmp_path, download=False)


def test_independent_pixel_replay_counts_half_coverage_and_isolated_fragments():
    ref = np.zeros((9, 12), dtype=np.int32)
    ref[2:4, 2:4], ref[2:4, 4:6] = 12, 17
    ref[4:7, 8:10] = 9
    pred = np.zeros_like(ref)
    pred[2, 2:6] = 31  # Exactly half of both touching nuclei.
    pred[4:7, 8], pred[4:7, 9] = 42, 88
    counts, pairs = pixel_counts(ref, pred)
    assert counts == {"pairs": 1, "merged": 1, "isolated": 1, "isolated_split": 1}
    assert pairs == {(12, 17)}
