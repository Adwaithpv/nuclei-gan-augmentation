import numpy as np
from PIL import Image
import pytest

from nuclei.cohort_overlap import signature
from nuclei.contrast_fidelity import paired_gap_errors
from nuclei.kromp_identity_sensitivity import compare
from nuclei.kromp_transitions import pair_status
from nuclei.study import digest, write_json


def test_identity_sensitivity_rejects_legacy_scoring_manifest(tmp_path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("corrected cohort\n", encoding="utf-8")
    write_json(tmp_path / "identity_audit.json", {"manifest_sha256": digest(manifest)})
    write_json(tmp_path / "evaluation.json", {"schedule": "long", "data_manifest_sha256": "old release"})
    with pytest.raises(ValueError, match="same corrected Kromp manifest"):
        compare(tmp_path, tmp_path, tmp_path / "estimates.csv")


def test_overlap_recognizes_rotated_affine_intensity_and_replicated_grayscale(tmp_path):
    raw = np.random.default_rng(123).integers(0, 85, (64, 42), dtype=np.uint8)
    rotated = np.rot90(raw * 2 + 6)
    Image.fromarray(raw).save(tmp_path / "original.tif")
    Image.fromarray(np.stack([rotated] * 3, axis=-1)).save(tmp_path / "changed.tif")
    original_hash, original_views = signature(tmp_path / "original.tif")
    changed_hash, changed_views = signature(tmp_path / "changed.tif")
    assert original_hash != changed_hash
    assert (original_views @ changed_views[0]).max() > .98


def test_avoiding_a_merge_can_mean_losing_both_nuclei():
    truth = np.zeros((10, 16), dtype=np.int32)
    truth[2:8, 2:8] = 1
    truth[2:8, 8:14] = 2
    pair = [(1, 2)]
    assert pair_status(truth, (truth > 0).astype(np.int32), pair) == [(True, 1)]
    assert pair_status(truth, truth, pair) == [(False, 2)]
    assert pair_status(truth, np.zeros_like(truth), pair) == [(False, 0)]


def test_calibration_intervals_weight_groups_evenly():
    rows = []
    for group, field, match_error in [("g1", "1", .4), ("g1", "2", .4), ("g2", "3", 0)]:
        for rep in (1, 2, 3):
            for arm in "BCSM":
                rows.append(dict(cohort="Kromp", schedule="long", group=group, field_id=field,
                                 repeat=rep, arm=arm, gap_mae=match_error if arm == "M" else .1))
    result = paired_gap_errors(rows)
    assert all(abs(row["estimate"] - .1) < 1e-10 and row["fields"] == 3 for row in result)
