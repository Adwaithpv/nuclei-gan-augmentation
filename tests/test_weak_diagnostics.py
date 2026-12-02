import numpy as np
import pytest

from nuclei.contacts import pick_contact, summarize_contact
from nuclei.weak_diagnostics import measurable_gaps, stratify


def test_measurable_gaps_use_same_original_ids_and_weights_as_rendering():
    labels = np.zeros((70, 70), dtype=np.int32)
    labels[16:49, 12:31] = 81
    labels[16:49, 31:56] = 9
    contact = pick_contact(labels, "toy", crop_size=70)
    image = np.zeros(labels.shape)
    image[contact.flank_a] = .4
    image[contact.flank_b] = .2
    image[contact.seam] = .5
    gaps = measurable_gaps(labels, image, 70)
    assert set(gaps) == {(9, 81)}
    assert gaps[9, 81] == pytest.approx(-.2)
    assert gaps[9, 81] == pytest.approx(summarize_contact(image, contact)["gap"])


def test_contrast_strata_use_equal_line_weight_and_report_missing():
    rows = []
    for rep in (1, 2, 3):
        for field, group, status in [("a", "g1", 1), ("b", "g1", 1), ("c", "g2", 0)]:
            rows.append(dict(stratum="weak", group=group, field_id=field, repeat=rep,
                             C_merged=status, W_merged=0, C_matches=0, W_matches=2))
    result = {(r["stratum"], r["arm"], r["metric"]): r for r in stratify(rows)}
    assert result["weak", "C", "merge"]["rate"] == .5
    assert result["weak", "W", "recovery"]["unique_pairs"] == 3
    assert result["stronger", "W", "recovery"]["rate"] is None
