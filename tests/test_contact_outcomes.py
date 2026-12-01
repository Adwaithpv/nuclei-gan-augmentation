import numpy as np

from nuclei.contact_outcomes import classify_pair, summarize_outcomes


def test_pair_matching_requires_distinct_predictions_at_inclusive_threshold():
    truth = np.array([[1, 1, 2, 2], [1, 1, 2, 2]])
    perfect = np.where(truth == 1, 9001, 17)
    assert classify_pair(truth, perfect) == {"matched_nuclei": 2, "separated": 1, "merged": 0}
    # The single prediction has IoU exactly .5 with each of two references.
    single = np.ones_like(truth)
    assert classify_pair(truth, single) == {"matched_nuclei": 1, "separated": 0, "merged": 1}
    assert classify_pair(truth, np.zeros_like(truth)) == {"matched_nuclei": 0, "separated": 0, "merged": 0}


def test_full_field_predicted_area_and_independent_merge_criterion():
    truth = np.array([[1, 1, 2, 2, 0, 0, 0, 0], [1, 1, 2, 2, 0, 0, 0, 0]])
    leak = np.where(truth == 2, 20, 10)
    # Label 10 includes all eight background pixels. Cropping at the pair would incorrectly score it.
    assert classify_pair(truth, leak) == {"matched_nuclei": 1, "separated": 0, "merged": 0}
    mixed = np.array([[7, 7, 7, 7, 0, 0, 0, 0], [8, 8, 9, 9, 0, 0, 0, 0]])
    assert classify_pair(truth, mixed) == {"matched_nuclei": 2, "separated": 1, "merged": 1}


def test_bootstrap_uses_fields_after_pairing_repeats():
    rows = []
    for field in ("f1", "f2"):
        for repeat in (1, 2):
            for arm in ("B", "C"):
                positive = int(arm == "C" and repeat == 2)
                rows.append(dict(budget=10, field_id=field, repeat=repeat, arm=arm,
                                 separated=positive, merged=1-positive))
    rates, contrasts = summarize_outcomes(rows)
    assert rates[1]["separated_count"] == 2
    # Identical seed-averaged differences on each field yield degenerate field CIs.
    assert contrasts[0]["difference"] == contrasts[0]["low"] == contrasts[0]["high"] == 0.5
    assert contrasts[1]["difference"] == -0.5
