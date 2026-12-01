import numpy as np
import pytest
from PIL import Image

from nuclei.kromp_eval import ARMS, REPEATS, _write_table, field_counts, field_geometry, oracle_summary, summarize


def test_pair_edges_isolation_and_complete_prediction_areas():
    mask = np.zeros((8, 12), dtype=int)
    mask[2:5, 2:4], mask[2:5, 4:6] = 3, 987654321
    mask[0:3, 7], mask[2:4, 8] = 44, 77  # Border object makes this pair ineligible.
    mask[5:7, 9:11] = 9
    geom = field_geometry(mask)
    assert geom[0].tolist() == [[3, 987654321]]
    assert geom[1].tolist() == [9] and geom[2] == 4
    prediction = mask.copy()
    prediction[mask == 987654321] = 3
    prediction[5:7, 10] = 10
    obs = field_counts(mask, prediction, geom)
    assert (obs["merged"], obs["one_matched"], obs["separated"], obs["isolated_split"]) == (1, 1, 0, 1)
    assert obs["n_pred"] == obs["n_true"] == 5
    ideal = field_counts(mask, mask, geom)
    assert (ideal["merged"], ideal["separated"], ideal["isolated_split"]) == (0, 1, 0)
    absent = field_counts(mask, np.zeros_like(mask), geom)
    assert (absent["merged"], absent["neither_matched"], absent["count_abs_error"]) == (0, 1, 5)


def test_diagonal_contact_and_overlapping_half_area_rules():
    mask = np.zeros((8, 8), dtype=int)
    mask[1:3, 1:3], mask[3:5, 3:5] = 4, 8
    assert field_geometry(mask)[0].size == 0
    assert len(field_geometry(mask)[1]) == 2
    mask[2, 3] = 4
    prediction = np.ones_like(mask)
    # A prediction need not satisfy IoU >= 0.5 to completely cover two true objects.
    counts = field_counts(mask, prediction)
    assert (counts["pairs"], counts["merged"], counts["neither_matched"]) == (1, 1, 1)


def _fields():
    rows = []
    specs = [("x1", "g1", 1), ("x2", "g1", 9), ("x3", "g2", 1), ("x4", "g3", 0)]
    for arm in ARMS:
        for rep in REPEATS:
            for field, group, pairs in specs:
                merged = pairs if arm == "C" else int(field == "x1")
                rows.append({"arm": arm, "repeat": rep, "field_id": field, "group": group,
                             "pairs": pairs, "merged": merged, "separated": pairs-merged,
                             "n_true": 4, "visible": 4, "isolated": 0, "isolated_split": 0,
                             "count_abs_error": 2, "one": 1, "twice_tp": 4, "true_plus_pred": 10})
    return rows


def test_summaries_weight_fields_groups_and_repeats_and_keep_missing_visible():
    rows = _fields()
    outputs = summarize(rows, bootstrap=500)
    record = next(r for r in outputs["summary.csv"] if r["arm"] == "M" and r["metric"] == "merge_rate")
    assert record["estimate"] == pytest.approx(0.25)
    assert record["equal_field"] == pytest.approx(1 / 3)
    assert record["pooled"] == pytest.approx(1 / 11)
    assert (record["groups"], record["eligible_groups"], record["fields"], record["eligible_fields"]) == (3, 2, 4, 3)
    paired = next(r for r in outputs["paired.csv"] if r["comparator"] == "C" and r["metric"] == "merge_rate")
    assert paired["estimate"] == pytest.approx(-0.75)
    assert (paired["lo95"], paired["hi95"], paired["loo_min"], paired["loo_max"]) == (-1, -0.5, -1, -0.5)
    assert paired["lo98333"] <= paired["lo95"] <= paired["hi95"] <= paired["hi98333"]
    strata = outputs["groups.csv"]
    assert all(r["estimate"] is None for r in strata if r["group"] == "g3" and r["metric"] == "merge_rate")
    assert all(r["estimate"] is None for r in outputs["summary.csv"] if r["metric"] == "isolated_split_rate")
    oracle = oracle_summary([r for r in rows if r["arm"] == "M" and r["repeat"] == 1])
    assert next(r for r in oracle if r["metric"] == "merge_rate")["estimate"] == 0.25
    with pytest.raises(ValueError, match="Missing or duplicate"):
        summarize(rows[:-1], bootstrap=20)
    rows[-1]["pairs"] = 1000
    with pytest.raises(ValueError, match="reference geometry"):
        summarize(rows, bootstrap=20)


def test_figure_export_includes_missing_group(tmp_path):
    from nuclei.kromp_figures import make_figures

    tables = summarize(_fields(), bootstrap=100)
    for name in ("long", "compact"):
        folder = tmp_path / name
        folder.mkdir()
        for table, records in tables.items():
            _write_table(folder / table, records)
    output = make_figures(tmp_path)
    for name in ("merge_effects.png", "group_effects.png"):
        with Image.open(output / name) as im:
            assert im.width > 1000 and im.height > 500
            im.verify()
