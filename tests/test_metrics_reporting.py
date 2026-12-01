import csv
import json

import numpy as np
import pytest

from nuclei.metrics import aggregate_fields, field_metrics
from nuclei.reporting import build_report, save_field_example, save_generation_example


def test_merges_splits_and_inclusive_matching_with_sparse_ids():
    truth = np.array([[10**10, 10**10, 350, 350]], dtype=np.int64)
    merged = np.ones_like(truth)
    outcome = field_metrics(truth, merged)
    assert (outcome["tp"], outcome["fp"], outcome["fn"]) == (1, 0, 1)
    assert outcome["tp_75"] == 0
    assert outcome["instance_f1"] == pytest.approx(2 / 3)
    assert outcome["merges"] == 1 and outcome["splits"] == 0
    assert outcome["matched_area_mae_px"] == 2
    assert outcome["pixel_dice"] == 1 and outcome["count_abs_error"] == 1
    reverse = field_metrics(merged, truth)
    assert (reverse["splits"], reverse["merges"]) == (1, 0)


def test_absent_objects_and_micro_aggregation():
    ref = np.array([[0, 8, 0, 4]])
    empty = np.zeros_like(ref)
    missed = field_metrics(ref, empty)
    assert missed["matched_area_mae_px"] is None
    assert field_metrics(empty, empty)["instance_f1"] == 1
    assert field_metrics(empty, ref)["recall"] is None
    scores = aggregate_fields([missed, field_metrics(ref, ref)])
    assert scores["instance_f1"] == pytest.approx(2 / 3)
    assert scores["count_mae"] == 1 and scores["recall"] == 0.5
    assert scores["matched_area_mae_px"] == 0


def test_report_pairs_bootstrap_units_and_writes_all_figures(tmp_path):
    (tmp_path / "generation_review.md").write_text("Review of saved training crops", encoding="utf-8")
    mask = np.zeros((64, 64), dtype=int)
    mask[10:30, 5:25], mask[10:30, 25:45] = 7, 890
    pred = (mask > 0).astype(int)
    image = (mask > 0).astype(np.float32) * 0.7
    for phase, arms, repeats in [("main", "ABCD", [1, 2]), ("pilot", "A", [1])]:
        for repeat in repeats:
            for arm in arms:
                folder = tmp_path / phase / str(repeat) / arm
                folder.mkdir(parents=True)
                fields = [{"field_id": "both", **field_metrics(mask, pred)},
                          {"field_id": "one", **field_metrics(pred, pred)}]
                run = dict(phase=phase, split="test" if phase == "main" else "validation",
                           budget=10, repeat=repeat, arm=arm, fields=fields)
                (folder / "evaluation.json").write_text(json.dumps(run))
                if (phase, arm, repeat) == ("main", "C", 1):
                    save_generation_example(folder, "training/field", image, mask, image)
                    save_field_example(folder, "test/field", image, mask, pred)
    report = build_report(tmp_path, bootstrap=50)
    assert "(<../generation_review.md>)" in report.read_text(encoding="utf-8")
    for name in ("learning_curve.png", "generation_quality.png", "segmentation_failures.png"):
        assert (report.parent / name).stat().st_size > 1024
    with (report.parent / "paired.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    assert {row["comparison"] for row in rows} == {"B-A", "C-A", "C-B", "C-D"}
    assert all(float(row["instance_f1_lo"]) == float(row["instance_f1_hi"]) == 0 for row in rows)
    assert all(row["repeats"] == "2" and float(row["count_mae_sd"]) == 0 for row in rows)
    # Prevent accidental pairing when one run evaluated a different field.
    path = tmp_path / "main" / "1" / "C" / "evaluation.json"
    run = json.loads(path.read_text())
    run["fields"][0]["field_id"] = "different"
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="identical fields"):
        build_report(tmp_path, bootstrap=50)
