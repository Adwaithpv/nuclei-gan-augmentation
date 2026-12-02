import csv
from pathlib import Path

import numpy as np
import pytest

from research.bbbc038_provenance import decode_masks, read_manifest, load_field
from research.bbbc038_source_matching import fits, matching_subsets


def test_column_major_release_order_and_disconnected_objects():
    # Width five versus height three reveals transpose errors; object 2 has two islands.
    decoded = decode_masks((3, 5), ["4 3", "1 1 15 1", "10 2"])
    np.testing.assert_array_equal(decoded, [[2, 1, 0, 3, 0], [0, 1, 0, 3, 0], [0, 1, 0, 0, 2]])
    for invalid in (["1 1", "1 1"], ["1 1 bad"], ["0 1"], ["15 2"], ["1 1 8"]):
        with pytest.raises(ValueError, match="RLE|overlapping"):
            decode_masks((3, 5), invalid)


def test_aggregate_source_fingerprints_resolve_equal_dimensions_and_object_counts():
    rows = [dict(field_id=str(k), h=8, w=9, nuclei=3, avg_object_size=area, snr=snr, contrast_ratio=0.6)
            for k, (area, snr) in enumerate(((4.25,1.3), (4.25,3.5), (8.5,3.1), (8.5,1.4)))]
    project = dict(fields=2, h=8, w=9, nuclei=6, avg_object_size=6.375, snr=2.2, contrast_ratio=.6)
    result = matching_subsets(rows, project)
    assert [[r["field_id"] for r in chosen] for chosen in result] == [["0", "2"]]
    assert fits(result[0], project)
    incomplete = {**project, "snr": 99}
    assert not matching_subsets(rows, incomplete)


@pytest.mark.parametrize("stage,count,objects", [("stage1",65,4152), ("stage2",106,3716)])
def test_original_heldout_ledger_and_all_decoded_support(stage, count, objects):
    root = Path(__file__).resolve().parents[1] / "data/external/bbbc038"
    location = root if stage=="stage1" else root/stage
    if not (location/"manifest.csv").exists():
        pytest.skip("Optional official release unavailable")
    name = "stage1_solution.csv" if stage=="stage1" else "stage2_solution_final.csv"
    with (root/"archives"/name).open(encoding="utf-8-sig",newline="") as src:
        expected = {}
        for row in csv.DictReader(src):
            if row["Usage"] != "Ignored":
                runs = np.fromstring(row["EncodedPixels"],dtype=int,sep=" ")
                expected.setdefault(row["ImageId"], []).append(int(runs[1::2].sum()))
    fields = read_manifest(location)
    assert len(fields) == count and sum(map(len,expected.values())) == objects
    assert {f.id for f in fields} == set(expected)
    for f in fields:
        _, mask = load_field(f)
        np.testing.assert_array_equal(np.bincount(mask.ravel())[1:], expected[f.id])
