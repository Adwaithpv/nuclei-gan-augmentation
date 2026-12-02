import csv

import numpy as np

from nuclei.kromp_eval import field_geometry
from research.evaluate_bbbc038 import ISOLATED_COLUMNS, PAIR_COLUMNS, _official_counts, _pixel_hash, _records, _write


def test_per_reference_raw_evidence_matches_field_counts():
    ref = np.zeros((12, 14), dtype=np.int32)
    ref[2:6, 2:5], ref[2:6, 5:8], ref[8:10, 8:12] = 2, 4, 9
    comp = ref.copy()
    comp[ref == 4] = 2
    comp[8:10, 10:12] = 11
    records, pairs, isolated, transitions = _records(
        ref, field_geometry(ref), {"C": comp, "R": ref},
        {"field_id": "source", "group": "uncertain", "repeat": 2, "seed": 3972})
    assert [(r["merged"], r["separated"], r["isolated_split"]) for r in records] == [(1, 0, 1), (0, 1, 0)]
    assert len(pairs) == 1 and (pairs[0]["a"], pairs[0]["b"], pairs[0]["R_matches"]) == (2, 4, 2)
    assert len(isolated) == 1 and (isolated[0]["reference_id"], isolated[0]["C_split"], isolated[0]["R_split"]) == (9, 1, 0)
    assert transitions["c_only_both_r"] == 1
    assert records[0]["prediction_labels_sha256"] == _pixel_hash(comp.astype(">i4"), "<i4")


def test_empty_contact_and_isolated_tables_keep_their_schema(tmp_path):
    for columns, name in ((PAIR_COLUMNS, "pairs.csv"), (ISOLATED_COLUMNS, "isolated.csv")):
        path = tmp_path / name
        _write(path, [], columns)
        with path.open(newline="", encoding="utf-8") as handle:
            table = csv.DictReader(handle)
            assert tuple(table.fieldnames) == columns and list(table) == []


def test_private_stage2_uses_solution_usage_to_exclude_decoy_rle(tmp_path):
    solution = tmp_path / "stage2_solution_final.csv"
    solution.write_text("ImageId,Usage,EncodedPixels\ndecoy,Ignored,1 1\nkeep,Private,1 1\nkeep,Private,9 2\n")
    assert _official_counts(solution, "stage2") == {"keep": 2}
