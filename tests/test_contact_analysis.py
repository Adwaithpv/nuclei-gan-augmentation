import csv

import pytest
from PIL import Image

from nuclei.contact_analysis import analyze


def _contacts():
    rows = []
    for arm in "BCD":
        for repeat in (1, 2):
            for index, field in enumerate(("east", "west")):
                real = (0.3, 0.5)[index]
                intact = ((0.2, 0.3), (0.4, 0.7))[repeat - 1][index]
                response = {"B": 0, "C": ((0.0, 0.1), (0.2, 0.1))[repeat - 1][index],
                            "D": (0.0, 0.04)[index]}[arm]
                merged = intact - response
                rows.append(dict(arm=arm, budget=10, repeat=repeat, field_id=field, split="validation",
                                 real_gap=real, intact_gap=intact, merged_gap=merged, intact_seam=0.1,
                                 merged_seam=0.1, intact_flank=intact + 0.1, merged_flank=merged + 0.1,
                                 remote_abs_delta="" if index else (0 if arm == "B" else 0.02)))
    return rows


def _write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_field_bootstrap_fixed_fits_and_absolute_error_before_seed_averaging(tmp_path):
    source = tmp_path / "contacts.csv"
    _write(source, _contacts())
    output = analyze(source, tmp_path / "publication", bootstrap=200, seed=11)
    rows = {r["arm"]: r for r in _read(output / "summary.csv")}
    assert rows["C"]["repeat_count"] == rows["C"]["field_count"] == "2"
    for key in ("response", "response_lo", "response_hi"):
        assert float(rows["C"][key]) == pytest.approx(0.1)
        assert float(rows["B"][key]) == 0
    assert float(rows["C"]["gap_mae"]) == pytest.approx(0.15)
    assert rows["C"]["remote_field_count"] == "1"
    assert float(rows["C"]["remote_abs_delta"]) == pytest.approx(0.02)
    paired = {r["comparison"]: r for r in _read(output / "paired.csv")}
    assert float(paired["C-D"]["response"]) == pytest.approx(0.08)
    assert float(paired["C-D"]["response_lo"]) == pytest.approx(0.06)
    assert float(paired["C-D"]["response_hi"]) == pytest.approx(0.10)
    seeds = [r for r in _read(output / "per_seed.csv") if r["arm"] == "C"]
    assert [float(r["response"]) for r in seeds] == pytest.approx([0.05, 0.15])
    with Image.open(output / "contact_response.png") as im:
        assert im.width > 1000 and im.height > 500
        im.verify()


@pytest.mark.parametrize(("change", "error"), [
    ("duplicate", "Duplicate"), ("missing_field", "same eligible fields"),
    ("missing_repeat", "same repeats"), ("impossible_binary", "Binary structural control"),
    ("other_split", "validation"), ("misaligned_real", "Real reference gap"),
])
def test_reject_unpaired_or_invalid_observations(tmp_path, change, error):
    rows = _contacts()
    if change == "duplicate":
        rows.append(rows[0])
    if change == "missing_field":
        rows.pop()
    if change == "missing_repeat":
        rows = [r for r in rows if (r["arm"], r["repeat"]) != ("D", 2)]
    if change == "impossible_binary":
        rows[0].update(merged_gap=0, merged_flank=0.1)
    if change == "other_split":
        rows[0]["split"] = "test"
    if change == "misaligned_real":
        rows[-1]["real_gap"] = 0
    path = tmp_path / "contacts.csv"
    _write(path, rows)
    with pytest.raises(ValueError, match=error):
        analyze(path, tmp_path / "figures", bootstrap=50)
