import json
from pathlib import Path

import pytest

from nuclei.data import Field
from nuclei.study import Run, Study, checked_config, published_fields, run_matrix


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "study.json"


def test_formal_matrix():
    config = checked_config(CONFIG)
    main = run_matrix(config, "main")
    assert len(main) == len(set(main)) == 21
    assert {r.budget for r in main if r.arm == "D"} == {10}
    assert {r.repeat for r in main if r.arm == "C" and r.budget == 25} == {1, 2, 3}
    assert [r.budget for r in run_matrix(config, "pilot")] == [5, 10, 25, 50]


def test_cannot_score_test_fields_before_freeze(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.csv").write_text("id,split,image,mask\na,train,a.tif,a.png\n")
    with pytest.raises(ValueError, match="published BBBC039"):
        published_fields(data)
    monkeypatch.setattr("nuclei.study.published_fields", lambda path: [])
    study = Study(data, CONFIG, tmp_path / "runs", "cpu")
    monkeypatch.setattr(study, "pairs", lambda *args: pytest.fail("Premature access to pixels"))
    with pytest.raises(ValueError, match="full main matrix"):
        study.evaluate()
    config = json.loads(CONFIG.read_text())
    config["base_seed"] += 1
    edited = tmp_path / "config.json"
    edited.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="new output directory"):
        Study(data, edited, study.out, "cpu")


def test_arms_get_identical_fields_and_exclude_held_out_labels(tmp_path, monkeypatch):
    study = Study.__new__(Study)
    study.out, study.config, study.options, study.device = tmp_path, checked_config(CONFIG), None, "cpu"
    fields = [Field(str(i), split, Path("image"), Path("mask"))
              for i, split in enumerate(["train"] * 12 + ["validation", "test"])]
    study.fields, study.val_fields = fields, [fields[-2]]
    monkeypatch.setattr(study, "pairs", lambda fields: fields)
    monkeypatch.setattr(study, "generation_examples", lambda *args: None)
    observed = []

    def capture(train, val, arm, seed, config, directory, device):
        observed.append(([f.id for f in train], [f.id for f in val], seed))
        return {}

    monkeypatch.setattr("nuclei.study.train_arm", capture)
    for arm in "ABCD":
        study.fit(Run("main", 10, 2, arm))
    assert all(draw == observed[0] for draw in observed)
    assert len(set(observed[0][0])) == 10
    assert set(observed[0][0]).issubset(str(i) for i in range(12))
    assert observed[0][1] == ["12"]
