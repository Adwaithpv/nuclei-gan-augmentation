import csv

import numpy as np
import tifffile
import torch

from nuclei import cli
from nuclei.models import Segmenter


def test_predict_exports_matching_instance_ids_and_measurements(tmp_path, monkeypatch, capsys):
    source = tmp_path / "real.tif"
    tifffile.imwrite(source, np.arange(225, dtype=np.uint16).reshape(15, 15))
    truth = np.zeros((15, 15), dtype=np.int32)
    truth[1:4, 2:6] = 1
    truth[8:11, 7:10] = 2
    checkpoint = tmp_path / "model.pt"
    torch.save({"config": {"width": 2}, "weights": Segmenter(2).state_dict()}, checkpoint)
    monkeypatch.setattr(cli, "predict_instances", lambda model, image, config, device: truth)
    out = tmp_path / "output"
    cli.main(["predict", str(checkpoint), str(source), "--out", str(out), "--device", "cpu"])
    np.testing.assert_array_equal(tifffile.imread(out / "instances.tif"), truth)
    with (out / "measurements.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    assert [(int(r["instance_id"]), int(r["area_px"])) for r in rows] == [(1, 12), (2, 9)]
    assert "Identified 2 nuclei" in capsys.readouterr().out


def test_render_keeps_label_ids_and_fixed_intensity_scale(tmp_path, monkeypatch):
    mask = np.zeros((8, 11), dtype=np.uint32)
    mask[2:5, 2:5] = 1987
    source = tmp_path / "mask.tif"
    tifffile.imwrite(source, mask)
    monkeypatch.setattr(cli, "load_renderer", lambda path, device: None)

    def render(model, labels, device):
        np.testing.assert_array_equal(labels, mask)
        return np.where(labels == 1987, 0.5, 0.25).astype(np.float32)

    monkeypatch.setattr(cli, "render", render)
    output = tmp_path / "rendered.tif"
    cli.main(["render", "renderer.pt", str(source), "--out", str(output), "--device", "cpu"])
    rendered = tifffile.imread(output)
    assert rendered.dtype == np.uint16
    np.testing.assert_array_equal(rendered, np.where(mask > 0, 32768, 16384))


def test_predict_with_calibrated_decoder(tmp_path):
    from nuclei.contact_refinement import candidates
    from nuclei.study import digest, write_json

    source = tmp_path / "field.tif"
    tifffile.imwrite(source, np.arange(256, dtype=np.uint16).reshape(16, 16))
    checkpoint = tmp_path / "model.pt"
    torch.save({"config": {"width": 2}, "weights": Segmenter(2).state_dict()}, checkpoint)
    calibration = tmp_path / "calibration.json"
    write_json(calibration, {"parameters": candidates()[0], "checkpoint_sha256": {"r1": digest(checkpoint)}})
    out = tmp_path / "results"
    cli.main(["predict", str(checkpoint), str(source), "--out", str(out), "--device", "cpu",
              "--refinement", str(calibration)])
    labels = tifffile.imread(out / "instances.tif")
    assert labels.shape == (16, 16) and labels.dtype == np.uint32
    with (out / "measurements.csv").open(newline="") as stream:
        measured = {int(r["instance_id"]) for r in csv.DictReader(stream)}
    assert measured == set(np.unique(labels[labels != 0]))
