from dataclasses import replace

import numpy as np
from PIL import Image
import pytest

from nuclei.kromp_data import KrompField, _groups, load_field, prepare


def example(tmp_path):
    return KrompField(
        id="example", group=None, source_group="source", split="train",
        image=tmp_path / "image.tif", mask=tmp_path / "labels.tif", pixel_size_um=None,
        magnification="63x", preparation="cellline grown", diagnosis="normal (HaCaT)",
        modality="FM", device="example scope", software="test", test_class=None,
        image_sha256="", mask_sha256="",
    )


def test_preserves_touching_ids_and_replicated_grayscale(tmp_path):
    f = example(tmp_path)
    pixels = np.arange(16, dtype=np.uint8).reshape(4, 4)
    rgb = np.repeat(pixels[..., None], 3, axis=2)
    Image.fromarray(rgb).save(f.image)
    labels = np.array([[0, 0, 0, 0], [0, 515, 22, 22], [0, 515, 22, 22], [0, 0, 0, 0]], dtype=np.uint16)
    Image.fromarray(labels).save(f.mask)
    image, decoded = load_field(f)
    assert image.dtype == np.float32 and image.min() == 0 and image.max() == 1
    np.testing.assert_array_equal(labels, decoded)
    gray = replace(f, image=tmp_path / "gray.tif")
    Image.fromarray(pixels).save(gray.image)
    np.testing.assert_array_equal(image, load_field(gray)[0])
    rgb[0, 0, 1] = 255
    Image.fromarray(rgb).save(f.image)
    with pytest.raises(ValueError, match="Ambiguous color"):
        load_field(f)


def test_specimen_groups_and_acquisition_proxies_have_distinct_meanings():
    row = dict(Diagnosis="Ganglioneuroblastoma", Preparation="tissue section", Modality="FM")
    group, proxy = _groups(row)
    assert group and proxy == "Ganglioneuroblastoma | tissue section | FM"
    row.update(Diagnosis="Neuroblastoma", Preparation="BM cytospin")
    assert _groups(row) == (None, "Neuroblastoma | BM cytospin | FM")


def test_rejects_incomplete_offline_archive(tmp_path):
    folder = tmp_path / "archives"
    folder.mkdir()
    (folder / "dataset.zip").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare(tmp_path, download=False)
