from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from nuclei.kromp_data import KrompField, _groups, decode_instances, load_field, prepare, read_manifest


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


def _svg(*elements):
    return ('<svg><g id="Not_annotated"><polygon points="0,0 7,0 7,7 0,7"/></g>'
            '<g id="Single_Nuclei">' + "".join(elements) + "</g></svg>").encode()


def test_one_disconnected_source_object_survives_overpaint():
    svg = _svg('<polygon points="1,1 5,1 5,3 1,3"/>', '<polygon points="3,0 3,4 3,1"/>')
    native = np.zeros((5, 7), dtype=np.uint16)
    native[1:4, 1:6] = 17
    native[:, 3] = 9
    decoded, stats, objects = decode_instances(native, svg)
    np.testing.assert_array_equal(decoded, native)
    assert stats["native_components_8"] == 3 and stats["decoded_ids"] == 2
    assert objects[0]["decoded_components_8"] == 2
    assert objects[0]["painted_pixels"] == 15 and objects[0]["visible_pixels"] == 12


def test_connected_scalar_split_and_tied_residual_follow_source_order():
    svg = _svg('<polygon points="1,1 2,1 2,3 1,3"/>', '<polyline points="4,1 5,1 5,3 4,3"/>',
               '<path d="M3,0L3,1z"/>', '<polygon points="7,0 7,1 6,1"/>')
    native = np.zeros((5, 8), dtype=np.uint16)
    native[1:4, 1:6] = 83
    decoded, stats, objects = decode_instances(native, svg)
    expected = native.copy()
    expected[1:4, 4:6] = 84
    np.testing.assert_array_equal(decoded, expected)
    assert stats["native_components_8"] == 1 and stats["decoded_ids"] == 2
    assert stats["inferred_pixels_in_split_ids"] == stats["native_only_pixels"] == 3
    assert objects[0]["inferred_pixels"] == 3
    assert [r["status"] for r in objects[2:]] == ["without_exportable_points", "outside_native_foreground"]


def test_ambiguous_correspondence_and_legacy_manifest_fail_clearly(tmp_path):
    svg = _svg('<polygon points="0,0 1,0 1,1 0,1"/>')
    with pytest.raises(ValueError, match="unique majority"):
        decode_instances(np.array([[1, 1], [2, 2]]), svg)
    (tmp_path / "manifest.csv").write_text("id,image,mask\nold,image.tif,mask.tif\n")
    with pytest.raises(ValueError, match="python -m nuclei.kromp_data --offline"):
        read_manifest(tmp_path)


@pytest.mark.parametrize("name,native_ids,expected_ids", [
    ("otherspecimen_3", 55, 102), ("Ganglioneuroblastoma_8", 183, 183),
    ("normal_40", 71, 74), ("otherspecimen_1", 265, 269),
])
def test_published_source_object_identities(name, native_ids, expected_ids):
    from io import BytesIO

    archive = Path(__file__).resolve().parents[1] / "data/kromp/archives/dataset.zip"
    if not archive.exists():
        pytest.skip("Optional original Kromp release unavailable")
    with ZipFile(archive) as source:
        with Image.open(BytesIO(source.read(f"groundtruth/{name}.tif"))) as image:
            native = np.asarray(image)
        decoded, stats, objects = decode_instances(native, source.read(f"groundtruth_svgs/{name}.svg"))
    np.testing.assert_array_equal(decoded > 0, native > 0)
    assert (stats["native_ids"], stats["decoded_ids"]) == (native_ids, expected_ids)
    if name == "otherspecimen_3":
        assert stats["split_native_ids"] == 47 and stats["inferred_pixels_in_split_ids"] == 0
        assert stats["svg_only_pixels"] == 202
    if name == "Ganglioneuroblastoma_8":
        obj = objects[157]
        assert obj["decoded_id"] == 88 and obj["decoded_components_8"] == 3
        assert obj["painted_pixels"] == 205 and obj["decoded_pixels"] == 12
    if name == "otherspecimen_1":
        assert [obj["source_element"] for obj in objects if obj["status"] == "outside_native_foreground"] == [270, 271]
