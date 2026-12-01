from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from nuclei.data import Field, decode_annotation, load_field, normalize_image, read_manifest, select_train_fields


def test_reference_decoding_splits_touching_colors_and_disconnected_reuse():
    first_channel = np.array([[1, 2, 0, 1], [0, 1, 0, 0]], dtype=np.uint8)
    rgba = np.zeros((*first_channel.shape, 4), dtype=np.uint8)
    rgba[..., 0] = first_channel
    rgba[..., 1:] = 255
    decoded = decode_annotation(rgba)
    assert decoded[0, 0] == decoded[1, 1]  # diagonal, same color
    assert len({decoded[0, 0], decoded[0, 1], decoded[0, 3]}) == 3
    assert set(np.unique(decoded)) == {0, 1, 2, 3}


def test_load_preserves_high_bit_depth_and_decoded_instance_ids(tmp_path):
    image = 1200 + np.arange(512, dtype=np.uint16).reshape(16, 32)
    mask = np.where(image < 1500, 0, 302).astype(np.uint16)
    field = Field("one", "train", tmp_path / "image.tif", tmp_path / "mask.png")
    Image.fromarray(image).save(field.image)
    Image.fromarray(mask).save(field.mask)
    normalized, labels = load_field(field)
    assert normalized.dtype == np.float32
    assert len(np.unique(normalized)) > 256
    assert normalized.min() == 0 and normalized.max() == 1
    np.testing.assert_array_equal(mask, labels)
    assert labels.dtype == np.int32
    assert np.all(normalize_image(np.full((5, 8), 1200, dtype=np.uint16)) == 0)


def test_field_budgets_are_nested_and_exclude_held_out_partitions():
    fields = [Field(str(i), split, Path("im"), Path("mask"))
              for i, split in enumerate(["train"] * 12 + ["validation", "test"])]
    small = select_train_fields(fields, 5, 913)
    large = select_train_fields(fields[::-1], 10, 913)
    assert small == large[:5]
    assert len(set(large)) == 10 and all(f.split == "train" for f in large)
    with pytest.raises(ValueError):
        select_train_fields(fields, 13, 913)


def test_field_cannot_appear_in_two_splits(tmp_path):
    manifest = "id,split,image,mask\none,train,a.tif,a.png\none,test,a.tif,a.png\n"
    (tmp_path / "manifest.csv").write_text(manifest)
    with pytest.raises(ValueError, match="unique"):
        read_manifest(tmp_path)
