from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from nuclei.fresh_data import census
from nuclei.refinement_data import ARCHIVE, SHA256, _archive, decode_rgb
from nuclei.data import _sha256


def test_aitslab_retains_disjoint_support_and_distinguishes_rgb_channels():
    rgb = np.zeros((5, 7, 3), dtype=np.uint8)
    rgb[1:3, 2] = (44, 4, 0)
    rgb[1:3, 3] = (44, 0, 4)
    rgb[3, 5] = (44, 4, 0)
    masks, colors = decode_rgb(rgb)
    assert list(colors) == [0, 0x2C0004, 0x2C0400]
    assert masks[1, 2] == masks[3, 5] == 2 and masks[1, 3] == 1
    assert census(masks)["pairs"] == 1
    with pytest.raises(ValueError, match="RGB"):
        decode_rgb(rgb[:, :, 0])
    with pytest.raises(ValueError, match="black background"):
        decode_rgb(np.full_like(rgb, 30))


def test_unverified_aitslab_archive_fails_offline(tmp_path):
    (tmp_path / "archives").mkdir()
    (tmp_path / "archives" / ARCHIVE).write_bytes(b"incomplete download")
    with pytest.raises(ValueError, match="SHA-256"):
        _archive(tmp_path, download=False)


def test_official_rgb_codes_and_object_inventory():
    root = Path(__file__).resolve().parents[1] / "data/refinement"
    archive = root / "archives" / ARCHIVE
    if not archive.exists():
        pytest.skip("Optional publisher archive unavailable")
    assert _sha256(archive) == SHA256
    total = 0
    with ZipFile(archive) as z:
        entries = [name for name in z.namelist() if name.endswith("_objects.png")]
        assert len(entries) == 10
        for entry in entries:
            with Image.open(BytesIO(z.read(entry))) as png:
                rgb = np.asarray(png)
                mask, colors = decode_rgb(rgb)
            np.testing.assert_array_equal(mask > 0, np.any(rgb > 0, axis=2))
            color = colors[mask]
            for k, channel in enumerate((16, 8, 0)):
                np.testing.assert_array_equal((color >> channel) & 255, rgb[:, :, k])
            total += len(colors) - 1
    assert total == 438
