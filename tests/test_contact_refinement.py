import numpy as np
import pytest

from nuclei.contact_refinement import candidates, refine_instances
from nuclei.training import TrainConfig, separate_instances


def test_touching_lobes_recover_at_two_image_scales():
    p = {"support": "network", "image_weight": 0.55, "prominence": 0.08, "spacing": 0.8}
    for factor in (1, 2):
        y, x = np.indices((76 * factor, 96 * factor)) / factor
        left = np.hypot(x - 32, y - 38)
        right = np.hypot(x - 62, y - 38)
        fg = (np.minimum(left, right) <= 17).astype(np.float32)
        image = (0.05 + 0.85 * np.maximum(np.exp(-left**2 / 180),
                                            np.exp(-right**2 / 180))).astype(np.float32)
        boundary = np.zeros_like(fg)
        cfg = TrainConfig()
        assert separate_instances(fg, boundary, cfg).max() == 1
        labels = refine_instances(image, fg, boundary, cfg, p)
        assert labels.dtype == np.int32 and labels.max() == 2
        assert labels[38 * factor, 32 * factor] != labels[38 * factor, 62 * factor]
        np.testing.assert_array_equal(labels > 0, fg > 0)


def test_disjoint_component_markers_and_input_immutability():
    y, x = np.indices((48, 64))
    fg = ((np.hypot(x - 13, y - 20) < 8) | (np.hypot(x - 44, y - 20) < 8)).astype(np.float32)
    image, boundary = fg.copy(), np.zeros_like(fg)
    copies = [a.copy() for a in (image, fg, boundary)]
    # Exaggerated inter-marker spacing must never suppress another foreground component.
    params = {"support": "fluorescence_gated", "image_weight": 0.0, "prominence": .16, "spacing": 100.0}
    labels = refine_instances(image, fg, boundary, TrainConfig(), params)
    assert labels[20, 13] != labels[20, 44] and labels.max() == 2
    for actual, old in zip((image, fg, boundary), copies):
        np.testing.assert_array_equal(actual, old)


def test_empty_fields_and_bad_alignment():
    empty = np.zeros((24, 32), np.float32)
    assert not refine_instances(empty, empty, empty, TrainConfig(), candidates()[0]).any()
    with pytest.raises(ValueError, match="aligned"):
        refine_instances(empty[:5], empty, empty, TrainConfig(), candidates()[0])
