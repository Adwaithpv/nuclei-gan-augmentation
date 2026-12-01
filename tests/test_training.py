"""Regression checks for categorical conditioning, matched arms and frozen inference."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from nuclei.training import (
    TrainConfig, load_renderer, load_segmenter, predict_instances, render, separate_instances, train_arm,
)
from nuclei.transforms import condition, sample_crop


def touching_field():
    mask = np.zeros((32, 38), dtype=np.int32)
    mask[5:24, 2:16] = 900_000
    mask[8:20, 16:24] = 5
    return (mask != 0).astype(np.float32), mask


class TrainingChecks(unittest.TestCase):
    def test_encoding_uses_instance_ids_and_normalizes_each_object(self):
        image, mask = touching_field()
        maps = condition(mask)
        np.testing.assert_equal(maps[0], image)
        self.assertTrue((maps[1, 8:20, 15:17] == 1).all())
        self.assertTrue((maps[2][maps[1] == 1] == 0).all())
        for label in (900_000, 5):
            self.assertEqual(maps[2][mask == label].max(), 1.0)
        binary = condition(mask, "binary")
        np.testing.assert_equal(binary[0], maps[0])
        self.assertFalse(binary[1:].any())
        self.assertEqual(condition(np.full((5, 5), 42, dtype=np.int32))[2, 2, 2], 1)

    def test_geometry_is_repeatable_and_preserves_categorical_ids(self):
        image, mask = touching_field()
        paired = sample_crop(image, mask, 28, np.random.default_rng(42))
        replay = sample_crop(image, mask, 28, np.random.default_rng(42))
        for actual, expected in zip(paired, replay):
            np.testing.assert_array_equal(actual, expected)
        self.assertTrue(set(np.unique(paired[1])) <= {0, 5, 900_000})
        # Bilinear edge pixels may be fractional. Unmixed pixels must agree exactly.
        self.assertTrue((paired[1][paired[0] == 1] > 0).all())
        self.assertTrue((paired[1][paired[0] == 0] == 0).all())

    def test_touching_nuclei_separate_and_seedless_components_survive(self):
        _, mask = touching_field()
        foreground, boundary, _ = condition(mask)
        cfg = TrainConfig(min_area=1)
        labels = separate_instances(foreground, boundary, cfg)
        self.assertEqual(labels.max(), 2)
        self.assertNotEqual(labels[12, 8], labels[12, 20])
        np.testing.assert_array_equal(labels > 0, foreground > 0)
        # An isolated foreground component entirely predicted as boundary still gets a marker.
        foreground[27:30, 8:12] = boundary[27:30, 8:12] = 1
        self.assertEqual(separate_instances(foreground, boundary, cfg).max(), 3)

    def test_checkpoint_reloads_and_sampling_is_matched(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        image, mask = touching_field()
        fields = [(image, mask)]
        cfg = TrainConfig(width=2, crop_size=24, batch_size=2, segmenter_steps=2,
                          renderer_steps=1, validate_every=1)
        with TemporaryDirectory() as tmp:
            paths = {arm: Path(tmp) / arm for arm in "ABCD"}
            for arm, path in paths.items():
                stats = train_arm(fields, fields, arm, 42, cfg, path)
                self.assertEqual(stats["synthetic_presentations"], 0 if arm == "A" else 2)
                self.assertEqual(stats["real_presentations"] + stats["synthetic_presentations"], 4)
                self.assertEqual(len(stats["validation_history"]), 2)
                segmenter = load_segmenter(path / "segmenter.pt")
                self.assertEqual(predict_instances(segmenter, image, cfg).shape, mask.shape)
                if arm != "A":
                    renderer = load_renderer(path / "renderer.pt")
                    self.assertFalse(any(p.requires_grad for p in renderer.parameters()))
                    generated = render(renderer, mask)
                    self.assertEqual(generated.shape, image.shape)
                    self.assertTrue(((generated >= 0) & (generated <= 1)).all())
            # Running the renderer first must not perturb the segmenter or crop schedule.
            cfg_zero = replace(cfg, synthetic_fraction=0)
            path_zero = Path(tmp) / "zero"
            train_arm(fields, fields, "C", 42, cfg_zero, path_zero)
            baseline = load_segmenter(paths["A"] / "segmenter.pt")
            comparator = load_segmenter(path_zero / "segmenter.pt")
            for a, b in zip(baseline.parameters(), comparator.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
