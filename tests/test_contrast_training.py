from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from nuclei.contacts import pick_contact, summarize_contact
from nuclei.contrast_training import contrast_loss, fit_renderer, fit_segmenter, weight_difference
from nuclei.training import TrainConfig, train_arm


def pair():
    mask = np.zeros((64, 64), dtype=np.int32)
    mask[12:43, 12:28] = 42
    mask[12:43, 28:47] = 3
    return mask


def test_signed_bilateral_loss_matches_independent_contact_readout():
    mask = pair()
    c = pick_contact(mask, "toy", crop_size=64)
    image = (mask > 0).astype(np.float32) * .25
    image[c.seam] = .45  # a bright real seam gives a negative target contrast
    gap = summarize_contact(image, c)["gap"]
    assert gap < 0
    real = torch.from_numpy(image)[None, None]
    for inputs, expected in [(real.clone(), 0), (torch.zeros_like(real), abs(gap)-.025)]:
        fake = inputs.requires_grad_(True)
        value, n, crops = contrast_loss(fake, real, [mask], "M")
        assert (n, crops) == (1, 1)
        np.testing.assert_allclose(value.item(), expected, atol=1e-6)
        value.backward()
        if expected:
            assert fake.grad[0, 0, c.seam].mean() < 0  # descent raises seam brightness
            assert fake.grad[0, 0, c.flank].mean() > 0


def test_sharpening_target_ignores_real_appearance_and_empty_crops_contribute_zero():
    mask = pair()
    real = torch.zeros((1, 1, 64, 64))
    fake = torch.zeros_like(real, requires_grad=True)
    value, n, crops = contrast_loss(fake, real, [mask], "S")
    assert (n, crops) == (2, 1)
    np.testing.assert_allclose(value.item(), .075, atol=1e-6)
    value2, _, _ = contrast_loss(fake, real+1, [mask], "S")
    torch.testing.assert_close(value2, value)
    value.backward()
    assert fake.grad.abs().sum() > 0
    empty, n, crops = contrast_loss(fake, real, [mask * 0], "M")
    assert empty.item() == n == crops == 0


def test_matched_renderer_and_segmenter_reproduce_original_baselines():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        mask = pair()
        fields = [((mask > 0).astype(np.float32), mask)]
        cfg = TrainConfig(width=2, crop_size=32, batch_size=2, segmenter_steps=2,
                          renderer_steps=2, validate_every=1)
        with TemporaryDirectory() as tmp:
            for arm in ("B", "C"):
                path = Path(tmp) / arm
                orig = train_arm(fields, fields, arm, 3971, cfg, path)
                renderer, stats = fit_renderer(fields, arm, 3971, cfg, "cpu")
                checkpoint = torch.load(path / "renderer.pt", weights_only=True)
                for k, v in renderer.state_dict().items():
                    torch.testing.assert_close(v, checkpoint["weights"][k], atol=0, rtol=0)
                assert stats["mean_auxiliary"] == 0
                dst = path / "comparison.pt"
                summary = fit_segmenter(fields, fields, renderer, arm, 3971, cfg, dst, "cpu")
                assert weight_difference(dst, path / "segmenter.pt") == 0
                assert summary["validation_history"] == orig["validation_history"]
    finally:
        torch.set_num_threads(threads)
