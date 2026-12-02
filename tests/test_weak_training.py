import numpy as np
import torch
from torch.nn import functional as F

from nuclei.contacts import pick_contact, summarize_contact
from nuclei.contrast_training import HUBER_BETA, fit_renderer
from nuclei.training import TrainConfig
from nuclei.weak_training import GAP_SCALE, fit_weak_renderer, weak_contrast_loss


def test_weak_target_preserves_signed_gap_and_ignores_uniform_intensity_offset():
    mask = np.zeros((64, 64), dtype=np.int32)
    mask[12:44, 10:29] = 41
    mask[12:44, 29:46] = 7
    contact = pick_contact(mask, "signed", crop_size=64)
    assert GAP_SCALE == 0.28
    for seam, side in ((0.55, 0.15), (0.15, 0.55)):
        observation = np.zeros_like(mask, dtype=np.float32)
        observation[contact.seam] = seam
        observation[contact.flank] = side
        real = torch.from_numpy(observation)[None, None]
        gap = summarize_contact(observation, contact)["gap"]
        predicted = torch.zeros_like(real, requires_grad=True)
        measured, units, crops = weak_contrast_loss(predicted, real, [mask])
        assert (units, crops) == (1, 1)
        expected = F.smooth_l1_loss(torch.tensor(0.), torch.tensor(float(0.28*gap)), beta=HUBER_BETA)
        torch.testing.assert_close(measured, expected)
        measured.backward()
        assert np.sign(predicted.grad[0, 0, contact.seam].mean().item()) == np.sign(gap)
        exact, _, _ = weak_contrast_loss(real * 0.28 + 0.5, real, [mask])
        assert exact.item() < 1e-10


def test_without_contacts_weak_renderer_matches_original_boundary_gan_bit_for_bit():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        mask = np.zeros((64, 64), dtype=np.int32)
        mask[7:33, 10:39] = 1
        image = np.random.default_rng(7).uniform(0, 1, mask.shape).astype(np.float32)
        fields = [(image, mask)]
        cfg = TrainConfig(crop_size=32, width=2, renderer_steps=2, batch_size=2)
        original, c = fit_renderer(fields, "C", 3971, cfg, "cpu")
        weak, w = fit_weak_renderer(fields, 3971, cfg, "cpu")
        assert w["eligible_units"] == w["positive_auxiliary_steps"] == 0
        for k in ("mean_l1", "mean_adversarial", "mean_discriminator"):
            assert c[k] == w[k]
        for k, param in original.state_dict().items():
            torch.testing.assert_close(param, weak.state_dict()[k], atol=0, rtol=0)
    finally:
        torch.set_num_threads(threads)
