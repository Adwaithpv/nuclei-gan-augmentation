import numpy as np
import torch

from nuclei.texture_scale import textured_crop


class FlatRenderer(torch.nn.Module):
    conditioning = "boundary"

    def forward(self, maps):
        return torch.full_like(maps[:, :1], .5)


def test_resizing_preserves_instance_ids_and_transfers_aligned_texture():
    real = np.zeros((16, 16), np.float32)
    real[4:10, 4:10] = 1
    ids = np.zeros(real.shape, dtype=np.int32)
    ids[4:8, 4:10] = 503
    ids[8:10, 4:10] = 1009
    image, labels = textured_crop(FlatRenderer(), real, ids, 8, "cpu")
    np.testing.assert_array_equal(labels, ids[1::2, 1::2])
    assert image.shape == (1, 8, 8) and float(image.min()) < .5 < float(image.max())
    assert image[0, 2, 2] > image[0, 1, 1]
