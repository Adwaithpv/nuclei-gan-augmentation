"""Small 2-D U-Nets for rendering and segmentation and a conditional PatchGAN."""

import torch
from torch import nn
from torch.nn import functional as F


def _norm(channels):
    # GroupNorm is independent of how many synthetic slots a minibatch contains.
    groups = next(g for g in (8, 4, 2, 1) if channels % g == 0 and channels // g >= 2)
    return nn.GroupNorm(groups, channels)


class ConvBlock(nn.Sequential):
    def __init__(self, inputs, channels):
        super().__init__(
            nn.Conv2d(inputs, channels, 3, padding=1, bias=False),
            _norm(channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            _norm(channels), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, inputs, outputs, width):
        super().__init__()
        sizes = [width, 2 * width, 4 * width, 8 * width]
        self.encoders = nn.ModuleList(ConvBlock(a, b) for a, b in zip([inputs, *sizes], sizes))
        self.decoders = nn.ModuleList(ConvBlock(a + b, b) for a, b in zip(sizes[:0:-1], sizes[-2::-1]))
        self.output = nn.Conv2d(width, outputs, 1)

    def forward(self, x):
        skips = []
        for encoder in self.encoders[:-1]:
            x = encoder(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.encoders[-1](x)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = decoder(torch.cat((x, skip), dim=1))
        return self.output(x)


class Renderer(UNet):
    def __init__(self, width, conditioning):
        super().__init__(3, 1, width)
        self.conditioning = conditioning

    def forward(self, x):
        return torch.sigmoid(super().forward(x))


class Segmenter(UNet):
    def __init__(self, width):
        super().__init__(1, 2, width)


class PatchDiscriminator(nn.Module):
    """Each logit scores a local receptive field of the four-channel input."""

    def __init__(self, width):
        super().__init__()
        self.blocks = nn.Sequential(
            nn.Conv2d(4, width, 4, stride=2, padding=1), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(width, width * 2, 4, stride=2, padding=1, bias=False),
            _norm(width * 2), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(width * 2, width * 4, 4, stride=2, padding=1, bias=False),
            _norm(width * 4), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(width * 4, 1, 3, padding=1),
        )

    def forward(self, condition, image):
        return self.blocks(torch.cat((condition, image), dim=1))
