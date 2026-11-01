"""Conditional PatchGAN discriminator for grayscale-to-colour training.

It receives a normalized L channel and either real or generated ab channels.
The existing ColorizationCNN is reused unchanged as the generator.
"""

import torch
from torch import nn


class ColorizationDiscriminator(nn.Module):
    """Return a grid of real/fake logits conditioned on image lightness."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        c = base_channels
        self.network = nn.Sequential(
            nn.Conv2d(3, c, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(c, 2 * c, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(2 * c),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(2 * c, 4 * c, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(4 * c),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(4 * c, 8 * c, kernel_size=4, stride=1, padding=1),
            nn.InstanceNorm2d(8 * c),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(8 * c, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, lightness: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
        if lightness.ndim != 4 or ab.ndim != 4:
            raise ValueError("Expected L and ab tensors with shape (batch, channels, H, W)")
        if lightness.shape[1] != 1 or ab.shape[1] != 2:
            raise ValueError("Expected 1 L channel and 2 ab channels")
        if lightness.shape[0] != ab.shape[0] or lightness.shape[-2:] != ab.shape[-2:]:
            raise ValueError("L and ab batch/spatial dimensions must match")
        return self.network(torch.cat((lightness, ab), dim=1))
