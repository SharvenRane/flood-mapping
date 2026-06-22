"""A small UNet for flood extent segmentation.

The network is deliberately compact so it trains in seconds on CPU during the
tests. It keeps the real UNet structure though: an encoder that downsamples
twice, a bottleneck, and a decoder that upsamples back while concatenating the
matching skip connections. The output is a single logit map for the flood class.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two 3x3 convolutions with normalization and a nonlinearity."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """Compact UNet with two downsampling stages.

    Args:
        in_channels: number of input channels, 1 for single polarization SAR.
        out_channels: number of output channels, 1 for binary flood logits.
        base_channels: width of the first encoder stage.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 16):
        super().__init__()
        c1, c2, c3 = base_channels, base_channels * 2, base_channels * 4

        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(c2, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c3, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c2, c1)

        self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)                 # full resolution
        e2 = self.enc2(self.pool(e1))     # 1/2
        b = self.bottleneck(self.pool(e2))  # 1/4

        d2 = self.up2(b)                  # 1/2
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)                 # full resolution
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Return a binary flood mask by thresholding the sigmoid probability."""
        probs = torch.sigmoid(self.forward(x))
        return (probs >= threshold).float()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
