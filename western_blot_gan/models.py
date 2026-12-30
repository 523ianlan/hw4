"""Pix2Pix / LithoNet-Fig.4 style Conditional GAN architectures in PyTorch.

Architecture overview:
  1. UNetGenerator (256x256):
     Follows the 8-layer Encoder-Decoder with skip connections shown in LithoNet (Fig. 4)
     and Pix2Pix (Isola et al., 2017):
       Encoder:  256 -> 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1
       Channels:  64 -> 128 -> 256 -> 512 -> 512 -> 512 -> 512 -> 512
       Decoder:  Symmetrical transposed convolutions with skip concatenations and
                 50% Dropout in the first 3 decoder blocks, ending in Tanh.
     Normalization is intentionally omitted on the first encoder conv and the 1x1
     bottleneck conv so training works reliably for any batch size (including batch=1).

  2. PatchGANDiscriminator:
     Conditional 70x70 PatchGAN discriminator taking concatenated [mask, image] as input
     and predicting a spatial grid of real/fake logits to capture realistic local band
     edges and membrane grain texture.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DownBlock(nn.Module):
    """Encoder downsampling block: Conv(k=4, s=2, p=1) -> [BatchNorm] -> LeakyReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_norm: bool = True,
        use_act: bool = True,
    ) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=not use_norm,
            )
        ]
        if use_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        if use_act:
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """Decoder upsampling block: ReLU -> ConvTranspose(k=4, s=2, p=1) -> BatchNorm -> [Dropout]."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_dropout: bool = False,
    ) -> None:
        super().__init__()
        layers = [
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.block(x)
        return torch.cat([x, skip], dim=1)


class UNetGenerator(nn.Module):
    """8-layer U-Net Generator for 256x256 Mask-to-Western-Blot translation."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        ngf: int = 64,
    ) -> None:
        super().__init__()
        # Encoder: 256 -> 128 -> 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1
        self.enc1 = DownBlock(in_channels, ngf, use_norm=False)          # 128x128x64
        self.enc2 = DownBlock(ngf, ngf * 2)                              # 64x64x128
        self.enc3 = DownBlock(ngf * 2, ngf * 4)                          # 32x32x256
        self.enc4 = DownBlock(ngf * 4, ngf * 8)                          # 16x16x512
        self.enc5 = DownBlock(ngf * 8, ngf * 8)                          # 8x8x512
        self.enc6 = DownBlock(ngf * 8, ngf * 8)                          # 4x4x512
        self.enc7 = DownBlock(ngf * 8, ngf * 8)                          # 2x2x512
        self.bottleneck = DownBlock(
            ngf * 8, ngf * 8, use_norm=False, use_act=False
        )                                                                # 1x1x512

        # Decoder: 1 -> 2 -> 4 -> 8 -> 16 -> 32 -> 64 -> 128 -> 256
        self.dec1 = UpBlock(ngf * 8, ngf * 8, use_dropout=True)          # 2x2x1024
        self.dec2 = UpBlock(ngf * 16, ngf * 8, use_dropout=True)         # 4x4x1024
        self.dec3 = UpBlock(ngf * 16, ngf * 8, use_dropout=True)         # 8x8x1024
        self.dec4 = UpBlock(ngf * 16, ngf * 8, use_dropout=False)        # 16x16x1024
        self.dec5 = UpBlock(ngf * 16, ngf * 4, use_dropout=False)        # 32x32x512
        self.dec6 = UpBlock(ngf * 8, ngf * 2, use_dropout=False)         # 64x64x256
        self.dec7 = UpBlock(ngf * 4, ngf, use_dropout=False)             # 128x128x128

        self.final = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(ngf * 2, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )                                                                # 256x256xout_channels

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(mask)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        e6 = self.enc6(e5)
        e7 = self.enc7(e6)
        b = self.bottleneck(e7)

        d1 = self.dec1(b, e7)
        d2 = self.dec2(d1, e6)
        d3 = self.dec3(d2, e5)
        d4 = self.dec4(d3, e4)
        d5 = self.dec5(d4, e3)
        d6 = self.dec6(d5, e2)
        d7 = self.dec7(d6, e1)
        return self.final(d7)


class PatchGANDiscriminator(nn.Module):
    """Conditional 70x70 PatchGAN Discriminator taking (mask, image) pairs."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        ndf: int = 64,
    ) -> None:
        super().__init__()
        total_in = in_channels + out_channels
        self.model = nn.Sequential(
            # Layer 1: 256 -> 128 (no normalization on first layer)
            nn.Conv2d(total_in, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 2: 128 -> 64
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 3: 64 -> 32
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 4: 32 -> 31
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # Output patch logits: 31 -> 30
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, mask: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        pair = torch.cat([mask, image], dim=1)
        return self.model(pair)


def init_weights(module: nn.Module, std: float = 0.02) -> None:
    """Initialize Conv and BatchNorm layers following DCGAN / Pix2Pix guidelines."""
    classname = module.__class__.__name__
    if "Conv" in classname and hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight.data, 0.0, std)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)
    elif "BatchNorm" in classname and hasattr(module, "weight") and module.weight is not None:
        nn.init.normal_(module.weight.data, 1.0, std)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)
