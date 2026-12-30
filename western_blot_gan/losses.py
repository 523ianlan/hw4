"""Loss functions for Conditional Western Blot GAN (Pix2Pix + LithoNet TV term)."""

from __future__ import annotations

import torch
import torch.nn as nn


class GANLoss(nn.Module):
    """Adversarial loss supporting LSGAN (default, stable MSE) and Vanilla BCE."""

    def __init__(self, gan_mode: str = "lsgan") -> None:
        super().__init__()
        self.gan_mode = gan_mode.lower()
        if self.gan_mode == "lsgan":
            self.criterion = nn.MSELoss()
        elif self.gan_mode == "vanilla":
            self.criterion = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(
                f"Unsupported gan_mode '{gan_mode}'. Choose 'lsgan' or 'vanilla'."
            )

    def forward(self, predictions: torch.Tensor, target_is_real: bool) -> torch.Tensor:
        target_value = 1.0 if target_is_real else 0.0
        targets = torch.full_like(predictions, fill_value=target_value)
        return self.criterion(predictions, targets)


class TotalVariationLoss(nn.Module):
    """Total variation loss on difference or generated image (inspired by LithoNet Eq. 3).

    Encourages spatially smooth band contours and suppresses checkerboard artifacts.
    """

    def forward(self, pred: torch.Tensor, target: torch.Tensor | None = None) -> torch.Tensor:
        x = pred if target is None else (pred - target)
        diff_h = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
        diff_w = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean()
        return diff_h + diff_w
