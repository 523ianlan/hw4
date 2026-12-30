"""Image quality metrics (L1, PSNR, SSIM) implemented in pure PyTorch."""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn.functional as F


def denormalize_to_01(tensor: torch.Tensor) -> torch.Tensor:
    """Map image tensor from [-1, 1] to [0, 1]."""
    return ((tensor + 1.0) * 0.5).clamp(0.0, 1.0)


def _create_gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = torch.outer(g, g)
    return window_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


@torch.no_grad()
def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> torch.Tensor:
    """Compute per-image SSIM (Wang et al., 2004 / LithoNet Eq. 14) for [0, 1] tensors.

    Args:
        pred:   [B, C, H, W] tensor in [0, 1]
        target: [B, C, H, W] tensor in [0, 1]
    Returns:
        [B] tensor of SSIM values per image.
    """
    channels = pred.shape[1]
    window = _create_gaussian_window(
        window_size, sigma, channels, pred.device, pred.dtype
    )
    padding = window_size // 2

    mu_x = F.conv2d(pred, window, padding=padding, groups=channels)
    mu_y = F.conv2d(target, window, padding=padding, groups=channels)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(pred * pred, window, padding=padding, groups=channels) - mu_x_sq
    sigma_y_sq = F.conv2d(target * target, window, padding=padding, groups=channels) - mu_y_sq
    sigma_xy = F.conv2d(pred * target, window, padding=padding, groups=channels) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = numerator / (denominator + 1e-12)
    return ssim_map.mean(dim=(1, 2, 3))


@torch.no_grad()
def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Compute per-image PSNR (dB) for [0, 1] tensors."""
    mse = ((pred - target) ** 2).mean(dim=(1, 2, 3))
    psnr = 10.0 * torch.log10(1.0 / (mse + 1e-10))
    return psnr


@torch.no_grad()
def compute_batch_metrics(
    fake_neg1_1: torch.Tensor,
    real_neg1_1: torch.Tensor,
) -> Dict[str, float]:
    """Compute mean L1, PSNR (dB), and SSIM over a batch of [-1, 1] images."""
    fake = denormalize_to_01(fake_neg1_1)
    real = denormalize_to_01(real_neg1_1)

    l1 = torch.abs(fake - real).mean().item()
    psnr = compute_psnr(fake, real).mean().item()
    ssim = compute_ssim(fake, real).mean().item()
    return {
        "l1": float(l1),
        "psnr": float(psnr) if math.isfinite(psnr) else 0.0,
        "ssim": float(ssim),
    }
