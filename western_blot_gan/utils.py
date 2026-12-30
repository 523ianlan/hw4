"""Utility helpers: device detection, reproducibility, visualization, and plotting."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")  # Headless-safe backend for servers and Colab scripts
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from metrics import denormalize_to_01


def get_device(requested: str = "auto") -> torch.device:
    """Select the best available compute device (CUDA -> MPS -> CPU)."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint(path: str | Path, device: torch.device) -> Dict[str, object]:
    """Load a PyTorch checkpoint safely across PyTorch 1.x and 2.6+ versions."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def tensor_to_pil(tensor_neg1_1: torch.Tensor) -> Image.Image:
    """Convert a single [C, H, W] tensor in [-1, 1] to a PIL Image."""
    img = denormalize_to_01(tensor_neg1_1.detach().cpu())
    arr = (img.numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    if arr.shape[0] == 1:
        return Image.fromarray(arr[0], mode="L")
    return Image.fromarray(np.transpose(arr, (1, 2, 0)), mode="RGB")


def save_comparison_grid(
    masks: torch.Tensor,
    fakes: torch.Tensor,
    reals: Optional[torch.Tensor],
    save_path: str | Path,
    titles: Optional[Sequence[str]] = None,
    orig_sizes: Optional[torch.Tensor] = None,
    suptitle: Optional[str] = None,
) -> None:
    """Save a publication-ready visual grid comparing Input Mask | Generated Fake WB | [Real WB].

    When `orig_sizes` ([N, 2] containing (width, height)) is provided, each row is
    resized back to its original Western Blot aspect ratio for natural visual inspection.
    """
    n = masks.shape[0]
    cols = 3 if reals is not None else 2
    col_headers = ["Input Template Mask", "Generated Fake WB"]
    if reals is not None:
        col_headers.append("Ground-Truth Real WB")

    fig, axes = plt.subplots(n, cols, figsize=(4.2 * cols, 1.85 * n), squeeze=False)
    for row in range(n):
        mask_pil = tensor_to_pil(masks[row])
        fake_pil = tensor_to_pil(fakes[row])
        real_pil = tensor_to_pil(reals[row]) if reals is not None else None

        if orig_sizes is not None:
            w, h = int(orig_sizes[row, 0].item()), int(orig_sizes[row, 1].item())
            mask_pil = mask_pil.resize((w, h), Image.NEAREST)
            fake_pil = fake_pil.resize((w, h), Image.BICUBIC)
            if real_pil is not None:
                real_pil = real_pil.resize((w, h), Image.BICUBIC)

        row_imgs = [mask_pil, fake_pil] + ([real_pil] if real_pil is not None else [])
        for col, pil_img in enumerate(row_imgs):
            ax = axes[row, col]
            if pil_img.mode == "L":
                ax.imshow(pil_img, cmap="gray", vmin=0, vmax=255)
            else:
                ax.imshow(pil_img)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(col_headers[col], fontsize=11, fontweight="bold")
            if col == 0 and titles is not None:
                ax.set_ylabel(
                    titles[row],
                    fontsize=9,
                    rotation=0,
                    labelpad=10,
                    ha="right",
                    va="center",
                )

    if suptitle:
        fig.suptitle(suptitle, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_history_csv(history: List[Dict[str, float]], csv_path: str | Path) -> None:
    """Write per-epoch training & validation metrics to CSV."""
    if not history:
        return
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(history[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def plot_training_curves(history: List[Dict[str, float]], save_path: str | Path) -> None:
    """Plot Generator/Discriminator losses and validation PSNR/SSIM curves."""
    if not history:
        return
    epochs = [row["epoch"] for row in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # 1. Adversarial losses
    axes[0].plot(epochs, [r["d_loss"] for r in history], label="D Loss", linewidth=1.8)
    axes[0].plot(epochs, [r["g_gan"] for r in history], label="G Adv Loss", linewidth=1.8)
    axes[0].set_title("Adversarial Losses")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # 2. Reconstruction L1 loss
    axes[1].plot(epochs, [r["g_l1"] for r in history], label="Train L1 ([-1,1])", linewidth=1.8)
    axes[1].plot(epochs, [r["val_l1"] for r in history], label="Val L1 ([0,1])", linewidth=1.8)
    axes[1].set_title("Reconstruction L1 Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("L1 Error")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # 3. Validation SSIM & PSNR
    ax_ssim = axes[2]
    ax_psnr = ax_ssim.twinx()
    l1 = ax_ssim.plot(epochs, [r["val_ssim"] for r in history], color="tab:green", label="Val SSIM", linewidth=1.8)
    l2 = ax_psnr.plot(epochs, [r["val_psnr"] for r in history], color="tab:orange", label="Val PSNR (dB)", linewidth=1.8)
    ax_ssim.set_title("Validation Quality Metrics")
    ax_ssim.set_xlabel("Epoch")
    ax_ssim.set_ylabel("SSIM", color="tab:green")
    ax_psnr.set_ylabel("PSNR (dB)", color="tab:orange")
    ax_ssim.grid(True, alpha=0.3)
    lines = l1 + l2
    ax_ssim.legend(lines, [line.get_label() for line in lines], loc="lower right")

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
