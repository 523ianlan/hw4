"""Centralized configuration for Western Blot Pix2Pix / LithoNet-style GAN."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainConfig:
    """Default hyperparameters and paths for training and evaluation."""

    # Data settings
    zip_path: str = "../Hw4_GAN_western_blot.zip"
    data_dir: str = "./data"
    template_type: str = "band_mask"  # "band_mask" (wb_template) or "base_pattern" (wb_template2)
    image_size: int = 256
    out_channels: int = 1  # 1 for grayscale (default, LithoNet Fig. 4 style), 3 for RGB
    val_ratio: float = 0.2
    seed: int = 42

    # Model settings
    ngf: int = 64  # Base feature channels in U-Net Generator
    ndf: int = 64  # Base feature channels in PatchGAN Discriminator
    gan_mode: str = "lsgan"  # "lsgan" (stable MSE) or "vanilla" (BCEWithLogits)

    # Loss weights
    lambda_l1: float = 100.0  # Reconstruction L1 loss weight (Pix2Pix / LithoNet Eq. 2)
    lambda_tv: float = 0.0  # Optional Total Variation loss weight (LithoNet Eq. 3), e.g. 1e-4

    # Optimization settings
    epochs: int = 200
    decay_epoch: int = 100  # Epoch to start linear LR decay to 0
    batch_size: int = 16
    lr: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    num_workers: int = 2

    # Output & logging settings
    output_dir: str = "./outputs/band_mask"
    sample_interval: int = 10
    save_interval: int = 50
    num_vis_samples: int = 6


TEMPLATE_SUBDIRS = {
    "band_mask": ("wb_template", "BandMask_"),
    "base_pattern": ("wb_template2", "BasePattern_"),
}


def resolve_project_root() -> Path:
    """Return the directory containing this project."""
    return Path(__file__).resolve().parent
