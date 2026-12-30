"""Dataset preparation, paired loading, and augmentation for Western Blot GAN.

Expected extracted dataset structure (from Hw4_GAN_western_blot.zip):
    <data_dir>/
        wb_dataset/    bg_0001.png ... bg_0400.png           (real Western Blot images)
        wb_template/   BandMask_bg_0001.png ...              (fine band contour masks)
        wb_template2/  BasePattern_bg_0001.png ...           (rectangular template masks)
"""

from __future__ import annotations

import random
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF

from config import TEMPLATE_SUBDIRS


def ensure_dataset_extracted(data_dir: str | Path, zip_path: Optional[str | Path] = None) -> Path:
    """Ensure the Western Blot dataset exists at `data_dir`, unzipping if needed."""
    data_path = Path(data_dir)
    wb_dir = data_path / "wb_dataset"
    if wb_dir.is_dir() and any(wb_dir.glob("*.png")):
        return data_path

    # Also support the case where the user passed the parent directory directly
    if (data_path / "wb_template").is_dir() and (data_path / "wb_dataset").is_dir():
        return data_path

    if zip_path is None:
        raise FileNotFoundError(
            f"Dataset not found in '{data_path}', and no --zip-path was provided."
        )

    zip_file = Path(zip_path)
    if not zip_file.is_file():
        raise FileNotFoundError(
            f"Dataset not found in '{data_path}', and zip file '{zip_file}' does not exist."
        )

    data_path.mkdir(parents=True, exist_ok=True)
    print(f"[Dataset] Extracting '{zip_file}' -> '{data_path}' ...")
    with zipfile.ZipFile(zip_file, "r") as zf:
        zf.extractall(data_path)

    if not (data_path / "wb_dataset").is_dir():
        raise RuntimeError(
            f"Extracted '{zip_file}' into '{data_path}', but 'wb_dataset/' was not found."
        )
    return data_path


def build_paired_file_list(
    data_dir: str | Path,
    template_type: str = "band_mask",
) -> List[Tuple[Path, Path]]:
    """Collect sorted (mask_path, real_wb_path) pairs and verify alignment."""
    if template_type not in TEMPLATE_SUBDIRS:
        raise ValueError(
            f"Unsupported template_type '{template_type}'. "
            f"Choose from: {list(TEMPLATE_SUBDIRS.keys())}"
        )

    data_path = Path(data_dir)
    wb_dir = data_path / "wb_dataset"
    tpl_subdir, prefix = TEMPLATE_SUBDIRS[template_type]
    tpl_dir = data_path / tpl_subdir

    if not wb_dir.is_dir() or not tpl_dir.is_dir():
        raise FileNotFoundError(
            f"Expected directories '{wb_dir}' and '{tpl_dir}' to exist."
        )

    pairs: List[Tuple[Path, Path]] = []
    for real_path in sorted(wb_dir.glob("*.png")):
        mask_path = tpl_dir / f"{prefix}{real_path.name}"
        if not mask_path.is_file():
            raise FileNotFoundError(
                f"Missing paired mask '{mask_path}' for target image '{real_path}'."
            )
        pairs.append((mask_path, real_path))

    if not pairs:
        raise RuntimeError(f"No PNG image pairs found in '{wb_dir}'.")
    return pairs


def split_pairs(
    pairs: List[Tuple[Path, Path]],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    """Deterministically split paired paths into train and validation subsets."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")

    indices = list(range(len(pairs)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    val_count = max(1, int(round(len(pairs) * val_ratio)))
    val_indices = sorted(indices[:val_count])
    train_indices = sorted(indices[val_count:])

    train_pairs = [pairs[i] for i in train_indices]
    val_pairs = [pairs[i] for i in val_indices]
    return train_pairs, val_pairs


def load_mask_image(path: str | Path, invert: bool = False) -> Image.Image:
    """Load a black-and-white template mask as clean 8-bit grayscale ('L')."""
    img = Image.open(path).convert("L")
    if invert:
        arr = 255 - np.array(img, dtype=np.uint8)
        img = Image.fromarray(arr, mode="L")
    return img


def load_wb_image(path: str | Path, out_channels: int = 1) -> Image.Image:
    """Load a Western Blot target image, safely handling RGB/RGBA/L PNGs."""
    img = Image.open(path)
    if out_channels == 1:
        return img.convert("L")
    if out_channels == 3:
        return img.convert("RGB")
    raise ValueError(f"out_channels must be 1 or 3, got {out_channels}.")


def pil_to_normalized_tensor(img: Image.Image) -> torch.Tensor:
    """Convert a PIL image in [0, 255] to float tensor normalized to [-1, 1]."""
    tensor = TF.to_tensor(img)  # [C, H, W] in [0, 1]
    return tensor * 2.0 - 1.0


class WesternBlotPairedDataset(Dataset):
    """Paired (template mask, real Western Blot) dataset with synchronized augmentation.

    Notes on preprocessing:
      - Real Western Blot images have varying aspect ratios (e.g., 184x35, 548x141).
      - Both mask and target are resized to (image_size, image_size) for the 8-layer
        U-Net (256x256), while preserving each image's original (width, height) in the
        returned metadata so inference/evaluation can restore the original aspect ratio.
      - During training, we apply Pix2Pix-style synchronized random jitter (upscale to
        ~1.12x then random crop) and random horizontal flip. Vertical flip is avoided
        because gel electrophoresis smears have a consistent top-to-bottom direction.
    """

    def __init__(
        self,
        pairs: List[Tuple[Path, Path]],
        image_size: int = 256,
        out_channels: int = 1,
        augment: bool = False,
        binarize_mask: bool = True,
    ) -> None:
        self.pairs = pairs
        self.image_size = image_size
        self.out_channels = out_channels
        self.augment = augment
        self.binarize_mask = binarize_mask

    def __len__(self) -> int:
        return len(self.pairs)

    def _preprocess_pair(
        self,
        mask_img: Image.Image,
        target_img: Image.Image,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.augment:
            # Pix2Pix random jitter: resize slightly larger, then take the same random crop
            jitter_size = int(round(self.image_size * 1.12))  # 286 for 256
            mask_img = TF.resize(
                mask_img,
                [jitter_size, jitter_size],
                interpolation=InterpolationMode.NEAREST,
            )
            target_img = TF.resize(
                target_img,
                [jitter_size, jitter_size],
                interpolation=InterpolationMode.BICUBIC,
            )

            max_offset = jitter_size - self.image_size
            top = random.randint(0, max_offset)
            left = random.randint(0, max_offset)
            mask_img = TF.crop(mask_img, top, left, self.image_size, self.image_size)
            target_img = TF.crop(target_img, top, left, self.image_size, self.image_size)

            # Horizontal flip is physically valid for Western Blot lanes
            if random.random() < 0.5:
                mask_img = TF.hflip(mask_img)
                target_img = TF.hflip(target_img)
        else:
            mask_img = TF.resize(
                mask_img,
                [self.image_size, self.image_size],
                interpolation=InterpolationMode.NEAREST,
            )
            target_img = TF.resize(
                target_img,
                [self.image_size, self.image_size],
                interpolation=InterpolationMode.BICUBIC,
            )

        mask_tensor = TF.to_tensor(mask_img)
        if self.binarize_mask:
            mask_tensor = (mask_tensor >= 0.5).float()
        mask_tensor = mask_tensor * 2.0 - 1.0  # [-1, 1]

        target_tensor = pil_to_normalized_tensor(target_img)  # [-1, 1]
        return mask_tensor, target_tensor

    def __getitem__(self, idx: int) -> Dict[str, object]:
        mask_path, real_path = self.pairs[idx]
        mask_img = load_mask_image(mask_path)
        target_img = load_wb_image(real_path, out_channels=self.out_channels)
        orig_w, orig_h = target_img.size

        mask_tensor, target_tensor = self._preprocess_pair(mask_img, target_img)
        return {
            "mask": mask_tensor,
            "target": target_tensor,
            "name": real_path.name,
            "orig_size": torch.tensor([orig_w, orig_h], dtype=torch.long),
        }
