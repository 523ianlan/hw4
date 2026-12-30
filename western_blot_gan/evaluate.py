"""Evaluate a trained Western Blot GAN checkpoint on the held-out validation set.

Example usage:
    python evaluate.py \
        --checkpoint ./outputs/band_mask/checkpoints/best_generator.pth \
        --data-dir ./data \
        --output-dir ./outputs/band_mask/eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import (
    WesternBlotPairedDataset,
    build_paired_file_list,
    ensure_dataset_extracted,
    split_pairs,
)
from metrics import compute_psnr, compute_ssim, denormalize_to_01
from models import UNetGenerator
from utils import get_device, load_checkpoint, save_comparison_grid, tensor_to_pil


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained Western Blot Generator on validation set.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_generator.pth or latest_checkpoint.pth.")
    parser.add_argument("--zip-path", type=str, default="../Hw4_GAN_western_blot.zip", help="Path to dataset zip if not extracted.")
    parser.add_argument("--data-dir", type=str, default="./data", help="Extracted dataset directory.")
    parser.add_argument("--template-type", type=str, default="", choices=["", "band_mask", "base_pattern"], help="Override template type (defaults to checkpoint metadata).")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio (must match training).")
    parser.add_argument("--seed", type=int, default=42, help="Split seed (must match training).")
    parser.add_argument("--batch-size", type=int, default=16, help="Evaluation batch size.")
    parser.add_argument("--output-dir", type=str, default="./outputs/eval", help="Directory to save metrics and comparison figures.")
    parser.add_argument("--num-grid-samples", type=int, default=8, help="Number of validation examples in the summary grid.")
    parser.add_argument("--save-all-fakes", action="store_true", help="Also save every generated validation PNG at original aspect ratio.")
    parser.add_argument("--device", type=str, default="auto", help="Compute device: 'auto', 'cuda', 'mps', or 'cpu'.")
    return parser.parse_args()


def load_generator_from_checkpoint(checkpoint_path: str | Path, device: torch.device):
    """Load UNetGenerator and its saved architecture metadata from a checkpoint."""
    ckpt = load_checkpoint(checkpoint_path, device)
    cfg = ckpt.get("model_config", {})
    in_channels = int(cfg.get("in_channels", 1))
    out_channels = int(cfg.get("out_channels", 1))
    ngf = int(cfg.get("ngf", 64))
    image_size = int(cfg.get("image_size", 256))
    template_type = str(cfg.get("template_type", "band_mask"))

    generator = UNetGenerator(in_channels=in_channels, out_channels=out_channels, ngf=ngf).to(device)
    generator.load_state_dict(ckpt["generator_state_dict"])
    generator.eval()
    return generator, {
        "in_channels": in_channels,
        "out_channels": out_channels,
        "ngf": ngf,
        "image_size": image_size,
        "template_type": template_type,
        "epoch": ckpt.get("epoch", None),
    }


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generator, meta = load_generator_from_checkpoint(args.checkpoint, device)
    template_type = args.template_type or meta["template_type"]

    data_root = ensure_dataset_extracted(args.data_dir, args.zip_path)
    all_pairs = build_paired_file_list(data_root, template_type=template_type)
    _, val_pairs = split_pairs(all_pairs, val_ratio=args.val_ratio, seed=args.seed)

    val_dataset = WesternBlotPairedDataset(
        val_pairs,
        image_size=meta["image_size"],
        out_channels=meta["out_channels"],
        augment=False,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    per_image_records: List[Dict[str, object]] = []
    grid_masks, grid_fakes, grid_reals, grid_sizes, grid_names = [], [], [], [], []

    if args.save_all_fakes:
        (out_dir / "generated_val").mkdir(parents=True, exist_ok=True)

    for batch in val_loader:
        masks = batch["mask"].to(device)
        reals = batch["target"].to(device)
        names = batch["name"]
        orig_sizes = batch["orig_size"]

        fakes = generator(masks)

        fake_01 = denormalize_to_01(fakes)
        real_01 = denormalize_to_01(reals)
        l1_vec = torch.abs(fake_01 - real_01).mean(dim=(1, 2, 3)).cpu().numpy()
        psnr_vec = compute_psnr(fake_01, real_01).cpu().numpy()
        ssim_vec = compute_ssim(fake_01, real_01).cpu().numpy()

        for i in range(masks.size(0)):
            per_image_records.append(
                {
                    "name": names[i],
                    "l1": float(l1_vec[i]),
                    "psnr": float(psnr_vec[i]),
                    "ssim": float(ssim_vec[i]),
                }
            )
            if len(grid_names) < args.num_grid_samples:
                grid_masks.append(masks[i].cpu())
                grid_fakes.append(fakes[i].cpu())
                grid_reals.append(reals[i].cpu())
                grid_sizes.append(orig_sizes[i].cpu())
                grid_names.append(f"{names[i]}\nSSIM={ssim_vec[i]:.3f}")

            if args.save_all_fakes:
                w, h = int(orig_sizes[i, 0].item()), int(orig_sizes[i, 1].item())
                fake_pil = tensor_to_pil(fakes[i]).resize((w, h), Image.BICUBIC)
                fake_pil.save(out_dir / "generated_val" / f"fake_{names[i]}")

    l1_vals = np.array([r["l1"] for r in per_image_records])
    psnr_vals = np.array([r["psnr"] for r in per_image_records])
    ssim_vals = np.array([r["ssim"] for r in per_image_records])

    summary = {
        "checkpoint": str(args.checkpoint),
        "template_type": template_type,
        "num_val_samples": len(per_image_records),
        "l1_mean": float(l1_vals.mean()),
        "l1_std": float(l1_vals.std()),
        "psnr_mean_db": float(psnr_vals.mean()),
        "psnr_std_db": float(psnr_vals.std()),
        "ssim_mean": float(ssim_vals.mean()),
        "ssim_std": float(ssim_vals.std()),
    }

    with open(out_dir / "eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "per_image": per_image_records}, f, indent=2)

    save_comparison_grid(
        torch.stack(grid_masks),
        torch.stack(grid_fakes),
        torch.stack(grid_reals),
        save_path=out_dir / "val_comparison_grid.png",
        titles=grid_names,
        orig_sizes=torch.stack(grid_sizes),
        suptitle=(
            f"Validation Evaluation ({template_type}) | "
            f"SSIM: {summary['ssim_mean']:.4f} ± {summary['ssim_std']:.4f} | "
            f"PSNR: {summary['psnr_mean_db']:.2f} ± {summary['psnr_std_db']:.2f} dB"
        ),
    )

    print("=== Evaluation Summary ===")
    print(f"Template Type : {template_type}")
    print(f"Val Samples   : {summary['num_val_samples']}")
    print(f"L1 (MAE)      : {summary['l1_mean']:.4f} ± {summary['l1_std']:.4f}")
    print(f"PSNR          : {summary['psnr_mean_db']:.2f} ± {summary['psnr_std_db']:.2f} dB")
    print(f"SSIM          : {summary['ssim_mean']:.4f} ± {summary['ssim_std']:.4f}")
    print(f"Saved report  : {out_dir / 'eval_metrics.json'}")
    print(f"Saved figure  : {out_dir / 'val_comparison_grid.png'}")


if __name__ == "__main__":
    main()
