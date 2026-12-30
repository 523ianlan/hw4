"""Inference script: generate fake Western Blot image(s) from any black-and-white mask.

Example usage:
    # Single custom mask image
    python infer.py \
        --checkpoint ./outputs/band_mask/checkpoints/best_generator.pth \
        --input ./my_custom_mask.png \
        --output-dir ./outputs/infer_results

    # Entire folder of masks (use --invert-mask if bands are drawn in black on white background)
    python infer.py \
        --checkpoint ./outputs/base_pattern/checkpoints/best_generator.pth \
        --input ./my_masks_folder \
        --output-dir ./outputs/infer_results
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF

from dataset import load_mask_image
from evaluate import load_generator_from_checkpoint
from utils import get_device, save_comparison_grid, tensor_to_pil

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate fake Western Blot image(s) from black-and-white template mask(s)."
    )
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained generator checkpoint (.pth).")
    parser.add_argument("--input", type=str, required=True, help="Path to a single mask image or a folder of mask images.")
    parser.add_argument("--output-dir", type=str, default="./outputs/infer", help="Directory to save generated images.")
    parser.add_argument("--invert-mask", action="store_true", help="Invert mask colors (use if bands are black on white).")
    parser.add_argument("--no-binarize", action="store_true", help="Disable thresholding mask at 0.5 before generation.")
    parser.add_argument("--keep-square", action="store_true", help="Save outputs at 256x256 instead of restoring input aspect ratio.")
    parser.add_argument("--device", type=str, default="auto", help="Compute device: 'auto', 'cuda', 'mps', or 'cpu'.")
    return parser.parse_args()


def collect_input_images(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = sorted(
            p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise RuntimeError(f"No image files found in directory '{input_path}'.")
        return files
    raise FileNotFoundError(f"Input path '{input_path}' does not exist.")


def preprocess_mask_for_inference(
    mask_pil: Image.Image,
    image_size: int,
    binarize: bool = True,
) -> torch.Tensor:
    """Resize mask to model input size and normalize to [-1, 1]."""
    resized = TF.resize(mask_pil, [image_size, image_size], interpolation=InterpolationMode.NEAREST)
    tensor = TF.to_tensor(resized)  # [1, H, W] in [0, 1]
    if binarize:
        tensor = (tensor >= 0.5).float()
    return tensor * 2.0 - 1.0


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generator, meta = load_generator_from_checkpoint(args.checkpoint, device)
    image_size = meta["image_size"]

    input_files = collect_input_images(Path(args.input))
    print(f"[Infer] Loaded checkpoint '{args.checkpoint}' | Processing {len(input_files)} mask(s)...")

    grid_masks, grid_fakes, grid_sizes, grid_names = [], [], [], []

    for mask_path in input_files:
        mask_pil = load_mask_image(mask_path, invert=args.invert_mask)
        orig_w, orig_h = mask_pil.size

        mask_tensor = preprocess_mask_for_inference(
            mask_pil, image_size=image_size, binarize=not args.no_binarize
        )
        fake_tensor = generator(mask_tensor.unsqueeze(0).to(device))[0].cpu()

        fake_pil = tensor_to_pil(fake_tensor)
        if not args.keep_square:
            fake_pil = fake_pil.resize((orig_w, orig_h), Image.BICUBIC)

        save_file = out_dir / f"fake_{mask_path.stem}.png"
        fake_pil.save(save_file)

        # Also save a side-by-side comparison for single image or grid for batch
        grid_masks.append(mask_tensor)
        grid_fakes.append(fake_tensor)
        grid_sizes.append(torch.tensor([orig_w, orig_h], dtype=torch.long))
        grid_names.append(mask_path.name)
        print(f"  -> Saved {save_file} ({fake_pil.size[0]}x{fake_pil.size[1]})")

    # Save summary comparison figure (up to 10 rows per grid)
    max_rows = min(len(grid_masks), 10)
    save_comparison_grid(
        torch.stack(grid_masks[:max_rows]),
        torch.stack(grid_fakes[:max_rows]),
        reals=None,
        save_path=out_dir / "inference_comparison_grid.png",
        titles=grid_names[:max_rows],
        orig_sizes=None if args.keep_square else torch.stack(grid_sizes[:max_rows]),
        suptitle="Controllable Mask-to-Western-Blot Inference Results",
    )
    print(f"[Infer] Saved comparison grid: {out_dir / 'inference_comparison_grid.png'}")


if __name__ == "__main__":
    main()
