"""Controllable Western Blot generation demo (mask editing & synthetic template creation).

This script directly showcases controllable image generation by creating a series of
controlled black-and-white template edits and translating each into a fake Western Blot:
  1. Baseline template (4 standard lanes)
  2. Band removal (simulating gene knockout / missing signal)
  3. Band addition (simulating an extra lane / defect injection)
  4. Band size scaling (thicker / stronger expression vs. faint / thin band)
  5. Vertical position shift (different molecular weight / kDa position)
  6. Double-band pattern (simulating phosphorylation / cleaved protein isoforms)

If `--checkpoint` is omitted, the script still generates and saves all controllable masks
so you can inspect them before training. When `--checkpoint` is provided, it generates the
corresponding fake Western Blot images and a report-ready comparison figure.

Example usage:
    python controllable_demo.py \
        --checkpoint ./outputs/base_pattern/checkpoints/best_generator.pth \
        --output-dir ./outputs/controllable_demo
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image, ImageDraw

from evaluate import load_generator_from_checkpoint
from infer import preprocess_mask_for_inference
from utils import get_device, save_comparison_grid, tensor_to_pil


def draw_template_mask(
    width: int,
    height: int,
    bands: List[Tuple[float, float, float, float]],
    rounded: bool = False,
) -> Image.Image:
    """Create a black-and-white mask with bands defined by normalized (x1, y1, x2, y2).

    Args:
        width, height: Output canvas size in pixels.
        bands: List of (x1, y1, x2, y2) boxes in normalized [0, 1] coordinates.
        rounded: If True, draw rounded pill-like bands (BandMask style);
                 if False, draw crisp rectangles (BasePattern style).
    """
    mask = Image.new("L", (width, height), color=0)
    draw = ImageDraw.Draw(mask)
    for x1, y1, x2, y2 in bands:
        box = [
            int(round(x1 * width)),
            int(round(y1 * height)),
            int(round(x2 * width)),
            int(round(y2 * height)),
        ]
        if rounded:
            radius = max(2, int(round(0.35 * (box[3] - box[1]))))
            draw.rounded_rectangle(box, radius=radius, fill=255)
        else:
            draw.rectangle(box, fill=255)
    return mask


def build_controllable_scenarios(
    width: int = 320,
    height: int = 72,
    rounded: bool = False,
) -> List[Tuple[str, Image.Image]]:
    """Build 6 controlled template masks illustrating interpretable edits."""
    # Baseline: 4 balanced lanes across the gel strip
    baseline = [
        (0.06, 0.35, 0.22, 0.68),
        (0.29, 0.35, 0.45, 0.68),
        (0.53, 0.35, 0.69, 0.68),
        (0.76, 0.35, 0.92, 0.68),
    ]

    scenarios: Dict[str, List[Tuple[float, float, float, float]]] = {
        "1_baseline_4_bands": baseline,
        "2_remove_lane3": [baseline[0], baseline[1], baseline[3]],
        "3_add_extra_lane": [
            (0.04, 0.35, 0.17, 0.68),
            (0.22, 0.35, 0.35, 0.68),
            (0.41, 0.35, 0.54, 0.68),
            (0.60, 0.35, 0.73, 0.68),
            (0.79, 0.35, 0.94, 0.68),
        ],
        "4_gradient_thickness": [
            (0.06, 0.46, 0.22, 0.58),  # thin / weak band
            (0.29, 0.40, 0.45, 0.63),  # medium band
            (0.53, 0.32, 0.69, 0.71),  # strong band
            (0.76, 0.24, 0.92, 0.79),  # very thick / over-expressed band
        ],
        "5_vertical_shift_kDa": [
            (0.06, 0.15, 0.22, 0.45),  # higher molecular weight
            (0.29, 0.28, 0.45, 0.58),
            (0.53, 0.42, 0.69, 0.72),
            (0.76, 0.55, 0.92, 0.85),  # lower molecular weight
        ],
        "6_double_isoform_bands": [
            (0.06, 0.18, 0.22, 0.42),
            (0.06, 0.58, 0.22, 0.80),
            (0.29, 0.35, 0.45, 0.66),
            (0.53, 0.18, 0.69, 0.42),
            (0.53, 0.58, 0.69, 0.80),
            (0.76, 0.35, 0.92, 0.66),
        ],
    }

    return [
        (name, draw_template_mask(width, height, boxes, rounded=rounded))
        for name, boxes in scenarios.items()
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Demonstrate controllable Western Blot generation using synthetic edited masks."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="",
        help="Path to trained generator checkpoint (.pth). If omitted, only saves the masks.",
    )
    parser.add_argument("--output-dir", type=str, default="./outputs/controllable_demo", help="Output directory.")
    parser.add_argument("--width", type=int, default=320, help="Canvas width of synthetic masks.")
    parser.add_argument("--height", type=int, default=72, help="Canvas height of synthetic masks.")
    parser.add_argument(
        "--mask-style",
        type=str,
        default="auto",
        choices=["auto", "rounded", "rectangle"],
        help="Draw rounded (BandMask) or rectangular (BasePattern) masks. 'auto' matches checkpoint.",
    )
    parser.add_argument("--device", type=str, default="auto", help="Compute device: 'auto', 'cuda', 'mps', or 'cpu'.")
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    masks_dir = out_dir / "masks"
    fakes_dir = out_dir / "generated"
    masks_dir.mkdir(parents=True, exist_ok=True)

    generator = None
    image_size = 256
    template_type = "band_mask"
    device = get_device(args.device)

    if args.checkpoint:
        generator, meta = load_generator_from_checkpoint(args.checkpoint, device)
        image_size = meta["image_size"]
        template_type = meta["template_type"]
        fakes_dir.mkdir(parents=True, exist_ok=True)

    if args.mask_style == "auto":
        rounded = template_type == "band_mask"
    else:
        rounded = args.mask_style == "rounded"

    scenarios = build_controllable_scenarios(
        width=args.width, height=args.height, rounded=rounded
    )

    grid_masks, grid_fakes, grid_sizes, grid_names = [], [], [], []
    for name, mask_pil in scenarios:
        mask_pil.save(masks_dir / f"{name}.png")
        if generator is not None:
            mask_tensor = preprocess_mask_for_inference(mask_pil, image_size=image_size, binarize=True)
            fake_tensor = generator(mask_tensor.unsqueeze(0).to(device))[0].cpu()
            fake_pil = tensor_to_pil(fake_tensor).resize((args.width, args.height), Image.BICUBIC)
            fake_pil.save(fakes_dir / f"fake_{name}.png")

            grid_masks.append(mask_tensor)
            grid_fakes.append(fake_tensor)
            grid_sizes.append(torch.tensor([args.width, args.height], dtype=torch.long))
            grid_names.append(name.replace("_", " "))

    if generator is None:
        print(f"[Demo] No --checkpoint provided; saved {len(scenarios)} controllable masks to '{masks_dir}'.")
        return

    grid_path = out_dir / "controllable_generation_grid.png"
    save_comparison_grid(
        torch.stack(grid_masks),
        torch.stack(grid_fakes),
        reals=None,
        save_path=grid_path,
        titles=grid_names,
        orig_sizes=torch.stack(grid_sizes),
        suptitle=f"Controllable Western Blot Generation Demo ({template_type})",
    )
    print(f"[Demo] Saved controllable masks      : {masks_dir}")
    print(f"[Demo] Saved generated fake WB images: {fakes_dir}")
    print(f"[Demo] Saved report-ready grid       : {grid_path}")


if __name__ == "__main__":
    main()
