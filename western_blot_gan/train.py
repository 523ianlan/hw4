"""Training entry point for Western Blot Conditional GAN (Pix2Pix / LithoNet-Fig.4 style).

Example usage (Google Colab or NVIDIA GPU):
    # Train using fine band contour masks (wb_template/BandMask_*)
    python train.py --zip-path ../Hw4_GAN_western_blot.zip --template-type band_mask --output-dir ./outputs/band_mask

    # Train using coarse rectangular templates (wb_template2/BasePattern_*)
    python train.py --zip-path ../Hw4_GAN_western_blot.zip --template-type base_pattern --output-dir ./outputs/base_pattern
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import TrainConfig
from dataset import (
    WesternBlotPairedDataset,
    build_paired_file_list,
    ensure_dataset_extracted,
    split_pairs,
)
from losses import GANLoss, TotalVariationLoss
from metrics import compute_batch_metrics
from models import PatchGANDiscriminator, UNetGenerator, init_weights
from utils import (
    get_device,
    load_checkpoint,
    plot_training_curves,
    save_comparison_grid,
    save_history_csv,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(
        description="Train a Pix2Pix / LithoNet-style Conditional GAN for Western Blot generation."
    )
    parser.add_argument("--zip-path", type=str, default=defaults.zip_path, help="Path to Hw4_GAN_western_blot.zip.")
    parser.add_argument("--data-dir", type=str, default=defaults.data_dir, help="Directory for extracted dataset.")
    parser.add_argument(
        "--template-type",
        type=str,
        default=defaults.template_type,
        choices=["band_mask", "base_pattern"],
        help="Input mask type: 'band_mask' (wb_template) or 'base_pattern' (wb_template2).",
    )
    parser.add_argument("--image-size", type=int, default=defaults.image_size, help="Training resolution (default: 256).")
    parser.add_argument("--out-channels", type=int, default=defaults.out_channels, choices=[1, 3], help="1=grayscale, 3=RGB.")
    parser.add_argument("--val-ratio", type=float, default=defaults.val_ratio, help="Validation split ratio.")
    parser.add_argument("--seed", type=int, default=defaults.seed, help="Random seed.")

    parser.add_argument("--ngf", type=int, default=defaults.ngf, help="Generator base channels.")
    parser.add_argument("--ndf", type=int, default=defaults.ndf, help="Discriminator base channels.")
    parser.add_argument("--gan-mode", type=str, default=defaults.gan_mode, choices=["lsgan", "vanilla"], help="Adversarial loss type.")
    parser.add_argument("--lambda-l1", type=float, default=defaults.lambda_l1, help="L1 reconstruction loss weight.")
    parser.add_argument("--lambda-tv", type=float, default=defaults.lambda_tv, help="Optional Total Variation loss weight (LithoNet Eq. 3).")

    parser.add_argument("--epochs", type=int, default=defaults.epochs, help="Total training epochs.")
    parser.add_argument("--decay-epoch", type=int, default=defaults.decay_epoch, help="Epoch to start linear LR decay.")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=defaults.lr, help="Initial Adam learning rate.")
    parser.add_argument("--beta1", type=float, default=defaults.beta1, help="Adam beta1.")
    parser.add_argument("--beta2", type=float, default=defaults.beta2, help="Adam beta2.")
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers, help="DataLoader workers.")

    parser.add_argument("--output-dir", type=str, default=defaults.output_dir, help="Directory for checkpoints, logs, and figures.")
    parser.add_argument("--sample-interval", type=int, default=defaults.sample_interval, help="Save validation image grid every N epochs.")
    parser.add_argument("--save-interval", type=int, default=defaults.save_interval, help="Save periodic checkpoint every N epochs.")
    parser.add_argument("--num-vis-samples", type=int, default=defaults.num_vis_samples, help="Number of fixed validation images to visualize.")
    parser.add_argument("--device", type=str, default="auto", help="Compute device: 'auto', 'cuda', 'mps', or 'cpu'.")
    parser.add_argument("--resume", type=str, default="", help="Optional path to latest_checkpoint.pth to resume training.")
    return parser.parse_args()


def make_linear_lr_lambda(total_epochs: int, decay_epoch: int):
    """Keep LR constant until `decay_epoch`, then linearly decay toward 0."""
    decay_span = max(1, total_epochs - decay_epoch + 1)

    def lr_lambda(epoch_idx: int) -> float:
        epoch_num = epoch_idx + 1
        if epoch_num <= decay_epoch:
            return 1.0
        return max(0.0, 1.0 - (epoch_num - decay_epoch) / float(decay_span))

    return lr_lambda


@torch.no_grad()
def evaluate_validation(
    generator: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Compute average L1, PSNR, and SSIM across the validation set."""
    generator.eval()
    total_l1 = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    num_samples = 0

    for batch in val_loader:
        masks = batch["mask"].to(device)
        reals = batch["target"].to(device)
        fakes = generator(masks)

        bs = masks.size(0)
        m = compute_batch_metrics(fakes, reals)
        total_l1 += m["l1"] * bs
        total_psnr += m["psnr"] * bs
        total_ssim += m["ssim"] * bs
        num_samples += bs

    generator.train()
    return {
        "val_l1": total_l1 / max(1, num_samples),
        "val_psnr": total_psnr / max(1, num_samples),
        "val_ssim": total_ssim / max(1, num_samples),
    }


def save_generator_checkpoint(
    path: Path,
    generator: nn.Module,
    args: argparse.Namespace,
    epoch: int,
    val_metrics: Dict[str, float],
) -> None:
    """Save standalone generator weights + metadata for portable inference."""
    payload = {
        "epoch": epoch,
        "generator_state_dict": generator.state_dict(),
        "model_config": {
            "in_channels": 1,
            "out_channels": args.out_channels,
            "ngf": args.ngf,
            "image_size": args.image_size,
            "template_type": args.template_type,
        },
        "val_metrics": val_metrics,
    }
    torch.save(payload, path)


def main() -> None:
    args = parse_args()
    if args.image_size % 256 != 0:
        raise ValueError(
            f"--image-size must be a multiple of 256 for the 8-layer U-Net, got {args.image_size}."
        )
    set_seed(args.seed)
    device = get_device(args.device)

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    sample_dir = out_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    print(f"[Setup] Device: {device} | Template: {args.template_type} | Output: {out_dir}")

    # 1. Prepare dataset
    data_root = ensure_dataset_extracted(args.data_dir, args.zip_path)
    all_pairs = build_paired_file_list(data_root, template_type=args.template_type)
    train_pairs, val_pairs = split_pairs(all_pairs, val_ratio=args.val_ratio, seed=args.seed)
    print(f"[Dataset] Total pairs: {len(all_pairs)} | Train: {len(train_pairs)} | Val: {len(val_pairs)}")

    train_dataset = WesternBlotPairedDataset(
        train_pairs,
        image_size=args.image_size,
        out_channels=args.out_channels,
        augment=True,
    )
    val_dataset = WesternBlotPairedDataset(
        val_pairs,
        image_size=args.image_size,
        out_channels=args.out_channels,
        augment=False,
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    # Fixed validation batch for consistent visual progress tracking
    vis_count = min(args.num_vis_samples, len(val_dataset))
    vis_items = [val_dataset[i] for i in range(vis_count)]
    vis_masks = torch.stack([item["mask"] for item in vis_items]).to(device)
    vis_reals = torch.stack([item["target"] for item in vis_items]).to(device)
    vis_names = [str(item["name"]) for item in vis_items]
    vis_orig_sizes = torch.stack([item["orig_size"] for item in vis_items])

    # 2. Build Generator & Discriminator
    generator = UNetGenerator(in_channels=1, out_channels=args.out_channels, ngf=args.ngf).to(device)
    discriminator = PatchGANDiscriminator(
        in_channels=1, out_channels=args.out_channels, ndf=args.ndf
    ).to(device)
    generator.apply(init_weights)
    discriminator.apply(init_weights)

    g_params = sum(p.numel() for p in generator.parameters()) / 1e6
    d_params = sum(p.numel() for p in discriminator.parameters()) / 1e6
    print(f"[Model] UNetGenerator: {g_params:.2f}M params | PatchGANDiscriminator: {d_params:.2f}M params")

    # 3. Losses, optimizers, and schedulers
    criterion_gan = GANLoss(args.gan_mode).to(device)
    criterion_l1 = nn.L1Loss()
    criterion_tv = TotalVariationLoss()

    opt_g = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))

    lr_fn = make_linear_lr_lambda(args.epochs, args.decay_epoch)
    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_lambda=lr_fn)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lr_lambda=lr_fn)

    start_epoch = 1
    best_ssim = -1.0
    history: List[Dict[str, float]] = []

    if args.resume:
        ckpt = load_checkpoint(args.resume, device)
        generator.load_state_dict(ckpt["generator_state_dict"])
        discriminator.load_state_dict(ckpt["discriminator_state_dict"])
        opt_g.load_state_dict(ckpt["opt_g_state_dict"])
        opt_d.load_state_dict(ckpt["opt_d_state_dict"])
        sched_g.load_state_dict(ckpt["sched_g_state_dict"])
        sched_d.load_state_dict(ckpt["sched_d_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_ssim = float(ckpt.get("best_ssim", -1.0))
        history = list(ckpt.get("history", []))
        print(f"[Resume] Loaded '{args.resume}', resuming from epoch {start_epoch} (best SSIM={best_ssim:.4f})")

    # 4. Training loop
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        generator.train()
        discriminator.train()

        running_d = 0.0
        running_g_total = 0.0
        running_g_gan = 0.0
        running_g_l1 = 0.0
        running_g_tv = 0.0
        num_batches = 0

        for batch in train_loader:
            masks = batch["mask"].to(device)
            reals = batch["target"].to(device)

            # ---- (A) Update Discriminator: maximize log D(x, y) + log(1 - D(x, G(x))) ----
            opt_d.zero_grad(set_to_none=True)
            fakes = generator(masks)

            pred_real = discriminator(masks, reals)
            loss_d_real = criterion_gan(pred_real, target_is_real=True)

            pred_fake = discriminator(masks, fakes.detach())
            loss_d_fake = criterion_gan(pred_fake, target_is_real=False)

            loss_d = 0.5 * (loss_d_real + loss_d_fake)
            loss_d.backward()
            opt_d.step()

            # ---- (B) Update Generator: fool D + match ground truth via L1 (+ optional TV) ----
            opt_g.zero_grad(set_to_none=True)
            pred_fake_for_g = discriminator(masks, fakes)
            loss_g_gan = criterion_gan(pred_fake_for_g, target_is_real=True)
            loss_g_l1 = criterion_l1(fakes, reals)
            loss_g_tv = criterion_tv(fakes, reals) if args.lambda_tv > 0.0 else torch.tensor(0.0, device=device)

            loss_g = loss_g_gan + args.lambda_l1 * loss_g_l1 + args.lambda_tv * loss_g_tv
            loss_g.backward()
            opt_g.step()

            running_d += loss_d.item()
            running_g_total += loss_g.item()
            running_g_gan += loss_g_gan.item()
            running_g_l1 += loss_g_l1.item()
            running_g_tv += loss_g_tv.item()
            num_batches += 1

        sched_g.step()
        sched_d.step()

        # Validation evaluation
        val_metrics = evaluate_validation(generator, val_loader, device)
        elapsed = time.time() - t0
        current_lr = opt_g.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "d_loss": running_d / max(1, num_batches),
            "g_total": running_g_total / max(1, num_batches),
            "g_gan": running_g_gan / max(1, num_batches),
            "g_l1": running_g_l1 / max(1, num_batches),
            "g_tv": running_g_tv / max(1, num_batches),
            "val_l1": val_metrics["val_l1"],
            "val_psnr": val_metrics["val_psnr"],
            "val_ssim": val_metrics["val_ssim"],
        }
        history.append(row)

        print(
            f"Epoch {epoch:03d}/{args.epochs:03d} | "
            f"D: {row['d_loss']:.4f} | G_adv: {row['g_gan']:.4f} | G_L1: {row['g_l1']:.4f} | "
            f"Val L1: {row['val_l1']:.4f} | PSNR: {row['val_psnr']:.2f} dB | "
            f"SSIM: {row['val_ssim']:.4f} | LR: {current_lr:.2e} | {elapsed:.1f}s"
        )

        # Save best generator by validation SSIM
        if val_metrics["val_ssim"] > best_ssim:
            best_ssim = val_metrics["val_ssim"]
            save_generator_checkpoint(
                ckpt_dir / "best_generator.pth", generator, args, epoch, val_metrics
            )

        # Save latest resumable checkpoint
        torch.save(
            {
                "epoch": epoch,
                "best_ssim": best_ssim,
                "generator_state_dict": generator.state_dict(),
                "discriminator_state_dict": discriminator.state_dict(),
                "opt_g_state_dict": opt_g.state_dict(),
                "opt_d_state_dict": opt_d.state_dict(),
                "sched_g_state_dict": sched_g.state_dict(),
                "sched_d_state_dict": sched_d.state_dict(),
                "model_config": {
                    "in_channels": 1,
                    "out_channels": args.out_channels,
                    "ngf": args.ngf,
                    "image_size": args.image_size,
                    "template_type": args.template_type,
                },
                "history": history,
            },
            ckpt_dir / "latest_checkpoint.pth",
        )

        if epoch % args.save_interval == 0:
            save_generator_checkpoint(
                ckpt_dir / f"generator_epoch_{epoch:03d}.pth", generator, args, epoch, val_metrics
            )

        # Save visual progress grid
        if epoch == 1 or epoch % args.sample_interval == 0 or epoch == args.epochs:
            generator.eval()
            with torch.no_grad():
                vis_fakes = generator(vis_masks)
            save_comparison_grid(
                vis_masks,
                vis_fakes,
                vis_reals,
                save_path=sample_dir / f"val_epoch_{epoch:03d}.png",
                titles=vis_names,
                orig_sizes=vis_orig_sizes,
                suptitle=f"Validation Results - Epoch {epoch:03d} ({args.template_type}) | SSIM={val_metrics['val_ssim']:.4f}, PSNR={val_metrics['val_psnr']:.2f} dB",
            )
            save_history_csv(history, out_dir / "history.csv")
            plot_training_curves(history, out_dir / "training_curves.png")

    print(f"[Done] Training finished! Best validation SSIM: {best_ssim:.4f}")
    print(f"[Done] Best generator saved at: {ckpt_dir / 'best_generator.pth'}")


if __name__ == "__main__":
    main()
