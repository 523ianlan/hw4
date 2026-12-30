# Western Blot Controllable GAN (HW4)

PyTorch implementation of a **Pix2Pix / LithoNet-Fig.4 style Conditional GAN** that generates realistic fake Western Blot images from controllable black-and-white template masks (`BandMask` or `BasePattern`).

## Project Structure

```text
western_blot_gan/
├── config.py             # Centralized default hyperparameters & dataset folder mapping
├── dataset.py            # Auto-unzip, deterministic 80/20 split, paired Dataset & augmentation
├── models.py             # 8-layer U-Net Generator (LithoNet Fig. 4 / Pix2Pix) + 70x70 PatchGAN Discriminator
├── losses.py             # LSGAN / Vanilla adversarial loss + Total Variation loss (LithoNet Eq. 3)
├── metrics.py            # Pure-PyTorch L1, PSNR, and SSIM (LithoNet Eq. 14)
├── utils.py              # Auto device (CUDA/MPS/CPU), seeding, comparison grids, training curves
├── train.py              # Full training loop with validation, checkpointing & plots
├── evaluate.py           # Quantitative validation evaluation & visual grid export
├── infer.py              # Generate fake Western Blot from any custom black-and-white mask image/folder
├── controllable_demo.py  # Create edited masks (add/remove/scale/shift bands) & generate fake WB grid
├── pack_py_zip.py        # Helper to package .py-only directory-preserved submission zip
└── requirements.txt      # Minimal portable dependencies
```

## Quick Start (Google Colab / NVIDIA GPU)

1. Place `western_blot_gan/` and `Hw4_GAN_western_blot.zip` in the same parent folder (or pass `--zip-path /path/to/Hw4_GAN_western_blot.zip`).
2. Install dependencies (already pre-installed on Colab):
   ```bash
   pip install -r western_blot_gan/requirements.txt
   ```
3. **Train with fine band masks (`wb_template / BandMask`)**:
   ```bash
   cd western_blot_gan
   python train.py \
       --zip-path ../Hw4_GAN_western_blot.zip \
       --template-type band_mask \
       --epochs 200 \
       --batch-size 16 \
       --output-dir ./outputs/band_mask
   ```
4. **Train with coarse rectangular templates (`wb_template2 / BasePattern`)**:
   ```bash
   python train.py \
       --zip-path ../Hw4_GAN_western_blot.zip \
       --template-type base_pattern \
       --epochs 200 \
       --batch-size 16 \
       --output-dir ./outputs/base_pattern
   ```
   *(Optional: add `--lambda-tv 0.1` to enable LithoNet-style Total Variation regularization, or `--out-channels 3` for RGB output.)*

5. **Evaluate on the held-out validation set (80 unseen pairs)**:
   ```bash
   python evaluate.py \
       --checkpoint ./outputs/band_mask/checkpoints/best_generator.pth \
       --data-dir ./data \
       --output-dir ./outputs/band_mask/eval \
       --save-all-fakes
   ```

6. **Controllable Generation Demo (synthetic edited masks -> fake Western Blots)**:
   ```bash
   python controllable_demo.py \
       --checkpoint ./outputs/base_pattern/checkpoints/best_generator.pth \
       --output-dir ./outputs/controllable_demo
   ```

7. **Inference on your own drawn black-and-white mask**:
   ```bash
   python infer.py \
       --checkpoint ./outputs/band_mask/checkpoints/best_generator.pth \
       --input ./my_mask.png \
       --output-dir ./outputs/my_infer
   ```
   *(If you drew black bands on a white canvas instead of white bands on black, add `--invert-mask`.)*

8. **Package `.py`-only zip for homework submission**:
   ```bash
   python pack_py_zip.py --output-zip ../hw4_source_code_py_only.zip
   ```
