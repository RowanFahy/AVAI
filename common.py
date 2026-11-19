"""Shared scaffold for the COMSM0160 SR coursework.

Provides: DIV2K pair loading, a fixed evaluation subset, PSNR/SSIM/LPIPS,
and a bicubic baseline. Every method (DIP, diffusion, third method) should
import from here so all results are computed identically.

Install: pip install torch torchvision lpips scikit-image pillow numpy

Expected layout (check your unzipped folder names and adjust if needed):
    data/DIV2K_valid_HR/0801.png
    data/DIV2K_valid_LR_x8/0801x8.png
"""
import argparse
import csv
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- data
def load_img(path):
    """PNG -> float tensor, shape 1x3xHxW, range [0, 1]."""
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def get_pairs(root, split="valid", scale=8, n_images=10):
    """Return a fixed, reproducible list of (name, lr_path, hr_path).

    Images are sorted and sampled at evenly spaced positions, so the same
    subset is used in every experiment. Report n_images in the paper.
    """
    root = Path(root)
    hr_dir = root / f"DIV2K_{split}_HR"
    lr_dir = root / f"DIV2K_{split}_LR_x{scale}"
    hr_files = sorted(hr_dir.glob("*.png"))
    idx = np.linspace(0, len(hr_files) - 1, n_images).round().astype(int)
    pairs = []
    for i in idx:
        hr = hr_files[i]
        lr = lr_dir / f"{hr.stem}x{scale}.png"
        assert lr.exists(), f"Missing LR file: {lr}"
        pairs.append((hr.stem, lr, hr))
    return pairs


# ------------------------------------------------------------- metrics
_lpips_model = None


def _get_lpips():
    global _lpips_model
    if _lpips_model is None:
        _lpips_model = lpips.LPIPS(net="alex").to(DEVICE).eval()
    return _lpips_model


@torch.no_grad()
def evaluate(sr, hr):
    """sr, hr: 1x3xHxW tensors in [0, 1], same size. Returns dict of metrics.

    PSNR/SSIM on RGB, data_range=1. LPIPS (AlexNet) expects [-1, 1].
    Keep this identical for every method.
    """
    sr = sr.clamp(0, 1).cpu()
    hr = hr.clamp(0, 1).cpu()
    sr_np = sr[0].permute(1, 2, 0).numpy()
    hr_np = hr[0].permute(1, 2, 0).numpy()
    psnr = peak_signal_noise_ratio(hr_np, sr_np, data_range=1.0)
    ssim = structural_similarity(hr_np, sr_np, channel_axis=2, data_range=1.0)
    lp = _get_lpips()(sr.to(DEVICE) * 2 - 1, hr.to(DEVICE) * 2 - 1).item()
    return {"psnr": psnr, "ssim": ssim, "lpips": lp}


# ------------------------------------------------------------ baseline
def bicubic_upsample(lr, hr_size):
    """Bicubic upsample LR to the HR size.

    Using the HR size directly (rather than lr_size * scale) avoids
    off-by-a-few-pixel mismatches when the HR dimensions are not
    divisible by 8.
    """
    return F.interpolate(lr, size=hr_size, mode="bicubic", align_corners=False).clamp(0, 1)


def log_results(csv_path, method, condition, name, metrics):
    """Append one row: method x condition x image x metrics."""
    csv_path = Path(csv_path)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["method", "condition", "image", "psnr", "ssim", "lpips"])
        w.writerow([method, condition, name,
                    f"{metrics['psnr']:.4f}", f"{metrics['ssim']:.4f}", f"{metrics['lpips']:.4f}"])


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--out", default="results.csv")
    args = p.parse_args()

    scores = []
    for name, lr_path, hr_path in get_pairs(args.root, n_images=args.n):
        lr, hr = load_img(lr_path), load_img(hr_path)
        sr = bicubic_upsample(lr, hr.shape[-2:])
        m = evaluate(sr, hr)
        log_results(args.out, "bicubic", "x8_clean", name, m)
        scores.append(m)
        print(f"{name}: PSNR {m['psnr']:.2f}  SSIM {m['ssim']:.4f}  LPIPS {m['lpips']:.4f}")

    for k in ("psnr", "ssim", "lpips"):
        print(f"mean {k}: {np.mean([s[k] for s in scores]):.4f}")
