"""
MembraneNet 推理脚本
支持单张/批量增强
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from membrane_enhance.models.model import MembraneNet


def load_model(weights_path: str, device: torch.device = None) -> MembraneNet:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(weights_path, map_location=device, weights_only=False)

    if "config" in ckpt:
        mc = ckpt["config"]["model"]
    else:
        mc = {"encoder_channels": [48, 96, 192, 384], "bottleneck_embed_dim": 384,
              "bottleneck_heads": 6, "bottleneck_window": 8, "bottleneck_blocks": 2}

    model = MembraneNet(
        encoder_channels=list(mc["encoder_channels"]),
        bottleneck_embed_dim=mc["bottleneck_embed_dim"],
        bottleneck_heads=mc["bottleneck_heads"],
        bottleneck_window=mc["bottleneck_window"],
        bottleneck_blocks=mc["bottleneck_blocks"],
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model loaded: {weights_path}")
    print(f"Parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"Epoch: {ckpt.get('epoch', 'N/A')}, Best PSNR: {ckpt.get('best_psnr', 'N/A')} dB")
    return model


def enhance_image(model: MembraneNet, image: np.ndarray, tile_size: int = 512, tile_overlap: int = 32) -> np.ndarray:
    """增强单张图片 (RGB uint8 [H,W,3])"""
    device = next(model.parameters()).device
    h, w = image.shape[:2]

    if h <= tile_size and w <= tile_size:
        return model.enhance_single(image)

    # Tiled processing
    img_float = image.astype(np.float32) / 255.0
    enhanced = np.zeros_like(img_float)
    weight = np.zeros((h, w, 1), dtype=np.float32)

    for y in range(0, h, tile_size - tile_overlap):
        for x in range(0, w, tile_size - tile_overlap):
            y_end = min(y + tile_size, h)
            x_end = min(x + tile_size, w)
            y_start = max(0, y_end - tile_size)
            x_start = max(0, x_end - tile_size)

            patch = img_float[y_start:y_end, x_start:x_end]
            patch_t = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).to(device)

            with torch.no_grad():
                ep = model(patch_t)

            ep = ep.squeeze(0).permute(1, 2, 0).cpu().numpy()

            ph, pw = patch.shape[:2]
            wy = np.minimum(np.arange(ph)+1, ph-np.arange(ph)).reshape(-1,1) / (tile_overlap+1)
            wx = np.minimum(np.arange(pw)+1, pw-np.arange(pw)).reshape(1,-1) / (tile_overlap+1)
            pwgt = np.minimum(wy, wx).clip(0, 1)[:, :, np.newaxis]

            enhanced[y_start:y_end, x_start:x_end] += ep * pwgt
            weight[y_start:y_end, x_start:x_end] += pwgt

    enhanced = enhanced / (weight + 1e-8)
    return np.clip(enhanced * 255.0, 0, 255).astype(np.uint8)


def batch_evaluate(model, raw_dir, ref_dir, output_dir=None):
    """批量评估"""
    raw_path = Path(raw_dir)
    ref_path = Path(ref_dir)
    out_path = Path(output_dir) if output_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)

    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    raw_files = sorted(raw_path.glob("*.png"))
    psnr_list, ssim_list, times = [], [], []

    for f in raw_files:
        ref_file = ref_path / f.name
        if not ref_file.exists():
            continue

        raw_img = cv2.imread(str(f))
        ref_img = cv2.imread(str(ref_file))
        raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        ref_img = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)

        t0 = time.time()
        enhanced = enhance_image(model, raw_img)
        elapsed = time.time() - t0
        times.append(elapsed)

        psnr = peak_signal_noise_ratio(ref_img, enhanced, data_range=255)
        ssim = structural_similarity(ref_img, enhanced, channel_axis=2, data_range=255)
        psnr_list.append(psnr)
        ssim_list.append(ssim)

        if out_path:
            enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_path / f.name), enhanced_bgr)

    return {
        "count": len(psnr_list),
        "psnr_mean": np.mean(psnr_list), "psnr_std": np.std(psnr_list),
        "ssim_mean": np.mean(ssim_list), "ssim_std": np.std(ssim_list),
        "time_mean": np.mean(times), "time_std": np.std(times),
    }


def main():
    parser = argparse.ArgumentParser(description="MembraneNet Inference")
    parser.add_argument("--weights", type=str, required=True, help="Model weights path")
    parser.add_argument("--input", type=str, help="Input image path")
    parser.add_argument("--output", type=str, help="Output image path")
    parser.add_argument("--batch", action="store_true", help="Batch evaluation mode")
    parser.add_argument("--raw_dir", type=str, help="Raw images dir")
    parser.add_argument("--ref_dir", type=str, help="Reference images dir")
    parser.add_argument("--out_dir", type=str, help="Output dir")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, device)

    if args.batch:
        results = batch_evaluate(model, args.raw_dir, args.ref_dir, args.out_dir)
        print(f"\nResults ({results['count']} images):")
        print(f"  PSNR: {results['psnr_mean']:.2f} +/- {results['psnr_std']:.2f} dB")
        print(f"  SSIM: {results['ssim_mean']:.4f} +/- {results['ssim_std']:.4f}")
        print(f"  Time: {results['time_mean']:.3f} +/- {results['time_std']:.3f} s/img")
    else:
        img = cv2.imread(args.input)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t0 = time.time()
        enhanced = enhance_image(model, img)
        elapsed = time.time() - t0
        print(f"Inference time: {elapsed:.3f}s")
        if args.output:
            enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_RGB2BGR)
            cv2.imwrite(args.output, enhanced_bgr)
            print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
