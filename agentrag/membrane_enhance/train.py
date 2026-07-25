"""
MembraneNet 训练脚本
支持: 断点续训 / warmup / CosineAnnealing / Early Stopping / TXT日志
"""

from __future__ import annotations

import os
import sys
import time
import yaml
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from membrane_enhance.data.dataset import UIEBDataset
from membrane_enhance.models.model import MembraneNet, count_parameters
from membrane_enhance.losses.loss import CombinedLoss


# ==============================================================================
# TXT 训练日志器
# ==============================================================================

class TrainLogger:
    """同时输出到控制台和txt文件，方便训练后查看"""

    def __init__(self, log_dir: Path, resume: bool = False):
        log_dir.mkdir(parents=True, exist_ok=True)
        mode = "a" if resume else "w"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = log_dir / f"train_log_{timestamp}.txt"
        self.file = open(self.log_path, mode, encoding="utf-8")
        self._emit(f"Training Log  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self._emit("=" * 70)

    def _emit(self, msg: str):
        """同时写入控制台和文件"""
        print(msg)
        self.file.write(msg + "\n")
        self.file.flush()

    # ---- 分段日志方法 ----

    def log_header(self, cfg: dict, params: dict, device: str):
        self._emit(f"Device: {device}")
        if torch.cuda.is_available():
            self._emit(f"GPU: {torch.cuda.get_device_name(0)}")
        self._emit(f"Model: {cfg['model']['name']}")
        self._emit(f"Parameters: {params['total']:,} ({params['total_M']:.2f}M)")
        self._emit(f"Encoder channels: {cfg['model']['encoder_channels']}")
        self._emit(f"Bottleneck: embed={cfg['model']['bottleneck_embed_dim']}, "
                   f"heads={cfg['model']['bottleneck_heads']}, "
                   f"window={cfg['model']['bottleneck_window']}")
        self._emit(f"Train samples: {cfg.get('_train_size', 'N/A')}, "
                   f"Val samples: {cfg.get('_val_size', 'N/A')}")
        self._emit(f"Batch size: {cfg['train']['batch_size']}")
        self._emit(f"Epochs: {cfg['train']['epochs']}, "
                   f"Early stop patience: {cfg['train']['early_stop_patience']}")
        self._emit(f"Optimizer: {cfg['train']['optimizer']}, "
                   f"LR: {cfg['train']['lr']}, "
                   f"Weight decay: {cfg['train']['weight_decay']}")
        self._emit(f"Scheduler: {cfg['train']['scheduler']}, "
                   f"Warmup: {cfg['train']['warmup_epochs']} epochs, "
                   f"T_max: {cfg['train'].get('T_max', 'N/A')}, "
                   f"eta_min: {cfg['train'].get('eta_min', 'N/A')}")
        self._emit(f"Loss weights: L1={cfg['train']['loss_weights']['l1']}, "
                   f"SSIM={cfg['train']['loss_weights']['ssim']}, "
                   f"ColorLab={cfg['train']['loss_weights']['color_lab']}, "
                   f"Edge={cfg['train']['loss_weights']['edge']}")
        self._emit(f"AMP: {cfg['train'].get('amp', False)}, "
                   f"Gradient clip: {cfg['train'].get('gradient_clip', 'None')}")
        self._emit(f"Output strategy: Direct prediction (Conv + Sigmoid), color_prior disabled")
        self._emit("-" * 70)

    def log_resume(self, start_epoch: int, best_psnr: float, best_epoch: int, patience: int):
        self._emit(f"\n{'='*60}")
        self._emit(f"Resumed from epoch {start_epoch}")
        self._emit(f"Best PSNR so far: {best_psnr:.2f} dB (epoch {best_epoch})")
        self._emit(f"Patience counter: {patience}")
        self._emit(f"{'='*60}\n")

    def log_resume_failed(self, reason: str):
        self._emit(f"Resume failed: {reason}")
        self._emit("Starting from scratch.")

    def log_scratch_start(self):
        self._emit("Starting training from scratch.")

    def log_deleted(self, path: Path):
        self._emit(f"Deleted: {path}")

    def log_training_start(self, start_epoch: int, epochs: int, batch_size: int,
                           lr: float, amp: bool, warmup: int):
        self._emit(f"\nTraining: epochs {start_epoch} -> {epochs}")
        self._emit(f"Batch size: {batch_size}, LR: {lr}, AMP: {amp}")
        self._emit(f"Warmup: {warmup} epochs, Scheduler: CosineAnnealing")
        self._emit(f"Resume: enabled (checkpoint saved every epoch)")
        self._emit("-" * 60)

    def log_batch(self, epoch: int, batch_idx: int, total_batches: int, losses: dict):
        self._emit(
            f"  Epoch {epoch:3d} | Batch {batch_idx+1:4d}/{total_batches} | "
            f"Loss: {losses['total'].item():.4f} | L1: {losses['l1'].item():.4f} | "
            f"SSIM: {losses['ssim'].item():.4f} | Color: {losses['color_lab'].item():.4f}"
        )

    def log_epoch(self, epoch: int, epochs: int, avg_loss: float, avg_l1: float,
                  lr: float, epoch_time: float):
        self._emit(
            f"Epoch {epoch:3d}/{epochs} | "
            f"Loss: {avg_loss:.4f} | L1: {avg_l1:.4f} | "
            f"LR: {lr:.2e} | Time: {epoch_time:.1f}s"
        )

    def log_val(self, metrics: dict):
        self._emit(
            f"  Val | Loss: {metrics['loss']:.4f} | "
            f"PSNR: {metrics['psnr']:.2f} dB | "
            f"SSIM: {metrics['ssim']:.4f}"
        )

    def log_best(self, epoch: int, psnr: float, ssim: float):
        self._emit(f"  [BEST] New best model at epoch {epoch} (PSNR: {psnr:.2f} dB, SSIM: {ssim:.4f})")

    def log_early_stop(self, epoch: int, patience: int):
        self._emit(f"\nEarly stopping at epoch {epoch} (patience={patience})")

    def log_final(self, best_psnr: float, best_epoch: int, save_dir: Path,
                  checkpoint_path: Path, final_path: Path):
        self._emit(f"\n{'='*70}")
        self._emit(f"Training complete! Best PSNR: {best_psnr:.2f} dB (epoch {best_epoch})")
        self._emit(f"Models saved in: {save_dir}")
        self._emit(f"  checkpoint: {checkpoint_path}")
        self._emit(f"  best:       {save_dir / 'best.pt'}")
        self._emit(f"  final:      {final_path}")
        self._emit(f"  log:        {self.log_path}")
        self._emit(f"{'='*70}")

    def close(self):
        self.file.close()


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = Path(__file__).resolve().parent / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def calculate_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((pred - target) ** 2).item()
    if mse < 1e-10:
        return 100.0
    return 10 * np.log10(1.0 / mse)


@torch.no_grad()
def validate(model, dataloader, criterion, device) -> dict:
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    total_l1 = 0.0
    total_ssim = 0.0
    count = 0

    for batch in dataloader:
        raw = batch["raw"].to(device)
        ref = batch["reference"].to(device)

        enhanced, aux = model(raw, return_aux=True)
        losses = criterion(enhanced, ref)

        total_loss += losses["total"].item()
        total_l1 += losses["l1"].item()
        total_ssim += losses["ssim"].item()
        total_psnr += calculate_psnr(enhanced, ref)
        count += 1

    avg_ssim_loss = total_ssim / count
    return {
        "loss": total_loss / count,
        "l1": total_l1 / count,
        "ssim_loss": avg_ssim_loss,
        "ssim": 1.0 - avg_ssim_loss,
        "psnr": total_psnr / count,
    }


def train(resume_from: str = None):
    cfg = load_config()
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    log_cfg = cfg["logging"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # === Dataset ===
    raw_dir = ROOT / data_cfg["raw_dir"]
    ref_dir = ROOT / data_cfg["reference_dir"]
    if not raw_dir.exists():
        raw_dir = ROOT.parent / data_cfg["raw_dir"]
        ref_dir = ROOT.parent / data_cfg["reference_dir"]

    train_dataset = UIEBDataset(
        str(raw_dir), str(ref_dir), split="train",
        train_ratio=data_cfg["train_ratio"], img_size=data_cfg["img_size"], augment=True,
    )
    val_dataset = UIEBDataset(
        str(raw_dir), str(ref_dir), split="val",
        train_ratio=data_cfg["train_ratio"], img_size=data_cfg["img_size"], augment=False,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=train_cfg["batch_size"], shuffle=True,
        num_workers=train_cfg.get("num_workers", 0), pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=train_cfg["batch_size"], shuffle=False,
        num_workers=0, pin_memory=True,
    )

    # === Model ===
    model = MembraneNet(
        encoder_channels=list(model_cfg["encoder_channels"]),
        bottleneck_embed_dim=model_cfg["bottleneck_embed_dim"],
        bottleneck_heads=model_cfg["bottleneck_heads"],
        bottleneck_window=model_cfg["bottleneck_window"],
        bottleneck_blocks=model_cfg["bottleneck_blocks"],
    ).to(device)

    params = count_parameters(model)

    # === Loss ===
    lw = train_cfg["loss_weights"]
    criterion = CombinedLoss(
        w_l1=lw["l1"], w_ssim=lw["ssim"],
        w_color=lw["color_lab"], w_edge=lw["edge"],
    ).to(device)

    # === Optimizer ===
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"],
    )

    # === Scheduler: Warmup + Cosine ===
    warmup_epochs = train_cfg.get("warmup_epochs", 5)
    total_epochs = train_cfg["epochs"]
    cosine_epochs = total_epochs - warmup_epochs

    warmup_scheduler = LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer, T_max=train_cfg.get("T_max", cosine_epochs),
        eta_min=train_cfg.get("eta_min", 1e-7),
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )

    # === AMP ===
    use_amp = train_cfg.get("amp", False) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # === Save dir ===
    save_dir = ROOT / log_cfg["save_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)

    # ========== Logger 初始化 ==========
    logger = TrainLogger(save_dir, resume=bool(resume_from or (save_dir / "checkpoint.pt").exists()))

    # 数据集大小存入cfg供日志使用
    cfg['_train_size'] = len(train_dataset)
    cfg['_val_size'] = len(val_dataset)

    # 打印配置头
    logger.log_header(cfg, params, str(device))

    # ========== 断点续训 ==========
    start_epoch = 1
    best_psnr = 0.0
    best_epoch = 0
    patience_counter = 0

    if resume_from:
        checkpoint_path = Path(resume_from)
        if not checkpoint_path.is_absolute():
            checkpoint_path = ROOT / checkpoint_path
    else:
        checkpoint_path = save_dir / "checkpoint.pt"

    resume_success = False
    if checkpoint_path.exists():
        try:
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

            # Architecture compatibility check
            model_state = ckpt["model_state_dict"]
            model_keys = set(model.state_dict().keys())
            ckpt_keys = set(model_state.keys())
            if model_keys != ckpt_keys:
                missing = model_keys - ckpt_keys
                unexpected = ckpt_keys - model_keys
                logger._emit(f"[WARNING] Architecture mismatch!")
                if missing:
                    logger._emit(f"  Missing keys ({len(missing)}): {list(missing)[:5]}...")
                if unexpected:
                    logger._emit(f"  Unexpected keys ({len(unexpected)}): {list(unexpected)[:5]}...")
                logger._emit("  Starting from scratch.")
                raise RuntimeError("Architecture mismatch")

            model.load_state_dict(model_state)
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])

            start_epoch = ckpt["epoch"] + 1
            best_psnr = ckpt.get("best_psnr", 0.0)
            best_epoch = ckpt.get("best_epoch", 0)
            patience_counter = ckpt.get("patience_counter", 0)
            resume_success = True

            logger.log_resume(start_epoch, best_psnr, best_epoch, patience_counter)
        except Exception as e:
            logger.log_resume_failed(str(e))
            backup = checkpoint_path.with_suffix(".pt.bak")
            checkpoint_path.rename(backup)
            logger._emit(f"Old checkpoint backed up: {backup}")

    if not resume_success:
        logger.log_scratch_start()
        for old_file in ["best.pt", "final.pt", "checkpoint.pt"]:
            old_path = save_dir / old_file
            if old_path.exists():
                old_path.unlink()
                logger.log_deleted(old_path)

    # === Training loop ===
    epochs = train_cfg["epochs"]
    log_interval = log_cfg.get("log_interval", 20)
    val_interval = log_cfg.get("val_interval", 5)

    logger.log_training_start(start_epoch, epochs, train_cfg["batch_size"],
                              train_cfg["lr"], use_amp, warmup_epochs)

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_l1 = 0.0
        epoch_start = time.time()

        for batch_idx, batch in enumerate(train_loader):
            raw = batch["raw"].to(device)
            ref = batch["reference"].to(device)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=use_amp):
                enhanced, aux = model(raw, return_aux=True)
                losses = criterion(enhanced, ref)
                loss = losses["total"]

            scaler.scale(loss).backward()

            if train_cfg.get("gradient_clip", 0) > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), train_cfg["gradient_clip"])

            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            epoch_l1 += losses["l1"].item()

            if (batch_idx + 1) % log_interval == 0:
                logger.log_batch(epoch, batch_idx, len(train_loader), losses)

        scheduler.step()

        avg_loss = epoch_loss / len(train_loader)
        avg_l1 = epoch_l1 / len(train_loader)
        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        logger.log_epoch(epoch, epochs, avg_loss, avg_l1, current_lr, epoch_time)

        # Save checkpoint every epoch (for resume)
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_psnr": best_psnr,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
            "config": cfg,
        }, checkpoint_path)

        # Validation
        if epoch % val_interval == 0 or epoch == epochs:
            val_metrics = validate(model, val_loader, criterion, device)
            logger.log_val(val_metrics)

            if val_metrics["psnr"] > best_psnr:
                best_psnr = val_metrics["psnr"]
                best_epoch = epoch
                patience_counter = 0

                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_psnr": best_psnr,
                    "best_epoch": best_epoch,
                    "config": cfg,
                }, save_dir / "best.pt")
                logger.log_best(epoch, val_metrics["psnr"], val_metrics["ssim"])
            else:
                patience_counter += val_interval

            if patience_counter >= train_cfg.get("early_stop_patience", 50):
                logger.log_early_stop(epoch, patience_counter)
                break

    # Save final model
    final_path = save_dir / "final.pt"
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "config": cfg,
    }, final_path)

    logger.log_final(best_psnr, best_epoch, save_dir, checkpoint_path, final_path)
    logger.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MembraneNet Training")
    parser.add_argument("--resume", type=str, default=None,
                        help="Checkpoint path to resume training")
    args = parser.parse_args()
    train(resume_from=args.resume)
