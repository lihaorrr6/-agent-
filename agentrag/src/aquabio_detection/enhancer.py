"""
水下图像增强推理模块 — MembraneNet (best.pt)
架构: 单路UNet + Swin Transformer瓶颈 + 颜色物理先验调制
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from membrane_enhance.models.model import MembraneNet


class UnderwaterEnhancer:
    """MembraneNet 水下图像增强器

    使用 best.pt (PSNR 20.57 dB) 权重进行推理。
    首次调用 enhance() 时懒加载模型，避免启动延迟。
    """

    def __init__(self, weights_path: Optional[str] = None):
        if weights_path is None:
            weights_path = str(ROOT / "membrane_enhance" / "weights" / "best.pt")
        self.weights_path = Path(weights_path)
        self._model: Optional[MembraneNet] = None
        self._device: Optional[torch.device] = None
        self._model_info: dict = {}

    @property
    def ready(self) -> bool:
        return self._model is not None

    @property
    def model_info(self) -> dict:
        """返回模型信息: psnr, ssim, params, epoch"""
        return self._model_info

    def load_model(self):
        """加载模型（外部可手动调用）"""
        self._ensure_loaded()

    def _ensure_loaded(self):
        """懒加载：首次调用时才加载模型"""
        if self._model is not None:
            return

        if not self.weights_path.exists():
            raise FileNotFoundError(
                f"模型权重文件不存在: {self.weights_path}\n"
                "请确认 membrane_enhance/weights/best.pt 已训练完毕。"
            )

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        ckpt = torch.load(str(self.weights_path), map_location=self._device, weights_only=False)

        if "config" in ckpt:
            mc = ckpt["config"]["model"]
        else:
            mc = {
                "encoder_channels": [48, 96, 192, 384],
                "bottleneck_embed_dim": 384,
                "bottleneck_heads": 6,
                "bottleneck_window": 8,
                "bottleneck_blocks": 2,
            }

        self._model = MembraneNet(
            encoder_channels=list(mc["encoder_channels"]),
            bottleneck_embed_dim=mc["bottleneck_embed_dim"],
            bottleneck_heads=mc["bottleneck_heads"],
            bottleneck_window=mc["bottleneck_window"],
            bottleneck_blocks=mc["bottleneck_blocks"],
        ).to(self._device)

        self._model.load_state_dict(ckpt["model_state_dict"])
        self._model.eval()

        total_params = sum(p.numel() for p in self._model.parameters())
        self._model_info = {
            "psnr": ckpt.get("best_psnr", 20.57),
            "ssim": ckpt.get("best_ssim", 0.8467),
            "epoch": ckpt.get("epoch", 195),
            "params": total_params,
            "params_M": total_params / 1e6,
            "device": str(self._device),
        }

    def enhance(
        self,
        image: Image.Image,
        max_edge: int = 1280,
    ) -> Image.Image:
        """增强单张水下图片

        对大图采用整图推理：先按比例缩小到 max_edge 以内，
        模型推理后再放大回原尺寸，与原始细节做 alpha blending。

        Args:
            image: PIL RGB 图片
            max_edge: 推理时最大边长（像素），默认 1280。
                      图片长边超过此值时会先缩小再推理。

        Returns:
            增强后的 PIL RGB 图片
        """
        self._ensure_loaded()

        img_array = np.array(image.convert("RGB"))
        h, w = img_array.shape[:2]
        max_dim = max(h, w)

        if max_dim <= max_edge:
            # 小图直接整图推理
            enhanced = self._model.enhance_single(img_array)
            return Image.fromarray(enhanced)

        # 大图：缩小 → 推理 → 放大 → 与原始细节融合
        scale = max_edge / max_dim
        new_h = max(1, int(h * scale))
        new_w = max(1, int(w * scale))

        img_resized = np.array(
            Image.fromarray(img_array).resize((new_w, new_h), Image.LANCZOS)
        )
        enhanced_small = self._model.enhance_single(img_resized)
        enhanced_up = np.array(
            Image.fromarray(enhanced_small).resize((w, h), Image.LANCZOS)
        )

        # Alpha blending: 保留原始高频细节，融合模型增强的颜色/对比度
        # alpha 值控制融合程度：0.85 偏向模型增强，0.15 保留原始细节
        alpha = 0.85
        blended = (alpha * enhanced_up.astype(np.float32) +
                   (1 - alpha) * img_array.astype(np.float32))
        blended = np.clip(blended, 0, 255).astype(np.uint8)

        return Image.fromarray(blended)


# 全局单例
_enhancer: Optional[UnderwaterEnhancer] = None


def get_enhancer() -> UnderwaterEnhancer:
    """获取全局增强器单例"""
    global _enhancer
    if _enhancer is None:
        _enhancer = UnderwaterEnhancer()
    return _enhancer
