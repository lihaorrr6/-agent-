"""
UIEB 配对水下图像数据集加载器
"""

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class UIEBDataset(Dataset):
    """UIEB paired underwater image enhancement dataset."""

    def __init__(
        self,
        raw_dir: str,
        reference_dir: str,
        split: str = "train",
        train_ratio: float = 0.90,
        img_size: int = 256,
        augment: bool = True,
        seed: int = 42,
    ):
        raw_path = Path(raw_dir)
        ref_path = Path(reference_dir)

        self.raw_files = sorted(raw_path.glob("*.png"))
        self.ref_files = sorted(ref_path.glob("*.png"))

        assert len(self.raw_files) == len(self.ref_files), \
            f"raw({len(self.raw_files)}) and reference({len(self.ref_files)}) mismatch"
        assert len(self.raw_files) > 0, f"No images found in {raw_dir}"

        # Fixed train/val split
        rng = random.Random(seed)
        indices = list(range(len(self.raw_files)))
        rng.shuffle(indices)
        split_idx = int(len(indices) * train_ratio)

        if split == "train":
            self.indices = indices[:split_idx]
        elif split == "val":
            self.indices = indices[split_idx:]
        else:
            raise ValueError(f"split must be 'train' or 'val', got '{split}'")

        self.img_size = img_size
        self.augment = augment and split == "train"

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        real_idx = self.indices[idx]
        raw_path = self.raw_files[real_idx]
        ref_path = self.ref_files[real_idx]

        raw_img = cv2.imread(str(raw_path))
        ref_img = cv2.imread(str(ref_path))

        if raw_img is None or ref_img is None:
            raise FileNotFoundError(f"Cannot read: {raw_path} or {ref_path}")

        # BGR → RGB
        raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        ref_img = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)

        # Resize + crop
        if self.augment:
            raw_img, ref_img = self._random_crop(raw_img, ref_img, self.img_size)
            raw_img, ref_img = self._augment(raw_img, ref_img)
        else:
            raw_img = cv2.resize(raw_img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            ref_img = cv2.resize(ref_img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        # Normalize to [0, 1]
        raw_img = raw_img.astype(np.float32) / 255.0
        ref_img = ref_img.astype(np.float32) / 255.0

        # HWC → CHW
        raw_tensor = torch.from_numpy(raw_img).permute(2, 0, 1)
        ref_tensor = torch.from_numpy(ref_img).permute(2, 0, 1)

        return {
            "raw": raw_tensor,
            "reference": ref_tensor,
            "name": self.raw_files[real_idx].stem,
        }

    @staticmethod
    def _random_crop(raw, ref, size):
        h, w = raw.shape[:2]
        if h < size or w < size:
            scale = max(size / h, size / w) + 0.1
            new_h, new_w = int(h * scale), int(w * scale)
            raw = cv2.resize(raw, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            ref = cv2.resize(ref, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            h, w = new_h, new_w
        top = random.randint(0, max(1, h - size))
        left = random.randint(0, max(1, w - size))
        return raw[top:top+size, left:left+size], ref[top:top+size, left:left+size]

    @staticmethod
    def _augment(raw, ref):
        # Horizontal flip
        if random.random() < 0.5:
            raw = np.fliplr(raw).copy()
            ref = np.fliplr(ref).copy()
        # Rotation ±10°
        if random.random() < 0.3:
            angle = random.uniform(-10, 10)
            h, w = raw.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            raw = cv2.warpAffine(raw, M, (w, h), borderMode=cv2.BORDER_REFLECT)
            ref = cv2.warpAffine(ref, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        return raw, ref
