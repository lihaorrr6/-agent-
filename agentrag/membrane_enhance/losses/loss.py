"""
组合损失: L1 + SSIM + Color_Lab + Edge
L = 1.0*L1 + 0.2*SSIM + 0.1*Color_Lab + 0.05*Edge
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSIMLoss(nn.Module):
    """结构相似性损失 L_SSIM = 1 - SSIM"""
    def __init__(self, window_size: int = 11, size_average: bool = True):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.window = self._create_window(window_size)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        channels = pred.size(1)
        window = self.window.to(pred.device)
        ssim_val = 0.0
        for ch in range(channels):
            ssim_ch, _ = self._ssim(pred[:, ch:ch+1], target[:, ch:ch+1], window, self.window_size, 1)
            ssim_val += ssim_ch
        return 1.0 - ssim_val / channels

    def _gaussian(self, window_size, sigma):
        gauss = torch.tensor([-(x - window_size // 2) ** 2 / float(2 * sigma ** 2) for x in range(window_size)])
        gauss = torch.exp(gauss)
        return gauss / gauss.sum()

    def _create_window(self, window_size, channel=1):
        _1d = self._gaussian(window_size, 1.5).unsqueeze(1)
        _2d = _1d.mm(_1d.t()).float().unsqueeze(0).unsqueeze(0)
        return _2d.expand(channel, 1, window_size, window_size).contiguous()

    def _ssim(self, img1, img2, window, window_size, channel):
        mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
        mu1_sq, mu2_sq = mu1.pow(2), mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2
        C1, C2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        return ssim_map.mean(), ssim_map


class ColorLabLoss(nn.Module):
    """Lab空间的颜色损失: L_color = L1(a*, b*) difference"""
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_lab = self._rgb_to_lab(pred)
        target_lab = self._rgb_to_lab(target)
        # 只计算a*, b*通道的L1 (忽略L亮度)
        return F.l1_loss(pred_lab[:, 1:], target_lab[:, 1:])

    @staticmethod
    def _rgb_to_lab(rgb):
        mask = rgb > 0.04045
        rgb_linear = torch.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
        x = 0.4124564 * rgb_linear[:, 0:1] + 0.3575761 * rgb_linear[:, 1:2] + 0.1804375 * rgb_linear[:, 2:3]
        y = 0.2126729 * rgb_linear[:, 0:1] + 0.7151522 * rgb_linear[:, 1:2] + 0.0721750 * rgb_linear[:, 2:3]
        z = 0.0193339 * rgb_linear[:, 0:1] + 0.1191920 * rgb_linear[:, 1:2] + 0.9503041 * rgb_linear[:, 2:3]
        xn, yn, zn = 0.95047, 1.00000, 1.08883

        def f(t):
            d = 6.0 / 29.0
            return torch.where(t > d**3, t ** (1.0/3.0), t / (3.0 * d**2) + 4.0/29.0)

        fy, fx, fz = f(y / yn), f(x / xn), f(z / zn)
        L = (116.0 * fy - 16.0) / 100.0       # normalize to ~[0,1]
        a = 500.0 * (fx - fy) / 128.0          # normalize to ~[-1,1]
        b_val = 200.0 * (fy - fz) / 128.0      # normalize to ~[-1,1]
        return torch.cat([L, a, b_val], dim=1)


class EdgeLoss(nn.Module):
    """边缘损失: Sobel梯度差异"""
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # 转为灰度
        pred_gray = 0.299 * pred[:, 0:1] + 0.587 * pred[:, 1:2] + 0.114 * pred[:, 2:3]
        target_gray = 0.299 * target[:, 0:1] + 0.587 * target[:, 1:2] + 0.114 * target[:, 2:3]

        pred_gx = F.conv2d(pred_gray, self.sobel_x, padding=1)
        pred_gy = F.conv2d(pred_gray, self.sobel_y, padding=1)
        target_gx = F.conv2d(target_gray, self.sobel_x, padding=1)
        target_gy = F.conv2d(target_gray, self.sobel_y, padding=1)

        return F.l1_loss(pred_gx, target_gx) + F.l1_loss(pred_gy, target_gy)


class CombinedLoss(nn.Module):
    """组合损失:
    L = w_l1*L1 + w_ssim*(1-SSIM) + w_color*ColorLab + w_edge*Edge
    """
    def __init__(self, w_l1=1.0, w_ssim=0.2, w_color=0.1, w_edge=0.05):
        super().__init__()
        self.w_l1 = w_l1
        self.w_ssim = w_ssim
        self.w_color = w_color
        self.w_edge = w_edge

        self.l1 = nn.L1Loss()
        self.ssim = SSIMLoss()
        self.color_lab = ColorLabLoss()
        self.edge = EdgeLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        loss_l1 = self.l1(pred, target)
        loss_ssim = self.ssim(pred, target)
        loss_color = self.color_lab(pred, target)
        loss_edge = self.edge(pred, target)

        total = (
            self.w_l1 * loss_l1
            + self.w_ssim * loss_ssim
            + self.w_color * loss_color
            + self.w_edge * loss_edge
        )

        return {
            'total': total,
            'l1': loss_l1,
            'ssim': loss_ssim,
            'color_lab': loss_color,
            'edge': loss_edge,
        }
