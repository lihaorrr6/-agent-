"""
MembraneNet — 轻量级水下图像增强网络
架构: 单路UNet + Swin Transformer瓶颈 + 颜色物理先验调制

设计原则:
- 单路编码器(非三路并行)，~15M参数
- 颜色物理先验(HSV/Lab)仅作为特征调制信号
- Swin-style窗口注意力在bottleneck做全局色偏校正
- Additive跳跃连接(非Concat)节省参数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


# ==============================================================================
# 基础模块
# ==============================================================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力"""
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.GELU(),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x)


class ConvBlock(nn.Module):
    """Conv3×3 → GELU → Conv3×3 → SE → 残差"""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.se = SEBlock(channels)
        self.act = nn.GELU()

    def forward(self, x):
        residual = x
        x = self.act(self.conv1(x))
        x = self.conv2(x)
        x = self.se(x)
        return x + residual


# ==============================================================================
# Swin Transformer Bottleneck
# ==============================================================================

class WindowAttention(nn.Module):
    """Swin-style 窗口多头自注意力"""
    def __init__(self, dim: int, num_heads: int, window_size: int):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        """x: [B, N, C] where N = H*W"""
        B, N, C = x.shape
        H = W = int(N ** 0.5)
        ws = self.window_size

        # Pad to multiple of window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = x.reshape(B, H, W, C).permute(0, 3, 1, 2)
            x = F.pad(x, (0, pad_w, 0, pad_h))
            x = x.permute(0, 2, 3, 1).reshape(B, -1, C)
            H_p, W_p = H + pad_h, W + pad_w
        else:
            H_p, W_p = H, W

        # Partition into windows
        x = x.reshape(B, H_p, W_p, C)
        x = x.reshape(B, H_p // ws, ws, W_p // ws, ws, C)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, C)  # [B*num_win, ws*ws, C]
        x_windows = x

        # Self-attention within each window
        qkv = self.qkv(x_windows).reshape(-1, ws * ws, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B*num_win, heads, ws*ws, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(-1, ws * ws, C)
        x = self.proj(x)

        # Reverse window partition
        x = x.reshape(B, H_p // ws, W_p // ws, ws, ws, C)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, H_p, W_p, C)

        # Crop back
        if pad_h > 0 or pad_w > 0:
            x = x[:, :H, :W, :]

        return x.reshape(B, H * W, C)


class SwinBlock(nn.Module):
    """Swin Transformer Block with Pre-LN"""
    def __init__(self, dim: int, num_heads: int, window_size: int, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, num_heads, window_size)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, dim),
        )

    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        x_flat = x.flatten(2).transpose(1, 2)  # [B, H*W, C]

        # Pre-LN + Attention
        x_flat = x_flat + self.attn(self.norm1(x_flat))
        # Pre-LN + MLP
        x_flat = x_flat + self.mlp(self.norm2(x_flat))

        x = x_flat.transpose(1, 2).reshape(B, C, H, W)
        return x


class BottleneckTransformer(nn.Module):
    """Bottleneck: 256→384 投影 → 2×SwinBlock → 384→256 投影"""
    def __init__(self, in_channels: int = 256, embed_dim: int = 384,
                 num_heads: int = 6, window_size: int = 8, num_blocks: int = 2):
        super().__init__()
        self.proj_in = nn.Conv2d(in_channels, embed_dim, 1)
        self.proj_out = nn.Conv2d(embed_dim, in_channels, 1)

        self.blocks = nn.ModuleList([
            SwinBlock(embed_dim, num_heads, window_size, mlp_ratio=2.0)
            for _ in range(num_blocks)
        ])

    def forward(self, x):
        x = self.proj_in(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.proj_out(x)
        return x


# ==============================================================================
# 颜色物理先验模块 (Color Physics Prior)
# ==============================================================================

class ColorPhysicsPrior(nn.Module):
    """从HSV/Lab提取全局颜色统计量，生成特征调制参数
    
    设计:
    - 不构建独立编码器，仅用GAP+MLP提取全局颜色先验
    - 为编码器每级生成 gamma/beta 调制参数
    - 调制方式: F = F * (1 + gamma) + beta (Feature-wise Linear Modulation)
    """
    def __init__(self, encoder_channels: list, hidden_dim: int = 128):
        """
        Args:
            encoder_channels: 编码器各级通道数 [32, 64, 128, 256]
            hidden_dim: MLP隐藏维度
        """
        super().__init__()
        total_out = sum(encoder_channels) * 2  # gamma + beta for each stage

        # 共享MLP: 6维输入(HSV3+Lab3) → 调制参数
        self.mlp = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, total_out),
        )

        self.encoder_channels = encoder_channels

    def forward(self, hsv: torch.Tensor, lab: torch.Tensor):
        """
        Args:
            hsv: [B, 3, H, W]
            lab: [B, 3, H, W]
        Returns:
            modulations: list of (gamma, beta) tuples for each encoder stage
        """
        B = hsv.shape[0]

        # GAP over spatial dimensions
        hsv_stat = hsv.mean(dim=[2, 3])  # [B, 3]
        lab_stat = lab.mean(dim=[2, 3])  # [B, 3]
        color_stat = torch.cat([hsv_stat, lab_stat], dim=1)  # [B, 6]

        # MLP生成调制参数
        params = self.mlp(color_stat)  # [B, total_out]

        # 拆分到各级
        modulations = []
        offset = 0
        for ch in self.encoder_channels:
            gamma = params[:, offset:offset + ch].view(B, ch, 1, 1)
            beta = params[:, offset + ch:offset + 2 * ch].view(B, ch, 1, 1)
            modulations.append((gamma, beta))
            offset += 2 * ch

        return modulations


# ==============================================================================
# 颜色空间转换工具 (纯PyTorch, 可微)
# ==============================================================================

def rgb_to_hsv(rgb: torch.Tensor) -> torch.Tensor:
    """RGB → HSV [0,1]"""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    max_val, max_idx = torch.max(rgb, dim=1, keepdim=True)
    min_val, _ = torch.min(rgb, dim=1, keepdim=True)
    delta = max_val - min_val + 1e-8

    h = torch.zeros_like(max_val)
    h[max_idx == 0] = (60.0 * ((g - b) / delta))[max_idx == 0] % 360.0
    h[max_idx == 1] = (60.0 * ((b - r) / delta) + 120.0)[max_idx == 1]
    h[max_idx == 2] = (60.0 * ((r - g) / delta) + 240.0)[max_idx == 2]
    h = h / 360.0

    s = torch.where(max_val > 1e-8, delta / (max_val + 1e-8), torch.zeros_like(max_val))
    v = max_val
    return torch.cat([h, s, v], dim=1)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """RGB → Lab (归一化)"""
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
    L = (116.0 * fy - 16.0) / 100.0
    a = 500.0 * (fx - fy) / 128.0
    b_val = 200.0 * (fy - fz) / 128.0
    return torch.cat([L, a, b_val], dim=1)


# ==============================================================================
# 编码器 / 解码器
# ==============================================================================

class EncoderBlock(nn.Module):
    """单级编码块: ConvBlock×2 + 下采样"""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            ConvBlock(in_ch),
            ConvBlock(in_ch),
        )
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=2, padding=1),
            nn.GELU(),
        )

    def forward(self, x, gamma=None, beta=None):
        x = self.conv(x)
        # 颜色物理先验调制
        if gamma is not None and beta is not None:
            x = x * (1.0 + gamma) + beta
        skip = x
        x = self.down(x)
        return skip, x


class DecoderBlock(nn.Module):
    """单级解码块: 上采样 + Add skip + ConvBlock×2"""
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GELU(),
        )
        # Additive fusion: 先用1×1对齐skip通道
        self.skip_proj = nn.Conv2d(skip_ch, out_ch, 1) if skip_ch != out_ch else nn.Identity()
        self.conv = nn.Sequential(
            ConvBlock(out_ch),
            ConvBlock(out_ch),
        )

    def forward(self, x, skip):
        x = self.upsample(x)
        skip = self.skip_proj(skip)
        x = x + skip  # Additive fusion
        x = self.conv(x)
        return x


# ==============================================================================
# 可选: 透射率/背景光估计分支
# ==============================================================================

class TransmissionBranch(nn.Module):
    """透射率图 + 背景光估计（辅助分支，用于额外监督）"""
    def __init__(self, in_channels: int = 32):
        super().__init__()
        # 透射率估计
        self.trans_conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Sigmoid(),
        )
        # 背景光估计
        self.bg_light = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 3),
            nn.Sigmoid(),
        )

    def forward(self, feat):
        t = self.trans_conv(feat)  # [B, 1, H, W]
        B = self.bg_light(feat)    # [B, 3]
        return t, B


# ==============================================================================
# 主模型: MembraneNet
# ==============================================================================

class MembraneNet(nn.Module):
    """MembraneNet: 轻量级水下图像增强网络

    架构:
        RGB输入 → 颜色先验调制 → UNet编码器 → Swin Transformer瓶颈 → 解码器 → 增强输出
        辅助分支: 透射率图 + 背景光估计

    输入: 水下退化图像 [B, 3, H, W], 值域 [0, 1]
    输出: 增强图像 [B, 3, H, W], 值域 [0, 1]
    """

    def __init__(
        self,
        encoder_channels: list = [48, 96, 192, 384],
        bottleneck_embed_dim: int = 384,
        bottleneck_heads: int = 6,
        bottleneck_window: int = 8,
        bottleneck_blocks: int = 2,
    ):
        super().__init__()
        self.encoder_channels = encoder_channels

        # === 输入投影 (stem) ===
        # 3 → encoder_channels[0], 不下采样
        self.stem = nn.Sequential(
            nn.Conv2d(3, encoder_channels[0], 3, padding=1),
            nn.GELU(),
        )

        # === 颜色物理先验 ===
        # 调制位置: stem后(ch=48) + enc0内(ch=48) + enc1内(ch=96) + enc2内(ch=192)
        modulation_channels = [encoder_channels[0]] + encoder_channels[:-1]
        # [48, 48, 96, 192]
        self.color_prior = ColorPhysicsPrior(modulation_channels, hidden_dim=128)

        # === 编码器 (3级, 每级含下采样) ===
        # enc0: 48→96, down H→H/2; enc1: 96→192, down H→H/4; enc2: 192→384, down H→H/8
        self.encoders = nn.ModuleList()
        in_ch = encoder_channels[0]
        for out_ch in encoder_channels[1:]:
            self.encoders.append(EncoderBlock(in_ch, out_ch))
            in_ch = out_ch

        # Bottleneck: Swin Transformer @ H/8
        self.bottleneck = BottleneckTransformer(
            in_channels=encoder_channels[-1],
            embed_dim=bottleneck_embed_dim,
            num_heads=bottleneck_heads,
            window_size=bottleneck_window,
            num_blocks=bottleneck_blocks,
        )

        # === 解码器 ===
        # skips: [stem(48@H), enc0(48@H/2), enc1(96@H/4), enc2(192@H/8)]
        # 3级上采样 + final fusion
        decoder_out_channels = list(reversed(encoder_channels[1:]))  # [384, 192, 96]
        decoder_skip_channels = list(reversed(encoder_channels[1:-1])) + [encoder_channels[0]]
        # [192, 96, 48] (enc2, enc1, enc0的skip通道)

        self.decoders = nn.ModuleList()
        in_ch = encoder_channels[-1]  # 384 (bottleneck输出)
        for out_ch, skip_ch in zip(decoder_out_channels, decoder_skip_channels):
            self.decoders.append(DecoderBlock(in_ch, skip_ch, out_ch))
            in_ch = out_ch

        # Final fusion: decoder最后输出(96) + stem skip(48) → 48
        self.final_fusion = nn.Sequential(
            nn.Conv2d(in_ch + encoder_channels[0], encoder_channels[0], 3, padding=1),
            nn.GELU(),
            ConvBlock(encoder_channels[0]),
            ConvBlock(encoder_channels[0]),
        )

        self.final_out_ch = encoder_channels[0]  # 48

        # 输出层: 直接预测增强图像，sigmoid 保证 [0,1]
        self.output_conv = nn.Sequential(
            nn.Conv2d(self.final_out_ch, 3, 3, padding=1),
            nn.Sigmoid(),
        )

        # 辅助分支
        self.trans_branch = TransmissionBranch(self.final_out_ch)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        # Stem
        feat = self.stem(x)
        skips = [feat]  # stem skip

        # 编码器 (3级) — 暂不使用 color_prior 调制，待训练稳定后可加回
        for enc in self.encoders:
            skip, feat = enc(feat)
            skips.append(skip)

        # Bottleneck
        feat = self.bottleneck(feat)

        # 解码器 (3级, 逆序用skips[1:]: enc2, enc1, enc0)
        for dec in self.decoders:
            skip = skips.pop()
            feat = dec(feat, skip)

        # Final fusion: stem skip
        stem_skip = skips.pop()
        feat = self.final_fusion(torch.cat([feat, stem_skip], dim=1))

        # 输出: sigmoid 直接预测增强图像 [0,1]
        enhanced = self.output_conv(feat)

        if return_aux:
            t, B = self.trans_branch(feat)
            return enhanced, {'transmission': t, 'bg_light': B}

        return enhanced

    def enhance_single(self, image: np.ndarray) -> np.ndarray:
        """单张图片增强推理"""
        device = next(self.parameters()).device
        self.eval()

        img = image.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            enhanced = self(img_tensor)

        enhanced = enhanced.squeeze(0).permute(1, 2, 0).cpu().numpy()
        enhanced = np.clip(enhanced * 255.0, 0, 255).astype(np.uint8)
        return enhanced


# ==============================================================================
# 参数统计工具
# ==============================================================================

def count_parameters(model: nn.Module) -> dict:
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'total': total,
        'trainable': trainable,
        'total_M': total / 1e6,
        'trainable_M': trainable / 1e6,
    }
