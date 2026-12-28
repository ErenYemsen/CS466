"""Lightweight spatial/channel attention modules for IRSTD ablations.

Implements CBAM, Coordinate Attention (CoordAtt), and parameter-free SimAM as
specified in ``configs/experiments.yaml``.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CBAM(nn.Module):
    """Convolutional Block Attention Module (channel + spatial attention)."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(x.mean(dim=(2, 3), keepdim=True))
        max_out = self.mlp(x.amax(dim=(2, 3), keepdim=True))
        ca = torch.sigmoid(avg_out + max_out)
        x = x * ca

        avg_sp = x.mean(dim=1, keepdim=True)
        max_sp = x.amax(dim=1, keepdim=True)
        sa = torch.sigmoid(self.spatial(torch.cat([avg_sp, max_sp], dim=1)))
        return x * sa


class CoordAtt(nn.Module):
    """Coordinate Attention preserving directional positional information."""

    def __init__(self, channels: int, reduction: int = 32) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.act = nn.SiLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mid, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        _, _, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)  # (B, C, H, 1)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # (B, C, W, 1)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        return identity * a_h * a_w


class SimAM(nn.Module):
    """Parameter-free Simple Attention Module (Yang et al., ICML 2021)."""

    def __init__(self, e_lambda: float = 1e-4) -> None:
        super().__init__()
        self.e_lambda = float(e_lambda)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        n = max(1, h * w - 1)
        mean = x.mean(dim=(2, 3), keepdim=True)
        d = (x - mean).pow(2)
        v = d.sum(dim=(2, 3), keepdim=True) / n
        e_inv = d / (4.0 * (v + self.e_lambda)) + 0.5
        return x * torch.sigmoid(e_inv)


def build_attention(name: str | None, channels: int) -> nn.Module:
    """Instantiate an attention module by name (``none``, ``cbam``, ``coordatt``, ``simam``)."""
    key = (name or "none").strip().lower()
    if key in ("none", "", "identity"):
        return nn.Identity()
    if key == "cbam":
        return CBAM(channels)
    if key in ("coordatt", "coord_att", "ca"):
        return CoordAtt(channels)
    if key == "simam":
        return SimAM()
    raise ValueError(f"Unsupported attention type: {name}")
