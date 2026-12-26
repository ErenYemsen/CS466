"""Pure-PyTorch 2.x compatibility shim for NATTEN (Neighborhood Attention).

Implements exact NATTEN 2D shifted-border windows and full ``(2*K-1, 2*K-1)``
relative position bias (RPB) indexing so ``ShuCvlab/MIST`` runs faithfully on
modern Colab runtimes (Python 3.13 / PyTorch 2.x / CUDA 12-13) even without
native ``natten`` wheels.
"""

from __future__ import annotations

import importlib
import sys
import types
from typing import Tuple
import torch
import torch.nn as nn


def _to_2tuple(val: int | Tuple[int, int]) -> tuple[int, int]:
    if isinstance(val, (tuple, list)):
        return int(val[0]), int(val[1])
    return int(val), int(val)


def _shifted_window_indices_1d(
    length: int,
    kernel_size: int,
    dilation: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute NATTEN 1D shifted-border neighbor indices and RPB indices.

    For each position ``i`` in ``[0, length - 1]`` and kernel offset ``k`` in
    ``[0, kernel_size - 1]``, shifts border windows inward so every position
    attends to ``kernel_size`` distinct neighbors (when ``length >= span``) and
    uses the full ``[0, 2 * kernel_size - 2]`` relative position bias range.
    """
    half = kernel_size // 2
    span = (kernel_size - 1) * dilation + 1
    pos = torch.arange(length, device=device)  # (L,)
    k_offs = torch.arange(kernel_size, device=device)  # (K,)

    if length >= span:
        # Clamped window start so window [start, start + (K-1)*d] stays inside [0, L-1]
        start = torch.clamp(pos - half * dilation, min=0, max=length - span)
        nbr_idx = start[:, None] + k_offs[None, :] * dilation  # (L, K)
        # Exact relative step in kernel units: (nbr_idx - pos) // dilation + (K - 1)
        # For interior pixels: offsets in [-half, +half] -> [K-1-half, K-1+half].
        # For border pixels: shifted window spans up to +/-(K-1) -> [0, 2*K-2]!
        rel_steps = (nbr_idx - pos[:, None]) // max(1, dilation)
        rpb_idx = torch.clamp(rel_steps + (kernel_size - 1), min=0, max=2 * kernel_size - 2)
    else:
        nbr_idx = torch.clamp(pos[:, None] + (k_offs[None, :] - half) * dilation, min=0, max=length - 1)
        rel_steps = (nbr_idx - pos[:, None]) // max(1, dilation)
        rpb_idx = torch.clamp(rel_steps + (kernel_size - 1), min=0, max=2 * kernel_size - 2)

    return nbr_idx, rpb_idx


def _gather_2d_windows(
    x: torch.Tensor,
    ih: torch.Tensor,
    iw: torch.Tensor,
) -> torch.Tensor:
    """Gather 2D shifted windows for ``x`` of shape ``(B, heads, H, W, D)``.

    ``ih`` has shape ``(H, kh)`` and ``iw`` has shape ``(W, kw)``.
    Returns ``(B, heads, H, W, kh * kw, D)``.
    """
    b, heads, h, w, dim = x.shape
    kh = ih.shape[1]
    kw = iw.shape[1]
    # Flatten spatial dims (H, W) -> H*W and compute 2D flat gather indices (H, W, kh, kw)
    flat_idx = (ih[:, None, :, None] * w + iw[None, :, None, :]).reshape(h * w * kh * kw)
    x_flat = x.reshape(b, heads, h * w, dim)
    gathered = x_flat.index_select(dim=2, index=flat_idx)
    return gathered.view(b, heads, h, w, kh * kw, dim)


def natten2dqkrpb(
    query: torch.Tensor,
    key: torch.Tensor,
    rpb: torch.Tensor | None,
    kernel_size: int | tuple[int, int],
    dilation: int | tuple[int, int] = 1,
) -> torch.Tensor:
    """Pure-PyTorch exact equivalent of ``natten.functional.natten2dqkrpb``.

    Args:
        query: ``(B, num_heads, H, W, head_dim)``
        key:   ``(B, num_heads, H, W, head_dim)``
        rpb:   optional ``(num_heads, 2*kh-1, 2*kw-1)`` relative position bias
    Returns:
        attention logits of shape ``(B, num_heads, H, W, kh * kw)``
    """
    kh, kw = _to_2tuple(kernel_size)
    dh, dw = _to_2tuple(dilation)
    _, heads, h, w, _ = query.shape

    ih, rh = _shifted_window_indices_1d(h, kh, dh, query.device)
    iw, rw = _shifted_window_indices_1d(w, kw, dw, query.device)

    k_win = _gather_2d_windows(key, ih, iw)  # (B, heads, H, W, K2, D)
    attn = torch.einsum("bhxyd,bhxykd->bhxyk", query, k_win)

    if rpb is not None:
        # Full (heads, 2*kh-1, 2*kw-1) relative position bias indexed per spatial (y, x)
        rh_grid = rh[:, None, :, None].expand(h, w, kh, kw).reshape(h, w, kh * kw)
        rw_grid = rw[None, :, None, :].expand(h, w, kh, kw).reshape(h, w, kh * kw)
        bias = rpb[:, rh_grid, rw_grid]  # (heads, H, W, K2)
        attn = attn + bias.unsqueeze(0).to(dtype=attn.dtype, device=attn.device)
    return attn


def natten2dav(
    attn: torch.Tensor,
    value: torch.Tensor,
    kernel_size: int | tuple[int, int],
    dilation: int | tuple[int, int] = 1,
) -> torch.Tensor:
    """Pure-PyTorch exact equivalent of ``natten.functional.natten2dav``.

    Args:
        attn:  ``(B, num_heads, H, W, kh * kw)``
        value: ``(B, num_heads, H, W, head_dim)``
    Returns:
        output tensor of shape ``(B, num_heads, H, W, head_dim)``
    """
    kh, kw = _to_2tuple(kernel_size)
    dh, dw = _to_2tuple(dilation)
    _, _, h, w, _ = value.shape

    ih, _ = _shifted_window_indices_1d(h, kh, dh, value.device)
    iw, _ = _shifted_window_indices_1d(w, kw, dw, value.device)

    v_win = _gather_2d_windows(value, ih, iw)  # (B, heads, H, W, K2, D)
    return torch.einsum("bhxyk,bhxykd->bhxyd", attn, v_win)


def na2d(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    kernel_size: int | tuple[int, int],
    dilation: int | tuple[int, int] = 1,
    rpb: torch.Tensor | None = None,
    scale: float | None = None,
) -> torch.Tensor:
    """Pure-PyTorch ``na2d`` supporting modern ``(B, H, W, heads, dim)`` layout."""
    q = query.permute(0, 3, 1, 2, 4).contiguous()
    k = key.permute(0, 3, 1, 2, 4).contiguous()
    v = value.permute(0, 3, 1, 2, 4).contiguous()
    if scale is None:
        scale = q.shape[-1] ** -0.5
    logits = natten2dqkrpb(q * scale, k, rpb, kernel_size=kernel_size, dilation=dilation)
    probs = logits.softmax(dim=-1)
    out = natten2dav(probs, v, kernel_size=kernel_size, dilation=dilation)
    return out.permute(0, 2, 3, 1, 4).contiguous()


class NeighborhoodAttention2D(nn.Module):
    """Drop-in pure-PyTorch replacement for ``natten.NeighborhoodAttention2D``."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        kernel_size: int | tuple[int, int],
        dilation: int | tuple[int, int] = 1,
        bias: bool = True,
        qkv_bias: bool = True,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        rel_pos_bias: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.scale = float(qk_scale) if qk_scale is not None else self.head_dim ** -0.5
        self.kernel_size = _to_2tuple(kernel_size)
        self.dilation = _to_2tuple(dilation)

        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=qkv_bias)
        if rel_pos_bias and bias:
            self.rpb = nn.Parameter(
                torch.zeros(
                    self.num_heads,
                    2 * self.kernel_size[0] - 1,
                    2 * self.kernel_size[1] - 1,
                )
            )
            nn.init.trunc_normal_(self.rpb, std=0.02)
        else:
            self.register_parameter("rpb", None)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(self.dim, self.dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        qkv = (
            self.qkv(x)
            .reshape(b, h, w, 3, self.num_heads, self.head_dim)
            .permute(3, 0, 4, 1, 2, 5)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = natten2dqkrpb(q, k, self.rpb, kernel_size=self.kernel_size, dilation=self.dilation)
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = natten2dav(attn, v, kernel_size=self.kernel_size, dilation=self.dilation)
        out = out.permute(0, 2, 3, 1, 4).reshape(b, h, w, c)
        return self.proj_drop(self.proj(out))


class NATTEN2DQKRPBFunction:
    """Drop-in ``.apply(...)`` wrapper matching legacy ``natten==0.14.6`` autograd API."""

    @staticmethod
    def apply(
        query: torch.Tensor,
        key: torch.Tensor,
        rpb: torch.Tensor | None,
        kernel_size: int | tuple[int, int],
        dilation: int | tuple[int, int] = 1,
    ) -> torch.Tensor:
        return natten2dqkrpb(query, key, rpb, kernel_size=kernel_size, dilation=dilation)


class NATTEN2DAVFunction:
    """Drop-in ``.apply(...)`` wrapper matching legacy ``natten==0.14.6`` autograd API."""

    @staticmethod
    def apply(
        attn: torch.Tensor,
        value: torch.Tensor,
        kernel_size: int | tuple[int, int],
        dilation: int | tuple[int, int] = 1,
    ) -> torch.Tensor:
        return natten2dav(attn, value, kernel_size=kernel_size, dilation=dilation)


def ensure_natten_available(force_shim: bool = False) -> str:
    """Ensure ``natten`` and its 2D functional symbols are importable."""
    if not force_shim:
        try:
            native = importlib.import_module("natten")
            func_mod = importlib.import_module("natten.functional")
            has_na2d_cls = hasattr(native, "NeighborhoodAttention2D")
            has_legacy_fns = (
                hasattr(func_mod, "natten2dqkrpb")
                and hasattr(func_mod, "natten2dav")
                and hasattr(func_mod, "NATTEN2DQKRPBFunction")
                and hasattr(func_mod, "NATTEN2DAVFunction")
            )
            if has_na2d_cls and has_legacy_fns:
                return "native"
            if not hasattr(func_mod, "natten2dqkrpb"):
                setattr(func_mod, "natten2dqkrpb", natten2dqkrpb)
            if not hasattr(func_mod, "natten2dav"):
                setattr(func_mod, "natten2dav", natten2dav)
            if not hasattr(func_mod, "NATTEN2DQKRPBFunction"):
                setattr(func_mod, "NATTEN2DQKRPBFunction", NATTEN2DQKRPBFunction)
            if not hasattr(func_mod, "NATTEN2DAVFunction"):
                setattr(func_mod, "NATTEN2DAVFunction", NATTEN2DAVFunction)
            if not has_na2d_cls:
                setattr(native, "NeighborhoodAttention2D", NeighborhoodAttention2D)
            print("[MISTNet] Patched installed natten with legacy NATTEN2D compatibility.")
            return "native_with_legacy_shim"
        except Exception:
            pass

    natten_mod = types.ModuleType("natten")
    func_mod = types.ModuleType("natten.functional")
    natten2d_mod = types.ModuleType("natten.natten2d")

    func_mod.natten2dqkrpb = natten2dqkrpb  # type: ignore[attr-defined]
    func_mod.natten2dav = natten2dav  # type: ignore[attr-defined]
    func_mod.NATTEN2DQKRPBFunction = NATTEN2DQKRPBFunction  # type: ignore[attr-defined]
    func_mod.NATTEN2DAVFunction = NATTEN2DAVFunction  # type: ignore[attr-defined]
    func_mod.na2d_qk = natten2dqkrpb  # type: ignore[attr-defined]
    func_mod.na2d_av = natten2dav  # type: ignore[attr-defined]
    func_mod.na2d = na2d  # type: ignore[attr-defined]

    natten2d_mod.NeighborhoodAttention2D = NeighborhoodAttention2D  # type: ignore[attr-defined]

    natten_mod.NeighborhoodAttention2D = NeighborhoodAttention2D  # type: ignore[attr-defined]
    natten_mod.functional = func_mod  # type: ignore[attr-defined]
    natten_mod.natten2d = natten2d_mod  # type: ignore[attr-defined]
    natten_mod.na2d = na2d  # type: ignore[attr-defined]

    sys.modules["natten"] = natten_mod
    sys.modules["natten.functional"] = func_mod
    sys.modules["natten.natten2d"] = natten2d_mod
    print(
        "[MISTNet] Native natten not available; using pure-PyTorch NATTEN compatibility shim "
        "(note: slower than native CUDA kernel during FPS benchmark)."
    )
    return "pure_pytorch_shim"
