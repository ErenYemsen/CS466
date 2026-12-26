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
import torch.nn.functional as F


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


def _extract_shifted_windows_2d(
    x: torch.Tensor,
    kh: int,
    kw: int,
    dh: int,
    dw: int,
) -> torch.Tensor:
    """Extract 2D shifted-border windows for ``x`` of shape ``(B, heads, H, W, D)``.

    Returns ``(B, heads, H, W, kh * kw, D)``.
    When ``H >= span_h`` and ``W >= span_w`` (the common case), uses ``F.unfold``
    with ``padding=0`` followed by replicate edge padding on the unfolded grid.
    This is mathematically identical to NATTEN's clamped shifted-border windows
    while avoiding slow ``index_select`` atomic scatter-add in backward.
    """
    b, heads, h, w, dim = x.shape
    span_h = (kh - 1) * dh + 1
    span_w = (kw - 1) * dw + 1

    if h >= span_h and w >= span_w:
        # (B*heads, D, H, W)
        x_nchw = x.permute(0, 1, 4, 2, 3).contiguous().view(b * heads, dim, h, w)
        # Valid windows: (B*heads, D*kh*kw, h_v * w_v)
        h_v = h - span_h + 1
        w_v = w - span_w + 1
        unfolded = F.unfold(
            x_nchw,
            kernel_size=(kh, kw),
            dilation=(dh, dw),
            padding=0,
            stride=1,
        ).view(b * heads, dim * kh * kw, h_v, w_v)
        pad_top = (kh // 2) * dh
        pad_bottom = h - h_v - pad_top
        pad_left = (kw // 2) * dw
        pad_right = w - w_v - pad_left
        if pad_top or pad_bottom or pad_left or pad_right:
            unfolded = F.pad(unfolded, (pad_left, pad_right, pad_top, pad_bottom), mode="replicate")
        # (B, heads, D, kh*kw, H, W) -> (B, heads, H, W, kh*kw, D)
        return unfolded.view(b, heads, dim, kh * kw, h, w).permute(0, 1, 4, 5, 3, 2)

    ih, _ = _shifted_window_indices_1d(h, kh, dh, x.device)
    iw, _ = _shifted_window_indices_1d(w, kw, dw, x.device)
    return _gather_2d_windows(x, ih, iw)


def _gather_2d_windows(
    x: torch.Tensor,
    ih: torch.Tensor,
    iw: torch.Tensor,
) -> torch.Tensor:
    """Fallback gather for tiny feature maps smaller than kernel span."""
    b, heads, h, w, dim = x.shape
    kh = ih.shape[1]
    kw = iw.shape[1]
    flat_idx = (ih[:, None, :, None] * w + iw[None, :, None, :]).reshape(h * w * kh * kw)
    x_flat = x.reshape(b, heads, h * w, dim)
    gathered = x_flat.index_select(dim=2, index=flat_idx)
    return gathered.view(b, heads, h, w, kh * kw, dim)


def _apply_rpb_fast(
    attn: torch.Tensor,
    rpb: torch.Tensor,
    kh: int,
    kw: int,
    dh: int,
    dw: int,
) -> torch.Tensor:
    """Add exact ``(heads, 2*kh-1, 2*kw-1)`` NATTEN RPB without 2D full-grid atomic scatter.

    Interior pixels all share the same centered ``(kh, kw)`` slice of ``rpb``,
    so broadcasting that slice avoids millions of serialized atomicAdd calls on
    the same ``rpb`` elements during backward. Only the thin border strips use
    per-position RPB indexing.
    """
    _, heads, h, w, _ = attn.shape
    span_h = (kh - 1) * dh + 1
    span_w = (kw - 1) * dw + 1
    rpb_t = rpb.to(dtype=attn.dtype, device=attn.device)

    if h < span_h or w < span_w:
        _, rh = _shifted_window_indices_1d(h, kh, dh, attn.device)
        _, rw = _shifted_window_indices_1d(w, kw, dw, attn.device)
        rh_grid = rh[:, None, :, None].expand(h, w, kh, kw).reshape(h, w, kh * kw)
        rw_grid = rw[None, :, None, :].expand(h, w, kh, kw).reshape(h, w, kh * kw)
        return attn + rpb_t[:, rh_grid, rw_grid].unsqueeze(0)

    pad_top = (kh // 2) * dh
    pad_bottom = h - (h - span_h + 1) - pad_top
    pad_left = (kw // 2) * dw
    pad_right = w - (w - span_w + 1) - pad_left

    # Centered interior slice: offsets in [-kh//2, +kh//2] -> [kh-1-kh//2, ...]
    c0_h = (kh - 1) - (kh // 2)
    c0_w = (kw - 1) - (kw // 2)
    rpb_center = rpb_t[:, c0_h : c0_h + kh, c0_w : c0_w + kw].reshape(1, heads, 1, 1, kh * kw)

    # Fast broadcast add across the whole grid
    out = attn + rpb_center

    if pad_top == 0 and pad_bottom == 0 and pad_left == 0 and pad_right == 0:
        return out

    # Correct the thin border strips with exact shifted RPB (delta = border - center)
    _, rh = _shifted_window_indices_1d(h, kh, dh, attn.device)
    _, rw = _shifted_window_indices_1d(w, kw, dw, attn.device)

    out = out.clone()

    def _border_delta(y_slice: slice, x_slice: slice) -> torch.Tensor:
        rh_s = rh[y_slice]
        rw_s = rw[x_slice]
        hs, ws = rh_s.shape[0], rw_s.shape[0]
        rh_g = rh_s[:, None, :, None].expand(hs, ws, kh, kw).reshape(hs, ws, kh * kw)
        rw_g = rw_s[None, :, None, :].expand(hs, ws, kh, kw).reshape(hs, ws, kh * kw)
        return rpb_t[:, rh_g, rw_g].unsqueeze(0) - rpb_center

    if pad_top > 0:
        out[:, :, :pad_top, :, :] = out[:, :, :pad_top, :, :] + _border_delta(slice(0, pad_top), slice(0, w))
    if pad_bottom > 0:
        y_end = h - pad_bottom
        out[:, :, y_end:, :, :] = out[:, :, y_end:, :, :] + _border_delta(slice(y_end, h), slice(0, w))
    y_mid = slice(pad_top, h - pad_bottom)
    if y_mid.start < y_mid.stop:
        if pad_left > 0:
            out[:, :, y_mid, :pad_left, :] = out[:, :, y_mid, :pad_left, :] + _border_delta(y_mid, slice(0, pad_left))
        if pad_right > 0:
            x_end = w - pad_right
            out[:, :, y_mid, x_end:, :] = out[:, :, y_mid, x_end:, :] + _border_delta(y_mid, slice(x_end, w))
    return out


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

    k_win = _extract_shifted_windows_2d(key, kh, kw, dh, dw)  # (B, heads, H, W, K2, D)
    attn = torch.matmul(query.unsqueeze(-2), k_win.transpose(-1, -2)).squeeze(-2)

    if rpb is not None:
        attn = _apply_rpb_fast(attn, rpb, kh, kw, dh, dw)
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

    v_win = _extract_shifted_windows_2d(value, kh, kw, dh, dw)  # (B, heads, H, W, K2, D)
    return torch.matmul(attn.unsqueeze(-2), v_win).squeeze(-2)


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

            # Bridge modern native natten CUDA kernels (na2d_qk_with_bias / na2d_qk / na2d_av)
            # to the legacy NATTEN2DQKRPBFunction / NATTEN2DAVFunction .apply() interface.
            native_qk_bias = getattr(func_mod, "na2d_qk_with_bias", None)
            native_qk = getattr(func_mod, "na2d_qk", None)
            native_av = getattr(func_mod, "na2d_av", None)
            if callable(native_qk_bias) and callable(native_av):
                def _native_qk(q, k, rpb, kernel_size, dilation=1):
                    return native_qk_bias(q, k, rpb, kernel_size=kernel_size, dilation=dilation)
                def _native_av(attn, v, kernel_size, dilation=1):
                    return native_av(attn, v, kernel_size=kernel_size, dilation=dilation)
                qk_fn, av_fn = _native_qk, _native_av
                mode = "native_cuda_bridged"
            elif callable(native_qk) and callable(native_av):
                def _native_qk(q, k, rpb, kernel_size, dilation=1):
                    attn = native_qk(q, k, kernel_size=kernel_size, dilation=dilation)
                    if rpb is not None:
                        kh, kw = _to_2tuple(kernel_size)
                        dh, dw = _to_2tuple(dilation)
                        attn = _apply_rpb_fast(attn, rpb, kh, kw, dh, dw)
                    return attn
                def _native_av(attn, v, kernel_size, dilation=1):
                    return native_av(attn, v, kernel_size=kernel_size, dilation=dilation)
                qk_fn, av_fn = _native_qk, _native_av
                mode = "native_cuda_bridged"
            else:
                qk_fn, av_fn = natten2dqkrpb, natten2dav
                mode = "native_with_legacy_shim"

            class _BridgedQKFunction:
                @staticmethod
                def apply(query, key, rpb, kernel_size, dilation=1):
                    return qk_fn(query, key, rpb, kernel_size, dilation)

            class _BridgedAVFunction:
                @staticmethod
                def apply(attn, value, kernel_size, dilation=1):
                    return av_fn(attn, value, kernel_size, dilation)

            if not hasattr(func_mod, "natten2dqkrpb"):
                setattr(func_mod, "natten2dqkrpb", qk_fn)
            if not hasattr(func_mod, "natten2dav"):
                setattr(func_mod, "natten2dav", av_fn)
            if not hasattr(func_mod, "NATTEN2DQKRPBFunction"):
                setattr(func_mod, "NATTEN2DQKRPBFunction", _BridgedQKFunction)
            if not hasattr(func_mod, "NATTEN2DAVFunction"):
                setattr(func_mod, "NATTEN2DAVFunction", _BridgedAVFunction)
            if not has_na2d_cls:
                setattr(native, "NeighborhoodAttention2D", NeighborhoodAttention2D)
            print(f"[MISTNet] Patched installed natten with legacy NATTEN2D compatibility ({mode}).")
            return mode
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
