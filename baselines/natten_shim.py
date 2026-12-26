"""Pure-PyTorch 2.x compatibility shim for NATTEN (Neighborhood Attention).

Allows ``ShuCvlab/MIST`` (written for ``natten==0.14.6`` / PyTorch 1.10) to run on
modern Colab runtimes (Python 3.13 / PyTorch 2.x / CUDA 12–13) even when native
``natten`` wheels cannot be installed or when newer NATTEN versions removed the
legacy ``natten2dqkrpb`` / ``natten2dav`` symbols.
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


def _pad_and_unfold_2d(
    x: torch.Tensor,
    kernel_size: tuple[int, int],
    dilation: tuple[int, int],
) -> torch.Tensor:
    """Extract local ``(kh, kw)`` patches for ``x`` of shape ``(N, C, H, W)``.

    Returns ``(N, C, kh * kw, H, W)``.
    """
    kh, kw = kernel_size
    dh, dw = dilation
    _, c, h, w = x.shape
    pad_h = (kh // 2) * dh
    pad_w = (kw // 2) * dw
    x_pad = F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode="replicate")
    # unfold -> (N, C * kh * kw, H * W)
    unfolded = F.unfold(x_pad, kernel_size=(kh, kw), dilation=(dh, dw), stride=1)
    return unfolded.view(x.shape[0], c, kh * kw, h, w)


def natten2dqkrpb(
    query: torch.Tensor,
    key: torch.Tensor,
    rpb: torch.Tensor | None,
    kernel_size: int | tuple[int, int],
    dilation: int | tuple[int, int] = 1,
) -> torch.Tensor:
    """Pure-PyTorch equivalent of ``natten.functional.natten2dqkrpb``.

    Args:
        query: ``(B, num_heads, H, W, head_dim)``
        key:   ``(B, num_heads, H, W, head_dim)``
        rpb:   optional ``(num_heads, 2*kh-1, 2*kw-1)`` relative position bias
    Returns:
        attention logits of shape ``(B, num_heads, H, W, kh * kw)``
    """
    kh, kw = _to_2tuple(kernel_size)
    dh, dw = _to_2tuple(dilation)
    b, heads, h, w, dim = query.shape

    k_nchw = key.permute(0, 1, 4, 2, 3).reshape(b * heads, dim, h, w)
    k_win = _pad_and_unfold_2d(k_nchw, (kh, kw), (dh, dw))  # (B*H, D, K2, H, W)
    k_win = k_win.view(b, heads, dim, kh * kw, h, w)

    # query: (B, heads, H, W, D) -> dot with k_win along D -> (B, heads, H, W, K2)
    attn = torch.einsum("bhxyd,bhdkxy->bhxyk", query, k_win)

    if rpb is not None:
        # Center crop (kh, kw) from (heads, 2*kh-1, 2*kw-1)
        ch, cw = rpb.shape[1] // 2, rpb.shape[2] // 2
        half_h, half_w = kh // 2, kw // 2
        bias = rpb[
            :,
            ch - half_h : ch - half_h + kh,
            cw - half_w : cw - half_w + kw,
        ].reshape(1, heads, 1, 1, kh * kw)
        attn = attn + bias.to(dtype=attn.dtype, device=attn.device)
    return attn


def natten2dav(
    attn: torch.Tensor,
    value: torch.Tensor,
    kernel_size: int | tuple[int, int],
    dilation: int | tuple[int, int] = 1,
) -> torch.Tensor:
    """Pure-PyTorch equivalent of ``natten.functional.natten2dav``.

    Args:
        attn:  ``(B, num_heads, H, W, kh * kw)``
        value: ``(B, num_heads, H, W, head_dim)``
    Returns:
        output tensor of shape ``(B, num_heads, H, W, head_dim)``
    """
    kh, kw = _to_2tuple(kernel_size)
    dh, dw = _to_2tuple(dilation)
    b, heads, h, w, dim = value.shape

    v_nchw = value.permute(0, 1, 4, 2, 3).reshape(b * heads, dim, h, w)
    v_win = _pad_and_unfold_2d(v_nchw, (kh, kw), (dh, dw))  # (B*H, D, K2, H, W)
    v_win = v_win.view(b, heads, dim, kh * kw, h, w)

    return torch.einsum("bhxyk,bhdkxy->bhxyd", attn, v_win)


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
        # Expects (B, H, W, C)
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


def ensure_natten_available(force_shim: bool = False) -> str:
    """Ensure ``natten`` and its 2D functional symbols are importable.

    Returns ``"native"`` when an installed native ``natten`` wheel provides the
    required API, ``"native_with_legacy_shim"`` when native ``natten`` is patched
    with legacy functional aliases, or ``"pure_pytorch_shim"`` when the pure-PyTorch
    fallback module is registered into ``sys.modules``.
    """
    if not force_shim:
        try:
            native = importlib.import_module("natten")
            func_mod = importlib.import_module("natten.functional")
            has_na2d_cls = hasattr(native, "NeighborhoodAttention2D")
            has_legacy_fns = hasattr(func_mod, "natten2dqkrpb") and hasattr(func_mod, "natten2dav")
            if has_na2d_cls and has_legacy_fns:
                return "native"
            # Modern NATTEN installed without legacy 0.14.x symbols: patch missing symbols only
            if not hasattr(func_mod, "natten2dqkrpb"):
                setattr(func_mod, "natten2dqkrpb", natten2dqkrpb)
            if not hasattr(func_mod, "natten2dav"):
                setattr(func_mod, "natten2dav", natten2dav)
            if not has_na2d_cls:
                setattr(native, "NeighborhoodAttention2D", NeighborhoodAttention2D)
            print("[MISTNet] Patched installed natten with legacy natten2dqkrpb/natten2dav compatibility.")
            return "native_with_legacy_shim"
        except Exception:
            pass

    natten_mod = types.ModuleType("natten")
    func_mod = types.ModuleType("natten.functional")
    natten2d_mod = types.ModuleType("natten.natten2d")

    func_mod.natten2dqkrpb = natten2dqkrpb  # type: ignore[attr-defined]
    func_mod.natten2dav = natten2dav  # type: ignore[attr-defined]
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
