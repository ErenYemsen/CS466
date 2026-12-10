"""Normalized Wasserstein Distance (NWD) similarity and PyTorch loss modules.

Reference:
    Wang et al., "A Normalized Gaussian Wasserstein Distance for Tiny Object
    Detection" (arXiv:2110.13389).

Note on constant ``C``:
    The original NWD paper used ``C = 12.8`` for AI-TOD where average target
    size is ~12.8 px. For IRSTD targets (1-10 px), we default to ``C = 6.0``
    and recommend ablating across ``{4.0, 6.0, 8.0, 12.8}``.
"""

from __future__ import annotations

from typing import Literal
import numpy as np

BoxFormat = Literal["xyxy", "cxcywh"]


def _to_cxcywh_np(boxes: np.ndarray, box_format: BoxFormat) -> np.ndarray:
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    if box_format == "cxcywh":
        return arr
    if box_format == "xyxy":
        cx = (arr[:, 0] + arr[:, 2]) * 0.5
        cy = (arr[:, 1] + arr[:, 3]) * 0.5
        w = np.maximum(0.0, arr[:, 2] - arr[:, 0])
        h = np.maximum(0.0, arr[:, 3] - arr[:, 1])
        return np.stack([cx, cy, w, h], axis=1)
    raise ValueError(f"Unsupported box_format: {box_format}")


def _to_xyxy_np(boxes: np.ndarray, box_format: BoxFormat) -> np.ndarray:
    arr = np.asarray(boxes, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    if box_format == "xyxy":
        return arr
    if box_format == "cxcywh":
        hw = arr[:, 2] * 0.5
        hh = arr[:, 3] * 0.5
        return np.stack([arr[:, 0] - hw, arr[:, 1] - hh, arr[:, 0] + hw, arr[:, 1] + hh], axis=1)
    raise ValueError(f"Unsupported box_format: {box_format}")


def compute_nwd_matrix_np(
    boxes1: np.ndarray,
    boxes2: np.ndarray,
    C: float = 6.0,
    box_format: BoxFormat = "xyxy",
    eps: float = 1e-7,
) -> np.ndarray:
    """Compute pairwise NWD similarity matrix of shape ``(N, M)`` in ``(0, 1]``."""
    b1 = _to_cxcywh_np(boxes1, box_format)
    b2 = _to_cxcywh_np(boxes2, box_format)
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)), dtype=np.float64)

    cx1, cy1, w1, h1 = b1[:, 0:1], b1[:, 1:2], b1[:, 2:3], b1[:, 3:4]
    cx2, cy2, w2, h2 = b2[:, 0][None, :], b2[:, 1][None, :], b2[:, 2][None, :], b2[:, 3][None, :]

    center_sq = (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2
    size_sq = ((w1 - w2) * 0.5) ** 2 + ((h1 - h2) * 0.5) ** 2
    w2_dist = np.sqrt(np.maximum(center_sq + size_sq, 0.0) + eps)
    return np.exp(-w2_dist / C)


def compute_iou_matrix_np(
    boxes1: np.ndarray,
    boxes2: np.ndarray,
    box_format: BoxFormat = "xyxy",
    eps: float = 1e-7,
) -> np.ndarray:
    """Compute pairwise IoU matrix of shape ``(N, M)`` in ``[0, 1]``."""
    b1 = _to_xyxy_np(boxes1, box_format)
    b2 = _to_xyxy_np(boxes2, box_format)
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)), dtype=np.float64)

    x1 = np.maximum(b1[:, 0:1], b2[:, 0][None, :])
    y1 = np.maximum(b1[:, 1:2], b2[:, 1][None, :])
    x2 = np.minimum(b1[:, 2:3], b2[:, 2][None, :])
    y2 = np.minimum(b1[:, 3:4], b2[:, 3][None, :])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(0.0, b1[:, 2] - b1[:, 0]) * np.maximum(0.0, b1[:, 3] - b1[:, 1])
    area2 = np.maximum(0.0, b2[:, 2] - b2[:, 0]) * np.maximum(0.0, b2[:, 3] - b2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + eps)


try:
    import torch
    import torch.nn as nn

    def _to_cxcywh_torch(boxes: torch.Tensor, box_format: BoxFormat) -> torch.Tensor:
        if box_format == "cxcywh":
            return boxes
        if box_format == "xyxy":
            cx = (boxes[..., 0] + boxes[..., 2]) * 0.5
            cy = (boxes[..., 1] + boxes[..., 3]) * 0.5
            w = torch.clamp(boxes[..., 2] - boxes[..., 0], min=0.0)
            h = torch.clamp(boxes[..., 3] - boxes[..., 1], min=0.0)
            return torch.stack((cx, cy, w, h), dim=-1)
        raise ValueError(f"Unsupported box_format: {box_format}")

    def _to_xyxy_torch(boxes: torch.Tensor, box_format: BoxFormat) -> torch.Tensor:
        if box_format == "xyxy":
            return boxes
        if box_format == "cxcywh":
            hw = boxes[..., 2] * 0.5
            hh = boxes[..., 3] * 0.5
            return torch.stack(
                (boxes[..., 0] - hw, boxes[..., 1] - hh, boxes[..., 0] + hw, boxes[..., 1] + hh),
                dim=-1,
            )
        raise ValueError(f"Unsupported box_format: {box_format}")

    def _reduce_loss(loss: torch.Tensor, reduction: str) -> torch.Tensor:
        if reduction == "mean":
            return loss.mean()
        if reduction == "sum":
            return loss.sum()
        if reduction == "none":
            return loss
        raise ValueError(f"Unsupported reduction: {reduction}")

    class NWDLoss(nn.Module):
        """Normalized Wasserstein Distance loss ``1 - NWD`` for tiny boxes."""

        def __init__(
            self,
            C: float = 6.0,
            box_format: BoxFormat = "cxcywh",
            reduction: Literal["mean", "sum", "none"] = "mean",
            eps: float = 1e-7,
        ) -> None:
            super().__init__()
            self.C = float(C)
            self.box_format = box_format
            self.reduction = reduction
            self.eps = float(eps)

        def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
            pred = _to_cxcywh_torch(pred_boxes, self.box_format)
            target = _to_cxcywh_torch(target_boxes, self.box_format)

            center_sq = (pred[..., 0] - target[..., 0]) ** 2 + (pred[..., 1] - target[..., 1]) ** 2
            size_sq = ((pred[..., 2] - target[..., 2]) * 0.5) ** 2 + (
                (pred[..., 3] - target[..., 3]) * 0.5
            ) ** 2
            w2_dist = torch.sqrt(torch.clamp(center_sq + size_sq, min=0.0) + self.eps)
            nwd = torch.exp(-w2_dist / self.C)
            return _reduce_loss(1.0 - nwd, self.reduction)

    class HybridNWDIoULoss(nn.Module):
        """Weighted combination ``w * (1 - NWD) + (1 - w) * (1 - IoU)``."""

        def __init__(
            self,
            nwd_weight: float = 0.5,
            C: float = 6.0,
            box_format: BoxFormat = "cxcywh",
            reduction: Literal["mean", "sum", "none"] = "mean",
            eps: float = 1e-7,
        ) -> None:
            super().__init__()
            if not 0.0 <= nwd_weight <= 1.0:
                raise ValueError(f"nwd_weight must be in [0, 1], got {nwd_weight}")
            self.nwd_weight = float(nwd_weight)
            self.box_format = box_format
            self.reduction = reduction
            self.eps = float(eps)
            self.nwd_loss = NWDLoss(C=C, box_format=box_format, reduction="none", eps=eps)

        def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
            nwd_term = self.nwd_loss(pred_boxes, target_boxes)

            p_xyxy = _to_xyxy_torch(pred_boxes, self.box_format)
            t_xyxy = _to_xyxy_torch(target_boxes, self.box_format)
            ix1 = torch.maximum(p_xyxy[..., 0], t_xyxy[..., 0])
            iy1 = torch.maximum(p_xyxy[..., 1], t_xyxy[..., 1])
            ix2 = torch.minimum(p_xyxy[..., 2], t_xyxy[..., 2])
            iy2 = torch.minimum(p_xyxy[..., 3], t_xyxy[..., 3])

            inter = torch.clamp(ix2 - ix1, min=0.0) * torch.clamp(iy2 - iy1, min=0.0)
            area_p = torch.clamp(p_xyxy[..., 2] - p_xyxy[..., 0], min=0.0) * torch.clamp(
                p_xyxy[..., 3] - p_xyxy[..., 1], min=0.0
            )
            area_t = torch.clamp(t_xyxy[..., 2] - t_xyxy[..., 0], min=0.0) * torch.clamp(
                t_xyxy[..., 3] - t_xyxy[..., 1], min=0.0
            )
            iou = inter / (area_p + area_t - inter + self.eps)
            iou_term = 1.0 - iou

            combined = self.nwd_weight * nwd_term + (1.0 - self.nwd_weight) * iou_term
            return _reduce_loss(combined, self.reduction)

except ImportError:
    # PyTorch modules remain unavailable when running pure-NumPy evaluation only.
    pass
