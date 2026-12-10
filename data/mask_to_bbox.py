"""Utilities to prepare IR images and convert pixel masks into bounding boxes."""

from __future__ import annotations

from typing import Literal
import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - fallback tested via scipy if available
    cv2 = None

try:
    from scipy import ndimage as ndi
except ImportError:  # pragma: no cover
    ndi = None

BoxFormat = Literal["xyxy", "cxcywh"]


def gray_to_3ch(image: np.ndarray) -> np.ndarray:
    """Convert a 1-channel infrared image ``(H, W)`` or ``(H, W, 1)`` to ``(H, W, 3)``.

    Repeating the single IR channel across 3 channels lets us keep RGB-pretrained
    StreamYOLO input layers intact.
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        return np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr
    raise ValueError(f"Expected (H, W), (H, W, 1), or (H, W, 3) image, got shape {arr.shape}")


def xyxy_to_cxcywh(boxes: np.ndarray) -> np.ndarray:
    """Convert ``[x1, y1, x2, y2]`` boxes to ``[cx, cy, w, h]``."""
    arr = np.asarray(boxes, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    cx = (arr[:, 0] + arr[:, 2]) * 0.5
    cy = (arr[:, 1] + arr[:, 3]) * 0.5
    w = arr[:, 2] - arr[:, 0]
    h = arr[:, 3] - arr[:, 1]
    return np.stack([cx, cy, w, h], axis=1)


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert ``[cx, cy, w, h]`` boxes to ``[x1, y1, x2, y2]``."""
    arr = np.asarray(boxes, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    half_w = arr[:, 2] * 0.5
    half_h = arr[:, 3] * 0.5
    x1 = arr[:, 0] - half_w
    y1 = arr[:, 1] - half_h
    x2 = arr[:, 0] + half_w
    y2 = arr[:, 1] + half_h
    return np.stack([x1, y1, x2, y2], axis=1)


def _connected_components(binary_mask: np.ndarray, connectivity: int) -> tuple[int, np.ndarray]:
    """Return ``(num_labels, label_map)`` using OpenCV or SciPy fallback."""
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")

    if cv2 is not None:
        num_labels, labels = cv2.connectedComponents(binary_mask, connectivity=connectivity)
        return int(num_labels), labels

    if ndi is not None:
        structure = np.ones((3, 3), dtype=np.int32) if connectivity == 8 else None
        labels, num_features = ndi.label(binary_mask, structure=structure)
        return int(num_features) + 1, labels

    # Pure-NumPy BFS fallback for minimal environments without cv2/scipy.
    h, w = binary_mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    neighbors = (
        [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
        if connectivity == 8
        else [(-1, 0), (1, 0), (0, -1), (0, 1)]
    )
    current_label = 0
    ys, xs = np.nonzero(binary_mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if labels[sy, sx] != 0:
            continue
        current_label += 1
        stack = [(sy, sx)]
        labels[sy, sx] = current_label
        while stack:
            cy, cx = stack.pop()
            for dy, dx in neighbors:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and binary_mask[ny, nx] and labels[ny, nx] == 0:
                    labels[ny, nx] = current_label
                    stack.append((ny, nx))
    return current_label + 1, labels


def mask_to_boxes(
    mask: np.ndarray,
    threshold: float = 0.5,
    connectivity: int = 8,
    min_area: int = 1,
    pad: int = 0,
    return_format: BoxFormat = "xyxy",
    return_scores: bool = False,
    score_mode: Literal["max", "mean"] = "max",
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Extract bounding boxes from connected components of a GT or predicted mask.

    Each component occupying pixel columns ``[x_min, x_max]`` and rows
    ``[y_min, y_max]`` is converted to exclusive upper bounds
    ``[x_min, y_min, x_max + 1, y_max + 1]`` so a single-pixel target has
    ``width = 1, height = 1`` rather than zero area.
    """
    arr = np.asarray(mask)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask (or HxWx1), got shape {arr.shape}")

    h, w = arr.shape
    binary = (arr > threshold).astype(np.uint8) if arr.dtype.kind == "f" else (arr > 0).astype(np.uint8)
    num_labels, labels = _connected_components(binary, connectivity=connectivity)

    boxes: list[list[float]] = []
    scores: list[float] = []

    for label_id in range(1, num_labels):
        ys, xs = np.where(labels == label_id)
        area = int(ys.size)
        if area < min_area:
            continue

        x1 = max(0, int(xs.min()) - pad)
        y1 = max(0, int(ys.min()) - pad)
        x2 = min(w, int(xs.max()) + 1 + pad)
        y2 = min(h, int(ys.max()) + 1 + pad)
        boxes.append([float(x1), float(y1), float(x2), float(y2)])

        if return_scores:
            vals = arr[ys, xs].astype(np.float32)
            score = float(vals.max() if score_mode == "max" else vals.mean())
            scores.append(score)

    if boxes:
        box_arr = np.asarray(boxes, dtype=np.float32)
    else:
        box_arr = np.zeros((0, 4), dtype=np.float32)

    if return_format == "cxcywh":
        box_arr = xyxy_to_cxcywh(box_arr)
    elif return_format != "xyxy":
        raise ValueError(f"Unsupported return_format: {return_format}")

    if return_scores:
        score_arr = np.asarray(scores, dtype=np.float32)
        return box_arr, score_arr
    return box_arr
