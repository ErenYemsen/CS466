"""Signal-to-Clutter Ratio (SCR) calculation and binned error analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np


def compute_target_scr(
    image: np.ndarray,
    box_xyxy: Sequence[float],
    target_mask: np.ndarray | None = None,
    bg_margin: int = 10,
    guard_margin: int = 2,
    other_boxes: Sequence[Sequence[float]] | None = None,
    eps: float = 1e-6,
) -> float:
    """Compute local Signal-to-Clutter Ratio ``|mu_t - mu_b| / (sigma_b + eps)``.

    Uses target pixels (inside ``target_mask`` if provided, otherwise inside
    ``box_xyxy``) against a local surrounding background ring of width
    ``bg_margin`` outside ``guard_margin``, excluding any ``other_boxes``.
    """
    img = np.asarray(image, dtype=np.float64)
    if img.ndim == 3:
        img = img.mean(axis=2)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D or HxWxC image, got shape {img.shape}")

    h, w = img.shape
    x1 = max(0, int(np.floor(box_xyxy[0])))
    y1 = max(0, int(np.floor(box_xyxy[1])))
    x2 = min(w, int(np.ceil(box_xyxy[2])))
    y2 = min(h, int(np.ceil(box_xyxy[3])))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid empty target box: {box_xyxy}")

    if target_mask is not None:
        mask_arr = np.asarray(target_mask) > 0
        roi_mask = mask_arr[y1:y2, x1:x2]
        if np.any(roi_mask):
            target_pixels = img[y1:y2, x1:x2][roi_mask]
        else:
            target_pixels = img[y1:y2, x1:x2].ravel()
    else:
        target_pixels = img[y1:y2, x1:x2].ravel()

    mu_t = float(np.mean(target_pixels))

    bx1 = max(0, x1 - guard_margin - bg_margin)
    by1 = max(0, y1 - guard_margin - bg_margin)
    bx2 = min(w, x2 + guard_margin + bg_margin)
    by2 = min(h, y2 + guard_margin + bg_margin)

    bg_valid = np.ones((by2 - by1, bx2 - bx1), dtype=bool)
    gx1 = max(0, x1 - guard_margin) - bx1
    gy1 = max(0, y1 - guard_margin) - by1
    gx2 = min(w, x2 + guard_margin) - bx1
    gy2 = min(h, y2 + guard_margin) - by1
    bg_valid[gy1:gy2, gx1:gx2] = False

    if other_boxes:
        for ob in other_boxes:
            ox1 = max(0, int(np.floor(ob[0])) - guard_margin) - bx1
            oy1 = max(0, int(np.floor(ob[1])) - guard_margin) - by1
            ox2 = min(w, int(np.ceil(ob[2])) + guard_margin) - bx1
            oy2 = min(h, int(np.ceil(ob[3])) + guard_margin) - by1
            if ox2 > 0 and oy2 > 0 and ox1 < (bx2 - bx1) and oy1 < (by2 - by1):
                bg_valid[max(0, oy1) : min(by2 - by1, oy2), max(0, ox1) : min(bx2 - bx1, ox2)] = False

    bg_patch = img[by1:by2, bx1:bx2]
    bg_pixels = bg_patch[bg_valid]
    if bg_pixels.size == 0:
        # Fallback if the guard box covers the full image.
        bg_pixels = img.ravel()

    mu_b = float(np.mean(bg_pixels))
    sigma_b = float(np.std(bg_pixels))
    # Guard constant-background patches (sigma_b == 0) from exploding to 1e6.
    if sigma_b < eps:
        return 0.0 if abs(mu_t - mu_b) < eps else float(abs(mu_t - mu_b))
    return abs(mu_t - mu_b) / (sigma_b + eps)


def analyze_errors_by_scr(
    target_records_with_scr: Sequence[Mapping[str, Any]],
    bins: Sequence[float] = (0.0, 2.0, 5.0, 10.0, float("inf")),
) -> list[dict[str, Any]]:
    """Aggregate detection rate and miss rate across SCR ranges."""
    if len(bins) < 2:
        raise ValueError("bins must contain at least two edges")

    results: list[dict[str, Any]] = []
    for i in range(len(bins) - 1):
        low, high = float(bins[i]), float(bins[i + 1])
        label = f"[{low:g}, inf)" if np.isinf(high) else f"[{low:g}, {high:g})"
        in_bin = [
            rec
            for rec in target_records_with_scr
            if low <= float(rec["scr"]) < high
        ]
        count = len(in_bin)
        tp = sum(1 for rec in in_bin if rec["matched"])
        fn = count - tp
        pd = tp / count if count > 0 else 0.0
        miss_rate = fn / count if count > 0 else 0.0
        dists = [float(rec["center_dist"]) for rec in in_bin if rec["matched"] and rec.get("center_dist") is not None]

        results.append({
            "bin_label": label,
            "low": low,
            "high": high,
            "count": count,
            "tp": tp,
            "fn": fn,
            "Pd": float(pd),
            "miss_rate": float(miss_rate),
            "mean_center_dist_px": float(np.mean(dists)) if dists else None,
        })
    return results


def plot_scr_comparison(
    model_scr_results: Mapping[str, Sequence[Mapping[str, Any]]],
    save_path: str | Path | None = None,
    title: str = "Target Miss Rate across SCR Ranges",
) -> Any:
    """Plot grouped miss-rate bars by SCR bin across StreamYOLO and baselines."""
    import matplotlib.pyplot as plt

    model_names = list(model_scr_results.keys())
    if not model_names:
        raise ValueError("model_scr_results cannot be empty")

    bin_labels = [row["bin_label"] for row in model_scr_results[model_names[0]]]
    x = np.arange(len(bin_labels))
    width = 0.8 / max(1, len(model_names))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for idx, model_name in enumerate(model_names):
        rows = model_scr_results[model_name]
        miss_rates = [row["miss_rate"] * 100.0 for row in rows]
        offset = (idx - (len(model_names) - 1) / 2.0) * width
        ax.bar(x + offset, miss_rates, width=width, label=model_name)

    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels)
    ax.set_xlabel("Signal-to-Clutter Ratio (SCR) Range")
    ax.set_ylabel("Miss Rate (%)")
    ax.set_title(title)
    ax.set_ylim(0.0, 105.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200)
    return fig


def analyze_false_alarms_by_scr(
    fp_records_with_scr: Sequence[Mapping[str, Any]],
    total_frames: int,
    bins: Sequence[float] = (0.0, 2.0, 5.0, 10.0, float("inf")),
) -> list[dict[str, Any]]:
    """Aggregate false-alarm (FP) counts, shares, and Fa/frame across local SCR ranges."""
    if len(bins) < 2:
        raise ValueError("bins must contain at least two edges")

    total_fp = len(fp_records_with_scr)
    frames_denom = max(1, int(total_frames))
    results: list[dict[str, Any]] = []
    for i in range(len(bins) - 1):
        low, high = float(bins[i]), float(bins[i + 1])
        label = f"[{low:g}, inf)" if np.isinf(high) else f"[{low:g}, {high:g})"
        in_bin = [
            rec
            for rec in fp_records_with_scr
            if low <= float(rec["scr"]) < high
        ]
        fp_count = len(in_bin)
        results.append({
            "bin_label": label,
            "low": low,
            "high": high,
            "fp_count": fp_count,
            "fp_share": float(fp_count / total_fp) if total_fp > 0 else 0.0,
            "Fa_per_frame": float(fp_count / frames_denom),
        })
    return results


def plot_scr_false_alarms(
    model_fp_scr_results: Mapping[str, Sequence[Mapping[str, Any]]],
    save_path: str | Path | None = None,
    title: str = "False Alarms per Frame across SCR Ranges",
) -> Any:
    """Plot grouped false-alarm rates (Fa/frame) by SCR bin across models."""
    import matplotlib.pyplot as plt

    model_names = list(model_fp_scr_results.keys())
    if not model_names:
        raise ValueError("model_fp_scr_results cannot be empty")

    bin_labels = [row["bin_label"] for row in model_fp_scr_results[model_names[0]]]
    x = np.arange(len(bin_labels))
    width = 0.8 / max(1, len(model_names))

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for idx, model_name in enumerate(model_names):
        rows = model_fp_scr_results[model_name]
        fa_vals = [float(row["Fa_per_frame"]) for row in rows]
        offset = (idx - (len(model_names) - 1) / 2.0) * width
        ax.bar(x + offset, fa_vals, width=width, label=model_name)

    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels)
    ax.set_xlabel("False-Alarm Local Signal-to-Clutter Ratio (SCR) Range")
    ax.set_ylabel("False Alarms per Frame (Fa/frame)")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200)
    return fig
