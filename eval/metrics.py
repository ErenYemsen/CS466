"""Shared box-level IRSTD evaluator used across StreamYOLO and all baselines.

Standard per-frame record contract::

    {
        "image_id": str,
        "height": int,
        "width": int,
        "gt_boxes": np.ndarray | list,      # shape (N, 4) in xyxy
        "pred_boxes": np.ndarray | list,    # shape (M, 4) in xyxy
        "pred_scores": np.ndarray | list,   # optional shape (M,)
    }
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence
import numpy as np

from eval.nwd import compute_iou_matrix_np, compute_nwd_matrix_np

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # pragma: no cover
    linear_sum_assignment = None

MatchCriterion = Literal["center_distance", "iou", "nwd"]


@dataclass(frozen=True)
class MatchResult:
    """One-to-one assignment results for a single frame."""

    matches: list[tuple[int, int]]
    unmatched_gt: list[int]
    unmatched_pred: list[int]
    center_distances: list[float]
    ious: list[float]
    nwds: list[float]


def _compute_center_dist_matrix(gt_boxes: np.ndarray, pred_boxes: np.ndarray) -> np.ndarray:
    gt_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) * 0.5
    gt_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) * 0.5
    pr_cx = (pred_boxes[:, 0] + pred_boxes[:, 2]) * 0.5
    pr_cy = (pred_boxes[:, 1] + pred_boxes[:, 3]) * 0.5
    return np.sqrt((gt_cx[:, None] - pr_cx[None, :]) ** 2 + (gt_cy[:, None] - pr_cy[None, :]) ** 2)


def _greedy_match(valid_mask: np.ndarray, cost_matrix: np.ndarray) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    candidates = [
        (float(cost_matrix[g, p]), g, p)
        for g, p in zip(*np.nonzero(valid_mask))
    ]
    candidates.sort(key=lambda item: item[0])
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    for _, g, p in candidates:
        if g not in used_gt and p not in used_pred:
            used_gt.add(g)
            used_pred.add(p)
            pairs.append((g, p))
    return pairs


def match_frame_boxes(
    gt_boxes: np.ndarray | Sequence[Sequence[float]],
    pred_boxes: np.ndarray | Sequence[Sequence[float]],
    pred_scores: np.ndarray | Sequence[float] | None = None,
    criterion: MatchCriterion = "center_distance",
    threshold: float = 3.0,
    nwd_c: float = 6.0,
) -> MatchResult:
    """Match GT and predicted boxes 1-to-1 under a chosen IRSTD criterion."""
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    pred = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    n_gt, n_pred = len(gt), len(pred)

    if n_gt == 0 or n_pred == 0:
        return MatchResult(
            matches=[],
            unmatched_gt=list(range(n_gt)),
            unmatched_pred=list(range(n_pred)),
            center_distances=[],
            ious=[],
            nwds=[],
        )

    # Sort predictions by descending confidence when greedy matching breaks ties.
    if pred_scores is not None:
        scores = np.asarray(pred_scores, dtype=np.float64).reshape(-1)
        order = np.argsort(-scores, kind="stable")
    else:
        order = np.arange(n_pred)
    pred_sorted = pred[order]

    dist_mat = _compute_center_dist_matrix(gt, pred_sorted)
    iou_mat = compute_iou_matrix_np(gt, pred_sorted, box_format="xyxy")
    nwd_mat = compute_nwd_matrix_np(gt, pred_sorted, C=nwd_c, box_format="xyxy")

    if criterion == "center_distance":
        valid_mask = dist_mat <= threshold
        cost_matrix = dist_mat
    elif criterion == "iou":
        valid_mask = iou_mat >= threshold
        cost_matrix = 1.0 - iou_mat
    elif criterion == "nwd":
        valid_mask = nwd_mat >= threshold
        cost_matrix = 1.0 - nwd_mat
    else:
        raise ValueError(f"Unsupported criterion: {criterion}")

    if linear_sum_assignment is not None:
        large_cost = 1e6
        padded = np.where(valid_mask, cost_matrix, large_cost)
        row_ind, col_ind = linear_sum_assignment(padded)
        raw_pairs = [
            (int(r), int(c))
            for r, c in zip(row_ind.tolist(), col_ind.tolist())
            if valid_mask[r, c]
        ]
    else:
        raw_pairs = _greedy_match(valid_mask, cost_matrix)

    matches: list[tuple[int, int]] = []
    center_distances: list[float] = []
    ious: list[float] = []
    nwds: list[float] = []
    matched_gt: set[int] = set()
    matched_pred_orig: set[int] = set()

    for g_idx, p_sorted_idx in raw_pairs:
        p_orig_idx = int(order[p_sorted_idx])
        matches.append((g_idx, p_orig_idx))
        matched_gt.add(g_idx)
        matched_pred_orig.add(p_orig_idx)
        center_distances.append(float(dist_mat[g_idx, p_sorted_idx]))
        ious.append(float(iou_mat[g_idx, p_sorted_idx]))
        nwds.append(float(nwd_mat[g_idx, p_sorted_idx]))

    unmatched_gt = [i for i in range(n_gt) if i not in matched_gt]
    unmatched_pred = [i for i in range(n_pred) if i not in matched_pred_orig]
    return MatchResult(
        matches=matches,
        unmatched_gt=unmatched_gt,
        unmatched_pred=unmatched_pred,
        center_distances=center_distances,
        ious=ious,
        nwds=nwds,
    )


class BoxDetectionEvaluator:
    """Accumulates frame predictions and computes Pd, Fa, and distance metrics."""

    def __init__(
        self,
        criterion: MatchCriterion = "center_distance",
        threshold: float = 3.0,
        nwd_c: float = 6.0,
        score_threshold: float | None = None,
    ) -> None:
        self.criterion = criterion
        self.threshold = float(threshold)
        self.nwd_c = float(nwd_c)
        self.score_threshold = score_threshold
        self.reset()

    def reset(self) -> None:
        """Clear accumulated frame statistics."""
        self.total_frames = 0
        self.total_gt = 0
        self.total_tp = 0
        self.total_fp = 0
        self.total_fn = 0
        self.total_fp_box_area = 0.0
        self.total_image_pixels = 0
        self.tp_center_dists: list[float] = []
        self.tp_ious: list[float] = []
        self.tp_nwds: list[float] = []
        self.per_target_records: list[dict[str, Any]] = []
        self.per_fp_records: list[dict[str, Any]] = []

    def update(
        self,
        image_id: str,
        height: int,
        width: int,
        gt_boxes: np.ndarray | Sequence[Sequence[float]],
        pred_boxes: np.ndarray | Sequence[Sequence[float]],
        pred_scores: np.ndarray | Sequence[float] | None = None,
    ) -> MatchResult:
        """Evaluate one frame and accumulate TP/FP/FN and target-level records."""
        gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
        pred = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
        scores = (
            np.asarray(pred_scores, dtype=np.float64).reshape(-1)
            if pred_scores is not None
            else None
        )

        if self.score_threshold is not None and scores is not None and len(pred) > 0:
            keep = scores >= self.score_threshold
            pred = pred[keep]
            scores = scores[keep]

        res = match_frame_boxes(
            gt_boxes=gt,
            pred_boxes=pred,
            pred_scores=scores,
            criterion=self.criterion,
            threshold=self.threshold,
            nwd_c=self.nwd_c,
        )

        self.total_frames += 1
        self.total_gt += len(gt)
        self.total_tp += len(res.matches)
        self.total_fp += len(res.unmatched_pred)
        self.total_fn += len(res.unmatched_gt)
        self.total_image_pixels += int(height) * int(width)

        for p_idx in res.unmatched_pred:
            box = pred[p_idx]
            area = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
            self.total_fp_box_area += area
            self.per_fp_records.append({
                "image_id": image_id,
                "pred_idx": int(p_idx),
                "pred_box": box.tolist(),
                "score": float(scores[p_idx]) if scores is not None else None,
            })

        self.tp_center_dists.extend(res.center_distances)
        self.tp_ious.extend(res.ious)
        self.tp_nwds.extend(res.nwds)

        match_lookup = {
            g_idx: (res.center_distances[k], res.ious[k], res.nwds[k])
            for k, (g_idx, _) in enumerate(res.matches)
        }
        for g_idx in range(len(gt)):
            matched = g_idx in match_lookup
            c_dist, iou_val, nwd_val = match_lookup.get(g_idx, (None, None, None))
            self.per_target_records.append({
                "image_id": image_id,
                "gt_idx": g_idx,
                "gt_box": gt[g_idx].tolist(),
                "matched": matched,
                "center_dist": c_dist,
                "iou": iou_val,
                "nwd": nwd_val,
            })

        return res

    def compute(self) -> dict[str, Any]:
        """Compute dataset-level IRSTD box metrics."""
        pd = self.total_tp / self.total_gt if self.total_gt > 0 else 0.0
        precision = (
            self.total_tp / (self.total_tp + self.total_fp)
            if (self.total_tp + self.total_fp) > 0
            else 0.0
        )
        recall = pd
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        fa_per_frame = self.total_fp / self.total_frames if self.total_frames > 0 else 0.0
        fa_pixel_rate = (
            self.total_fp_box_area / self.total_image_pixels
            if self.total_image_pixels > 0
            else 0.0
        )

        return {
            "criterion": self.criterion,
            "threshold": self.threshold,
            "frames": self.total_frames,
            "gt_targets": self.total_gt,
            "tp": self.total_tp,
            "fp": self.total_fp,
            "fn": self.total_fn,
            "Pd": float(pd),
            "Fa_per_frame": float(fa_per_frame),
            "Fa_pixel_rate": float(fa_pixel_rate),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "mean_center_dist_px": float(np.mean(self.tp_center_dists)) if self.tp_center_dists else None,
            "median_center_dist_px": (
                float(np.median(self.tp_center_dists)) if self.tp_center_dists else None
            ),
            "mean_iou_tp": float(np.mean(self.tp_ious)) if self.tp_ious else None,
            "mean_nwd_tp": float(np.mean(self.tp_nwds)) if self.tp_nwds else None,
        }


def compute_box_ap(
    frame_records: Sequence[Mapping[str, Any]],
    criterion: MatchCriterion = "center_distance",
    threshold: float = 3.0,
    nwd_c: float = 6.0,
) -> float:
    """Compute continuous precision-recall Average Precision (AP) under an IRSTD box criterion."""
    gt_by_frame: list[np.ndarray] = []
    matched_by_frame: list[np.ndarray] = []
    all_preds: list[tuple[float, int, np.ndarray]] = []
    total_gt = 0

    for frame_idx, rec in enumerate(frame_records):
        gt = np.asarray(rec["gt_boxes"], dtype=np.float64).reshape(-1, 4)
        pred = np.asarray(rec["pred_boxes"], dtype=np.float64).reshape(-1, 4)
        scores_raw = rec.get("pred_scores")
        scores = (
            np.asarray(scores_raw, dtype=np.float64).reshape(-1)
            if scores_raw is not None
            else np.ones((len(pred),), dtype=np.float64)
        )
        gt_by_frame.append(gt)
        matched_by_frame.append(np.zeros((len(gt),), dtype=bool))
        total_gt += len(gt)
        for p_box, sc in zip(pred, scores):
            all_preds.append((float(sc), frame_idx, p_box))

    if total_gt == 0 or not all_preds:
        return 0.0

    all_preds.sort(key=lambda item: item[0], reverse=True)
    tp = np.zeros((len(all_preds),), dtype=np.float64)
    fp = np.zeros((len(all_preds),), dtype=np.float64)

    for idx, (_, frame_idx, p_box) in enumerate(all_preds):
        gt = gt_by_frame[frame_idx]
        if len(gt) == 0:
            fp[idx] = 1.0
            continue
        p_arr = p_box.reshape(1, 4)
        used = matched_by_frame[frame_idx]
        if criterion == "center_distance":
            vals = _compute_center_dist_matrix(gt, p_arr)[:, 0]
            valid = (vals <= threshold) & (~used)
            if np.any(valid):
                best_g = int(np.argmin(np.where(valid, vals, np.inf)))
                matched_by_frame[frame_idx][best_g] = True
                tp[idx] = 1.0
            else:
                fp[idx] = 1.0
        elif criterion == "iou":
            vals = compute_iou_matrix_np(gt, p_arr, box_format="xyxy")[:, 0]
            valid = (vals >= threshold) & (~used)
            if np.any(valid):
                best_g = int(np.argmax(np.where(valid, vals, -1.0)))
                matched_by_frame[frame_idx][best_g] = True
                tp[idx] = 1.0
            else:
                fp[idx] = 1.0
        elif criterion == "nwd":
            vals = compute_nwd_matrix_np(gt, p_arr, C=nwd_c, box_format="xyxy")[:, 0]
            valid = (vals >= threshold) & (~used)
            if np.any(valid):
                best_g = int(np.argmax(np.where(valid, vals, -1.0)))
                matched_by_frame[frame_idx][best_g] = True
                tp[idx] = 1.0
            else:
                fp[idx] = 1.0
        else:
            raise ValueError(f"Unsupported criterion: {criterion}")

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))


DEFAULT_THRESHOLD_SWEEP: tuple[float, ...] = (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9)
DEFAULT_FROC_THRESHOLDS: tuple[float, ...] = (0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def compute_froc_curve(
    frame_records: Sequence[Mapping[str, Any]],
    thresholds: Sequence[float] = DEFAULT_FROC_THRESHOLDS,
    criterion: MatchCriterion = "center_distance",
    match_threshold: float = 3.0,
    nwd_c: float = 6.0,
) -> list[dict[str, Any]]:
    """Compute FROC (Pd vs. Fa per frame) operating points across score thresholds."""
    points: list[dict[str, Any]] = []
    for thr in thresholds:
        ev = BoxDetectionEvaluator(
            criterion=criterion,
            threshold=match_threshold,
            nwd_c=nwd_c,
            score_threshold=float(thr),
        )
        for rec in frame_records:
            ev.update(
                image_id=str(rec["image_id"]),
                height=int(rec["height"]),
                width=int(rec["width"]),
                gt_boxes=rec["gt_boxes"],
                pred_boxes=rec["pred_boxes"],
                pred_scores=rec.get("pred_scores"),
            )
        m = ev.compute()
        points.append({
            "threshold": float(thr),
            "Pd": float(m["Pd"]),
            "Fa_per_frame": float(m["Fa_per_frame"]),
            "Fa_pixel_rate": float(m["Fa_pixel_rate"]),
            "precision": float(m["precision"]),
            "f1": float(m["f1"]),
        })
    points.sort(key=lambda r: (r["Fa_per_frame"], r["Pd"]))
    return points


def evaluate_all_criteria(
    frame_records: Sequence[Mapping[str, Any]],
    center_thresh: float = 3.0,
    iou_thresh: float = 0.1,
    nwd_thresh: float = 0.5,
    nwd_c: float = 6.0,
    score_threshold: float | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate predictions under center distance, low IoU, and NWD criteria (with AP & FP records)."""
    specs: dict[str, tuple[MatchCriterion, float]] = {
        "center_distance": ("center_distance", center_thresh),
        "low_iou": ("iou", iou_thresh),
        "nwd": ("nwd", nwd_thresh),
    }
    evaluators = {
        name: BoxDetectionEvaluator(
            criterion=crit,
            threshold=thr,
            nwd_c=nwd_c,
            score_threshold=score_threshold,
        )
        for name, (crit, thr) in specs.items()
    }

    for rec in frame_records:
        for ev in evaluators.values():
            ev.update(
                image_id=str(rec["image_id"]),
                height=int(rec["height"]),
                width=int(rec["width"]),
                gt_boxes=rec["gt_boxes"],
                pred_boxes=rec["pred_boxes"],
                pred_scores=rec.get("pred_scores"),
            )

    results: dict[str, dict[str, Any]] = {}
    for name, (crit, thr) in specs.items():
        ev = evaluators[name]
        ap = compute_box_ap(frame_records, criterion=crit, threshold=thr, nwd_c=nwd_c)
        results[name] = {
            **ev.compute(),
            "AP": float(ap),
            "per_target_records": ev.per_target_records,
            "per_fp_records": ev.per_fp_records,
        }
    return results


def sweep_score_thresholds(
    frame_records: Sequence[Mapping[str, Any]],
    thresholds: Sequence[float] = DEFAULT_THRESHOLD_SWEEP,
    criterion: MatchCriterion = "center_distance",
    match_threshold: float = 3.0,
    nwd_c: float = 6.0,
    select_by: Literal["f1", "Pd"] = "f1",
    max_fa_per_frame: float | None = None,
) -> dict[str, Any]:
    """Sweep confidence/score thresholds on validation records and pick the best one."""
    if not thresholds:
        raise ValueError("thresholds must not be empty")

    sweep_rows: list[dict[str, Any]] = []
    for thr in thresholds:
        ev = BoxDetectionEvaluator(
            criterion=criterion,
            threshold=match_threshold,
            nwd_c=nwd_c,
            score_threshold=float(thr),
        )
        for rec in frame_records:
            ev.update(
                image_id=str(rec["image_id"]),
                height=int(rec["height"]),
                width=int(rec["width"]),
                gt_boxes=rec["gt_boxes"],
                pred_boxes=rec["pred_boxes"],
                pred_scores=rec.get("pred_scores"),
            )
        metrics = ev.compute()
        sweep_rows.append({"score_threshold": float(thr), **metrics})

    candidates = sweep_rows
    if max_fa_per_frame is not None:
        filtered = [r for r in sweep_rows if r["Fa_per_frame"] <= max_fa_per_frame]
        if filtered:
            candidates = filtered

    if select_by == "f1":
        best = max(candidates, key=lambda r: (r["f1"], r["Pd"], -r["Fa_per_frame"]))
    elif select_by == "Pd":
        best = max(candidates, key=lambda r: (r["Pd"], -r["Fa_per_frame"], r["f1"]))
    else:
        raise ValueError(f"Unsupported select_by: {select_by}")

    return {
        "best_threshold": float(best["score_threshold"]),
        "best_metrics": best,
        "sweep": sweep_rows,
    }
