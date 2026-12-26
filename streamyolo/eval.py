"""Evaluation, threshold sweep, FROC, AP, SCR (miss + FP) analysis, and benchmark CLI for StreamYOLO."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

from eval.benchmark import count_parameters, measure_flops, measure_fps
from eval.metrics import (
    DEFAULT_FROC_THRESHOLDS,
    DEFAULT_THRESHOLD_SWEEP,
    compute_froc_curve,
    evaluate_all_criteria,
    sweep_score_thresholds,
)
from eval.reporting import build_log_row_from_result, save_run_result_json, upsert_experiment_log
from eval.scr_analysis import analyze_errors_by_scr, analyze_false_alarms_by_scr, compute_target_scr
from streamyolo.dataset import StreamYOLOIRSTDDataset, streamyolo_collate_fn
from streamyolo.model import build_streamyolo, load_pretrained_weights, postprocess_detections


class _StreamYOLOOnPipeWrapper(torch.nn.Module):
    """Wraps StreamYOLO in true streaming ``mode='on_pipe'`` (1x backbone per frame) for benchmarking."""

    def __init__(self, model: torch.nn.Module, dummy_3ch: torch.Tensor) -> None:
        super().__init__()
        self.model = model
        self.model.eval()
        with torch.inference_mode():
            _, buf = self.model(dummy_3ch, buffer=None, mode="on_pipe")
        self._buffer = tuple(b.detach() for b in buf)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.model(x, buffer=self._buffer, mode="on_pipe")
        return out


@torch.inference_mode()
def collect_streamyolo_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    conf_thre: float = 0.01,
    nms_thre: float = 0.45,
    progress_desc: str | None = None,
) -> list[dict[str, Any]]:
    """Run inference over ``loader`` and return standard per-frame records in original image coords."""
    model.eval()
    frame_records: list[dict[str, Any]] = []

    use_amp = device.type == "cuda"
    iterator = (
        tqdm(loader, desc=progress_desc, dynamic_ncols=True, leave=False)
        if (progress_desc is not None and tqdm is not None)
        else loader
    )
    for batch in iterator:
        inputs = batch["inputs"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            raw_out = model(inputs, mode="off_pipe")
        decoded = postprocess_detections(
            raw_out.float(), num_classes=1, conf_thre=conf_thre, nms_thre=nms_thre
        )
        for idx, (boxes_t, scores_t) in enumerate(decoded):
            orig_h, orig_w = batch["orig_hw"][idx]
            scale = float(batch["scale"][idx])
            boxes_np = boxes_t.detach().cpu().numpy().astype(np.float32)
            scores_np = scores_t.detach().cpu().numpy().astype(np.float32)

            if len(boxes_np):
                boxes_np = boxes_np / max(scale, 1e-8)
                boxes_np[:, [0, 2]] = np.clip(boxes_np[:, [0, 2]], 0.0, float(orig_w))
                boxes_np[:, [1, 3]] = np.clip(boxes_np[:, [1, 3]], 0.0, float(orig_h))

            frame_records.append({
                "image_id": batch["image_id"][idx],
                "height": int(orig_h),
                "width": int(orig_w),
                "gt_boxes": batch["gt_boxes_orig"][idx],
                "pred_boxes": boxes_np,
                "pred_scores": scores_np,
                "curr_path": batch["curr_path"][idx],
                "mask_path": batch["mask_path"][idx],
            })
    return frame_records


def compute_scr_error_summary(
    frame_records: Sequence[dict[str, Any]],
    per_target_records: Sequence[dict[str, Any]],
    per_fp_records: Sequence[dict[str, Any]] | None = None,
    bins: Sequence[float] = (0.0, 2.0, 5.0, 10.0, float("inf")),
    bg_margin: int = 10,
    guard_margin: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute binned SCR miss-rate (GT) and false-alarm (FP) summaries."""
    frame_lookup = {rec["image_id"]: rec for rec in frame_records}
    img_cache: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}

    def _get_img_mask(image_id: str) -> tuple[np.ndarray, np.ndarray | None] | None:
        if image_id in img_cache:
            return img_cache[image_id]
        frame = frame_lookup.get(image_id)
        if frame is None:
            return None
        img = cv2.imread(frame["curr_path"], cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(frame["mask_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        img_cache[image_id] = (img, mask)
        return img, mask

    enriched_gt: list[dict[str, Any]] = []
    for rec in per_target_records:
        image_id = rec["image_id"]
        loaded = _get_img_mask(image_id)
        if loaded is None:
            continue
        img, mask = loaded
        gt_boxes = frame_lookup[image_id]["gt_boxes"]
        gt_idx = int(rec["gt_idx"])
        other_boxes = [gt_boxes[i] for i in range(len(gt_boxes)) if i != gt_idx]
        try:
            scr = compute_target_scr(
                image=img,
                box_xyxy=rec["gt_box"],
                target_mask=mask,
                bg_margin=bg_margin,
                guard_margin=guard_margin,
                other_boxes=other_boxes,
            )
            enriched_gt.append({**rec, "scr": float(scr)})
        except ValueError:
            continue

    enriched_fp: list[dict[str, Any]] = []
    for fp_rec in (per_fp_records or []):
        image_id = fp_rec["image_id"]
        loaded = _get_img_mask(image_id)
        if loaded is None:
            continue
        img, _ = loaded
        gt_boxes = frame_lookup[image_id]["gt_boxes"]
        try:
            scr = compute_target_scr(
                image=img,
                box_xyxy=fp_rec["pred_box"],
                target_mask=None,
                bg_margin=bg_margin,
                guard_margin=guard_margin,
                other_boxes=gt_boxes if len(gt_boxes) else None,
            )
            enriched_fp.append({**fp_rec, "scr": float(scr)})
        except ValueError:
            continue

    gt_summary = analyze_errors_by_scr(enriched_gt, bins=bins)
    fp_summary = analyze_false_alarms_by_scr(enriched_fp, total_frames=len(frame_records), bins=bins)
    return gt_summary, fp_summary


def evaluate_streamyolo_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    run_name: str,
    dataset_name: str,
    split_name: str = "test",
    meta: dict[str, Any] | None = None,
    conf_thre: float = 0.1,
    nms_thre: float = 0.45,
    sweep_threshold: bool = False,
    val_loader: DataLoader | None = None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLD_SWEEP,
    froc_thresholds: Sequence[float] = DEFAULT_FROC_THRESHOLDS,
    center_thresh: float = 3.0,
    iou_thresh: float = 0.1,
    nwd_thresh: float = 0.5,
    nwd_c: float = 6.0,
    run_scr: bool = True,
    run_benchmark: bool = True,
    img_size: tuple[int, int] = (512, 512),
    bench_warmup: int = 30,
    bench_iters: int = 200,
) -> dict[str, Any]:
    """Run full unified evaluation, optional threshold sweep, FROC, AP, SCR, and benchmark."""
    selected_threshold = float(conf_thre)
    sweep_info: dict[str, Any] | None = None

    if sweep_threshold:
        if val_loader is None:
            print("WARNING: --sweep-threshold requested without a non-empty val split; sweeping on test_loader.")
            sweep_loader = test_loader
        else:
            sweep_loader = val_loader
        min_thr = min(float(t) for t in thresholds)
        val_records = collect_streamyolo_predictions(
            model,
            sweep_loader,
            device=device,
            conf_thre=min(min_thr, 0.01),
            nms_thre=nms_thre,
            progress_desc="Val threshold sweep",
        )
        sweep_info = sweep_score_thresholds(
            val_records,
            thresholds=thresholds,
            criterion="center_distance",
            match_threshold=center_thresh,
            nwd_c=nwd_c,
        )
        selected_threshold = float(sweep_info["best_threshold"])

    # Single pass at low conf threshold enables exact AP and FROC without extra GPU inference.
    collect_min_thr = min(selected_threshold, min(float(t) for t in froc_thresholds), 0.01)
    test_records = collect_streamyolo_predictions(
        model,
        test_loader,
        device=device,
        conf_thre=collect_min_thr,
        nms_thre=nms_thre,
        progress_desc="Test eval + FROC",
    )
    criteria_res = evaluate_all_criteria(
        test_records,
        center_thresh=center_thresh,
        iou_thresh=iou_thresh,
        nwd_thresh=nwd_thresh,
        nwd_c=nwd_c,
        score_threshold=selected_threshold,
    )
    froc_curve = compute_froc_curve(
        test_records,
        thresholds=froc_thresholds,
        criterion="center_distance",
        match_threshold=center_thresh,
        nwd_c=nwd_c,
    )

    scr_summary: list[dict[str, Any]] = []
    scr_fp_summary: list[dict[str, Any]] = []
    if run_scr:
        scr_summary, scr_fp_summary = compute_scr_error_summary(
            test_records,
            criteria_res["center_distance"]["per_target_records"],
            criteria_res["center_distance"]["per_fp_records"],
        )

    compact_metrics = {
        name: {k: v for k, v in vals.items() if k not in ("per_target_records", "per_fp_records")}
        for name, vals in criteria_res.items()
    }

    bench_summary: dict[str, Any] = {}
    if run_benchmark:
        params_info = count_parameters(model)
        dummy_3ch = torch.zeros((1, 3, img_size[0], img_size[1]), device=device)
        on_pipe_wrapper = _StreamYOLOOnPipeWrapper(model, dummy_3ch).to(device)
        fps_info = measure_fps(on_pipe_wrapper, dummy_3ch, warmup=bench_warmup, iters=bench_iters)
        flops_info = measure_flops(on_pipe_wrapper, dummy_3ch)
        bench_summary = {
            "params_m": params_info["total_params_m"],
            "flops_g": flops_info.get("flops_g"),
            "macs_g": flops_info.get("macs_g"),
            "benchmark_mode": "on_pipe",
            **fps_info,
        }

    return {
        "run_name": run_name,
        "dataset": dataset_name,
        "split": split_name,
        "threshold": selected_threshold,
        "meta": {"model_family": "streamyolo", **(meta or {})},
        "metrics": compact_metrics,
        "threshold_sweep": sweep_info,
        "froc": froc_curve,
        "scr_analysis": scr_summary,
        "scr_false_alarms": scr_fp_summary,
        "benchmark": bench_summary,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate StreamYOLO-IRSTD model.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained checkpoint (.pt/.pth).")
    parser.add_argument("--manifest", type=Path, required=True, help="Split manifest JSON.")
    parser.add_argument("--image-root", type=Path, required=True, help="Image root directory.")
    parser.add_argument("--mask-root", type=Path, default=None, help="Optional separate mask root.")
    parser.add_argument("--split", type=str, default="test", help="Split name in manifest (e.g. test, test_hard, test_low_snr).")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="MIST")
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--loss", type=str, default=None, choices=("iou", "nwd", "hybrid_nwd_iou"))
    parser.add_argument("--nwd-c", type=float, default=None)
    parser.add_argument("--nwd-weight", type=float, default=None)
    parser.add_argument("--use-nwd-in-simota", type=str, default=None, choices=("true", "false"))
    parser.add_argument("--attention", type=str, default=None, choices=("none", "cbam", "coordatt", "simam"))
    parser.add_argument("--attention-locations", type=str, default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--conf-thre", type=float, default=0.1)
    parser.add_argument("--nms-thre", type=float, default=0.45)
    parser.add_argument("--sweep-threshold", action="store_true")
    parser.add_argument("--val-split", type=str, default="val")
    parser.add_argument("--skip-scr", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--bench-warmup", type=int, default=30)
    parser.add_argument("--bench-iters", type=int, default=200)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--log-csv", type=Path, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}

    backbone = args.backbone or cfg.get("backbone", "streamyolo_s")
    loss_type = args.loss or cfg.get("loss", "nwd")
    nwd_c = args.nwd_c if args.nwd_c is not None else float(cfg.get("nwd_c", 6.0))
    nwd_weight = args.nwd_weight if args.nwd_weight is not None else float(cfg.get("nwd_weight", 0.7))
    if args.use_nwd_in_simota is not None:
        use_nwd_in_simota = args.use_nwd_in_simota == "true"
    else:
        use_nwd_in_simota = bool(cfg.get("use_nwd_in_simota", loss_type != "iou"))
    attention = args.attention or cfg.get("attention", "none")
    if args.attention_locations is not None:
        att_locs = [s.strip() for s in args.attention_locations.split(",") if s.strip()]
    else:
        att_locs = list(cfg.get("attention_locations", []))
    img_sz = int(args.img_size or cfg.get("img_size", 512))
    run_name = args.run_name or cfg.get("run_name") or args.checkpoint.parent.name

    model = build_streamyolo(
        backbone_name=backbone,
        num_classes=1,
        loss_type=loss_type,
        nwd_c=nwd_c,
        nwd_weight=nwd_weight,
        use_nwd_in_simota=use_nwd_in_simota,
        attention=attention,
        attention_locations=att_locs,
    )
    load_pretrained_weights(model, args.checkpoint, map_location="cpu")
    model.to(device)

    test_ds = StreamYOLOIRSTDDataset(
        manifest_path=args.manifest,
        split=args.split,
        image_root=args.image_root,
        mask_root=args.mask_root,
        img_size=(img_sz, img_sz),
        augment=False,
        max_samples=args.max_samples,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=streamyolo_collate_fn,
    )

    val_loader = None
    if args.sweep_threshold and args.val_split != args.split:
        val_ds = StreamYOLOIRSTDDataset(
            manifest_path=args.manifest,
            split=args.val_split,
            image_root=args.image_root,
            mask_root=args.mask_root,
            img_size=(img_sz, img_sz),
            augment=False,
            max_samples=args.max_samples,
        )
        if len(val_ds) > 0:
            val_loader = DataLoader(
                val_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                collate_fn=streamyolo_collate_fn,
            )

    meta = {
        "backbone": backbone,
        "loss": loss_type,
        "nwd_c": nwd_c,
        "nwd_weight": nwd_weight if loss_type == "hybrid_nwd_iou" else None,
        "use_nwd_in_simota": use_nwd_in_simota,
        "attention": attention,
        "attention_locations": att_locs,
        "seed": cfg.get("seed", 42),
    }

    result = evaluate_streamyolo_model(
        model=model,
        test_loader=test_loader,
        device=device,
        run_name=run_name,
        dataset_name=args.dataset,
        split_name=args.split,
        meta=meta,
        conf_thre=args.conf_thre,
        nms_thre=args.nms_thre,
        sweep_threshold=args.sweep_threshold,
        val_loader=val_loader,
        nwd_c=nwd_c,
        run_scr=not args.skip_scr,
        run_benchmark=not args.skip_benchmark,
        img_size=(img_sz, img_sz),
        bench_warmup=args.bench_warmup,
        bench_iters=args.bench_iters,
    )

    save_run_result_json(result, args.output_json)
    if args.log_csv is not None:
        upsert_experiment_log(args.log_csv, build_log_row_from_result(result))

    cd = result["metrics"]["center_distance"]
    print(
        f"[{run_name} | {args.dataset}:{args.split}] thr={result['threshold']:.3f} "
        f"Pd={cd['Pd']:.4f} Fa/frame={cd['Fa_per_frame']:.4f} "
        f"F1={cd['f1']:.4f} AP={cd['AP']:.4f} center_dist={cd['mean_center_dist_px']}"
    )
    print(json.dumps(result["benchmark"], indent=2))


if __name__ == "__main__":
    main()
