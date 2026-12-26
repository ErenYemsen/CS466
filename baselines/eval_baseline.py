"""Unified evaluation, mask-threshold sweep, FROC, AP, SCR (miss + FP), and benchmark CLI for baselines."""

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

from baselines.adapters import load_basicirstd_model, load_mistnet_model
from baselines.dataset import (
    BaselineMultiFrameDataset,
    BaselineSingleFrameDataset,
    baseline_collate_fn,
)
from data.mask_to_bbox import mask_to_boxes
from eval.benchmark import count_parameters, measure_flops, measure_fps
from eval.metrics import (
    BoxDetectionEvaluator,
    DEFAULT_FROC_THRESHOLDS,
    DEFAULT_THRESHOLD_SWEEP,
    compute_box_ap,
    evaluate_all_criteria,
)
from eval.reporting import build_log_row_from_result, save_run_result_json, upsert_experiment_log
from eval.scr_analysis import analyze_errors_by_scr, analyze_false_alarms_by_scr, compute_target_scr


def _resize_prob_map_to_orig(prob_map: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    if prob_map.shape == (orig_h, orig_w):
        return prob_map
    return cv2.resize(prob_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


@torch.inference_mode()
def sweep_mask_thresholds_online(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    thresholds: Sequence[float] = DEFAULT_THRESHOLD_SWEEP,
    center_thresh: float = 3.0,
    nwd_c: float = 6.0,
    connectivity: int = 8,
    min_area: int = 1,
) -> dict[str, Any]:
    """Memory-safe single-pass validation sweep over mask probability thresholds."""
    model.eval()
    evaluators = {
        float(thr): BoxDetectionEvaluator(
            criterion="center_distance", threshold=center_thresh, nwd_c=nwd_c
        )
        for thr in thresholds
    }

    iterator = tqdm(loader, desc="Val threshold sweep", dynamic_ncols=True, leave=False) if tqdm is not None else loader
    for batch in iterator:
        inputs = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            probs = model(inputs)
        probs = probs.float().detach().cpu().numpy()  # (B, 1, H, W)
        for idx in range(probs.shape[0]):
            orig_h, orig_w = batch["orig_hw"][idx]
            prob_orig = _resize_prob_map_to_orig(probs[idx, 0], orig_h, orig_w)
            gt_boxes = batch["gt_boxes_orig"][idx]
            image_id = batch["image_id"][idx]

            for thr, ev in evaluators.items():
                pred_boxes, pred_scores = mask_to_boxes(
                    prob_orig,
                    threshold=thr,
                    connectivity=connectivity,
                    min_area=min_area,
                    return_format="xyxy",
                    return_scores=True,
                    score_mode="max",
                )
                ev.update(
                    image_id=image_id,
                    height=orig_h,
                    width=orig_w,
                    gt_boxes=gt_boxes,
                    pred_boxes=pred_boxes,
                    pred_scores=pred_scores,
                )

    sweep_rows = [{"mask_threshold": thr, **ev.compute()} for thr, ev in evaluators.items()]
    best = max(sweep_rows, key=lambda r: (r["f1"], r["Pd"], -r["Fa_per_frame"]))
    return {
        "best_threshold": float(best["mask_threshold"]),
        "best_metrics": best,
        "sweep": sweep_rows,
    }


@torch.inference_mode()
def collect_baseline_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    mask_threshold: float = 0.1,
    connectivity: int = 8,
    min_area: int = 1,
    progress_desc: str | None = None,
) -> list[dict[str, Any]]:
    """Run mask inference and convert probability maps to boxes via ``mask_to_boxes``."""
    model.eval()
    frame_records: list[dict[str, Any]] = []

    iterator = (
        tqdm(loader, desc=progress_desc, dynamic_ncols=True, leave=False)
        if (progress_desc is not None and tqdm is not None)
        else loader
    )
    for batch in iterator:
        inputs = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            probs = model(inputs)
        probs = probs.float().detach().cpu().numpy()
        for idx in range(probs.shape[0]):
            orig_h, orig_w = batch["orig_hw"][idx]
            prob_orig = _resize_prob_map_to_orig(probs[idx, 0], orig_h, orig_w)
            pred_boxes, pred_scores = mask_to_boxes(
                prob_orig,
                threshold=mask_threshold,
                connectivity=connectivity,
                min_area=min_area,
                return_format="xyxy",
                return_scores=True,
                score_mode="max",
            )
            frame_records.append({
                "image_id": batch["image_id"][idx],
                "height": int(orig_h),
                "width": int(orig_w),
                "gt_boxes": batch["gt_boxes_orig"][idx],
                "pred_boxes": pred_boxes,
                "pred_scores": pred_scores,
                "curr_path": batch["curr_path"][idx],
                "mask_path": batch["mask_path"][idx],
            })
    return frame_records


@torch.inference_mode()
def _collect_test_predictions_and_froc(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    selected_threshold: float,
    froc_thresholds: Sequence[float],
    center_thresh: float = 3.0,
    nwd_c: float = 6.0,
    connectivity: int = 8,
    min_area: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Single-pass memory-safe inference producing selected-threshold boxes, low-thr AP boxes, and FROC."""
    model.eval()
    selected_records: list[dict[str, Any]] = []
    ap_records: list[dict[str, Any]] = []
    ap_thr = min(0.01, float(selected_threshold))
    froc_thrs = sorted({float(t) for t in froc_thresholds if float(t) > 0.0})
    if float(selected_threshold) not in froc_thrs:
        froc_thrs.append(float(selected_threshold))
        froc_thrs.sort()

    froc_evals = {
        thr: BoxDetectionEvaluator(criterion="center_distance", threshold=center_thresh, nwd_c=nwd_c)
        for thr in froc_thrs
    }

    iterator = tqdm(loader, desc="Test eval + FROC", dynamic_ncols=True, leave=False) if tqdm is not None else loader
    for batch in iterator:
        inputs = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            probs = model(inputs)
        probs = probs.float().detach().cpu().numpy()

        for idx in range(probs.shape[0]):
            orig_h, orig_w = batch["orig_hw"][idx]
            prob_orig = _resize_prob_map_to_orig(probs[idx, 0], orig_h, orig_w)
            gt_boxes = batch["gt_boxes_orig"][idx]
            image_id = batch["image_id"][idx]

            thr_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
            for thr in froc_thrs:
                boxes, scores = mask_to_boxes(
                    prob_orig,
                    threshold=thr,
                    connectivity=connectivity,
                    min_area=min_area,
                    return_format="xyxy",
                    return_scores=True,
                    score_mode="max",
                )
                thr_cache[thr] = (boxes, scores)
                froc_evals[thr].update(
                    image_id=image_id,
                    height=orig_h,
                    width=orig_w,
                    gt_boxes=gt_boxes,
                    pred_boxes=boxes,
                    pred_scores=scores,
                )

            sel_boxes, sel_scores = thr_cache[float(selected_threshold)]
            selected_records.append({
                "image_id": image_id,
                "height": int(orig_h),
                "width": int(orig_w),
                "gt_boxes": gt_boxes,
                "pred_boxes": sel_boxes,
                "pred_scores": sel_scores,
                "curr_path": batch["curr_path"][idx],
                "mask_path": batch["mask_path"][idx],
            })

            if ap_thr in thr_cache:
                ap_boxes, ap_scores = thr_cache[ap_thr]
            else:
                ap_boxes, ap_scores = mask_to_boxes(
                    prob_orig,
                    threshold=ap_thr,
                    connectivity=connectivity,
                    min_area=min_area,
                    return_format="xyxy",
                    return_scores=True,
                    score_mode="max",
                )
            ap_records.append({
                "image_id": image_id,
                "height": int(orig_h),
                "width": int(orig_w),
                "gt_boxes": gt_boxes,
                "pred_boxes": ap_boxes,
                "pred_scores": ap_scores,
            })

    froc_points = []
    for thr, ev in froc_evals.items():
        m = ev.compute()
        froc_points.append({
            "threshold": float(thr),
            "Pd": float(m["Pd"]),
            "Fa_per_frame": float(m["Fa_per_frame"]),
            "Fa_pixel_rate": float(m["Fa_pixel_rate"]),
            "precision": float(m["precision"]),
            "f1": float(m["f1"]),
        })
    froc_points.sort(key=lambda r: (r["Fa_per_frame"], r["Pd"]))
    return selected_records, ap_records, froc_points


def _compute_scr_summary(
    frame_records: Sequence[dict[str, Any]],
    per_target_records: Sequence[dict[str, Any]],
    per_fp_records: Sequence[dict[str, Any]] | None = None,
    bins: Sequence[float] = (0.0, 2.0, 5.0, 10.0, float("inf")),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    frame_lookup = {rec["image_id"]: rec for rec in frame_records}
    cache: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}

    def _get_img_mask(image_id: str) -> tuple[np.ndarray, np.ndarray | None] | None:
        if image_id in cache:
            return cache[image_id]
        frame = frame_lookup.get(image_id)
        if frame is None:
            return None
        img = cv2.imread(frame["curr_path"], cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(frame["mask_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        cache[image_id] = (img, mask)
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
                other_boxes=gt_boxes if len(gt_boxes) else None,
            )
            enriched_fp.append({**fp_rec, "scr": float(scr)})
        except ValueError:
            continue

    gt_summary = analyze_errors_by_scr(enriched_gt, bins=bins)
    fp_summary = analyze_false_alarms_by_scr(enriched_fp, total_frames=len(frame_records), bins=bins)
    return gt_summary, fp_summary


def evaluate_baseline_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    run_name: str,
    dataset_name: str,
    model_name: str,
    split_name: str = "test",
    meta: dict[str, Any] | None = None,
    mask_threshold: float = 0.1,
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
    dummy_input_shape: tuple[int, ...] = (1, 1, 512, 512),
    bench_warmup: int = 30,
    bench_iters: int = 200,
) -> dict[str, Any]:
    """Evaluate a baseline mask model under the exact same box-level protocol as StreamYOLO."""
    selected_threshold = float(mask_threshold)
    sweep_info: dict[str, Any] | None = None

    if sweep_threshold:
        if val_loader is None:
            print("WARNING: --sweep-threshold requested without a non-empty val split; sweeping on test_loader.")
            sweep_loader = test_loader
        else:
            sweep_loader = val_loader
        sweep_info = sweep_mask_thresholds_online(
            model=model,
            loader=sweep_loader,
            device=device,
            thresholds=thresholds,
            center_thresh=center_thresh,
            nwd_c=nwd_c,
        )
        selected_threshold = float(sweep_info["best_threshold"])

    test_records, ap_records, froc_curve = _collect_test_predictions_and_froc(
        model=model,
        loader=test_loader,
        device=device,
        selected_threshold=selected_threshold,
        froc_thresholds=froc_thresholds,
        center_thresh=center_thresh,
        nwd_c=nwd_c,
    )
    criteria_res = evaluate_all_criteria(
        test_records,
        center_thresh=center_thresh,
        iou_thresh=iou_thresh,
        nwd_thresh=nwd_thresh,
        nwd_c=nwd_c,
        score_threshold=None,
    )
    # Replace AP with full low-threshold recall curve AP
    criteria_res["center_distance"]["AP"] = compute_box_ap(
        ap_records, criterion="center_distance", threshold=center_thresh, nwd_c=nwd_c
    )
    criteria_res["low_iou"]["AP"] = compute_box_ap(
        ap_records, criterion="iou", threshold=iou_thresh, nwd_c=nwd_c
    )
    criteria_res["nwd"]["AP"] = compute_box_ap(
        ap_records, criterion="nwd", threshold=nwd_thresh, nwd_c=nwd_c
    )

    scr_summary: list[dict[str, Any]] = []
    scr_fp_summary: list[dict[str, Any]] = []
    if run_scr:
        scr_summary, scr_fp_summary = _compute_scr_summary(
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
        dummy = torch.zeros(dummy_input_shape, device=device)
        fps_info = measure_fps(model, dummy, warmup=bench_warmup, iters=bench_iters)
        flops_info = measure_flops(model, dummy)
        bench_summary = {
            "params_m": params_info["total_params_m"],
            "flops_g": flops_info.get("flops_g"),
            "macs_g": flops_info.get("macs_g"),
            **fps_info,
        }

    return {
        "run_name": run_name,
        "dataset": dataset_name,
        "split": split_name,
        "threshold": selected_threshold,
        "meta": {"model_family": "baseline", "backbone": model_name, **(meta or {})},
        "metrics": compact_metrics,
        "threshold_sweep": sweep_info,
        "froc": froc_curve,
        "scr_analysis": scr_summary,
        "scr_false_alarms": scr_fp_summary,
        "benchmark": bench_summary,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DNA-Net, ISTDU-Net, or MISTNet.")
    parser.add_argument("--model", type=str, required=True, choices=("dna_net", "istdu_net", "mist_net", "mock_single", "mock_multi"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, default=None)
    parser.add_argument("--basicirstd-dir", type=Path, default=Path("/content/third_party/BasicIRSTD"))
    parser.add_argument("--mist-dir", type=Path, default=Path("/content/third_party/MIST"))
    parser.add_argument("--model-class", type=str, default=None)
    parser.add_argument("--input-layout", type=str, default="BTCHW", choices=("BTCHW", "BCTHW", "BTHW"))
    parser.add_argument("--in-channels", type=int, default=1)
    parser.add_argument("--outputs-are-probs", type=str, default=None, choices=("true", "false"))
    parser.add_argument("--clip-len", type=int, default=5)
    parser.add_argument("--split", type=str, default="test", help="Split name in manifest (e.g. test, test_hard, test_low_snr).")
    parser.add_argument("--val-split", type=str, default="val")
    parser.add_argument("--dataset", type=str, default="MIST")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--sweep-threshold", action="store_true")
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

    img_sz = int(args.img_size or cfg.get("img_size", 512))
    clip_len = int(cfg.get("clip_len", args.clip_len))
    run_name = args.run_name or cfg.get("run_name") or f"{args.model}_{args.dataset.lower()}"

    is_multi = args.model in ("mist_net", "mock_multi")
    if is_multi:
        if args.outputs_are_probs is not None:
            outputs_are_probs = args.outputs_are_probs == "true"
        else:
            outputs_are_probs = bool(cfg.get("outputs_are_probs", False))
        model = load_mistnet_model(
            mist_dir=args.mist_dir,
            clip_len=clip_len,
            input_layout=cfg.get("input_layout", args.input_layout),
            in_channels=int(cfg.get("in_channels", args.in_channels)),
            outputs_are_probs=outputs_are_probs,
            model_class=cfg.get("model_class", args.model_class),
            use_mock=(args.model == "mock_multi"),
        )
        dummy_shape: tuple[int, ...] = (1, clip_len, 1, img_sz, img_sz)
    else:
        model = load_basicirstd_model(
            model_name="mock" if args.model == "mock_single" else args.model,
            basicirstd_dir=args.basicirstd_dir,
            mode="test",
            model_class=cfg.get("model_class", args.model_class),
        )
        dummy_shape = (1, 1, img_sz, img_sz)

    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=False)
    model.to(device)

    ds_cls = BaselineMultiFrameDataset if is_multi else BaselineSingleFrameDataset
    ds_kwargs: dict[str, Any] = {
        "manifest_path": args.manifest,
        "image_root": args.image_root,
        "mask_root": args.mask_root,
        "img_size": (img_sz, img_sz),
        "augment": False,
        "max_samples": args.max_samples,
    }
    if is_multi:
        ds_kwargs["clip_len"] = clip_len

    test_ds = ds_cls(split=args.split, **ds_kwargs)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=baseline_collate_fn,
    )

    val_loader = None
    if args.sweep_threshold and args.val_split != args.split:
        val_ds = ds_cls(split=args.val_split, **ds_kwargs)
        if len(val_ds) > 0:
            val_loader = DataLoader(
                val_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                collate_fn=baseline_collate_fn,
            )

    extra_meta: dict[str, Any] = {"loss": "soft_iou_bce", "seed": cfg.get("seed", 42)}
    if hasattr(model, "natten_backend"):
        extra_meta["natten_backend"] = getattr(model, "natten_backend")

    result = evaluate_baseline_model(
        model=model,
        test_loader=test_loader,
        device=device,
        run_name=run_name,
        dataset_name=args.dataset,
        model_name=args.model,
        split_name=args.split,
        meta=extra_meta,
        mask_threshold=args.threshold,
        sweep_threshold=args.sweep_threshold,
        val_loader=val_loader,
        run_scr=not args.skip_scr,
        run_benchmark=not args.skip_benchmark,
        dummy_input_shape=dummy_shape,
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
