"""Qualitative side-by-side comparison grid (GT vs StreamYOLO vs Baselines) with target zoom insets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence
import cv2
import numpy as np
import torch

from baselines.adapters import load_basicirstd_model, load_mistnet_model
from baselines.dataset import BaselineMultiFrameDataset, BaselineSingleFrameDataset
from data.mask_to_bbox import mask_to_boxes
from data.splits import get_sequence_frames_and_masks, load_split_manifest
from eval.scr_analysis import compute_target_scr
from streamyolo.dataset import StreamYOLOIRSTDDataset
from streamyolo.model import build_streamyolo, load_pretrained_weights, postprocess_detections


def parse_model_spec(spec: str) -> dict[str, Any]:
    """Parse ``Label=kind:checkpoint_path[:threshold]`` model specification."""
    if "=" not in spec or ":" not in spec.split("=", 1)[1]:
        raise ValueError(
            f"Invalid --model-spec '{spec}'. Expected 'Label=kind:checkpoint_path[:threshold]' "
            f"(kind in streamyolo, dna_net, istdu_net, mist_net, mock_single, mock_multi)."
        )
    label, rhs = spec.split("=", 1)
    kind, rest = rhs.split(":", 1)
    # Handle optional trailing :threshold while preserving Windows drive letters (C:\...)
    threshold: float | None = None
    parts = rest.rsplit(":", 1)
    if len(parts) == 2:
        try:
            threshold = float(parts[1])
            ckpt_str = parts[0]
        except ValueError:
            ckpt_str = rest
    else:
        ckpt_str = rest
    return {
        "label": label.strip(),
        "kind": kind.strip().lower(),
        "checkpoint": Path(ckpt_str.strip()),
        "threshold": threshold,
    }


def select_sample_indices(
    manifest_path: str | Path,
    split: str,
    image_root: str | Path,
    mask_root: str | Path | None = None,
    num_samples: int = 4,
    mode: str = "low_scr",
    scan_limit: int = 400,
) -> list[int]:
    """Choose representative frame indices (either lowest-SCR targets or evenly spaced)."""
    manifest = load_split_manifest(manifest_path)
    img_root = Path(image_root)
    msk_root = Path(mask_root) if mask_root is not None else img_root

    flat_items: list[tuple[int, Path, Path]] = []
    idx = 0
    for seq in manifest["splits"][split]:
        frames, masks = get_sequence_frames_and_masks(manifest, seq)
        for f_rel, m_rel in zip(frames, masks):
            flat_items.append((idx, img_root / f_rel, msk_root / m_rel))
            idx += 1

    if not flat_items:
        return []
    n = min(int(num_samples), len(flat_items))
    if mode == "uniform" or len(flat_items) <= n:
        return [int(i) for i in np.linspace(0, len(flat_items) - 1, n, dtype=int)]

    # Subsample candidates evenly up to scan_limit and pick lowest-SCR frames that contain a target.
    cand_indices = (
        [int(i) for i in np.linspace(0, len(flat_items) - 1, scan_limit, dtype=int)]
        if len(flat_items) > scan_limit
        else list(range(len(flat_items)))
    )
    scored: list[tuple[float, int]] = []
    for ci in cand_indices:
        orig_idx, img_p, msk_p = flat_items[ci]
        img = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(str(msk_p), cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None:
            continue
        norm_msk = msk.astype(np.float32) / (255.0 if msk.max() > 1 else 1.0)
        boxes = mask_to_boxes(norm_msk, threshold=0.5, return_format="xyxy")
        if len(boxes) == 0:
            continue
        try:
            min_scr = min(compute_target_scr(img, b, target_mask=msk) for b in boxes)
            scored.append((float(min_scr), orig_idx))
        except ValueError:
            continue

    if not scored:
        return [int(i) for i in np.linspace(0, len(flat_items) - 1, n, dtype=int)]
    scored.sort(key=lambda item: item[0])
    return [orig_idx for _, orig_idx in scored[:n]]


@torch.inference_mode()
def _predict_indices_for_spec(
    spec: dict[str, Any],
    indices: Sequence[int],
    manifest_path: Path,
    split: str,
    image_root: Path,
    mask_root: Path | None,
    device: torch.device,
    basicirstd_dir: Path,
    mist_dir: Path,
    default_img_size: int = 512,
    default_threshold: float = 0.5,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    kind = spec["kind"]
    ckpt_path: Path = spec["checkpoint"]
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    img_sz = int(cfg.get("img_size", default_img_size))
    thr = float(spec["threshold"]) if spec["threshold"] is not None else float(default_threshold)
    preds: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    if kind == "streamyolo":
        model = build_streamyolo(
            backbone_name=cfg.get("backbone", "streamyolo_s"),
            num_classes=1,
            loss_type=cfg.get("loss", "nwd"),
            nwd_c=float(cfg.get("nwd_c", 6.0)),
            nwd_weight=float(cfg.get("nwd_weight", 0.7)),
            use_nwd_in_simota=bool(cfg.get("use_nwd_in_simota", True)),
            attention=cfg.get("attention", "none"),
            attention_locations=list(cfg.get("attention_locations", [])),
        )
        load_pretrained_weights(model, ckpt_path, map_location="cpu")
        model.to(device).eval()
        ds = StreamYOLOIRSTDDataset(
            manifest_path=manifest_path,
            split=split,
            image_root=image_root,
            mask_root=mask_root,
            img_size=(img_sz, img_sz),
            augment=False,
        )
        for idx in indices:
            sample = ds[idx]
            inp = sample["inputs"].unsqueeze(0).to(device)
            raw = model(inp, mode="off_pipe")
            boxes_t, scores_t = postprocess_detections(raw.float(), num_classes=1, conf_thre=thr)[0]
            boxes_np = boxes_t.cpu().numpy().astype(np.float32)
            scores_np = scores_t.cpu().numpy().astype(np.float32)
            if len(boxes_np):
                orig_h, orig_w = sample["orig_hw"]
                boxes_np = boxes_np / max(float(sample["scale"]), 1e-8)
                boxes_np[:, [0, 2]] = np.clip(boxes_np[:, [0, 2]], 0.0, float(orig_w))
                boxes_np[:, [1, 3]] = np.clip(boxes_np[:, [1, 3]], 0.0, float(orig_h))
            preds[idx] = (boxes_np, scores_np)
        return preds

    is_multi = kind in ("mist_net", "mock_multi")
    clip_len = int(cfg.get("clip_len", 5))
    if is_multi:
        model = load_mistnet_model(
            mist_dir=mist_dir,
            clip_len=clip_len,
            input_layout=cfg.get("input_layout", "BTCHW"),
            in_channels=int(cfg.get("in_channels", 1)),
            outputs_are_probs=bool(cfg.get("outputs_are_probs", False)),
            model_class=cfg.get("model_class"),
            use_mock=(kind == "mock_multi"),
        )
        ds = BaselineMultiFrameDataset(
            manifest_path=manifest_path,
            split=split,
            image_root=image_root,
            mask_root=mask_root,
            clip_len=clip_len,
            img_size=(img_sz, img_sz),
            augment=False,
        )
    else:
        model = load_basicirstd_model(
            model_name="mock" if kind == "mock_single" else kind,
            basicirstd_dir=basicirstd_dir,
            mode="test",
            model_class=cfg.get("model_class"),
        )
        ds = BaselineSingleFrameDataset(
            manifest_path=manifest_path,
            split=split,
            image_root=image_root,
            mask_root=mask_root,
            img_size=(img_sz, img_sz),
            augment=False,
        )

    state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    for idx in indices:
        sample = ds[idx]
        inp = sample["image"].unsqueeze(0).to(device)
        prob = model(inp).float().cpu().numpy()[0, 0]
        orig_h, orig_w = sample["orig_hw"]
        if prob.shape != (orig_h, orig_w):
            prob = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        boxes_np, scores_np = mask_to_boxes(
            prob, threshold=thr, connectivity=8, min_area=1, return_format="xyxy", return_scores=True
        )
        preds[idx] = (boxes_np, scores_np)
    return preds


def render_qualitative_grid(
    manifest_path: str | Path,
    split: str,
    image_root: str | Path,
    model_specs: Sequence[dict[str, Any]],
    output_path: str | Path,
    mask_root: str | Path | None = None,
    num_samples: int = 4,
    select_mode: str = "low_scr",
    basicirstd_dir: str | Path = "/content/third_party/BasicIRSTD",
    mist_dir: str | Path = "/content/third_party/MIST",
    default_img_size: int = 512,
    default_threshold: float = 0.5,
    device_str: str | None = None,
) -> Path:
    """Render a side-by-side qualitative detection grid with zoomed target insets."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    m_path = Path(manifest_path)
    img_root = Path(image_root)
    msk_root = Path(mask_root) if mask_root is not None else img_root

    indices = select_sample_indices(
        manifest_path=m_path,
        split=split,
        image_root=img_root,
        mask_root=msk_root,
        num_samples=num_samples,
        mode=select_mode,
    )
    if not indices:
        raise ValueError(f"No frames found in split '{split}' of {manifest_path}")

    ref_ds = BaselineSingleFrameDataset(
        manifest_path=m_path,
        split=split,
        image_root=img_root,
        mask_root=msk_root,
        img_size=None,
        augment=False,
    )

    per_model_preds: list[tuple[str, dict[int, tuple[np.ndarray, np.ndarray]]]] = []
    for spec in model_specs:
        preds = _predict_indices_for_spec(
            spec=spec,
            indices=indices,
            manifest_path=m_path,
            split=split,
            image_root=img_root,
            mask_root=msk_root,
            device=device,
            basicirstd_dir=Path(basicirstd_dir),
            mist_dir=Path(mist_dir),
            default_img_size=default_img_size,
            default_threshold=default_threshold,
        )
        per_model_preds.append((spec["label"], preds))

    n_rows = len(indices)
    n_cols = 1 + len(per_model_preds)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.8 * n_cols, 3.6 * n_rows), squeeze=False)

    for r_idx, frame_idx in enumerate(indices):
        sample = ref_ds[frame_idx]
        img = cv2.imread(sample["curr_path"], cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(sample["mask_path"], cv2.IMREAD_GRAYSCALE)
        gt_boxes = sample["gt_boxes_orig"]
        scr_str = ""
        if img is not None and len(gt_boxes):
            try:
                scrs = [compute_target_scr(img, b, target_mask=msk) for b in gt_boxes]
                scr_str = f" | SCR={min(scrs):.2f}"
            except ValueError:
                pass

        for c_idx in range(n_cols):
            ax = axes[r_idx][c_idx]
            ax.imshow(img, cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])

            # Always draw GT boxes in green (slightly expanded visually for visibility of 1-3 px targets)
            for gb in gt_boxes:
                gx1, gy1, gx2, gy2 = [float(v) for v in gb]
                pad = 3.0
                ax.add_patch(
                    patches.Rectangle(
                        (gx1 - pad, gy1 - pad),
                        (gx2 - gx1) + 2 * pad,
                        (gy2 - gy1) + 2 * pad,
                        linewidth=1.4,
                        edgecolor="lime",
                        facecolor="none",
                    )
                )

            if c_idx == 0:
                if r_idx == 0:
                    ax.set_title("Ground Truth (Green)", fontsize=10)
                ax.set_ylabel(f"{sample['image_id']}{scr_str}", fontsize=8)
            else:
                label, pred_map = per_model_preds[c_idx - 1]
                if r_idx == 0:
                    ax.set_title(label, fontsize=10)
                p_boxes, p_scores = pred_map[frame_idx]
                for pb, sc in zip(p_boxes, p_scores):
                    px1, py1, px2, py2 = [float(v) for v in pb]
                    pad = 2.0
                    ax.add_patch(
                        patches.Rectangle(
                            (px1 - pad, py1 - pad),
                            (px2 - px1) + 2 * pad,
                            (py2 - py1) + 2 * pad,
                            linewidth=1.2,
                            edgecolor="red",
                            facecolor="none",
                            linestyle="--",
                        )
                    )
                    ax.text(
                        px1,
                        max(0.0, py1 - 4.0),
                        f"{float(sc):.2f}",
                        color="yellow",
                        fontsize=6,
                    )

    fig.suptitle(f"Qualitative Comparison ({split}) — Green: GT | Red Dashed: Predictions", fontsize=11)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render qualitative GT vs model prediction grid.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, default=None)
    parser.add_argument(
        "--model-spec",
        action="append",
        required=True,
        help="Repeatable 'Label=kind:checkpoint_path[:threshold]' (kind: streamyolo|dna_net|istdu_net|mist_net).",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output PNG path (e.g. final_comparison/qualitative_grid.png).")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--select", type=str, default="low_scr", choices=("low_scr", "uniform"))
    parser.add_argument("--basicirstd-dir", type=Path, default=Path("/content/third_party/BasicIRSTD"))
    parser.add_argument("--mist-dir", type=Path, default=Path("/content/third_party/MIST"))
    parser.add_argument("--img-size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    specs = [parse_model_spec(s) for s in args.model_spec]
    out = render_qualitative_grid(
        manifest_path=args.manifest,
        split=args.split,
        image_root=args.image_root,
        mask_root=args.mask_root,
        model_specs=specs,
        output_path=args.output,
        num_samples=args.num_samples,
        select_mode=args.select,
        basicirstd_dir=args.basicirstd_dir,
        mist_dir=args.mist_dir,
        default_img_size=args.img_size,
        default_threshold=args.threshold,
    )
    print(f"Saved qualitative grid to {out}")


if __name__ == "__main__":
    main()
