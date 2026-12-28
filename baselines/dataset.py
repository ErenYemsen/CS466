"""Shared single-frame and multi-frame PyTorch Datasets for IRSTD baselines.

Reads the exact same ``splits/*.json`` manifests (with ``frames`` and ``masks``)
as StreamYOLO so DNA-Net, ISTDU-Net, MISTNet, and StreamYOLO are evaluated on
identical train/val/test sequences with zero data leakage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from data.mask_to_bbox import mask_to_boxes
from data.splits import get_sequence_frames_and_masks, load_split_manifest


def baseline_worker_init_fn(worker_id: int) -> None:
    """Disable OpenCV internal threading per DataLoader worker and seed worker RNG."""
    cv2.setNumThreads(0)
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    info = get_worker_info()
    if info is not None and hasattr(info.dataset, "rng"):
        info.dataset.rng = np.random.default_rng(info.seed)


def _read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def _normalize_mask_float(mask: np.ndarray) -> np.ndarray:
    """Normalize both ``{0, 255}`` and ``{0, 1}`` binary masks into ``[0.0, 1.0]``."""
    arr = mask.astype(np.float32)
    return arr / 255.0 if arr.max() > 1.0 else arr


def _resize_image_and_mask(
    img: np.ndarray,
    mask: np.ndarray,
    img_size: tuple[int, int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    if img_size is None:
        return img, mask
    target_h, target_w = int(img_size[0]), int(img_size[1])
    h, w = img.shape[:2]
    if (h, w) == (target_h, target_w):
        return img, mask
    img_r = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    # When downscaling, INTER_AREA > 0 preserves 1-px targets that INTER_NEAREST can drop.
    if target_h < h or target_w < w:
        mask_bin = (mask > 0).astype(np.uint8) * 255
        mask_r = (cv2.resize(mask_bin, (target_w, target_h), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
    else:
        mask_r = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    return img_r, mask_r


def _augment_frames_and_mask(
    frames: list[np.ndarray],
    mask: np.ndarray,
    rng: np.random.Generator,
    hflip_prob: float = 0.5,
    vflip_prob: float = 0.5,
    jitter_prob: float = 0.5,
) -> tuple[list[np.ndarray], np.ndarray]:
    out_frames = frames
    out_mask = mask
    if rng.random() < hflip_prob:
        out_frames = [np.ascontiguousarray(f[:, ::-1]) for f in out_frames]
        out_mask = np.ascontiguousarray(out_mask[:, ::-1])
    if rng.random() < vflip_prob:
        out_frames = [np.ascontiguousarray(f[::-1, :]) for f in out_frames]
        out_mask = np.ascontiguousarray(out_mask[::-1, :])
    if rng.random() < jitter_prob:
        alpha = float(rng.uniform(0.9, 1.1))
        beta = float(rng.uniform(-10.0, 10.0))
        out_frames = [
            np.clip(f.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
            for f in out_frames
        ]
    return out_frames, out_mask


class BaselineSingleFrameDataset(Dataset):
    """Single-frame dataset for DNA-Net and ISTDU-Net."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        image_root: str | Path,
        mask_root: str | Path | None = None,
        img_size: tuple[int, int] | None = (512, 512),
        augment: bool = False,
        max_samples: int | None = None,
        frame_stride: int = 1,
        compute_gt_boxes: bool = True,
        seed: int = 42,
    ) -> None:
        manifest = load_split_manifest(manifest_path)
        if split not in manifest["splits"]:
            raise KeyError(f"Split '{split}' not found in {manifest_path}")
        if frame_stride < 1:
            raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")

        self.image_root = Path(image_root)
        self.mask_root = Path(mask_root) if mask_root is not None else self.image_root
        self.img_size = (int(img_size[0]), int(img_size[1])) if img_size is not None else None
        self.augment = bool(augment)
        self.frame_stride = int(frame_stride)
        self.compute_gt_boxes = bool(compute_gt_boxes)
        self.rng = np.random.default_rng(seed)

        self.samples: list[tuple[str, str, str, int]] = []
        for seq in manifest["splits"][split]:
            frames, masks = get_sequence_frames_and_masks(manifest, seq)
            for idx in range(0, len(frames), self.frame_stride):
                self.samples.append((seq, frames[idx], masks[idx], idx))

        if max_samples is not None and max_samples > 0:
            self.samples = self.samples[: int(max_samples)]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        seq, img_rel, mask_rel, frame_idx = self.samples[index]
        img_path = self.image_root / img_rel
        mask_path = self.mask_root / mask_rel

        img_orig = _read_gray(img_path)
        mask_orig = _read_gray(mask_path)
        orig_h, orig_w = img_orig.shape[:2]

        if self.compute_gt_boxes:
            gt_boxes_orig = mask_to_boxes(
                _normalize_mask_float(mask_orig),
                threshold=0.5,
                connectivity=8,
                min_area=1,
                return_format="xyxy",
            )
        else:
            gt_boxes_orig = np.zeros((0, 4), dtype=np.float32)

        img_proc, mask_proc = _resize_image_and_mask(img_orig, mask_orig, self.img_size)
        if self.augment:
            [img_proc], mask_proc = _augment_frames_and_mask([img_proc], mask_proc, rng=self.rng)

        img_t = torch.from_numpy(img_proc.astype(np.float32) / 255.0).unsqueeze(0)
        mask_t = torch.from_numpy((_normalize_mask_float(mask_proc) >= 0.5).astype(np.float32)).unsqueeze(0)

        return {
            "image": img_t,
            "mask": mask_t,
            "image_id": f"{seq}/{Path(img_rel).name}",
            "orig_hw": (orig_h, orig_w),
            "gt_boxes_orig": gt_boxes_orig.astype(np.float32),
            "curr_path": img_path.as_posix(),
            "mask_path": mask_path.as_posix(),
            "frame_idx": frame_idx,
        }


class BaselineMultiFrameDataset(Dataset):
    """Multi-frame clip dataset for MISTNet (never crosses sequence boundaries).

    For frame index ``t`` inside a sequence, constructs a causal clip
    ``[f_{t-(T-1)}, ..., f_t]`` (clamping indices ``< 0`` to ``f_0``) paired with
    the mask of the current frame ``t``.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        image_root: str | Path,
        mask_root: str | Path | None = None,
        clip_len: int = 5,
        img_size: tuple[int, int] | None = (512, 512),
        augment: bool = False,
        max_samples: int | None = None,
        frame_stride: int = 1,
        compute_gt_boxes: bool = True,
        seed: int = 42,
    ) -> None:
        manifest = load_split_manifest(manifest_path)
        if split not in manifest["splits"]:
            raise KeyError(f"Split '{split}' not found in {manifest_path}")
        if clip_len < 1:
            raise ValueError(f"clip_len must be >= 1, got {clip_len}")
        if frame_stride < 1:
            raise ValueError(f"frame_stride must be >= 1, got {frame_stride}")

        self.image_root = Path(image_root)
        self.mask_root = Path(mask_root) if mask_root is not None else self.image_root
        self.clip_len = int(clip_len)
        self.img_size = (int(img_size[0]), int(img_size[1])) if img_size is not None else None
        self.augment = bool(augment)
        self.frame_stride = int(frame_stride)
        self.compute_gt_boxes = bool(compute_gt_boxes)
        self.rng = np.random.default_rng(seed)

        self.samples: list[tuple[str, list[str], str, int]] = []
        for seq in manifest["splits"][split]:
            frames, masks = get_sequence_frames_and_masks(manifest, seq)
            for t in range(0, len(frames), self.frame_stride):
                clip_rels = [frames[max(0, t - (self.clip_len - 1 - k))] for k in range(self.clip_len)]
                self.samples.append((seq, clip_rels, masks[t], t))

        if max_samples is not None and max_samples > 0:
            self.samples = self.samples[: int(max_samples)]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        seq, clip_rels, mask_rel, frame_idx = self.samples[index]
        curr_path = self.image_root / clip_rels[-1]
        mask_path = self.mask_root / mask_rel

        clip_imgs = [_read_gray(self.image_root / rel) for rel in clip_rels]
        mask_orig = _read_gray(mask_path)
        orig_h, orig_w = clip_imgs[-1].shape[:2]

        if self.compute_gt_boxes:
            gt_boxes_orig = mask_to_boxes(
                _normalize_mask_float(mask_orig),
                threshold=0.5,
                connectivity=8,
                min_area=1,
                return_format="xyxy",
            )
        else:
            gt_boxes_orig = np.zeros((0, 4), dtype=np.float32)

        resized_clip: list[np.ndarray] = []
        mask_proc = mask_orig
        for i, f_img in enumerate(clip_imgs):
            if i == len(clip_imgs) - 1:
                f_r, mask_proc = _resize_image_and_mask(f_img, mask_orig, self.img_size)
            else:
                f_r, _ = _resize_image_and_mask(f_img, mask_orig, self.img_size)
            resized_clip.append(f_r)

        if self.augment:
            resized_clip, mask_proc = _augment_frames_and_mask(resized_clip, mask_proc, rng=self.rng)

        # Shape: (T, 1, H, W)
        clip_arr = np.stack([f.astype(np.float32) / 255.0 for f in resized_clip], axis=0)[:, None, :, :]
        clip_t = torch.from_numpy(np.ascontiguousarray(clip_arr))
        mask_t = torch.from_numpy((_normalize_mask_float(mask_proc) >= 0.5).astype(np.float32)).unsqueeze(0)

        return {
            "image": clip_t,
            "mask": mask_t,
            "image_id": f"{seq}/{Path(clip_rels[-1]).name}",
            "orig_hw": (orig_h, orig_w),
            "gt_boxes_orig": gt_boxes_orig.astype(np.float32),
            "curr_path": curr_path.as_posix(),
            "mask_path": mask_path.as_posix(),
            "frame_idx": frame_idx,
        }


def baseline_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate fixed-size image/clip and mask tensors while preserving GT boxes as lists."""
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "mask": torch.stack([b["mask"] for b in batch], dim=0),
        "image_id": [b["image_id"] for b in batch],
        "orig_hw": [b["orig_hw"] for b in batch],
        "gt_boxes_orig": [b["gt_boxes_orig"] for b in batch],
        "curr_path": [b["curr_path"] for b in batch],
        "mask_path": [b["mask_path"] for b in batch],
        "frame_idx": [b["frame_idx"] for b in batch],
    }
