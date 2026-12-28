"""PyTorch Dataset and paired IRSTD augmentations for StreamYOLO-IRSTD."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from data.mask_to_bbox import mask_to_boxes, xyxy_to_cxcywh
from data.splits import build_two_frame_pairs, get_sequence_frames_and_masks, load_split_manifest


def streamyolo_worker_init_fn(worker_id: int) -> None:
    """Disable OpenCV internal threading per DataLoader worker and seed worker RNG."""
    cv2.setNumThreads(0)
    try:
        cv2.ocl.setUseOpenCL(False)
    except Exception:
        pass
    info = get_worker_info()
    if info is not None and hasattr(info.dataset, "rng"):
        info.dataset.rng = np.random.default_rng(info.seed)


def letterbox_image(
    img: np.ndarray,
    target_hw: tuple[int, int] = (512, 512),
    pad_value: int = 114,
) -> tuple[np.ndarray, float]:
    """Top-left letterbox resize preserving aspect ratio (no offset shift on boxes)."""
    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    h, w = img.shape[:2]
    scale = min(target_h / float(h), target_w / float(w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    if img.ndim == 2:
        canvas = np.full((target_h, target_w), pad_value, dtype=resized.dtype)
        canvas[:new_h, :new_w] = resized
    else:
        canvas = np.full((target_h, target_w, img.shape[2]), pad_value, dtype=resized.dtype)
        canvas[:new_h, :new_w, :] = resized
    return canvas, float(scale)


def apply_paired_augmentations(
    curr_img: np.ndarray,
    prev_img: np.ndarray,
    boxes_xyxy: np.ndarray,
    rng: np.random.Generator,
    hflip_prob: float = 0.5,
    vflip_prob: float = 0.5,
    jitter_prob: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply identical spatial/intensity augmentations to ``(curr_img, prev_img)`` and boxes."""
    h, w = curr_img.shape[:2]
    boxes = boxes_xyxy.copy()

    if rng.random() < hflip_prob:
        curr_img = np.ascontiguousarray(curr_img[:, ::-1])
        prev_img = np.ascontiguousarray(prev_img[:, ::-1])
        if len(boxes):
            x1 = w - boxes[:, 2]
            x2 = w - boxes[:, 0]
            boxes[:, 0] = x1
            boxes[:, 2] = x2

    if rng.random() < vflip_prob:
        curr_img = np.ascontiguousarray(curr_img[::-1, :])
        prev_img = np.ascontiguousarray(prev_img[::-1, :])
        if len(boxes):
            y1 = h - boxes[:, 3]
            y2 = h - boxes[:, 1]
            boxes[:, 1] = y1
            boxes[:, 3] = y2

    if rng.random() < jitter_prob:
        alpha = float(rng.uniform(0.9, 1.1))
        beta = float(rng.uniform(-10.0, 10.0))
        curr_img = np.clip(curr_img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
        prev_img = np.clip(prev_img.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)

    return curr_img, prev_img, boxes


class StreamYOLOIRSTDDataset(Dataset):
    """Two-frame ``(curr, prev) -> curr`` dataset reading ``splits/*.json``."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        image_root: str | Path,
        mask_root: str | Path | None = None,
        img_size: tuple[int, int] = (512, 512),
        max_labels: int = 50,
        mask_threshold: float = 0.5,
        connectivity: int = 8,
        min_area: int = 1,
        pad: int = 0,
        augment: bool = False,
        max_samples: int | None = None,
        seed: int = 42,
        cache_boxes: bool = True,
        cache_ram: bool = False,
    ) -> None:
        manifest = load_split_manifest(manifest_path)
        if split not in manifest["splits"]:
            raise KeyError(f"Split '{split}' not found in {manifest_path}")

        self.image_root = Path(image_root)
        self.mask_root = Path(mask_root) if mask_root is not None else self.image_root
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.max_labels = int(max_labels)
        self.mask_threshold = float(mask_threshold)
        self.connectivity = int(connectivity)
        self.min_area = int(min_area)
        self.pad = int(pad)
        self.augment = bool(augment)
        self.cache_boxes = bool(cache_boxes)
        self.cache_ram = bool(cache_ram)
        self.rng = np.random.default_rng(seed)
        self._img_cache: dict[str, np.ndarray] = {}
        self._box_cache: dict[str, tuple[np.ndarray, int, int]] = {}

        # Store (seq_name, prev_img_rel, curr_img_rel, curr_mask_rel, frame_idx)
        self.samples: list[tuple[str, str, str, str, int]] = []
        for seq in manifest["splits"][split]:
            frames, masks = get_sequence_frames_and_masks(manifest, seq)
            pairs = build_two_frame_pairs(frames)
            for (prev_rel, curr_rel, frame_idx), mask_rel in zip(pairs, masks):
                self.samples.append((seq, prev_rel, curr_rel, mask_rel, frame_idx))

        if max_samples is not None and max_samples > 0:
            self.samples = self.samples[: int(max_samples)]

        if self.cache_ram and self.samples:
            self._preload_ram()

    def _preload_ram(self) -> None:
        """Preload unique grayscale images (uint8) and GT boxes into shared RAM before worker fork."""
        unique_imgs = sorted({rel for _, prev_rel, curr_rel, _, _ in self.samples for rel in (prev_rel, curr_rel)})
        unique_masks = sorted({mask_rel for _, _, _, mask_rel, _ in self.samples})

        def _load_img(rel: str) -> tuple[str, np.ndarray]:
            return rel, self._read_gray(self.image_root / rel)

        def _load_boxes(rel: str) -> tuple[str, tuple[np.ndarray, int, int]]:
            mask_gray = self._read_gray(self.mask_root / rel)
            orig_h, orig_w = mask_gray.shape[:2]
            norm_mask = mask_gray.astype(np.float32) / (255.0 if mask_gray.max() > 1 else 1.0)
            boxes = mask_to_boxes(
                norm_mask,
                threshold=self.mask_threshold,
                connectivity=self.connectivity,
                min_area=self.min_area,
                pad=self.pad,
                return_format="xyxy",
            ).astype(np.float32)
            return rel, (boxes, orig_h, orig_w)

        with ThreadPoolExecutor(max_workers=8) as pool:
            for rel, img in pool.map(_load_img, unique_imgs):
                self._img_cache[rel] = img
            for rel, entry in pool.map(_load_boxes, unique_masks):
                self._box_cache[rel] = entry

        total_mb = sum(arr.nbytes for arr in self._img_cache.values()) / (1024.0 * 1024.0)
        print(
            f"[StreamYOLOIRSTDDataset] Preloaded {len(self._img_cache)} images "
            f"({total_mb:.1f} MiB uint8) and {len(self._box_cache)} mask box maps into RAM."
        )

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _read_gray(path: Path) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return img

    def __getitem__(self, index: int) -> dict[str, Any]:
        seq, prev_rel, curr_rel, mask_rel, frame_idx = self.samples[index]
        curr_path = self.image_root / curr_rel
        prev_path = self.image_root / prev_rel
        mask_path = self.mask_root / mask_rel

        curr_gray = self._img_cache.get(curr_rel)
        if curr_gray is None:
            curr_gray = self._read_gray(curr_path)

        prev_gray = self._img_cache.get(prev_rel)
        if prev_gray is None:
            prev_gray = self._read_gray(prev_path)

        cached_box = self._box_cache.get(mask_rel) if self.cache_boxes else None
        if cached_box is not None:
            gt_boxes_orig, orig_h, orig_w = cached_box
        else:
            mask_gray = self._read_gray(mask_path)
            orig_h, orig_w = curr_gray.shape[:2]
            norm_mask = mask_gray.astype(np.float32) / (255.0 if mask_gray.max() > 1 else 1.0)
            gt_boxes_orig = mask_to_boxes(
                norm_mask,
                threshold=self.mask_threshold,
                connectivity=self.connectivity,
                min_area=self.min_area,
                pad=self.pad,
                return_format="xyxy",
            ).astype(np.float32)
            if self.cache_boxes:
                self._box_cache[mask_rel] = (gt_boxes_orig, orig_h, orig_w)

        curr_aug, prev_aug, boxes_aug = curr_gray, prev_gray, gt_boxes_orig
        if self.augment:
            curr_aug, prev_aug, boxes_aug = apply_paired_augmentations(
                curr_gray, prev_gray, gt_boxes_orig, rng=self.rng
            )

        curr_lb, scale = letterbox_image(curr_aug, target_hw=self.img_size)
        prev_lb, _ = letterbox_image(prev_aug, target_hw=self.img_size)

        # Channel order: [curr_frame (0:3), prev_frame (3:6)] matching DFPPAFPN.off_forward
        stacked = np.empty((6, curr_lb.shape[0], curr_lb.shape[1]), dtype=np.float32)
        stacked[0:3] = curr_lb
        stacked[3:6] = prev_lb

        targets = np.zeros((self.max_labels, 5), dtype=np.float32)
        if len(boxes_aug):
            scaled_xyxy = boxes_aug * scale
            scaled_cxcywh = xyxy_to_cxcywh(scaled_xyxy)
            n_keep = min(len(scaled_cxcywh), self.max_labels)
            targets[:n_keep, 0] = 0.0  # single target class
            targets[:n_keep, 1:5] = scaled_cxcywh[:n_keep]

        return {
            "inputs": torch.from_numpy(stacked),
            "targets": torch.from_numpy(targets),
            "image_id": f"{seq}/{Path(curr_rel).name}",
            "orig_hw": (orig_h, orig_w),
            "scale": scale,
            "gt_boxes_orig": gt_boxes_orig,
            "curr_path": curr_path.as_posix(),
            "mask_path": mask_path.as_posix(),
            "frame_idx": frame_idx,
        }


def streamyolo_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate fixed-size tensors while keeping variable-length GT metadata as lists."""
    return {
        "inputs": torch.stack([b["inputs"] for b in batch], dim=0),
        "targets": torch.stack([b["targets"] for b in batch], dim=0),
        "image_id": [b["image_id"] for b in batch],
        "orig_hw": [b["orig_hw"] for b in batch],
        "scale": [b["scale"] for b in batch],
        "gt_boxes_orig": [b["gt_boxes_orig"] for b in batch],
        "curr_path": [b["curr_path"] for b in batch],
        "mask_path": [b["mask_path"] for b in batch],
        "frame_idx": [b["frame_idx"] for b in batch],
    }
