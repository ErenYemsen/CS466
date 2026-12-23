"""Two-frame (t-1, t) IRSTD dataset for StreamYOLO adaptation.

Inputs are the previous frame f_{t-1} and the current frame f_t, both converted
from 1-channel IR to 3-channel with ``data.mask_to_bbox.gray_to_3ch``. Labels are
bounding boxes from the connected components of the CURRENT frame's mask (frame t),
not t+1, as described in the project proposal (Section 2).

Assumption: the mask for a frame lives at ``mask_root / <same relative path>`` as
its image at ``image_root / <same relative path>``. Adjust ``mask_path`` if the
dataset stores masks elsewhere.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from data.mask_to_bbox import gray_to_3ch, mask_to_boxes
from data.splits import build_two_frame_pairs, get_sequence_frames_and_masks, load_split_manifest


class IRSTDTwoFrameDataset:
    """Yields one (t-1, t) pair per frame, with boxes of frame t.

    Args:
        manifest_path: split manifest JSON (``splits/*.json``).
        split: one of ``"train"``, ``"val"``, ``"test"``.
        image_root: root directory of the IR frames.
        mask_root: root directory of the masks.
        img_size: target ``(H, W)`` after resizing; same ``r`` scale as the
            Argoverse loader (``min(H_target/h, W_target/w)``).
        mask_threshold: threshold on the [0, 1] mask for connected components.
        connectivity: 4 or 8 (manifest default is 8).
        min_area: minimum component area in pixels.
        pad: box padding in pixels (manifest default 0).
    """

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        image_root: str | Path,
        mask_root: str | Path,
        img_size: tuple[int, int] = (416, 416),
        mask_threshold: float = 0.5,
        connectivity: int = 8,
        min_area: int = 1,
        pad: int = 0,
    ) -> None:
        manifest = load_split_manifest(manifest_path)
        if split not in manifest["splits"]:
            raise KeyError(f"Split '{split}' not found in {manifest_path}")

        self.image_root = Path(image_root)
        self.mask_root = Path(mask_root)
        self.img_size = tuple(img_size)
        self.mask_threshold = float(mask_threshold)
        self.connectivity = int(connectivity)
        self.min_area = int(min_area)
        self.pad = int(pad)

        # (prev_rel, curr_rel, frame_idx) for every frame of every sequence in the split.
        self.pairs: list[tuple[str, str, int]] = []
        self.mask_paths: list[str] = []
        for seq in manifest["splits"][split]:
            frames, masks = get_sequence_frames_and_masks(manifest, seq)
            self.pairs.extend(build_two_frame_pairs(frames))
            self.mask_paths.extend(masks)

    def __len__(self) -> int:
        return len(self.pairs)

    def _read_gray(self, path: Path) -> np.ndarray:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return img

    def __getitem__(self, index: int) -> dict[str, Any]:
        prev_rel, curr_rel, frame_idx = self.pairs[index]
        mask_rel = self.mask_paths[index]

        prev_gray = self._read_gray(self.image_root / prev_rel)
        curr_gray = self._read_gray(self.image_root / curr_rel)
        mask_gray = self._read_gray(self.mask_root / mask_rel)

        if mask_gray.shape != curr_gray.shape:
            raise ValueError(
                f"Mask/image shape mismatch for {curr_rel}: {mask_gray.shape} vs {curr_gray.shape}"
            )

        h, w = curr_gray.shape
        # Boxes come from frame t only; mask is scaled to [0, 1] so mask_threshold applies.
        boxes = mask_to_boxes(
            mask_gray.astype(np.float32) / 255.0,
            threshold=self.mask_threshold,
            connectivity=self.connectivity,
            min_area=self.min_area,
            pad=self.pad,
            return_format="xyxy",
        )

        r = min(self.img_size[0] / h, self.img_size[1] / w)
        new_w, new_h = int(w * r), int(h * r)
        prev_img = cv2.resize(prev_gray, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        curr_img = cv2.resize(curr_gray, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        labels = np.zeros((len(boxes), 5), dtype=np.float32)
        if len(boxes):
            labels[:, 0:4] = boxes * r
            labels[:, 4] = 0  # single class (num_classes=1)

        return {
            "prev_img": gray_to_3ch(prev_img).astype(np.uint8),
            "img": gray_to_3ch(curr_img).astype(np.uint8),
            "labels": labels,
            "img_info": (h, w),
            "resized_info": (new_h, new_w),
            "frame_idx": frame_idx,
            "file_name": str(self.image_root / curr_rel),
            "prev_file_name": str(self.image_root / prev_rel),
        }
