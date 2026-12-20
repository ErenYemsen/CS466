"""Unit test for the IRSTD two-frame (t-1, t) dataset loader using synthetic files."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import cv2
    HAS_DEPS = True
except ImportError:
    np = None  # type: ignore[assignment]
    cv2 = None  # type: ignore[assignment]
    HAS_DEPS = False

REPO_ROOT = Path(__file__).resolve().parents[1]
LOADER_PATH = REPO_ROOT / "streamyolo" / "exps_upstream_src" / "dataset" / "irstd_two_frame_dataset.py"


@unittest.skipUnless(HAS_DEPS, "numpy and OpenCV are required for the loader test")
class TestIRSTDTwoFrameDataset(unittest.TestCase):
    def test_pairs_labels_and_scaling(self) -> None:
        import sys
        sys.path.insert(0, str(REPO_ROOT))
        from data.splits import save_split_manifest

        spec = importlib.util.spec_from_file_location("irstd_two_frame_dataset", LOADER_PATH)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        h, w = 40, 60
        rels = {
            "s1": ["s1/0000.png", "s1/0001.png", "s1/0002.png"],
            "s2": ["s2/0000.png", "s2/0001.png"],
        }
        # target boxes (x, y, w, h) per frame; None means no target
        targets = {
            "s1/0000.png": (5, 6, 2, 2),
            "s1/0001.png": (10, 12, 3, 3),
            "s1/0002.png": None,
            "s2/0000.png": (20, 20, 1, 1),
            "s2/0001.png": (30, 8, 2, 2),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_root, mask_root = tmp / "image", tmp / "mask"
            rng = np.random.default_rng(0)
            for seq, frame_list in rels.items():
                (img_root / seq).mkdir(parents=True, exist_ok=True)
                (mask_root / seq).mkdir(parents=True, exist_ok=True)
                for rel in frame_list:
                    img = rng.integers(0, 255, (h, w), dtype=np.uint8)
                    mask = np.zeros((h, w), dtype=np.uint8)
                    box = targets[rel]
                    if box is not None:
                        x, y, bw, bh = box
                        mask[y:y + bh, x:x + bw] = 255
                    cv2.imwrite(str(img_root / rel), img)
                    cv2.imwrite(str(mask_root / rel), mask)

            manifest = {"splits": {"train": ["s1", "s2"], "val": [], "test": []}, "frames": rels}
            manifest_path = save_split_manifest(manifest, tmp / "manifest.json")

            ds = mod.IRSTDTwoFrameDataset(manifest_path, "train", img_root, mask_root, img_size=(80, 120))

            # (prev, curr, idx) pairs never cross a sequence boundary; t=0 duplicates f_0
            self.assertEqual(len(ds), 5)
            self.assertEqual(ds.pairs, [
                ("s1/0000.png", "s1/0000.png", 0),
                ("s1/0000.png", "s1/0001.png", 1),
                ("s1/0001.png", "s1/0002.png", 2),
                ("s2/0000.png", "s2/0000.png", 0),
                ("s2/0000.png", "s2/0001.png", 1),
            ])

            r = min(80 / h, 120 / w)
            by_name = {Path(ds[i]["file_name"]).relative_to(img_root).as_posix(): ds[i] for i in range(len(ds))}

            # labels come from frame t's mask, scaled by r
            s = by_name["s1/0001.png"]
            np.testing.assert_allclose(s["labels"][0, :4], np.array([10, 12, 13, 15]) * r, atol=1e-4)
            self.assertEqual(s["labels"][0, 4], 0)
            self.assertEqual(s["img"].shape, (80, 120, 3))
            self.assertEqual(s["prev_img"].shape, (80, 120, 3))
            self.assertEqual(s["img_info"], (h, w))
            self.assertEqual(s["resized_info"], (80, 120))

            # frame without a target yields an empty label array
            self.assertEqual(by_name["s1/0002.png"]["labels"].shape, (0, 5))


if __name__ == "__main__":
    unittest.main()
