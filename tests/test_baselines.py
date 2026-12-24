"""Unit and synthetic integration tests for baseline datasets, adapters, training, and eval."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines.adapters import (
    MaskModelAdapter,
    MockMaskModel,
    SoftIoUBCELoss,
    load_basicirstd_model,
    load_mistnet_model,
)
from baselines.dataset import (
    BaselineMultiFrameDataset,
    BaselineSingleFrameDataset,
    baseline_collate_fn,
)
from baselines.eval_baseline import evaluate_baseline_model
from baselines.train_basicirstd import train_basicirstd
from baselines.train_mistnet import train_mistnet
from data.splits import save_split_manifest


def _create_synthetic_dataset(root: Path, h: int = 48, w: int = 64) -> tuple[Path, Path, Path]:
    img_root = root / "images"
    mask_root = root / "masks"
    frames_map: dict[str, list[str]] = {}
    masks_map: dict[str, list[str]] = {}
    rng = np.random.default_rng(77)

    for seq in ("seq_train", "seq_val", "seq_test"):
        (img_root / seq).mkdir(parents=True, exist_ok=True)
        (mask_root / seq).mkdir(parents=True, exist_ok=True)
        f_list: list[str] = []
        m_list: list[str] = []
        for idx in range(4):
            img = np.clip(rng.normal(35.0, 2.5, size=(h, w)), 0, 255).astype(np.uint8)
            mask = np.zeros((h, w), dtype=np.uint8)
            x, y = 12 + idx * 4, 16 + idx * 2
            img[y : y + 3, x : x + 3] = 230
            mask[y : y + 3, x : x + 3] = 255

            f_rel = f"{seq}/{idx:04d}.jpg"
            m_rel = f"{seq}/{idx:04d}.png"
            cv2.imwrite(str(img_root / f_rel), img)
            cv2.imwrite(str(mask_root / m_rel), mask)
            f_list.append(f_rel)
            m_list.append(m_rel)
        frames_map[seq] = f_list
        masks_map[seq] = m_list

    manifest = {
        "dataset": "SYNTHETIC",
        "splits": {"train": ["seq_train"], "val": ["seq_val"], "test": ["seq_test"]},
        "frames": frames_map,
        "masks": masks_map,
    }
    manifest_path = save_split_manifest(manifest, root / "split.json")
    return manifest_path, img_root, mask_root


class TestBaselinesPipeline(unittest.TestCase):
    def test_single_and_multiframe_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, img_root, mask_root = _create_synthetic_dataset(Path(tmpdir))

            sf_ds = BaselineSingleFrameDataset(
                manifest_path=manifest_path,
                split="train",
                image_root=img_root,
                mask_root=mask_root,
                img_size=(64, 64),
                augment=True,
            )
            self.assertEqual(len(sf_ds), 4)
            sf = sf_ds[0]
            self.assertEqual(tuple(sf["image"].shape), (1, 64, 64))
            self.assertEqual(tuple(sf["mask"].shape), (1, 64, 64))
            self.assertEqual(sf["gt_boxes_orig"].shape, (1, 4))

            mf_ds = BaselineMultiFrameDataset(
                manifest_path=manifest_path,
                split="train",
                image_root=img_root,
                mask_root=mask_root,
                clip_len=3,
                img_size=(64, 64),
                augment=True,
            )
            self.assertEqual(len(mf_ds), 4)
            mf = mf_ds[0]
            self.assertEqual(tuple(mf["image"].shape), (3, 1, 64, 64))
            self.assertEqual(tuple(mf["mask"].shape), (1, 64, 64))

            sf_strided = BaselineSingleFrameDataset(
                manifest_path=manifest_path,
                split="train",
                image_root=img_root,
                mask_root=mask_root,
                img_size=(64, 64),
                frame_stride=2,
                compute_gt_boxes=False,
            )
            self.assertEqual(len(sf_strided), 2)
            self.assertEqual(sf_strided[0]["gt_boxes_orig"].shape, (0, 4))

            mf_strided = BaselineMultiFrameDataset(
                manifest_path=manifest_path,
                split="train",
                image_root=img_root,
                mask_root=mask_root,
                clip_len=3,
                img_size=(64, 64),
                frame_stride=2,
                compute_gt_boxes=False,
            )
            self.assertEqual(len(mf_strided), 2)
            self.assertEqual(mf_strided[0]["gt_boxes_orig"].shape, (0, 4))

    def test_third_party_adapter_loading_and_loss(self) -> None:
        loss_fn = SoftIoUBCELoss(bce_weight=0.5)
        probs = torch.full((2, 1, 32, 32), 0.2, requires_grad=True)
        target = torch.zeros((2, 1, 32, 32))
        target[:, :, 10:12, 10:12] = 1.0
        loss = loss_fn(probs, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(probs.grad)

        # Simulate cloned BasicIRSTD and MIST repos to verify dynamic adapter loading
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            basic_repo = tmp / "BasicIRSTD"
            basic_repo.mkdir()
            (basic_repo / "net.py").write_text(
                "import torch, torch.nn as nn\n"
                "class Net(nn.Module):\n"
                "    def __init__(self, model_name='DNANet', mode='train'):\n"
                "        super().__init__()\n"
                "        self.conv = nn.Conv2d(1, 1, 1)\n"
                "    def forward(self, x):\n"
                "        return torch.sigmoid(self.conv(x))\n",
                encoding="utf-8",
            )
            mist_repo = tmp / "MIST"
            (mist_repo / "model").mkdir(parents=True)
            (mist_repo / "model" / "__init__.py").write_text("", encoding="utf-8")
            (mist_repo / "model" / "MISTNet.py").write_text(
                "import torch.nn as nn\n"
                "class MISTNet(nn.Module):\n"
                "    def __init__(self, num_frames=5):\n"
                "        super().__init__()\n"
                "        self.conv = nn.Conv2d(1, 1, 1)\n"
                "    def forward(self, x):\n"
                "        return self.conv(x[:, -1])\n",
                encoding="utf-8",
            )

            old_path = list(sys.path)
            try:
                sys.modules.pop("net", None)
                sys.modules.pop("model", None)
                sys.modules.pop("model.MISTNet", None)

                dna = load_basicirstd_model("dna_net", basicirstd_dir=basic_repo)
                y_dna = dna(torch.zeros((1, 1, 32, 32)))
                self.assertEqual(tuple(y_dna.shape), (1, 1, 32, 32))
                self.assertTrue(bool((y_dna >= 0.0).all() and (y_dna <= 1.0).all()))

                mist = load_mistnet_model(mist_dir=mist_repo, clip_len=3, input_layout="BTCHW")
                y_mist = mist(torch.zeros((1, 3, 1, 32, 32)))
                self.assertEqual(tuple(y_mist.shape), (1, 1, 32, 32))
            finally:
                sys.path[:] = old_path
                sys.modules.pop("net", None)
                sys.modules.pop("model", None)
                sys.modules.pop("model.MISTNet", None)

    def test_single_and_multiframe_train_resume_early_stop_and_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest_path, img_root, mask_root = _create_synthetic_dataset(tmp)

            # Single-frame train + resume
            sf_out = tmp / "sf_run"
            r1 = train_basicirstd(
                model_name="mock",
                manifest_path=manifest_path,
                image_root=img_root,
                mask_root=mask_root,
                output_dir=sf_out,
                run_name="mock_dna",
                img_size=64,
                epochs=1,
                batch_size=2,
                num_workers=0,
                patience=3,
                threshold=0.1,
                use_amp=False,
                resume=True,
                overfit_samples=2,
                device_str="cpu",
            )
            self.assertEqual(r1["epochs_completed"], 1)
            r2 = train_basicirstd(
                model_name="mock",
                manifest_path=manifest_path,
                image_root=img_root,
                mask_root=mask_root,
                output_dir=sf_out,
                run_name="mock_dna",
                img_size=64,
                epochs=2,
                batch_size=2,
                num_workers=0,
                patience=3,
                threshold=0.1,
                use_amp=False,
                resume=True,
                overfit_samples=2,
                device_str="cpu",
            )
            self.assertEqual(r2["epochs_completed"], 2)

            # Multi-frame train + eval with online threshold sweep, SCR, and benchmark
            mf_out = tmp / "mf_run"
            rm = train_mistnet(
                manifest_path=manifest_path,
                image_root=img_root,
                mask_root=mask_root,
                output_dir=mf_out,
                clip_len=3,
                run_name="mock_mist",
                img_size=64,
                epochs=2,
                batch_size=2,
                num_workers=0,
                patience=5,
                threshold=0.1,
                use_amp=False,
                resume=False,
                overfit_samples=2,
                use_mock=True,
                device_str="cpu",
            )
            self.assertTrue((mf_out / "best.pt").exists())
            self.assertGreaterEqual(rm["epochs_completed"], 1)

            model = MaskModelAdapter(MockMaskModel(multi_frame=True), outputs_are_probs=False)
            ckpt = torch.load(str(mf_out / "best.pt"), map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"])
            test_ds = BaselineMultiFrameDataset(
                manifest_path=manifest_path,
                split="test",
                image_root=img_root,
                mask_root=mask_root,
                clip_len=3,
                img_size=(64, 64),
                augment=False,
            )
            test_loader = DataLoader(test_ds, batch_size=2, shuffle=False, collate_fn=baseline_collate_fn)
            eval_res = evaluate_baseline_model(
                model=model,
                test_loader=test_loader,
                device=torch.device("cpu"),
                run_name="mock_mist",
                dataset_name="SYNTHETIC",
                model_name="mist_net",
                mask_threshold=0.1,
                sweep_threshold=True,
                thresholds=(0.05, 0.1, 0.2),
                run_scr=True,
                run_benchmark=True,
                dummy_input_shape=(1, 3, 1, 64, 64),
                bench_warmup=1,
                bench_iters=2,
            )
            self.assertIn("center_distance", eval_res["metrics"])
            self.assertIn("low_iou", eval_res["metrics"])
            self.assertIn("nwd", eval_res["metrics"])
            self.assertEqual(len(eval_res["scr_analysis"]), 4)
            self.assertGreater(eval_res["benchmark"]["params_m"], 0.0)
            self.assertGreater(eval_res["benchmark"]["fps"], 0.0)


if __name__ == "__main__":
    unittest.main()
