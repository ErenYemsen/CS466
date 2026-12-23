"""Unit and synthetic integration tests for the pure-PyTorch 2.x StreamYOLO-IRSTD pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.splits import save_split_manifest
from streamyolo.dataset import StreamYOLOIRSTDDataset, letterbox_image, streamyolo_collate_fn
from streamyolo.eval import evaluate_streamyolo_model
from streamyolo.model import build_streamyolo, load_pretrained_weights, postprocess_detections
from streamyolo.train import train_streamyolo


def _create_synthetic_irstd_dataset(root: Path, h: int = 64, w: int = 80) -> tuple[Path, Path, Path]:
    img_root = root / "images"
    mask_root = root / "masks"
    frames_map: dict[str, list[str]] = {}
    masks_map: dict[str, list[str]] = {}
    rng = np.random.default_rng(123)

    for seq_idx, seq in enumerate(("seq_train", "seq_val", "seq_test")):
        (img_root / seq).mkdir(parents=True, exist_ok=True)
        (mask_root / seq).mkdir(parents=True, exist_ok=True)
        seq_frames: list[str] = []
        seq_masks: list[str] = []
        for f_idx in range(4):
            img = np.clip(rng.normal(40.0, 3.0, size=(h, w)), 0, 255).astype(np.uint8)
            mask = np.zeros((h, w), dtype=np.uint8)
            cx = 16 + f_idx * 4 + seq_idx * 2
            cy = 20 + f_idx * 3
            img[cy : cy + 3, cx : cx + 3] = 220
            mask[cy : cy + 3, cx : cx + 3] = 255

            img_rel = f"{seq}/{f_idx:04d}.jpg"
            mask_rel = f"{seq}/{f_idx:04d}.png"
            cv2.imwrite(str(img_root / img_rel), img)
            cv2.imwrite(str(mask_root / mask_rel), mask)
            seq_frames.append(img_rel)
            seq_masks.append(mask_rel)

        frames_map[seq] = seq_frames
        masks_map[seq] = seq_masks

    manifest = {
        "dataset": "SYNTHETIC",
        "splits": {"train": ["seq_train"], "val": ["seq_val"], "test": ["seq_test"]},
        "frames": frames_map,
        "masks": masks_map,
    }
    manifest_path = save_split_manifest(manifest, root / "split.json")
    return manifest_path, img_root, mask_root


class TestStreamYOLOIRSTD(unittest.TestCase):
    def test_forward_backward_losses_and_attentions(self) -> None:
        x = torch.randn(2, 6, 128, 128)
        targets = torch.zeros(2, 5, 5)
        # Tiny 2x2 target and 4x4 target in [cls, cx, cy, w, h]
        targets[0, 0] = torch.tensor([0.0, 35.0, 42.0, 2.0, 2.0])
        targets[1, 0] = torch.tensor([0.0, 80.0, 60.0, 4.0, 4.0])

        base_params = sum(p.numel() for p in build_streamyolo(loss_type="iou", use_nwd_in_simota=False).parameters())

        configs = [
            ("iou", False, "none", ()),
            ("nwd", True, "none", ()),
            ("hybrid_nwd_iou", True, "none", ()),
            ("nwd", True, "cbam", ("backbone_c2", "backbone_c3", "dfp_out")),
            ("nwd", True, "coordatt", ("backbone_c2", "backbone_c3", "dfp_out")),
            ("nwd", True, "simam", ("backbone_c2", "backbone_c3", "dfp_out")),
        ]
        for loss_type, use_nwd_simota, att, locs in configs:
            model = build_streamyolo(
                backbone_name="streamyolo_s",
                num_classes=1,
                loss_type=loss_type,  # type: ignore[arg-type]
                nwd_c=6.0,
                nwd_weight=0.7,
                use_nwd_in_simota=use_nwd_simota,
                attention=att,
                attention_locations=locs,
            )
            if att == "simam":
                simam_params = sum(p.numel() for p in model.parameters())
                self.assertEqual(simam_params, base_params)

            model.train()
            out = model(x, targets=targets, mode="off_pipe")
            self.assertTrue(torch.isfinite(out["total_loss"]))
            out["total_loss"].backward()

            model.eval()
            with torch.inference_mode():
                preds = model(x, mode="off_pipe")
            self.assertEqual(preds.shape[0], 2)
            self.assertEqual(preds.shape[2], 6)  # 4 box + 1 obj + 1 cls
            decoded = postprocess_detections(preds, num_classes=1, conf_thre=0.1, nms_thre=0.45)
            self.assertEqual(len(decoded), 2)

    def test_pretrained_8class_checkpoint_loading(self) -> None:
        rgb_model = build_streamyolo(backbone_name="streamyolo_s", num_classes=8, loss_type="iou", use_nwd_in_simota=False)
        irstd_model = build_streamyolo(
            backbone_name="streamyolo_s",
            num_classes=1,
            loss_type="nwd",
            use_nwd_in_simota=True,
            attention="cbam",
            attention_locations=("backbone_c2", "backbone_c3", "dfp_out"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "streamyolo_s.pth"
            torch.save({"model": rgb_model.state_dict()}, str(ckpt_path))
            report = load_pretrained_weights(irstd_model, ckpt_path)

        # Every tensor except 3x (weight+bias) cls_preds should load cleanly
        self.assertEqual(len(report["skipped_shape"]), 6)
        self.assertTrue(all("head.cls_preds" in k for k in report["skipped_shape"]))
        self.assertEqual(report["unexpected"], [])
        self.assertGreater(report["loaded"], 300)

    def test_letterbox_and_dataset_with_manifest_masks(self) -> None:
        img = np.zeros((64, 80), dtype=np.uint8)
        lb, scale = letterbox_image(img, target_hw=(128, 128))
        self.assertEqual(lb.shape, (128, 128))
        self.assertAlmostEqual(scale, 128.0 / 80.0, places=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            manifest_path, img_root, mask_root = _create_synthetic_irstd_dataset(Path(tmpdir))
            ds = StreamYOLOIRSTDDataset(
                manifest_path=manifest_path,
                split="train",
                image_root=img_root,
                mask_root=mask_root,
                img_size=(128, 128),
                augment=True,
            )
            self.assertEqual(len(ds), 4)
            sample = ds[1]
            self.assertEqual(tuple(sample["inputs"].shape), (6, 128, 128))
            self.assertEqual(tuple(sample["targets"].shape), (50, 5))
            self.assertGreater(float(sample["targets"][0, 3]), 0.0)

    def test_train_resume_early_stopping_and_eval_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest_path, img_root, mask_root = _create_synthetic_irstd_dataset(tmp)
            out_dir = tmp / "run_out"

            # Phase 1: train 1 epoch
            res1 = train_streamyolo(
                manifest_path=manifest_path,
                image_root=img_root,
                mask_root=mask_root,
                output_dir=out_dir,
                run_name="smoke_nwd",
                loss_type="nwd",
                use_nwd_in_simota=True,
                img_size=128,
                epochs=1,
                batch_size=2,
                num_workers=0,
                patience=2,
                conf_thre=0.1,
                use_amp=False,
                resume=True,
                overfit_samples=2,
                device_str="cpu",
            )
            self.assertEqual(res1["epochs_completed"], 1)
            self.assertTrue((out_dir / "last.pt").exists())
            self.assertTrue((out_dir / "best.pt").exists())

            # Phase 2: resume for 1 more epoch
            res2 = train_streamyolo(
                manifest_path=manifest_path,
                image_root=img_root,
                mask_root=mask_root,
                output_dir=out_dir,
                run_name="smoke_nwd",
                loss_type="nwd",
                use_nwd_in_simota=True,
                img_size=128,
                epochs=2,
                batch_size=2,
                num_workers=0,
                patience=5,
                conf_thre=0.1,
                use_amp=False,
                resume=True,
                overfit_samples=2,
                device_str="cpu",
            )
            self.assertEqual(res2["epochs_completed"], 2)

            # Phase 3: evaluate with threshold sweep, SCR, and benchmark
            model = build_streamyolo(backbone_name="streamyolo_s", num_classes=1, loss_type="nwd")
            load_pretrained_weights(model, out_dir / "best.pt")
            test_ds = StreamYOLOIRSTDDataset(
                manifest_path=manifest_path,
                split="test",
                image_root=img_root,
                mask_root=mask_root,
                img_size=(128, 128),
                augment=False,
            )
            test_loader = DataLoader(test_ds, batch_size=2, shuffle=False, collate_fn=streamyolo_collate_fn)
            eval_res = evaluate_streamyolo_model(
                model=model,
                test_loader=test_loader,
                device=torch.device("cpu"),
                run_name="smoke_nwd",
                dataset_name="SYNTHETIC",
                conf_thre=0.1,
                sweep_threshold=True,
                thresholds=(0.05, 0.1, 0.2),
                run_scr=True,
                run_benchmark=True,
                img_size=(128, 128),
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
