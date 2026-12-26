"""Unit and integration tests for NUDT-MIRSDT splits, NATTEN shim, AP/FROC/SCR-FP, reporting, visualize, and benchmark_all."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines.adapters import load_mistnet_model
from baselines.dataset import BaselineMultiFrameDataset, BaselineSingleFrameDataset, baseline_collate_fn
from baselines.eval_baseline import evaluate_baseline_model
from baselines.natten_shim import (
    NeighborhoodAttention2D,
    ensure_natten_available,
    na2d,
    natten2dav,
    natten2dqkrpb,
)
from baselines.train_basicirstd import train_basicirstd
from baselines.train_mistnet import train_mistnet
from data.splits import create_nudt_mirsdt_split, load_split_manifest, save_split_manifest
from eval.benchmark_all import benchmark_model_specs
from eval.metrics import (
    DEFAULT_THRESHOLD_SWEEP,
    compute_box_ap,
    compute_froc_curve,
    evaluate_all_criteria,
)
from eval.reporting import generate_comparison_report, save_run_result_json
from eval.scr_analysis import analyze_false_alarms_by_scr
from eval.visualize import parse_model_spec, render_qualitative_grid
from streamyolo.dataset import StreamYOLOIRSTDDataset, streamyolo_collate_fn
from streamyolo.eval import evaluate_streamyolo_model
from streamyolo.model import build_streamyolo, load_pretrained_weights
from streamyolo.train import train_streamyolo


def _make_dataset(root: Path, h: int = 64, w: int = 64) -> tuple[Path, Path, Path]:
    img_root = root / "images"
    mask_root = root / "masks"
    frames_map: dict[str, list[str]] = {}
    masks_map: dict[str, list[str]] = {}
    rng = np.random.default_rng(99)

    for seq in ("seq_1", "seq_2", "Sequence47", "Sequence119"):
        (img_root / seq).mkdir(parents=True, exist_ok=True)
        (mask_root / seq).mkdir(parents=True, exist_ok=True)
        fl, ml = [], []
        for idx in range(3):
            img = np.clip(rng.normal(40.0, 3.0, size=(h, w)), 0, 255).astype(np.uint8)
            msk = np.zeros((h, w), dtype=np.uint8)
            x, y = 18 + idx * 3, 22 + idx * 2
            img[y : y + 3, x : x + 3] = 200 if seq.startswith("seq") else 52
            msk[y : y + 3, x : x + 3] = 255
            f_rel = f"{seq}/{idx:04d}.png"
            cv2.imwrite(str(img_root / f_rel), img)
            cv2.imwrite(str(mask_root / f_rel), msk)
            fl.append(f_rel)
            ml.append(f_rel)
        frames_map[seq] = fl
        masks_map[seq] = ml

    manifest = {
        "dataset": "SYNTH",
        "splits": {
            "train": ["seq_1"],
            "val": ["seq_2"],
            "test": ["Sequence47", "Sequence119"],
            "test_hard": ["Sequence47"],
            "test_low_snr": ["Sequence47", "Sequence119"],
        },
        "frames": frames_map,
        "masks": masks_map,
    }
    manifest_path = save_split_manifest(manifest, root / "split.json")
    return manifest_path, img_root, mask_root


class TestFinalPipeline(unittest.TestCase):
    def test_nudt_mirsdt_split_and_cli(self) -> None:
        m = create_nudt_mirsdt_split(["Sequence1", "Sequence47", "Sequence56", "Sequence119"])
        self.assertEqual(m["counts"]["train"], 0)
        self.assertEqual(m["counts"]["test"], 4)
        self.assertEqual(m["splits"]["test_low_snr"], ["Sequence47", "Sequence56", "Sequence119"])

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "NUDT-MIRSDT"
            for seq in ("Sequence1", "Sequence47", "Sequence119"):
                (root / "images" / seq).mkdir(parents=True)
                (root / "masks" / seq).mkdir(parents=True)
                (root / "images" / seq / "0001.png").write_bytes(b"")
                (root / "masks" / seq / "0001.png").write_bytes(b"")

            out_json = Path(tmpdir) / "nudt.json"
            proc = subprocess.run(
                [sys.executable, "-m", "data.splits", "--dataset", "nudt_mirsdt", "--root", str(root), "--output", str(out_json)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            loaded = load_split_manifest(out_json)
            self.assertEqual(loaded["counts"]["test"], 3)
            self.assertEqual(loaded["splits"]["test_low_snr"], ["Sequence47", "Sequence119"])
            self.assertEqual(loaded["frames"]["Sequence47"], ["images/Sequence47/0001.png"])
            self.assertEqual(loaded["masks"]["Sequence47"], ["masks/Sequence47/0001.png"])

    def test_natten_pure_pytorch_shim_and_mistnet_loader(self) -> None:
        q = torch.randn(1, 2, 8, 8, 4, requires_grad=True)
        k = torch.randn(1, 2, 8, 8, 4, requires_grad=True)
        v = torch.randn(1, 2, 8, 8, 4, requires_grad=True)
        rpb = torch.randn(2, 5, 5, requires_grad=True)
        attn = natten2dqkrpb(q, k, rpb, kernel_size=3, dilation=1)
        self.assertEqual(tuple(attn.shape), (1, 2, 8, 8, 9))
        out = natten2dav(attn.softmax(dim=-1), v, kernel_size=3, dilation=1)
        self.assertEqual(tuple(out.shape), (1, 2, 8, 8, 4))
        out.sum().backward()
        self.assertIsNotNone(q.grad)
        # Verify ALL 2 * 5 * 5 = 50 RPB parameters receive non-zero gradients (no dead outer ring)
        self.assertEqual(int((rpb.grad.abs() > 0).sum().item()), rpb.numel())

        out_na2d = na2d(
            torch.randn(1, 8, 8, 2, 4),
            torch.randn(1, 8, 8, 2, 4),
            torch.randn(1, 8, 8, 2, 4),
            kernel_size=3,
        )
        self.assertEqual(tuple(out_na2d.shape), (1, 8, 8, 2, 4))

        layer = NeighborhoodAttention2D(dim=16, num_heads=2, kernel_size=3)
        y = layer(torch.randn(1, 8, 8, 16))
        self.assertEqual(tuple(y.shape), (1, 8, 8, 16))

        # Test MISTNet adapter importing natten via pure-PyTorch shim (matching ShuCvlab/MIST layout & API)
        with tempfile.TemporaryDirectory() as tmpdir:
            mist_repo = Path(tmpdir) / "MIST"
            pkg = mist_repo / "deepmist" / "models" / "multiframe" / "MISTNet"
            pkg.mkdir(parents=True)
            for p in (
                mist_repo / "deepmist",
                mist_repo / "deepmist" / "models",
                mist_repo / "deepmist" / "models" / "multiframe",
                pkg,
            ):
                (p / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "model_MISTNet.py").write_text(
                "import torch\n"
                "import torch.nn as nn\n"
                "from natten.functional import NATTEN2DQKRPBFunction, NATTEN2DAVFunction\n"
                "class MISTNet(nn.Module):\n"
                "    def __init__(self, num_frames=3, num_classes=1, in_channels=1, use_sufficiency_loss=False, deep_supervision=False):\n"
                "        super().__init__()\n"
                "        self.enc = nn.Conv2d(in_channels, 8, 3, padding=1)\n"
                "        self.rpb = nn.Parameter(torch.zeros(1, 5, 5))\n"
                "        self.dec = nn.Conv2d(8, num_classes, 1)\n"
                "    def forward(self, x):\n"
                "        b, c, t, h, w = x.shape\n"
                "        f = self.enc(x[:, :, -1])\n"
                "        q = f.unsqueeze(1).permute(0, 1, 3, 4, 2)\n"
                "        attn = NATTEN2DQKRPBFunction.apply(q, q, self.rpb, 3, 1).softmax(dim=-1)\n"
                "        out = NATTEN2DAVFunction.apply(attn, q, 3, 1).permute(0, 1, 4, 2, 3).contiguous().view(b, 8, h, w)\n"
                "        return self.dec(out)\n",
                encoding="utf-8",
            )
            mod_keys = (
                "natten",
                "natten.functional",
                "natten.natten2d",
                "deepmist",
                "deepmist.models",
                "deepmist.models.multiframe",
                "deepmist.models.multiframe.MISTNet",
                "deepmist.models.multiframe.MISTNet.model_MISTNet",
            )
            old_path = list(sys.path)
            saved_mods = {k: sys.modules.pop(k) for k in mod_keys if k in sys.modules}
            try:
                backend = ensure_natten_available(force_shim=True)
                self.assertEqual(backend, "pure_pytorch_shim")
                adapter = load_mistnet_model(mist_dir=mist_repo, clip_len=3, force_natten_shim=True)
                pred = adapter(torch.randn(1, 3, 1, 16, 16))
                self.assertEqual(tuple(pred.shape), (1, 1, 16, 16))
                self.assertTrue(bool((pred >= 0.0).all() and (pred <= 1.0).all()))
            finally:
                sys.path[:] = old_path
                for k in mod_keys:
                    sys.modules.pop(k, None)
                sys.modules.update(saved_mods)

    def test_ap_froc_scr_false_alarms_and_thresholds(self) -> None:
        self.assertIn(0.8, DEFAULT_THRESHOLD_SWEEP)
        self.assertIn(0.9, DEFAULT_THRESHOLD_SWEEP)

        records = [
            {
                "image_id": "f0",
                "height": 64,
                "width": 64,
                "gt_boxes": [[10.0, 10.0, 12.0, 12.0]],
                "pred_boxes": [[10.0, 10.0, 12.0, 12.0], [40.0, 40.0, 42.0, 42.0]],
                "pred_scores": [0.9, 0.2],
            },
            {
                "image_id": "f1",
                "height": 64,
                "width": 64,
                "gt_boxes": [[20.0, 20.0, 22.0, 22.0]],
                "pred_boxes": [[20.5, 20.0, 22.5, 22.0]],
                "pred_scores": [0.8],
            },
        ]
        ap = compute_box_ap(records, criterion="center_distance", threshold=3.0)
        self.assertAlmostEqual(ap, 1.0, places=5)

        froc = compute_froc_curve(records, thresholds=(0.1, 0.5, 0.95))
        self.assertEqual(len(froc), 3)
        all_res = evaluate_all_criteria(records, score_threshold=0.1)
        self.assertAlmostEqual(all_res["center_distance"]["AP"], 1.0, places=5)
        self.assertEqual(len(all_res["center_distance"]["per_fp_records"]), 1)

        fp_binned = analyze_false_alarms_by_scr(
            [{"scr": 1.2}, {"scr": 3.5}, {"scr": 12.0}],
            total_frames=2,
        )
        self.assertEqual(fp_binned[0]["fp_count"], 1)
        self.assertAlmostEqual(fp_binned[0]["Fa_per_frame"], 0.5, places=6)

    def test_end_to_end_eval_benchmark_all_reporting_and_qualitative_grid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest, img_root, mask_root = _make_dataset(tmp)
            ckpt_root = tmp / "checkpoints"
            sy_dir = ckpt_root / "streamyolo" / "sy_test"
            dna_dir = ckpt_root / "baselines" / "dna_test"
            mist_dir = ckpt_root / "baselines" / "mist_test"
            res_dir = tmp / "results"
            final_dir = tmp / "final_comparison"

            train_streamyolo(
                manifest_path=manifest,
                image_root=img_root,
                mask_root=mask_root,
                output_dir=sy_dir,
                run_name="sy_test",
                img_size=128,
                epochs=1,
                batch_size=2,
                num_workers=0,
                patience=2,
                use_amp=False,
                resume=False,
                overfit_samples=2,
                device_str="cpu",
            )
            train_basicirstd(
                model_name="mock",
                manifest_path=manifest,
                image_root=img_root,
                mask_root=mask_root,
                output_dir=dna_dir,
                run_name="dna_test",
                img_size=64,
                epochs=1,
                batch_size=2,
                num_workers=0,
                patience=2,
                use_amp=False,
                resume=False,
                overfit_samples=2,
                device_str="cpu",
            )
            train_mistnet(
                manifest_path=manifest,
                image_root=img_root,
                mask_root=mask_root,
                output_dir=mist_dir,
                clip_len=3,
                run_name="mist_test",
                img_size=64,
                epochs=1,
                batch_size=2,
                num_workers=0,
                patience=2,
                use_amp=False,
                resume=False,
                overfit_samples=2,
                use_mock=True,
                device_str="cpu",
            )

            # Evaluate StreamYOLO on test_low_snr split (with AP, FROC, SCR miss + SCR FP)
            sy_model = build_streamyolo(backbone_name="streamyolo_s", num_classes=1, loss_type="nwd")
            load_pretrained_weights(sy_model, sy_dir / "best.pt")
            sy_ds = StreamYOLOIRSTDDataset(manifest, "test_low_snr", img_root, mask_root, img_size=(128, 128))
            sy_eval = evaluate_streamyolo_model(
                model=sy_model,
                test_loader=DataLoader(sy_ds, batch_size=2, collate_fn=streamyolo_collate_fn),
                device=torch.device("cpu"),
                run_name="sy_test",
                dataset_name="NUDT-MIRSDT",
                split_name="test_low_snr",
                conf_thre=0.1,
                froc_thresholds=(0.05, 0.1, 0.5),
                run_scr=True,
                run_benchmark=False,
            )
            self.assertIn("AP", sy_eval["metrics"]["center_distance"])
            self.assertEqual(len(sy_eval["froc"]), 3)
            self.assertEqual(len(sy_eval["scr_false_alarms"]), 4)
            save_run_result_json(sy_eval, res_dir / "sy_test_eval.json")

            # Evaluate baseline on test_hard split
            dna_ckpt = torch.load(str(dna_dir / "best.pt"), map_location="cpu", weights_only=False)
            from baselines.adapters import MaskModelAdapter, MockMaskModel

            dna_model = MaskModelAdapter(MockMaskModel(multi_frame=False), outputs_are_probs=False)
            dna_model.load_state_dict(dna_ckpt["model"])
            dna_ds = BaselineSingleFrameDataset(manifest, "test_hard", img_root, mask_root, img_size=(64, 64))
            dna_eval = evaluate_baseline_model(
                model=dna_model,
                test_loader=DataLoader(dna_ds, batch_size=2, collate_fn=baseline_collate_fn),
                device=torch.device("cpu"),
                run_name="dna_test",
                dataset_name="MIST-Hard",
                model_name="dna_net",
                split_name="test_hard",
                mask_threshold=0.1,
                froc_thresholds=(0.1, 0.5, 0.8),
                run_scr=True,
                run_benchmark=False,
            )
            self.assertIn("AP", dna_eval["metrics"]["center_distance"])
            self.assertEqual(len(dna_eval["scr_false_alarms"]), 4)
            save_run_result_json(dna_eval, res_dir / "dna_test_eval.json")

            # Standardized single-device benchmark_all -> final_comparison/
            bench_specs = [
                parse_model_spec(f"sy_test=streamyolo:{sy_dir / 'best.pt'}"),
                parse_model_spec(f"dna_test=mock_single:{dna_dir / 'best.pt'}"),
                parse_model_spec(f"mist_test=mock_multi:{mist_dir / 'best.pt'}"),
            ]
            bench = benchmark_model_specs(bench_specs, img_size=64, warmup=1, iters=2, device_str="cpu")
            final_dir.mkdir(parents=True, exist_ok=True)
            bench_json = final_dir / "benchmark_summary.json"
            bench_json.write_text(json.dumps(bench, indent=2), encoding="utf-8")

            # Consolidated final_comparison report (with training curves + FROC + SCR miss/FP + Pd vs FPS)
            report = generate_comparison_report(
                results_dir=res_dir,
                output_dir=final_dir,
                checkpoints_dir=ckpt_root,
                benchmark_json=bench_json,
            )
            self.assertEqual(report["num_runs"], 2)
            for fname in (
                "experiment_log.csv",
                "summary_table.md",
                "froc_pd_vs_fa.png",
                "scr_comparison.png",
                "scr_false_alarms.png",
                "pd_vs_fps.png",
                "training_curves.png",
            ):
                self.assertTrue((final_dir / fname).exists(), f"Missing {fname}")

            # Qualitative GT vs predictions grid
            qual_out = render_qualitative_grid(
                manifest_path=manifest,
                split="test_low_snr",
                image_root=img_root,
                mask_root=mask_root,
                model_specs=[
                    parse_model_spec(f"StreamYOLO=streamyolo:{sy_dir / 'best.pt'}:0.1"),
                    parse_model_spec(f"DNA-Net=mock_single:{dna_dir / 'best.pt'}:0.1"),
                    parse_model_spec(f"MISTNet=mock_multi:{mist_dir / 'best.pt'}:0.1"),
                ],
                output_path=final_dir / "qualitative_grid.png",
                num_samples=2,
                select_mode="low_scr",
                default_img_size=64,
                device_str="cpu",
            )
            self.assertTrue(qual_out.exists())

    def test_audit_regression_fixes(self) -> None:
        import csv
        from baselines.dataset import _resize_image_and_mask
        from eval.scr_analysis import compute_target_scr

        # 1. {0, 1} binary masks must not lose targets in either StreamYOLO or Baseline loaders
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "images" / "s1").mkdir(parents=True)
            (tmp / "masks" / "s1").mkdir(parents=True)
            img = np.full((64, 64), 40, dtype=np.uint8)
            msk01 = np.zeros((64, 64), dtype=np.uint8)
            msk01[20:22, 20:22] = 1  # {0, 1} binary mask instead of {0, 255}
            cv2.imwrite(str(tmp / "images/s1/0000.png"), img)
            cv2.imwrite(str(tmp / "masks/s1/0000.png"), msk01)
            manifest = save_split_manifest(
                {
                    "splits": {"train": [], "val": [], "test": ["s1"]},
                    "frames": {"s1": ["s1/0000.png"]},
                    "masks": {"s1": ["s1/0000.png"]},
                },
                tmp / "m.json",
            )
            sy_ds = StreamYOLOIRSTDDataset(manifest, "test", tmp / "images", tmp / "masks", img_size=(64, 64))
            bl_ds = BaselineSingleFrameDataset(manifest, "test", tmp / "images", tmp / "masks", img_size=(64, 64))
            self.assertEqual(len(sy_ds[0]["gt_boxes_orig"]), 1)
            self.assertEqual(len(bl_ds[0]["gt_boxes_orig"]), 1)
            self.assertGreater(float(bl_ds[0]["mask"].sum().item()), 0.0)

        # 2. Downscaling 1-px target mask must preserve the target pixel
        big_img = np.zeros((1080, 1920), dtype=np.uint8)
        big_msk = np.zeros((1080, 1920), dtype=np.uint8)
        big_msk[500, 900] = 255
        _, small_msk = _resize_image_and_mask(big_img, big_msk, (512, 512))
        self.assertGreater(int((small_msk > 0).sum()), 0)

        # 3. compute_box_ap must not overwrite duplicate image_id entries
        dup_records = [
            {"image_id": "dup", "height": 64, "width": 64, "gt_boxes": [[10, 10, 12, 12]], "pred_boxes": [[10, 10, 12, 12]], "pred_scores": [0.9]},
            {"image_id": "dup", "height": 64, "width": 64, "gt_boxes": [[30, 30, 32, 32]], "pred_boxes": [[30, 30, 32, 32]], "pred_scores": [0.8]},
        ]
        self.assertAlmostEqual(compute_box_ap(dup_records, criterion="center_distance", threshold=3.0), 1.0, places=5)

        # 4. Constant-background SCR must not blow up to 1e6
        const_img = np.full((64, 64), 50.0, dtype=np.float32)
        const_img[20:22, 20:22] = 60.0
        scr_val = compute_target_scr(const_img, [20, 20, 22, 22])
        self.assertLess(scr_val, 100.0)

        # 5. results/experiment_log.csv must have consistent column counts and clean fps_t4
        csv_path = Path("results/experiment_log.csv")
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            header = rows[0]
            fps_idx = header.index("fps_t4")
            for row in rows[1:]:
                self.assertEqual(len(row), len(header))
                self.assertEqual(row[fps_idx], "")


if __name__ == "__main__":
    unittest.main()
