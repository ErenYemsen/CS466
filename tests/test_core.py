"""Unit tests for mask conversion, NWD loss/similarity, evaluator, and SCR analysis."""

import unittest

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore[assignment]
    HAS_NUMPY = False

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


@unittest.skipUnless(HAS_NUMPY, "NumPy is required for mask/metrics/SCR tests")
class TestCoreNumPy(unittest.TestCase):
    def test_gray_to_3ch_and_mask_to_boxes(self) -> None:
        from data.mask_to_bbox import cxcywh_to_xyxy, gray_to_3ch, mask_to_boxes, xyxy_to_cxcywh

        gray = np.full((16, 20), 128, dtype=np.uint8)
        rgb = gray_to_3ch(gray)
        self.assertEqual(rgb.shape, (16, 20, 3))
        self.assertTrue(np.all(rgb[:, :, 0] == 128))

        # 1-pixel target at (x=5, y=3) + 2x2 target at x=[10..11], y=[8..9]
        prob_mask = np.zeros((16, 20), dtype=np.float32)
        prob_mask[3, 5] = 0.9
        prob_mask[8:10, 10:12] = 0.75

        boxes, scores = mask_to_boxes(
            prob_mask,
            threshold=0.5,
            connectivity=8,
            min_area=1,
            return_format="xyxy",
            return_scores=True,
        )
        self.assertEqual(boxes.shape, (2, 4))
        self.assertTrue(np.allclose(boxes[0], [5.0, 3.0, 6.0, 4.0]))
        self.assertTrue(np.allclose(boxes[1], [10.0, 8.0, 12.0, 10.0]))
        self.assertTrue(np.allclose(scores, [0.9, 0.75]))

        padded = mask_to_boxes(prob_mask, threshold=0.5, pad=1, return_format="xyxy")
        self.assertTrue(np.allclose(padded[0], [4.0, 2.0, 7.0, 5.0]))

        roundtrip = cxcywh_to_xyxy(xyxy_to_cxcywh(boxes))
        self.assertTrue(np.allclose(roundtrip, boxes))

    def test_nwd_matrix_properties(self) -> None:
        from eval.nwd import compute_nwd_matrix_np

        b1 = np.array([[10.0, 10.0, 12.0, 12.0], [30.0, 30.0, 32.0, 32.0]])
        b2 = np.array([[10.0, 10.0, 12.0, 12.0], [13.0, 10.0, 15.0, 12.0]])
        nwd = compute_nwd_matrix_np(b1, b2, C=6.0, box_format="xyxy")

        self.assertEqual(nwd.shape, (2, 2))
        self.assertAlmostEqual(nwd[0, 0], 1.0, places=4)
        # Non-overlapping nearby box [13,10,15,12] vs [10,10,12,12] still gets meaningful similarity
        self.assertGreater(nwd[0, 1], 0.5)
        self.assertGreater(nwd[0, 1], nwd[1, 1])

    def test_box_detection_evaluator_and_all_criteria(self) -> None:
        from eval.metrics import BoxDetectionEvaluator, evaluate_all_criteria

        records = [
            {
                "image_id": "seq1/000",
                "height": 64,
                "width": 64,
                "gt_boxes": [[10.0, 10.0, 12.0, 12.0], [40.0, 40.0, 42.0, 42.0]],
                "pred_boxes": [[11.0, 10.0, 13.0, 12.0], [5.0, 5.0, 7.0, 7.0]],
                "pred_scores": [0.95, 0.60],
            },
            {
                "image_id": "seq1/001",
                "height": 64,
                "width": 64,
                "gt_boxes": [[20.0, 20.0, 22.0, 22.0]],
                "pred_boxes": [[20.0, 20.0, 22.0, 22.0]],
                "pred_scores": [0.90],
            },
        ]

        ev = BoxDetectionEvaluator(criterion="center_distance", threshold=3.0)
        for rec in records:
            ev.update(**rec)
        summary = ev.compute()

        # 3 GT total, 2 matched (1 in frame 0 shifted by 1 px, 1 exact in frame 1), 1 FP
        self.assertEqual(summary["gt_targets"], 3)
        self.assertEqual(summary["tp"], 2)
        self.assertEqual(summary["fp"], 1)
        self.assertEqual(summary["fn"], 1)
        self.assertAlmostEqual(summary["Pd"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(summary["Fa_per_frame"], 0.5, places=6)
        self.assertAlmostEqual(summary["mean_center_dist_px"], 0.5, places=6)

        all_res = evaluate_all_criteria(records, center_thresh=3.0, iou_thresh=0.1, nwd_thresh=0.5)
        self.assertEqual(set(all_res.keys()), {"center_distance", "low_iou", "nwd"})
        self.assertEqual(all_res["low_iou"]["tp"], 2)
        self.assertEqual(all_res["nwd"]["tp"], 2)

    def test_scr_computation_and_binning(self) -> None:
        from eval.scr_analysis import analyze_errors_by_scr, compute_target_scr

        rng = np.random.default_rng(42)
        img = rng.normal(loc=50.0, scale=2.0, size=(64, 64))
        img[20:22, 20:22] = 80.0  # bright target (SCR ~ 15)
        img[45:47, 45:47] = 53.0  # dim target (SCR ~ 1.5)

        bright_scr = compute_target_scr(img, [20, 20, 22, 22], other_boxes=[[45, 45, 47, 47]])
        dim_scr = compute_target_scr(img, [45, 45, 47, 47], other_boxes=[[20, 20, 22, 22]])
        self.assertGreater(bright_scr, 10.0)
        self.assertLess(dim_scr, 3.0)

        records = [
            {"scr": dim_scr, "matched": False, "center_dist": None},
            {"scr": bright_scr, "matched": True, "center_dist": 0.5},
        ]
        binned = analyze_errors_by_scr(records, bins=(0.0, 2.0, 5.0, 10.0, float("inf")))
        self.assertEqual(binned[-1]["tp"], 1)
        self.assertEqual(binned[-1]["miss_rate"], 0.0)

    def test_threshold_sweep_and_reporting(self) -> None:
        from pathlib import Path
        import tempfile
        from eval.metrics import sweep_score_thresholds
        from eval.reporting import generate_comparison_report, save_run_result_json

        records = [
            {
                "image_id": "seq1/000",
                "height": 64,
                "width": 64,
                "gt_boxes": [[10.0, 10.0, 12.0, 12.0]],
                "pred_boxes": [[10.0, 10.0, 12.0, 12.0], [40.0, 40.0, 42.0, 42.0]],
                "pred_scores": [0.18, 0.06],
            }
        ]
        sweep = sweep_score_thresholds(records, thresholds=(0.05, 0.1, 0.15, 0.25))
        self.assertEqual(sweep["best_threshold"], 0.1)
        self.assertAlmostEqual(sweep["best_metrics"]["f1"], 1.0, places=6)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            res_dir = tmp / "results"
            out_dir = tmp / "report"
            sample_result = {
                "run_name": "streamyolo_s_nwd",
                "dataset": "MIST",
                "threshold": 0.1,
                "meta": {
                    "model_family": "streamyolo",
                    "backbone": "streamyolo_s",
                    "loss": "nwd",
                    "nwd_c": 6.0,
                    "use_nwd_in_simota": True,
                    "attention": "none",
                    "seed": 42,
                },
                "metrics": {
                    "center_distance": {"Pd": 0.9, "Fa_per_frame": 0.1, "Fa_pixel_rate": 1e-5, "mean_center_dist_px": 0.8},
                    "low_iou": {"Pd": 0.85},
                    "nwd": {"Pd": 0.88},
                },
                "scr_analysis": [
                    {"bin_label": "[0, 2)", "miss_rate": 0.3, "count": 10},
                    {"bin_label": "[2, 5)", "miss_rate": 0.1, "count": 10},
                ],
                "benchmark": {"params_m": 9.0, "flops_g": 18.2, "fps": 120.5},
            }
            save_run_result_json(sample_result, res_dir / "streamyolo_s_nwd_eval.json")
            summary = generate_comparison_report(res_dir, out_dir)
            self.assertEqual(summary["num_runs"], 1)
            self.assertTrue((out_dir / "experiment_log.csv").exists())
            self.assertTrue((out_dir / "summary_table.md").exists())
            self.assertTrue((out_dir / "scr_comparison.png").exists())
            self.assertTrue((out_dir / "pd_vs_fps.png").exists())


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "PyTorch and NumPy are required for NWDLoss tests")
class TestNWDTorch(unittest.TestCase):
    def test_nwd_and_hybrid_loss_backward(self) -> None:
        from eval.nwd import HybridNWDIoULoss, NWDLoss

        preds = torch.tensor([[10.0, 10.0, 2.0, 2.0], [30.0, 30.0, 3.0, 3.0]], requires_grad=True)
        targets = torch.tensor([[14.0, 10.0, 2.0, 2.0], [30.0, 30.0, 3.0, 3.0]])

        loss_fn = NWDLoss(C=6.0, box_format="cxcywh")
        loss = loss_fn(preds, targets)
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        # Non-overlapping first box still receives non-zero gradient
        self.assertGreater(preds.grad[0].abs().sum().item(), 0.0)

        preds2 = preds.detach().clone().requires_grad_(True)
        hybrid_fn = HybridNWDIoULoss(nwd_weight=0.7, C=6.0, box_format="cxcywh")
        hybrid_loss = hybrid_fn(preds2, targets)
        hybrid_loss.backward()
        self.assertGreater(preds2.grad[0].abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
