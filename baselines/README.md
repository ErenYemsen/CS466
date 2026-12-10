# Baseline Models Integration Guide (Role C / Baselines Lead)

This directory holds lightweight adapter scripts to train and evaluate **DNA-Net**, **ISTDU-Net**, and the **MIST multi-frame baseline (MISTNet)** using the exact same dataset splits (`splits/*.json`) and box-level evaluation protocol (`eval.metrics.BoxDetectionEvaluator`).

## 1. Recommended Official Sources
- **DNA-Net & ISTDU-Net (Single-frame IRSTD):**
  - Unified toolbox: [`XinyiYing/BasicIRSTD`](https://github.com/XinyiYing/BasicIRSTD) — includes both `DNANet` and `ISTDU_Net` in one clean training/evaluation pipeline.
  - Standalone official repositories:
    - DNA-Net: [`YeRen123455/Infrared-Small-Target-Detection`](https://github.com/YeRen123455/Infrared-Small-Target-Detection)
    - ISTDU-Net: [`49709900/ISTDU-Net`](https://github.com/49709900/ISTDU-Net)
- **MIST Multi-frame Baseline (MISTNet):**
  - Official repository: [`ShuCvlab/MIST`](https://github.com/ShuCvlab/MIST)
  - *Compatibility warning:* The original repository requires `natten==0.14.6`; verify a compatible wheel for Colab Pro's PyTorch 2.x / CUDA 12.x environment on Day 1–2.

## 2. Fair Comparison Protocol (Mask → BBox Conversion)
All three baselines output pixel-level probability masks, whereas `StreamYOLO` directly predicts bounding boxes. To ensure an apples-to-apples comparison per the proposal:

1. **Follow Shared Splits:** Always load `splits/mist_split.json` and `splits/irdst_real_split.json` rather than each repository's built-in random splits.
2. **Convert Predicted Masks → Boxes:** For each test frame, extract connected-component boxes and confidence scores from the raw probability map (`float` in `[0, 1]`) via `data.mask_to_bbox.mask_to_boxes`:
   ```python
   from data.mask_to_bbox import mask_to_boxes

   gt_boxes = mask_to_boxes(gt_mask, connectivity=8, min_area=1, return_format="xyxy")
   pred_boxes, pred_scores = mask_to_boxes(
       pred_prob_map,
       threshold=0.5,
       connectivity=8,
       min_area=1,
       return_format="xyxy",
       return_scores=True,
       score_mode="max",
   )
   ```
3. **Run Shared Evaluator & SCR Analysis:** Pass all frame records to `eval.metrics.evaluate_all_criteria` and `eval.scr_analysis`.
4. **Standardized Efficiency Benchmark:** Measure `FPS`, `Params (M)`, and `FLOPs (G)` for every baseline and StreamYOLO variant on the **same GPU type (preferably T4)** with `batch_size=1` via `eval.benchmark`.
