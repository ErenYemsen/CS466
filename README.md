# Adapting StreamYOLO for Multiframe Small Target Detection (CS 466)

Özyeğin University CS 466 (Introduction to Deep Learning) Course Project.  
Proposal: [`Adapting_StreamYOLO_for_Multiframe_Small_Target_Detection.pdf`](./Adapting_StreamYOLO_for_Multiframe_Small_Target_Detection.pdf)

This repository provides the shared infrastructure for adapting **StreamYOLO-s** to multi-frame infrared small target detection (**IRSTD**, 1–10 px), benchmarking it against **DNA-Net**, **ISTDU-Net**, and **MISTNet** under unified box-level metrics ($P_d$, $F_a$, center distance, NWD), efficiency measurements (Params, FLOPs, FPS), and **SCR error analysis**.

---

## 1. Verified Official Repositories, Datasets, and Compatibility Notes

| Component | Official Source | Key Dataset / Weight Links | Colab Pro (PyTorch 2.x / CUDA 12.x) Compatibility Notes |
|---|---|---|---|
| **StreamYOLO** | [`yancie-yjr/StreamYOLO`](https://github.com/yancie-yjr/StreamYOLO) | Pretrained `StreamYOLO-s/m/l` weights: [GitHub Releases](https://github.com/yancie-yjr/StreamYOLO/releases) | Original repo targets `torch==1.7.1+cu110` and `yolox==0.3`. Do not downgrade PyTorch on Colab L4/A100/T4; move source into `streamyolo/` and apply `np.float`/`np.int` and `torch.meshgrid(..., indexing='ij')` patches (`pip install --no-deps yolox==0.3`). |
| **MIST Dataset & Baseline** | [`ShuCvlab/MIST`](https://github.com/ShuCvlab/MIST) | MIST dataset (78 train / 42 test sequences, including 11 challenging `MIST-Hard` sequences): Google Drive link in repo README | MISTNet originally uses PyTorch 1.10.1 and `natten==0.14.6`. Verify/install a compatible `natten` wheel for Colab PyTorch 2.x on Day 1–2. |
| **IRDST Dataset** | [`sun11999/RDIAN`](https://github.com/sun11999/RDIAN) | Lab page: [xzbai.buaa.edu.cn/datasets.html](http://xzbai.buaa.edu.cn/datasets.html) (Google Drive / Baidu mirrors for Real & Simulation; sequence version Baidu code `kk6h`) | Try the Google Drive Real mirror on the lab page first. Store the 40,650-frame dataset as a `.zip` in Drive and extract it to `/content/datasets/` per session. |
| **DNA-Net & ISTDU-Net** | [`XinyiYing/BasicIRSTD`](https://github.com/XinyiYing/BasicIRSTD) | Standalone repos: [`DNA-Net`](https://github.com/YeRen123455/Infrared-Small-Target-Detection), [`ISTDU-Net`](https://github.com/49709900/ISTDU-Net) | **BasicIRSTD** provides both models in a single modern PyTorch codebase, saving significant integration time. |

---

## 2. Repository Structure

```text
.
├── Adapting_StreamYOLO_for_Multiframe_Small_Target_Detection.pdf
├── configs/
│   └── experiments.yaml        # Shared dataset, threshold, ablation, and baseline configs
├── data/
│   ├── splits.py               # Leak-free sequence splits + (t-1, t) -> t pair builder
│   └── mask_to_bbox.py         # 1->3 ch IR conversion + connected-component Mask->BBox
├── eval/
│   ├── nwd.py                  # NumPy NWD/IoU matrices + PyTorch NWDLoss & HybridNWDIoULoss
│   ├── metrics.py              # Shared box-level Pd, Fa, center distance, low-IoU, NWD evaluator
│   ├── scr_analysis.py         # Local SCR calculation, binned miss-rate analysis & plotting
│   └── benchmark.py            # Params (M), FLOPs (G), and CUDA-synchronized FPS benchmarking
├── streamyolo/README.md        # Adaptation guide for Role B (StreamYOLO Lead)
├── baselines/README.md         # Integration guide for Role C (Baselines Lead)
├── notebooks/
│   └── 00_colab_setup_and_smoke_test.ipynb
├── splits/                     # Generated mist_split.json and irdst_real_split.json go here
└── tests/                      # Unit tests (python -m unittest discover -s tests -v)
```

---

## 3. 3-Person Git & Google Drive Workflow

1. **Datasets & Weights → Shared Google Drive Folder:**
   ```text
   CS466_StreamYOLO_IRSTD/
   ├── datasets/ (MIST.zip, IRDST_real.zip)
   ├── pretrained/ (streamyolo_s.pth, ...)
   └── checkpoints/ (experiment checkpoints)
   ```
   *(Never commit datasets or `.pth` weights to GitHub; `.gitignore` excludes them.)*

2. **Code → GitHub Branch Structure:**
   - `main`: Tested, stable code and committed `splits/*.json` manifests.
   - `feat/data-eval` (Role A): Split generation, shared evaluator, and SCR error analysis.
   - `feat/streamyolo` (Role B): StreamYOLO `(t-1, t) -> t` adaptation, NWD loss/SimOTA, attention ablations.
   - `feat/baselines` (Role C): BasicIRSTD (DNA-Net, ISTDU-Net) and MISTNet integration with the shared evaluator.

---

## 4. Initializing a New GitHub Repository

After creating an empty repository on GitHub, run the following commands inside this project folder:

```bash
git init
git branch -M main
git add .
git commit -m "Initialize CS466 StreamYOLO IRSTD project skeleton and core eval/data modules"
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

Then open `notebooks/00_colab_setup_and_smoke_test.ipynb` in Colab Pro to run the unit tests and smoke-test the external repository clones.
