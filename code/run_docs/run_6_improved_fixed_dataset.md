# MobileNetV2 Run 6 Improved (Fixed Dataset & 13-Class Color Head)

**Experiment**: **Run 6 Improved — Fixed External Color Dataset (`annotation_run3_updated`), 13-Class Color Supervision (`13 → 10` at inference), No `ColorJitter`, 15 Epochs**  
**Checkpoint**: [`code/run6/output_run6/stage3_multitask/models/mobilenet_v2_best.onnx`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/models/mobilenet_v2_best.onnx) (`27.36 MB`, 5 outputs, best at Epoch 10)  
**Annotation File**: [`main_branch_artifacts/annotation_run3_updated/annotations.csv`](file:///home/researchadmin/Econ-n/main_branch_artifacts/annotation_run3_updated/annotations.csv) (`1,171,376` rows; `1,124,305` with `color_conf >= 0.75`)  
**Evaluation Outputs**:
- [`full_test_results.json`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/reports/full_test_results.json) ([`eval_run6_improved_full.py`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/eval_run6_improved_full.py))
- [`color_apples_to_apples.json`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/reports/color_apples_to_apples.json) ([`eval_color_comparison.py`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/eval_color_comparison.py))
- [`training_history.csv`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/reports/training_history.csv)

---

## 1. What Changed vs. Previous Run 6 Improved

1. **Fixed External Color Supervision Gap (`2.4×` more external color labels)**:
   - Previously, `run3_letters_annotations.csv` only covered `31,659` external images (`color_conf >= 0.75`), leaving ~`85%` of external training samples (`--ext-fraction 0.2`) with `color_label = IGNORE_INDEX`.
   - [`build_run6_color_annotations.py`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/build_run6_color_annotations.py) merged `run3_letters_annotations.csv` with **`44,827`** external color labels from `MMC_MNv2_1235/REPORTS/comp_annotations.csv` (`+30,309` `dvm` + `+14,518` `compcars_cctv`), bringing external `color_conf >= 0.75` coverage to **`76,486`** (`compcars_cctv`: `33,894`, `dvm`: `30,309`, `boxcars116k`: `5,145`, `stanford_cars`: `4,127`, `compcars_web`: `3,011`).
2. **13-Class Color Supervision (`--color-classes 13`, `13 → 10` at inference)**:
   - Trained `color_tail` (`L13`, `96ch @ 32×32`) natively on all `13` Qwen colors (`white, black, silver, gray, red, blue, green, yellow, orange, brown, beige, gold, other`), with vCorR (`colour_dataset`, `10,373` images) mapped via `FOLDER_TO_COLOR13` (`grey → gray`, `tan → beige`, `purple → other`, `pink → red`).
   - Evaluated in 10-class benchmarks by summing softmax probabilities (`softmax(logits) @ MAP_13_TO_10`).
3. **No `ColorJitter` (`--no-color-jitter`) & 15-Epoch Schedule + Auto-Resume**:
   - Disabled brightness/contrast/saturation/gain/grayscale jitter in `augment_batch()` ([`train_common.py`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/train_common.py)) during Stage 3, trained for `15` epochs with `--resume-auto` (`last_checkpoint.pt`).

---

## 2. Executive Summary

| Benchmark | Metric | Prev Run 6 (10-cls / 12ep) | Prev Run 6 (13-cls, old data) | **New Run 6 (Fixed Data, 13→10)** | `MMC_MNv2_1235` |
|---|---|---:|---:|---:|---:|
| **CompCars CCTV GT** (`33,310`) | Color Top-1 / MF1 | `82.73%` / `60.08%` | `82.66%` / `60.77%` | **`85.75%`** / **`66.66%`** | `86.05%` / `67.98%` |
| **vCorR Test** (`1,556`) | Color Top-1 / MF1 | `93.25%` / `93.41%` | `93.77%` / `93.98%` | **`93.32%`** / **`93.38%`** | `83.61%` / `83.37%` |
| **Qwen `run3_letters` Test** (`10,000`) | Color Top-1 / MF1 | `94.07%` / `90.04%` | `93.80%` / `90.21%` | **`94.05%`** / **`90.48%`** | `95.37%` / `92.56%` |
| **Qwen `annotation_run2` Test** (`9,984`) | Color Top-1 / MF1 | `93.58%` / `88.29%` | `93.35%` / `86.94%` | **`93.37%`** / **`87.09%`** | `94.43%` / `90.51%` |
| **Run 6 PlatesMania Test** (`109,340`) | Model / Make / Body | `93.44%` / `98.90%` / `96.88%` | `93.40%` / `98.91%` / `96.89%` | **`93.39%` / `98.91%` / `96.88%`** | `94.41%` / `99.06%` / — |
| **Run 6 External Test** (`43,620`) | Model / Make / Body | `96.48%` / `98.74%` / `96.99%` | `96.47%` / `98.73%` / `96.97%` | **`96.49%` / `98.73%` / `96.96%`** | `96.97%` / `98.90%` / — |
| **MMC PlatesMania Test** (`164,585`) | Model / Make / Body | `94.66%` / `99.17%` / `97.17%` | `94.63%` / `99.18%` / `97.16%` | **`94.62%` / `99.18%` / `97.18%`** | `92.97%` / `98.69%` / — |
| **MMC External Test** (`43,489`) | Model / Make / Body | `97.15%` / `99.09%` / `97.26%` | `97.16%` / `99.10%` / `97.28%` | **`97.16%` / `99.11%` / `97.28%`** | `95.94%` / `98.43%` / — |

- **CompCars CCTV Human GT jumped `+3.09 pp` Top-1 (`+5.89 pp` Macro F1)** simply from fixing the external color labels (`82.66% → 85.75%`), closing 91% of the gap to `MMC_MNv2_1235` (`86.05%`) while maintaining **`+9.71 pp`** over MMC on `vCorR Test` (`93.32%` vs. `83.61%`).

---

## 3. Training Progression (`15` Epochs)

From [`training_history.csv`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/reports/training_history.csv):
- **Epoch 1**: `Train Acc 92.45%` | `Val PM 93.20%` | `Val EXT 95.95%` | `Val Color (vCorR) 88.26%` | `mean loss 0.2882`
- **Epoch 10 (Best Checkpoint Saved)**: `Train Acc 93.19%` | `Val PM 93.53%` | `Val EXT 96.33%` | `Val Color (vCorR) 90.32%` | **`mean loss 0.2694`**
- **Epoch 15 (Final)**: `Train Acc 93.27%` | `Val PM 93.62%` | `Val EXT 96.35%` | `Val Color (vCorR) 91.55%` | `mean loss 0.2718`

---

## 4. Detailed Color Benchmarks & Per-Class Breakdown

### 4.1 Apples-to-Apples Color Comparison (`eval_color_comparison.py`)

| Benchmark | Model | N | Top-1 | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|
| **CompCars CCTV GT** | `prev_qwen_mlp512x2` | 33,310 | 75.48% | 49.61% | 73.43% |
| | `prev_vcorr_mlp` | 33,310 | 4.58% | 7.66% | 6.09% |
| | **`run6_stage3_L13` (13→10, fixed)** | **33,310** | **85.83%** | **66.79%** | **84.59%** |
| **vCorR Test** | `prev_qwen_mlp512x2` | 1,556 | 61.25% | 57.10% | 60.01% |
| | `prev_vcorr_mlp` | 1,556 | 78.28% | 77.85% | 78.54% |
| | **`run6_stage3_L13` (13→10, fixed)** | **1,556** | **93.57%** | **93.71%** | **93.58%** |
| **Qwen `run2` Test (10k)** | `prev_qwen_mlp512x2` | 9,620 | 78.34% | 67.17% | 77.84% |
| | `prev_vcorr_mlp` | 9,620 | 28.13% | 27.17% | 31.89% |
| | **`run6_stage3_L13` (13→10, fixed)** | **9,620** | **93.27%** | **87.04%** | **93.21%** |

### 4.2 CompCars CCTV GT Per-Color Breakdown (`N = 33,310`)

| Color | Support | New Run 6 (`P / R / F1`) | Prev Run 6 F1 | `MMC_MNv2_1235` F1 | Delta vs. Prev Run 6 |
|---|---:|---|---:|---:|---:|
| **Black** | 11,992 | `84.1 / 96.3 / 89.8` | 88.2% | 90.4% | `+1.6 pp` |
| **White** | 5,765 | `98.7 / 90.4 / 94.4` | 91.9% | 95.2% | `+2.5 pp` |
| **Silver/Grey** | 8,985 | `79.9 / 87.1 / 83.3` | 79.9% | 84.0% | `+3.4 pp` |
| **Red** | 2,605 | `96.5 / 91.6 / 94.0` | 92.0% | 92.6% | **`+2.0 pp`** |
| **Blue** | 1,022 | `95.6 / 61.1 / 74.5` | 69.3% | 71.1% | **`+5.2 pp`** |
| **Yellow** | 824 | `87.8 / 60.3 / 71.5` | 57.4% | 65.7% | **`+14.1 pp`** |
| **Brown** | 1,139 | `61.8 / 24.4 / 35.0` | 14.1% | 46.3% | **`+20.9 pp`** |
| **Champagne** | 651 | `34.9 /  9.1 / 14.4` | 10.8% | 23.6% | **`+3.6 pp`** |
| **Green** | 198 | `60.4 / 32.3 / 42.1` | 36.1% | 48.3% | **`+6.0 pp`** |
| **Purple** | 129 | `87.7 / 55.0 / 67.6` | 68.0% | 62.4% | `-0.4 pp` |

### 4.3 Diagnostics Summary (`diagnose_run6_shortcomings.py`)
- **CompCars CCTV Confidence Calibration**: `77.8%` of predictions have `conf >= 0.9` at **`94.10%`** accuracy (`mean conf ok=0.948`, `err=0.773`). Remaining errors are dark/low-saturation CCTV shades (`Brown → black 46.6% / Silver/Grey 24.8%`, `Champagne → Silver/Grey 71.0% / black 16.6%`, `Green → black 58.6%`).
- **PlatesMania Qwen Test (`10,000`)**: `92.69%` (13-class, `87.99%` MF1) / `93.86%` (10-class, `90.06%` MF1); `79.9%` of predictions have `conf >= 0.9` at **`98.56%`** accuracy.
- **External Qwen Test (`4,648`)**: `92.51%` (13-class) / `94.30%` (10-class) — `boxcars116k` `96.01%`, `stanford_cars` `95.51%`, `compcars_web` `95.19%`, `compcars_cctv` `93.46%`.

---

## 5. External 43k Per-Source Breakdown (`Make / Model / Body Type`)

| Source | N | Run 6 Model | Run 6 Make | Run 6 Body | `MMC_MNv2_1235` Model |
|---|---:|---:|---:|---:|---:|
| `compcars_cctv` | 5,336 | 98.82% | 99.70% | 98.88% | 98.86% |
| `dvm` | 4,665 | 98.39% | 99.81% | 97.92% | 98.65% |
| `vmmrdb` | 24,096 | 96.74% | 98.49% | 97.11% | 97.10% |
| `compcars_web` | 4,746 | 96.23% | 99.01% | 96.23% | 96.90% |
| `car1000` | 3,231 | 92.97% | 99.16% | 96.19% | 94.74% |
| `stanford_cars` | 616 | 91.23% | 98.86% | 91.88% | 93.02% |
| `boxcars116k` | 930 | 84.19% | 90.86% | 87.31% | 84.84% |

---

## 6. ONNX Verification & Latency (`CUDAExecutionProvider`)

- **Model**: `mobilenet_v2_best.onnx` (`27.36 MB`)
- **Verified 5 Outputs**:
  - `predictions`: `['batch_size', 1235]`
  - `body_type_predictions`: `['batch_size', 9]`
  - `color_predictions`: `['batch_size', 13]`
  - `embeddings`: `['batch_size', 1280]`
  - `class_maps`: `['batch_size', 1235, 16, 16]`
- **Latency**:
  - `B=1`: **`1.22 ms/img`** (`819.8 FPS`)
  - `B=32`: **`1.104 ms/img`** (`905.6 FPS`)
  - `B=64`: **`1.195 ms/img`** (`837.0 FPS`)
