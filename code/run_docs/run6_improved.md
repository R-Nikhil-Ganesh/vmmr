# MobileNetV2 Run 6 Improved Report: Expanded 7-Source External, `run3_letters` Color & 9-Class Body Type

**Experiment**: **Run 6 Improved** — Re-trained 5-output multi-task MobileNetV2 upgrading Run 6 across three axes:
1. **Expanded External Dataset** (`290,765` images in `EXT_DATASETS_DIR` across `7` sources: `vmmrdb`, `compcars_cctv`, `compcars_web`, `dvm`, `car1000`, `boxcars116k`, `stanford_cars`; `203,525` train / `43,620` val / `43,620` test).
2. **Upgraded Color Teacher** (`code/run3_letters_annotations.csv` — Qwen3-VL full `bfloat16` multiple-choice letters, `1,112,774` high-confidence 10-class labels + `colour_dataset`).
3. **Verified 9-Class Body Type Map** (`body_type/data/body_type_map_1235.json` — added 9th class `motorcycle` for `77` two/three-wheeler classes + `160+` Qwen3-VL-audited overrides across all `1,235` classes).

**Final Checkpoint**: [`code/run6/output_run6/stage3_multitask/models/mobilenet_v2_best.onnx`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/models/mobilenet_v2_best.onnx) (`27.34 MB`, 5 outputs)  
**Evaluation Script & Raw Results**: [`code/run6/eval_run6_improved_full.py`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/eval_run6_improved_full.py) $\to$ [`full_test_results.json`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/reports/full_test_results.json)

---

## 1. Executive Summary & Progress Over Run 5 / Run 6 v1 / `MMC_MNv2_1235`

1. **PlatesMania Test (`109,340` images)**:
   - Model Top-1 rises from `92.19%` (Run 5) $\to$ `93.27%` (Run 6 v1) $\to$ **`93.44%`** (**`+1.25 pp`** over Run 5, **`+0.17 pp`** over Run 6 v1).
   - Model Macro F1 rises from `85.65%` (Run 5) $\to$ `86.78%` (Run 6 v1) $\to$ **`87.44%`**.
   - Marginalized Make Accuracy reaches **`98.90%`** (`98.41%` Macro F1), and **9-Class Body Type Accuracy** reaches **`96.88%`** (`95.66%` Macro F1, with `motorcycle` at **`98.28%` F1**).
2. **Expanded External Generalization (`43,620` & `43,489` images)**:
   - On the new 7-source **External Test (`43,620`)**: **`96.48%`** Model Top-1, **`99.29%`** Top-5, **`98.74%`** Make, and **`96.99%`** Body Type.
   - On **`MMC_MNv2_1235` External Test (`43,489`)**: Model Top-1 surges from `77.04%` (Run 6 v1) $\to$ **`97.15%`** (**`+20.11 pp`**), outperforming `MMC_MNv2_1235` itself (`95.94%`, **`+1.21 pp`**) and reaching **`99.09%`** Make Acc.
   - On **`MMC_MNv2_1235` PlatesMania Test (`164,585`)**: **`94.66%`** Model Top-1 / **`99.17%`** Make vs. `MMC_MNv2_1235` (`92.97%` / `98.69%`).
3. **Color Classification (`run3_letters` + `colour_dataset`)**:
   - **CompCars CCTV Human GT (`33,310`)**: improves from `79.06%` (Run 6 v1) $\to$ **`82.73%`** (**`+3.67 pp`** Top-1, **`+2.84 pp`** Macro F1 to `60.08%`), closing over half the gap to `MMC_MNv2_1235` (`86.05%`).
   - **vCorR Test (`1,556`)**: holds **`93.25%`** Top-1 / **`93.41%`** Macro F1 (vs. `MMC_MNv2_1235` `83.61%`).
   - **Qwen `run3_letters` Test (`10,000`)**: **`94.07%`** Top-1 / **`90.04%`** Macro F1.
   - **Qwen `annotation_run2` Test (`9,984`)**: **`93.58%`** Top-1 (vs. `93.44%` Run 6 v1).

---

## 2. Head-to-Head Make, Model & Body Type Benchmarks

### 2.1 PlatesMania & External Splits (`Run 5` vs. `Run 6 v1` vs. `Run 6 Improved` vs. `MMC_MNv2_1235`)

| Test Split | Model | N | Model Top-1 | Model Top-5 | Model Macro F1 | Model W-F1 | Make Acc | Make MF1 | Body Acc (MF1) | CE Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PlatesMania Test** | Run 5 | 109,340 | 92.19% | 98.65% | 85.65% | 91.94% | 98.62% | 97.72% | — | 0.3580 |
| | Run 6 v1 (Stage 3) | 109,340 | 93.27% | 98.86% | 86.78% | 93.04% | 98.88% | 98.16% | 95.53% (93.97%)* | 0.3181 |
| | Run 6 Improved (Stage 1) | 109,340 | 93.22% | 98.82% | 87.09% | 93.00% | 98.85% | 98.36% | 96.40% (95.02%) | 0.3278 |
| | **Run 6 Improved (Stage 3)** | **109,340** | **93.44%** | **98.89%** | **87.44%** | **93.22%** | **98.90%** | **98.41%** | **96.88% (95.66%)** | **0.3172** |
| | `MMC_MNv2_1235` | 109,340 | 94.41% | 99.17% | 89.77% | 94.25% | 99.06% | 98.55% | — | 0.2957 |
| **External Test (43k)** | Run 6 Improved (Stage 1) | 43,620 | 96.10% | 99.20% | 79.66% | 96.14% | 98.63% | 97.83% | 96.30% (82.59%) | 0.2396 |
| | **Run 6 Improved (Stage 3)** | **43,620** | **96.48%** | **99.29%** | **80.21%** | **96.50%** | **98.74%** | **97.97%** | **96.99% (83.59%)** | **0.2238** |
| | `MMC_MNv2_1235` | 43,620 | **96.97%** | **99.38%** | **81.65%** | **96.96%** | **98.90%** | **98.30%** | — | **0.2156** |
| **MMC PlatesMania Test** | **Run 6 Improved (Stage 3)** | **164,585** | **94.66%** | **99.21%** | **89.82%** | **94.49%** | **99.17%** | **98.68%** | **97.17% (96.11%)** | **0.2725** |
| | `MMC_MNv2_1235` *(in-domain)* | 164,585 | 92.97% | 98.73% | 86.57% | 92.75% | 98.69% | 97.99% | — | 0.3519 |
| **MMC External Test** | Run 6 v1 (Stage 3) | 43,489 | 77.04% | 92.30% | 51.94% | 78.92% | 89.88% | 87.06% | — | — |
| | **Run 6 Improved (Stage 3)** | **43,489** | **97.15%** | **99.47%** | **82.28%** | **97.17%** | **99.09%** | **98.47%** | **97.26% (84.27%)** | **0.1929** |
| | `MMC_MNv2_1235` *(in-domain)* | 43,489 | 95.94% | 99.05% | 78.59% | 95.96% | 98.43% | 97.58% | — | 0.2588 |

*\*Run 6 v1 used the earlier 8-class body-type map without `motorcycle` or the Tier 2 visual audit overrides.*

### 2.2 Per-Source Breakdown on Expanded External Test (`N = 43,620`)

| Source | N | Run 6 Improved Top-1 | Run 6 Improved Top-5 | Run 6 Improved Make | Run 6 Improved Body | `MMC_MNv2_1235` Top-1 | `MMC_MNv2_1235` Make |
|---|---:|---:|---:|---:|---:|---:|---:|
| `compcars_cctv` | 5,336 | 98.84% | **99.64%** | **99.68%** | 98.86% | **98.86%** | **99.68%** |
| `dvm` | 4,665 | 98.41% | 99.76% | 99.81% | 97.83% | **98.65%** | **99.83%** |
| `vmmrdb` | 24,096 | 96.68% | 99.24% | 98.49% | 97.16% | **97.10%** | **98.75%** |
| `compcars_web` | 4,746 | 96.23% | 99.64% | **99.14%** | 96.31% | **96.90%** | 99.05% |
| `car1000` | 3,231 | 93.10% | 99.38% | 99.23% | 95.91% | **94.74%** | **99.35%** |
| `stanford_cars` | 616 | 91.88% | 99.19% | 98.86% | 92.05% | **93.02%** | **99.19%** |
| `boxcars116k` | 930 | 84.19% | 93.98% | 90.75% | 88.28% | **84.84%** | **90.97%** |

---

## 3. 9-Class Body Type Performance (`body_type_predictions`)

| Body Type | PlatesMania Support | PlatesMania P / R / F1 | External 43k Support | External P / R / F1 |
|---|---:|---:|---:|---:|
| `sedan` | 27,408 | 95.36% / 97.26% / **96.30%** | 17,148 | 96.59% / 97.74% / **97.16%** |
| `suv` | 27,321 | 98.55% / 98.81% / **98.68%** | 13,349 | 98.60% / 98.57% / **98.58%** |
| `van` | 18,951 | 98.03% / 98.03% / **98.03%** | 3,761 | 97.81% / 97.37% / **97.59%** |
| `hatchback` | 13,259 | 96.35% / 93.77% / **95.04%** | 4,636 | 95.99% / 94.00% / **94.99%** |
| `coupe` | 7,821 | 95.85% / 95.36% / **95.60%** | 2,670 | 94.56% / 93.11% / **93.83%** |
| `pickup` | 6,851 | 95.99% / 95.75% / **95.87%** | 1,517 | 94.92% / 94.79% / **94.85%** |
| **`motorcycle`** | **4,145** | **98.57% / 98.00% / 98.28%** | 0 | — |
| `wagon` | 2,089 | 91.69% / 86.60% / **89.07%** | 398 | 89.69% / 80.90% / **85.07%** |
| `convertible` | 1,495 | 96.22% / 91.91% / **94.01%** | 141 | 91.91% / 88.65% / **90.25%** |
| **Overall** | **109,340** | **96.88%** Acc (`95.66%` Macro F1) | **43,620** | **96.99%** Acc (`83.59%` Macro F1*) |

*\*External Macro F1 includes `0.0%` on `motorcycle` because the External dataset contains 0 motorcycle samples (`support=0`); across the 8 present External body types, Macro F1 is `94.04%`.*

---

## 4. 10-Class Color Classification Benchmarks (`color_predictions`)

### 4.1 Aggregate Comparison

| Benchmark | N | Run 6 v1 | **Run 6 Improved** | `MMC_MNv2_1235` |
|---|---:|---:|---:|---:|
| **CompCars CCTV Human GT** | 33,310 | 79.06% (`57.24%` MF1) | **82.73%** (`60.08%` MF1) | **86.05%** (`67.98%` MF1) |
| **vCorR Test (`colour_dataset/test`)** | 1,556 | **93.44%** (`93.80%` MF1) | **93.25%** (`93.41%` MF1) | 83.61% (`83.37%` MF1) |
| **Qwen `run3_letters` Test** | 10,000 | — | **94.07%** (`90.04%` MF1) | **95.37%** (`92.56%` MF1) |
| **Qwen `annotation_run2` Test** | 9,984 | 93.44% (`88.75%` MF1) | **93.58%** (`88.29%` MF1) | **94.43%** (`90.51%` MF1) |

### 4.2 Per-Color F1 Breakdown (Run 6 Improved vs. `MMC_MNv2_1235`)

| Color | CompCars GT (`33,310`) | vCorR Test (`1,556`) | Qwen `run3_letters` (`10,000`) |
|---|---:|---:|---:|
| **Black** | 88.5% vs `90.4%` | **95.9%** vs `84.2%` | 94.1% vs `95.2%` |
| **White** | 92.1% vs `95.2%` | **93.3%** vs `85.7%` | 96.7% vs `97.2%` |
| **Silver/Grey** | 80.0% vs `84.0%` | **90.0%** vs `80.6%` | 92.8% vs `94.4%` |
| **Red** | 91.8% vs `92.6%` | **94.7%** vs `77.8%` | 98.1% vs `98.2%` |
| **Blue** | 67.6% vs `71.1%` | **99.1%** vs `94.5%` | 92.6% vs `94.8%` |
| **Yellow** | 57.6% vs `65.7%` | **93.8%** vs `93.2%` | 94.3% vs `95.7%` |
| **Brown** | 13.5% vs `46.3%` | **86.6%** vs `75.7%` | 84.3% vs `88.6%` |
| **Champagne** | 9.6% vs `23.6%` | **89.3%** vs `80.0%` | 83.6% vs `89.3%` |
| **Green** | 33.2% vs `48.3%` | 97.9% vs 97.9% | 88.3% vs `92.1%` |
| **Purple** | **67.0%** vs `62.4%` | **93.6%** vs `64.0%` | 75.6% vs `80.0%` |

- Switching to `run3_letters` lifted **CompCars CCTV Human GT** by **`+3.67 pp`** (`79.06%` $\to$ `82.73%`), notably boosting `White` (`85.7%` $\to$ `92.1%` F1), `Red` (`84.7%` $\to$ `91.8%`), `Silver/Grey` (`75.9%` $\to$ `80.0%`), and `Purple` (`63.0%` $\to$ `67.0%`).
- `Brown` (`13.5%`) and `Champagne` (`9.6%`) on CompCars CCTV remain lower than `MMC_MNv2_1235` (`46.3%` / `23.6%`) because Run 6 merges `beige`/`gold` into `Champagne` before training and includes `colour_dataset` (`vCorR`), whereas `MMC` supervises on 13 distinct color classes without `colour_dataset`.

---

## 5. 3-Stage Training Progression & ONNX Runtime Verification

- **Stage 1 (`stage1_mm/`, 15 epochs)**: Best mean val loss **`0.2855`** at Epoch 15 (Val PM `93.33%`, Val EXT `96.00%`).
- **Stage 2 (`color_probe/`, 10-class)**: Selected **`L13`** (`features[13]`, `32×32`, `96ch`) with `64.03%` Top-1 / `63.55%` Macro F1 on MLP probe.
- **Stage 3 (`stage3_multitask/`, 12 epochs)**: Best mean val loss **`0.2729`** at **Epoch 12** (Val PM `93.55%`, Val EXT `96.33%`, Val Color `92.32%` / peak `92.77%` at Epoch 11).

| Epoch | Train Loss | Train Acc | Val PM Loss | Val PM Acc | Val EXT Loss | Val EXT Acc | Val Color Loss | Val Color Acc | Mean Val Loss |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.8168 | 92.38% | 0.3271 | 93.16% | 0.2471 | 95.87% | 0.2912 | 90.13% | 0.2871 |
| 6 | 1.6869 | 92.81% | 0.3256 | 93.46% | 0.2453 | 96.18% | 0.2490 | 92.19% | 0.2854 |
| 11 | 1.6550 | 93.11% | 0.3152 | 93.52% | 0.2332 | **96.33%** | 0.2425 | **92.77%** | 0.2742 |
| **12 (Best)** | **1.6534** | **93.11%** | **0.3140** | **93.55%** | **0.2317** | **96.33%** | **0.2408** | 92.32% | **`0.2729`** |

- **ONNX Verification ([`verify_multitask_onnx.py`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/color_distillation/verify_multitask_onnx.py))**:
  - Outputs: `predictions [B, 1235]`, `body_type_predictions [B, 9]`, `color_predictions [B, 10]`, `embeddings [B, 1280]`, `class_maps [B, 1235, 16, 16]` (`27.34 MB`).
  - GPU Latency (`CUDAExecutionProvider`): **`1.220 ms`** (`819.4 FPS` at `B=1`), **`1.098 ms/img`** (`910.4 FPS` at `B=32`), **`1.200 ms/img`** (`833.2 FPS` at `B=64`).
  - Sample Check (`256` `run3_letters` test images): **`248/256` (`96.9%`)** Model Accuracy, **`238/256` (`93.0%`)** Color Agreement.

---

## 6. Generated Artifacts
- [`code/run6/output_run6/stage3_multitask/reports/full_test_results.json`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/reports/full_test_results.json)
- [`code/run6/output_run6/stage3_multitask/reports/classwise_make_acc_external.csv`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/reports/classwise_make_acc_external.csv)
- [`code/run6/output_run6/stage3_multitask/reports/classwise_model_acc_external.csv`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/reports/classwise_model_acc_external.csv)
