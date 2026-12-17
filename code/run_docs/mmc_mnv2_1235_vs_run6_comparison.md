# In-Depth Comparison: `MMC_MNv2_1235` vs. `Run 6 Stage 3` (Make, Model & Color)

**Models Compared**:
- **`MMC_MNv2_1235`**: [`/home/researchadmin/Econ/Models/MMC_MNv2_1235/OUTPUTS/mmc_mnv2_1235.onnx`](file:///home/researchadmin/Econ/Models/MMC_MNv2_1235/OUTPUTS/mmc_mnv2_1235.onnx)
- **`Run 6 Stage 3`**: [`code/run6/output_run6/stage3_multitask/models/mobilenet_v2_best.onnx`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/models/mobilenet_v2_best.onnx)

**Evaluation Script & Raw Results**:
- Script: [`code/run6/compare_mmc_vs_run6.py`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/compare_mmc_vs_run6.py)
- JSON Output: [`code/run6/output_run6/stage3_multitask/reports/mmc_vs_run6_comparison.json`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/reports/mmc_vs_run6_comparison.json)
- Methodology: Both models share the **exact same 1,235-class `class_to_idx` taxonomy** across 35 makes. Each model was evaluated using its **native preprocessing** (`MMC_MNv2_1235`: uncropped `512×512` bilinear; `Run 6`: `15%` top crop on PlatesMania, `5%` bottom crop on External `bbox_* < 0` / CompCars, antialiased bilinear `512×512`) across **all** test splits.

---

## 1. Executive Summary

| Dimension | `MMC_MNv2_1235` | `Run 6 Stage 3` | Winner / Takeaway |
|---|---:|---:|---|
| **Run 6 PlatesMania Test** (`N=109,331`) | **94.41%** Model / **99.06%** Make | 93.27% Model / 98.88% Make | `MMC` (+1.14 pp Model, +0.18 pp Make; *note split overlap*) |
| **MMC PlatesMania Test** (`N=164,585`) | 92.97% Model / 98.69% Make | **94.67%** Model / **99.17%** Make | `Run 6` (+1.70 pp Model, +0.48 pp Make; *note split overlap*) |
| **Run 6 External Test** (`N=5,205`) | 92.60% Model / **98.44%** Make | **92.81%** Model / 97.16% Make | Tie on Model (`+0.21 pp` Run 6); **`MMC` +1.28 pp on Make** & **+1.25 pp Top-5** |
| **MMC External Test** (`N=43,489`) | **95.94%** Model / **98.43%** Make | 77.04% Model / 89.88% Make | **`MMC` (+18.90 pp Model)** — Run 6 never trained on VMMRdb/DVM/Car1000 |
| **Color: CompCars CCTV GT** (`N=33,310`) | **86.05%** (`67.98%` Macro F1) | 79.06% (`57.24%` Macro F1) | **`MMC` (+6.99 pp Top-1, +10.74 pp Macro F1)** |
| **Color: vCorR Test** (`N=1,556`) | 83.61% (`83.37%` Macro F1) | **93.44%** (`93.80%` Macro F1) | **`Run 6` (+9.83 pp Top-1, +10.43 pp Macro F1)** |
| **Color: Qwen `run2` Test** (`N=10,000`) | **94.43%** (`90.51%` Macro F1) | 93.44% (`88.75%` Macro F1) | **`MMC` (+0.99 pp Top-1, +1.76 pp Macro F1)** |
| **GPU Latency (`B=1` / `B=64`)** | **1.072 ms** (`933 FPS`) / **1.110 ms** | 1.208 ms (`828 FPS`) / 1.193 ms | `MMC` (~11% faster, 21.28 MB vs 27.34 MB) |

> [!NOTE]
> **Why each model wins on the other's PlatesMania split**: `MMC_MNv2_1235` and `Run 6` were trained on different random train/val/test partitions of PlatesMania (`164k` vs `109k` test). On their own held-out PlatesMania test splits, both are virtually neck-and-neck (`92.97%` for `MMC` vs. `93.27%` for `Run 6` Model Top-1; `98.69%` vs. `98.88%` Make Acc).

---

## 2. Architecture & Training Recipe Comparison

| Feature | `MMC_MNv2_1235` | `Run 6 Stage 3` |
|---|---|---|
| **Backbone & Pooling** | MobileNetV2, GeM ($p=3.0$), `per_class` make gating | MobileNetV2, GeM ($p=3.0$), `per_class` make gating |
| **Color Tap & Tail** | `features[0:14]` (`L13`, 96ch @ `32×32`) + `color_tail` | `features[0:14]` (`L13`, 96ch @ `32×32`) + `color_tail` |
| **Output Heads** | 2 heads: `model_logits` (`1235`), `color_logits` (`13`) | 5 outputs: `predictions` (`1235`), `body_type_predictions` (`8`), `color_predictions` (`10`), `embeddings` (`1280`), `class_maps` |
| **ONNX File Size** | `21.28 MB` | `27.34 MB` |
| **Training Data (Make/Model)** | `resized_to_512/` (PlatesMania + VMMRdb + DVM-Car + CompCars Web/CCTV + Car1000 + BoxCars116k + Stanford Cars) | PlatesMania (`1.09M`) + External (`CompCars CCTV`, `BoxCars116k`, `Stanford Cars`, `CompCars Web`, `Cupra`) |
| **Training Data (Color)** | `comp_annotations.csv` (13-class Qwen, `min_conf=0.7`) | `annotation_run2` (10-class mapped) + `colour_dataset` (vCorR studio/web) |
| **Color Augmentation** | **No `ColorJitter`** (preserves true vehicle color) | Stage 1 MM warm-start + Stage 3 joint fine-tuning (`8` epochs) |
| **Epochs** | `19` epochs (single joint stage, `742 min`) | `15` epochs Stage 1 + `12` epochs Stage 3 |
| **Native Preprocessing** | Uncropped `512×512` bilinear (white letterbox in `resized_to_512/`) | `15%` top crop (PM) / `5%` bottom crop (Ext) + antialiased bilinear |

---

## 3. Fine-Grained Model Performance (1,235 Classes)

### 3.1 Overall Metrics Across All 4 Make/Model Test Splits

| Test Split | Model | N | Model Top-1 | Model Top-5 | Model Macro F1 | Model Weighted F1 | Mean Conf (Correct / Error) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Run 6 PlatesMania Test** | `MMC_MNv2_1235` | 109,331 | **94.41%** | **99.17%** | — | — | — |
| | `Run 6 Stage 3` *(in-domain)* | 109,331 | 93.27% | 98.86% | — | — | — |
| **MMC PlatesMania Test** | `MMC_MNv2_1235` *(in-domain)* | 164,585 | 92.97% | 98.73% | — | — | — |
| | `Run 6 Stage 3` | 164,585 | **94.67%** | **99.26%** | — | — | — |
| **Run 6 External Test** | `MMC_MNv2_1235` | 5,205 | 92.60% | **98.98%** | **86.30%** | 92.39% | `89.1% / 56.2%` |
| | `Run 6 Stage 3` *(in-domain)* | 5,205 | **92.81%** | 97.73% | 85.88% | **92.80%** | `89.9% / 38.9%` |
| **MMC External Test** | `MMC_MNv2_1235` *(in-domain)* | 43,489 | **95.94%** | **99.05%** | **78.59%** | **95.96%** | `88.5% / 48.0%` |
| | `Run 6 Stage 3` *(OOD for VMMRdb/DVM)* | 43,489 | 77.04% | 92.30% | 51.94% | 78.92% | `70.0% / 34.6%` |

### 3.2 Why `Run 6` Drops to `77.04%` on `MMC External Test`
Inspecting `MMC_MNv2_1235/splits/test.csv` (`N=43,489` external images) shows it is dominated by datasets **not in Run 6's `external_resized_512` manifest** (which only contains `compcars_cctv`: `14,561`, `boxcars116k`: `3,748`, `stanford_cars`: `3,051`, `compcars_web`: `2,678`, `resized_cupra`: `1,116`):
- `VMMRdb`: `23,978` images (`55.1%`)
- `DVM-Car`: `4,605` images (`10.6%`)
- `Car1000`: `3,325` images (`7.6%`)
- (`CompCars Web`: `4,320` and `CompCars CCTV`: `2,157` are also present, with `VMMRdb`/`DVM-Car`/`Car1000` driving the OOD drop)

On **Run 6 External Test** (`N=5,205`), `Run 6` (`92.81%`) and `MMC_MNv2_1235` (`92.60%`) are virtually identical in Top-1 accuracy, though `MMC_MNv2_1235` achieves higher Top-5 (`98.98%` vs. `97.73%`) and `Run 6` is much better calibrated on errors (`38.9%` mean error confidence vs. `56.2%` for `MMC`).

### 3.3 Model Complementarity (External Splits)

| Split | N | Both Correct | Only `MMC` Correct | Only `Run 6` Correct | Both Wrong | Prediction Agreement |
|---|---:|---:|---:|---:|---:|---:|
| **Run 6 External Test** | 5,205 | 90.07% | 2.54% | 2.75% | 4.65% | 93.24% |
| **MMC External Test** | 43,489 | 76.14% | 19.80% | 0.90% | 3.16% | 77.75% |

- On **Run 6 External Test**, an oracle ensemble of the two models reaches `95.35%` Top-1 (`+2.54 pp` over Run 6 alone).

---

## 4. Make-Level Performance (35 Makes)

| Test Split | `MMC_MNv2_1235` Make Acc (Macro F1) | `Run 6 Stage 3` Make Acc (Macro F1) | Delta (`MMC - Run 6`) |
|---|---|---|---|
| **Run 6 PlatesMania Test** (`109,331`) | **99.06%** | 98.88% | `+0.18 pp` |
| **MMC PlatesMania Test** (`164,585`) | 98.69% | **99.17%** | `-0.48 pp` |
| **Run 6 External Test** (`5,205`) | **98.44%** (`98.43%` F1) | 97.16% (`97.42%` F1) | **`+1.28 pp`** (`+1.01 pp` F1) |
| **MMC External Test** (`43,489`) | **98.43%** (`97.58%` F1) | 89.88% (`87.06%` F1) | **`+8.55 pp`** (`+10.52 pp` F1) |

### Biggest Per-Make Model Top-1 Differences (`Run 6 External Test`, `n >= 20`)
- **Where `MMC_MNv2_1235` leads `Run 6`**:
  - `Renault` (`n=87`): `97.70%` vs `85.06%` (**`+12.64 pp`**)
  - `Skoda` (`n=90`): `98.89%` vs `87.78%` (**`+11.11 pp`**)
  - `Opel` (`n=39`): `94.87%` vs `84.62%` (**`+10.26 pp`**)
  - `Audi` (`n=190`): `85.79%` vs `81.05%` (`+4.74 pp`)
  - `Ford` (`n=367`): `94.28%` vs `91.83%` (`+2.45 pp`)
- **Where `Run 6 Stage 3` leads `MMC_MNv2_1235`**:
  - `Hyundai` (`n=256`): `96.88%` vs `76.17%` (**`+20.70 pp`**)
  - `Dodge` (`n=72`): `100.00%` vs `91.67%` (**`+8.33 pp`**)
  - `MINI` (`n=98`): `92.86%` vs `85.71%` (**`+7.14 pp`**)
  - `Cupra` (`n=236`): `43.64%` vs `41.95%` (`+1.69 pp`)
  - `Porsche` (`n=69`): `100.00%` vs `98.55%` (`+1.45 pp`)

*(Note: On `MMC External Test`, `MMC` leads by `+24.6 pp` to `+39.2 pp` on `Acura`, `Audi`, `Dodge`, `Volkswagen`, and `Toyota` primarily due to `VMMRdb` and `DVM-Car` coverage.)*

---

## 5. Color Classification Performance (10-Class Aligned)

### 5.1 Aggregate Color Metrics

| Benchmark | Model | N | Top-1 Acc | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|
| **CompCars CCTV Human GT** | **`MMC_MNv2_1235`** | 33,310 | **86.05%** | **67.98%** | **85.31%** |
| | `Run 6 Stage 3` | 33,310 | 79.06% | 57.24% | 77.90% |
| **vCorR Test** | `MMC_MNv2_1235` | 1,556 | 83.61% | 83.37% | 83.68% |
| | **`Run 6 Stage 3`** | 1,556 | **93.44%** | **93.80%** | **93.44%** |
| **Qwen `annotation_run2` Test** | **`MMC_MNv2_1235`** | 10,000 | **94.43%** | **90.51%** | **94.42%** |
| | `Run 6 Stage 3` | 10,000 | 93.44% | 88.75% | 93.44% |

### 5.2 Per-Color F1 Breakdown

| Color | Support (CompCars / vCorR / Qwen) | CompCars F1 (`MMC` vs `Run 6`) | vCorR F1 (`MMC` vs `Run 6`) | Qwen `run2` F1 (`MMC` vs `Run 6`) |
|---|---:|---:|---:|---:|
| **Black** | `11,992` / `87` / `2,142` | **90.4%** vs 87.4% | 84.2% vs **94.2%** | **94.7%** vs 93.4% |
| **White** | `5,765` / `87` / `2,280` | **95.2%** vs 85.7% | 85.7% vs **95.5%** | **96.7%** vs 96.2% |
| **Silver/Grey** | `8,985` / `170` / `3,016` | **84.0%** vs 75.9% | 80.6% vs **90.4%** | **93.4%** vs 92.3% |
| **Red** | `2,605` / `239` / `870` | **92.6%** vs 84.7% | 77.8% vs **95.4%** | **97.3%** vs 97.2% |
| **Blue** | `1,022` / `159` / `890` | **71.1%** vs 68.4% | 94.5% vs **98.7%** | **93.4%** vs 92.1% |
| **Yellow** | `824` / `238` / `247` | **65.7%** vs 55.1% | **93.2%** vs 91.9% | 95.4% vs **95.9%** |
| **Brown** | `1,139` / `119` / `132` | **46.3%** vs 13.4% | 75.7% vs **88.3%** | 84.6% vs **84.7%** |
| **Champagne** | `651` / `221` / `151` | **23.6%** vs 8.5% | 80.0% vs **89.1%** | **84.2%** vs 83.4% |
| **Green** | `198` / `121` / `240` | **48.3%** vs 30.3% | **97.9%** vs 97.5% | **90.4%** vs 85.7% |
| **Purple** | `129` / `115` / `32` | 62.4% vs **63.0%** | 64.0% vs **96.9%** | **75.0%** vs 66.7% |

### 5.3 Root Causes of the Color Divergence
1. **`colour_dataset` (vCorR) trade-off**: Run 6 included vCorR studio/web images during training, boosting vCorR Test by `+9.83 pp` (e.g., `Purple` `+32.9 pp`, `Red` `+17.6 pp`), while shifting priors away from low-saturation CCTV tones (`Brown` `-32.9 pp`, `Champagne` `-15.1 pp`, `White` `-9.5 pp` on CompCars).
2. **13-class vs. 10-class supervision**: `MMC_MNv2_1235` keeps all 13 Qwen classes (`beige`, `gold`, `brown`, `orange`, `silver`, `gray`, etc.) separate during training and merges to 10 only at eval time; Run 6 collapses them to 10 classes prior to training.
3. **Training duration & jitter**: `MMC_MNv2_1235` trained its joint color tail for 19 epochs with no `ColorJitter`, whereas Run 6 Stage 3 ran 12 epochs (`--aug-strength strong`).

---

## 6. Latency, Footprint & Production Trade-Offs

| Metric | `MMC_MNv2_1235` | `Run 6 Stage 3` |
|---|---|---|
| **ONNX Size** | **21.28 MB** | 27.34 MB |
| **Outputs** | `model_logits`, `color_logits` | `predictions`, `body_type_predictions`, `color_predictions`, `embeddings`, `class_maps` |
| **GPU `B=1` Latency** | **1.072 ms/img** (`933.0 FPS`) | 1.208 ms/img (`827.7 FPS`) |
| **GPU `B=64` Latency** | **1.110 ms/img** (`901.0 FPS`) | 1.193 ms/img (`838.1 FPS`) |

- Choose **`MMC_MNv2_1235`** when you need **broad external coverage** (VMMRdb, DVM-Car, CompCars Web), **stronger real-world CCTV color accuracy** (`86.05%`), **higher Make accuracy on External** (`98.44%`), and slightly lower latency/size.
- Choose **`Run 6 Stage 3`** when you need **body-type predictions** (`8` classes), **1280-d embeddings & Grad-CAM `class_maps`**, **stronger error confidence calibration** (`38.9%` vs `56.2%` mean confidence on errors), or **web/studio color accuracy** (`93.44%` on vCorR).

---

## 7. Recommendations for Next Iteration
1. **Unify external training data**: Incorporate `VMMRdb`, `DVM-Car`, and `Car1000` (as in `MMC_MNv2_1235`) into the next `Run 7` manifest so Make/Model generalization does not drop on those external domains.
2. **Keep 13-class color supervision + down-weight vCorR**: Train the color tail on the 13-class schema without `ColorJitter` and limit/down-weight vCorR (`colour_dataset`) to rare classes (`Purple`, `Yellow`, `Green`) so CCTV neutral/brown/champagne accuracy stays at `~86%+` while keeping vCorR strong.
3. **Retain Run 6's extra heads & calibration**: Keep `body_type_predictions`, `embeddings`, and `class_maps` from Run 6 alongside the cleaner `MMC` data/color recipe.
