# In-Depth Comparison: `MMC_MNv2_1235` vs. `Run 6 Improved (Stage 3)` (Make, Model, Body Type & Color)

**Models Compared**:
- **`MMC_MNv2_1235`**: [`/home/researchadmin/Econ/Models/MMC_MNv2_1235/OUTPUTS/mmc_mnv2_1235.onnx`](file:///home/researchadmin/Econ/Models/MMC_MNv2_1235/OUTPUTS/mmc_mnv2_1235.onnx)
- **`Run 6 Improved (Stage 3)`**: [`code/run6/output_run6/stage3_multitask/models/mobilenet_v2_best.onnx`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/models/mobilenet_v2_best.onnx)

**Evaluation Script & Raw Results**:
- Script: [`code/run6/eval_run6_improved_full.py`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/eval_run6_improved_full.py)
- JSON Output: [`code/run6/output_run6/stage3_multitask/reports/full_test_results.json`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run6/output_run6/stage3_multitask/reports/full_test_results.json)
- Methodology: Both models share the **exact same 1,235-class `class_to_idx` taxonomy** across 35 makes. Each model was evaluated using its **native preprocessing** (`MMC_MNv2_1235`: uncropped `512×512` bilinear; `Run 6 Improved`: `15%` top crop on PlatesMania, `5%` bottom crop on External `bbox_* < 0` / CompCars, antialiased bilinear `512×512`) across **all** test splits.

---

## 1. Executive Summary

| Dimension | `MMC_MNv2_1235` | `Run 6 Improved (Stage 3)` | Winner / Takeaway |
|---|---:|---:|---|
| **Run 6 PlatesMania Test** (`N=109,340`) | **94.41%** Model / **99.06%** Make | 93.44% Model / 98.90% Make | `MMC` (+0.97 pp Model, +0.16 pp Make; *split overlap*) |
| **MMC PlatesMania Test** (`N=164,585`) | 92.97% Model / 98.69% Make | **94.66%** Model / **99.17%** Make | **`Run 6 Improved`** (+1.69 pp Model, +0.48 pp Make; *split overlap*) |
| **Run 6 External Test (43k)** (`N=43,620`) | **96.97%** Model / **98.90%** Make | 96.48% Model / 98.74% Make | `MMC` (+0.49 pp Model, +0.16 pp Make; *split overlap*) |
| **MMC External Test** (`N=43,489`) | 95.94% Model / 98.43% Make | **97.15%** Model / **99.09%** Make | **`Run 6 Improved`** (+1.21 pp Model, +0.66 pp Make; up **+20.11 pp** vs Run 6 v1) |
| **Body Type (9-Class)** | — *(not supported)* | **96.88%** PM / **96.99%** EXT | **`Run 6 Improved`** (`motorcycle` `98.28%` F1 on PM) |
| **Color: CompCars CCTV GT** (`N=33,310`) | **86.05%** (`67.98%` Macro F1) | 82.73% (`60.08%` Macro F1) | **`MMC`** (+3.32 pp Top-1; Run 6 Improved up **+3.67 pp** vs Run 6 v1) |
| **Color: vCorR Test** (`N=1,556`) | 83.61% (`83.37%` Macro F1) | **93.25%** (`93.41%` Macro F1) | **`Run 6 Improved`** (+9.64 pp Top-1, +10.04 pp Macro F1) |
| **Color: Qwen `run3_letters` Test** (`N=10,000`) | **95.37%** (`92.56%` Macro F1) | 94.07% (`90.04%` Macro F1) | **`MMC`** (+1.30 pp Top-1) |
| **Color: Qwen `run2` Test** (`N=9,984`) | **94.43%** (`90.51%` Macro F1) | 93.58% (`88.29%` Macro F1) | **`MMC`** (+0.85 pp Top-1) |
| **GPU Latency (`B=1` / `B=32` / `B=64`)** | **1.066** / **1.017** / **1.111 ms** | 1.220 / 1.098 / 1.200 ms | `MMC` (~8–13% faster, 21.28 MB vs 27.34 MB) |

> [!NOTE]
> **Parity on Make & Model**: Now that Run 6 Improved trains on the full 7-source external dataset (`290,765` images), the `18.90 pp` external gap from Run 6 v1 is **completely eliminated**. On their own held-out test splits, **Run 6 Improved** leads `MMC_MNv2_1235` on both PlatesMania (`93.44%` vs. `92.97%` Model; `98.90%` vs. `98.69%` Make) and External (`96.48%` vs. `95.94%` Model; `98.74%` vs. `98.43%` Make), while each model scores ~1 pp higher on the other's random split due to train/test partition overlap.

---

## 2. Architecture & Training Recipe Comparison

| Feature | `MMC_MNv2_1235` | `Run 6 Improved (Stage 3)` |
|---|---|---|
| **Backbone & Pooling** | MobileNetV2, GeM ($p=3.0$), `per_class` make gating | MobileNetV2, GeM ($p=3.0$), `per_class` make gating |
| **Color Tap & Tail** | `features[0:14]` (`L13`, 96ch @ `32×32`) + `color_tail` | `features[0:14]` (`L13`, 96ch @ `32×32`) + `color_tail` |
| **Output Heads** | 2 heads: `model_logits` (`1235`), `color_logits` (`13`) | 5 outputs: `predictions` (`1235`), `body_type_predictions` (**`9`** incl. `motorcycle`), `color_predictions` (`10`), `embeddings` (`1280`), `class_maps` |
| **ONNX File Size** | `21.28 MB` | `27.34 MB` |
| **Training Data (Make/Model)** | `resized_to_512/` (PlatesMania + 7 External sources) | PlatesMania (`874,773` train) + `resized_to_512/external` (`203,525` train across all 7 sources) |
| **Training Data (Color)** | `comp_annotations.csv` (13-class Qwen, `min_conf=0.7`) | `run3_letters_annotations.csv` (`1,112,774` 10-class mapped) + `colour_dataset` (vCorR studio/web) |
| **Color Augmentation** | **No `ColorJitter`** (preserves true vehicle color) | `--aug-strength strong` (`15` epochs Stage 1 + `12` epochs Stage 3) |
| **Native Preprocessing** | Uncropped `512×512` bilinear (white letterbox in `resized_to_512/`) | `15%` top crop (PM) / `5%` bottom crop (Ext) + antialiased bilinear |

---

## 3. Fine-Grained Model & Make Performance (1,235 Classes / 35 Makes)

### 3.1 Overall Metrics Across All 4 Make/Model Test Splits

| Test Split | Model | N | Model Top-1 | Model Top-5 | Model Macro F1 | Model W-F1 | Make Acc | Make Macro F1 | CE Loss | Conf (Ok / Err) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Run 6 PlatesMania Test** | `MMC_MNv2_1235` | 109,340 | **94.41%** | **99.17%** | **89.77%** | **94.25%** | **99.06%** | **98.55%** | **0.2957** | `86.7% / 48.6%` |
| | `Run 6 Improved` *(in-domain)* | 109,340 | 93.44% | 98.89% | 87.44% | 93.22% | 98.90% | 98.41% | 0.3172 | `87.5% / 50.0%` |
| **MMC PlatesMania Test** | `MMC_MNv2_1235` *(in-domain)* | 164,585 | 92.97% | 98.73% | 86.57% | 92.75% | 98.69% | 97.99% | 0.3519 | `86.1% / 47.9%` |
| | `Run 6 Improved` | 164,585 | **94.66%** | **99.21%** | **89.82%** | **94.49%** | **99.17%** | **98.68%** | **0.2725** | `88.1% / 51.2%` |
| **Run 6 External Test (43k)** | `MMC_MNv2_1235` | 43,620 | **96.97%** | **99.38%** | **81.65%** | **96.96%** | **98.90%** | **98.30%** | **0.2156** | `89.2% / 49.8%` |
| | `Run 6 Improved` *(in-domain)* | 43,620 | 96.48% | 99.29% | 80.21% | 96.50% | 98.74% | 97.97% | 0.2238 | `89.9% / 51.8%` |
| **MMC External Test** | `MMC_MNv2_1235` *(in-domain)* | 43,489 | 95.94% | 99.05% | 78.59% | 95.96% | 98.43% | 97.58% | 0.2588 | `88.5% / 48.0%` |
| | `Run 6 Improved` | 43,489 | **97.15%** | **99.47%** | **82.28%** | **97.17%** | **99.09%** | **98.47%** | **0.1929** | `90.4% / 52.6%` |

### 3.2 Per-Source Breakdown on Expanded External Test (`N = 43,620`)

| Source | N | `Run 6 Improved` Top-1 | `MMC_MNv2_1235` Top-1 | `Run 6 Improved` Make | `MMC_MNv2_1235` Make |
|---|---:|---:|---:|---:|---:|
| `compcars_cctv` | 5,336 | 98.84% | **98.86%** | **99.68%** | **99.68%** |
| `dvm` | 4,665 | 98.41% | **98.65%** | 99.81% | **99.83%** |
| `vmmrdb` | 24,096 | 96.68% | **97.10%** | 98.49% | **98.75%** |
| `compcars_web` | 4,746 | 96.23% | **96.90%** | **99.14%** | 99.05% |
| `car1000` | 3,231 | 93.10% | **94.74%** | 99.23% | **99.35%** |
| `stanford_cars` | 616 | 91.88% | **93.02%** | 98.86% | **99.19%** |
| `boxcars116k` | 930 | 84.19% | **84.84%** | 90.75% | **90.97%** |

---

## 4. Body Type Performance (`Run 6 Improved` Exclusive)

`MMC_MNv2_1235` does not export a body-type head. `Run 6 Improved` adds a verified **9-class** `body_type_predictions` head (including `motorcycle` across `77` two/three-wheeler classes):
- **PlatesMania Test (`109,340`)**: **96.88%** accuracy (`95.66%` Macro F1; `motorcycle` `n=4,145` at **`98.28%` F1**)
- **External 43k Test (`43,620`)**: **96.99%** accuracy (`94.04%` Macro F1 across the 8 present classes)
- **MMC PlatesMania (`164,585`) / MMC External (`43,489`)**: **97.17%** / **97.26%** accuracy

---

## 5. Color Classification Performance (10-Class Aligned)

### 5.1 Aggregate Color Metrics

| Benchmark | N | `MMC_MNv2_1235` | `Run 6 Improved` | `Run 6 v1` *(prev)* |
|---|---:|---:|---:|---:|
| **CompCars CCTV Human GT** | 33,310 | **86.05%** (`67.98%` MF1) | 82.73% (`60.08%` MF1) | 79.06% (`57.24%` MF1) |
| **vCorR Test (`colour_dataset/test`)** | 1,556 | 83.61% (`83.37%` MF1) | **93.25%** (`93.41%` MF1) | **93.44%** (`93.80%` MF1) |
| **Qwen `run3_letters` Test** | 10,000 | **95.37%** (`92.56%` MF1) | 94.07% (`90.04%` MF1) | — |
| **Qwen `annotation_run2` Test** | 9,984 | **94.43%** (`90.51%` MF1) | 93.58% (`88.29%` MF1) | 93.44% (`88.75%` MF1) |

### 5.2 Per-Color F1 Breakdown (`MMC_MNv2_1235` vs. `Run 6 Improved`)

| Color | CompCars GT (`33,310`) | vCorR Test (`1,556`) | Qwen `run3_letters` (`10,000`) |
|---|---:|---:|---:|
| **Black** | **90.4%** vs 88.5% | 84.2% vs **95.9%** | **95.2%** vs 94.1% |
| **White** | **95.2%** vs 92.1% | 85.7% vs **93.3%** | **97.2%** vs 96.7% |
| **Silver/Grey** | **84.0%** vs 80.0% | 80.6% vs **90.0%** | **94.4%** vs 92.8% |
| **Red** | **92.6%** vs 91.8% | 77.8% vs **94.7%** | **98.2%** vs 98.1% |
| **Blue** | **71.1%** vs 67.6% | 94.5% vs **99.1%** | **94.8%** vs 92.6% |
| **Yellow** | **65.7%** vs 57.6% | 93.2% vs **93.8%** | **95.7%** vs 94.3% |
| **Brown** | **46.3%** vs 13.5% | 75.7% vs **86.6%** | **88.6%** vs 84.3% |
| **Champagne** | **23.6%** vs 9.6% | 80.0% vs **89.3%** | **89.3%** vs 83.6% |
| **Green** | **48.3%** vs 33.2% | 97.9% vs 97.9% | **92.1%** vs 88.3% |
| **Purple** | 62.4% vs **67.0%** | 64.0% vs **93.6%** | **80.0%** vs 75.6% |

### 5.3 Root Causes of the Remaining Color Gap
1. **13-class vs. 10-class supervision**: `MMC_MNv2_1235` trains on all 13 Qwen classes (`beige`, `gold`, `brown`, `orange`, `silver`, `gray`, etc.) and merges to 10 only at eval time; Run 6 collapses them to 10 classes prior to training, which hurts `Brown` (`13.5%` vs `46.3%`) and `Champagne` (`9.6%` vs `23.6%`) under CCTV lighting.
2. **`colour_dataset` (vCorR) domain shift**: Including vCorR studio/web images gives Run 6 Improved `+9.64 pp` on vCorR Test (`93.25%` vs `83.61%`), while slightly pulling priors away from low-saturation CCTV tones.
3. **Color augmentation & duration**: `MMC_MNv2_1235` trained its joint color tail for 19 epochs with **no `ColorJitter`**, whereas Run 6 Improved Stage 3 ran 12 epochs with `--aug-strength strong`.

---

## 6. Latency, Footprint & Production Trade-Offs

| Metric | `MMC_MNv2_1235` | `Run 6 Improved (Stage 3)` |
|---|---|---|
| **ONNX Size** | **21.28 MB** | 27.34 MB |
| **Outputs** | `model_logits`, `color_logits` | `predictions`, `body_type_predictions`, `color_predictions`, `embeddings`, `class_maps` |
| **GPU `B=1` Latency** | **1.066 ms/img** (`938.5 FPS`) | 1.220 ms/img (`819.4 FPS`) |
| **GPU `B=32` Latency** | **1.017 ms/img** (`983.0 FPS`) | 1.098 ms/img (`910.4 FPS`) |
| **GPU `B=64` Latency** | **1.111 ms/img** (`899.9 FPS`) | 1.200 ms/img (`833.2 FPS`) |

- Choose **`Run 6 Improved (Stage 3)`** for **unified multi-task production** (Make/Model parity with `MMC`, **9-class Body Type** at `96.88–96.99%`, `1280-d` embeddings & Grad-CAM `class_maps`, and `93.25%` vCorR + `82.73%` CompCars CCTV color).
- Choose **`MMC_MNv2_1235`** when you only need **Make/Model + Color** with the **highest CCTV color accuracy** (`86.05%`) and slightly lower latency/size (`21.28 MB`, `1.066 ms`).
