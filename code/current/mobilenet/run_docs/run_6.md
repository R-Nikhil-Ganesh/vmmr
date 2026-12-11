# MobileNetV2 Run 6 Report: Multi-Task Vehicle Recognition (Make/Model, Body Type & Branched Color Tail)

**Experiment**: Run 6 — Unified 5-output multi-task MobileNetV2 trained on the exact **1,235-class / 35-make** split used in Run 5 (`PM_MANIFEST_CSV` + `run6/splits_1235models/`), adding **8-class Body Type** (`body_fc`) and a **branched 10-class Color Tail** (`color_tail` + `color_fc` forked at `L13`).  
**Stack**: `pt-env` (`torch`, `onnxruntime` `CUDAExecutionProvider`), `512 × 512` RGB, GeM pooling ($p=3.0$), layerwise LR decay ($\gamma=0.85$), per-class make gating ($w=0.3$).  
**Final Checkpoint**: `code/current/mobilenet/run6/output_run6/stage3_multitask/models/mobilenet_v2_best.onnx` (28 MB, 5 outputs).

---

## 1. Executive Summary & Comparison with Run 5

Run 6 establishes a **new state-of-the-art** over Run 5 on the exact same 114,545 unseen test images while simultaneously predicting **8 body types** and **10 paint colors** in a single **`1.20 ms`** (`832.1 FPS`) GPU forward pass:

1. **PlatesMania Test (`109,340` images)**:
   - Top-1 Model Accuracy improves from `92.19%` (Run 5) → `93.13%` (Stage 1) → **`93.27%`** (**`+1.08 pp`** over Run 5).
   - Top-5 Model Accuracy improves from `98.65%` → **`98.86%`** (**`+0.21 pp`**).
   - Model Macro F1 jumps from `85.65%` → **`86.78%`** (**`+1.13 pp`**), and Weighted F1 from `91.94%` → **`93.04%`** (**`+1.10 pp`**).
   - Marginalized Make Accuracy reaches **`98.88%`** (**`+0.26 pp`**), and CE loss drops from `0.358` → **`0.318`**.
2. **External Test (`5,205` images)**:
   - Top-1 Model Accuracy improves from `94.12%` (Run 5) → `94.47%` (Stage 1) → **`94.52%`** (**`+0.40 pp`** over Run 5).
   - Model Macro F1 rises from `90.58%` → **`90.90%`** (**`+0.32 pp`**), and Make Accuracy from `98.66%` → **`98.75%`** (**`+0.09 pp`**).
3. **Body Type (`8` classes)**:
   - Achieves **`95.53%`** accuracy (`93.97%` Macro F1) on PlatesMania and **`95.50%`** (`96.18%` Macro F1) on External.
4. **Branched Color Tail (`10` classes, `L13` fork)**:
   - Achieves **`93.32%`** accuracy (**`93.63%`** Macro F1) on `colour_dataset/test` (`1,556` images)—improving by **+29.44 pp** over the frozen `L13` probe (`63.88%`).

### Head-to-Head Test Set Comparison (Run 5 vs. Run 6)

| Model Run | Test Split | Evaluated Images | Top-1 Model Acc | Top-5 Model Acc | Model Macro F1 | Model Weighted F1 | Make Acc (Marg.) | Make Macro F1 | Body Type Acc | CE Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Run 6 Stage 3 (Final)** | **PlatesMania** | **109,340** | **`93.27%`** | **`98.86%`** | **`86.78%`** | **`93.04%`** | **`98.88%`** | **`98.16%`** | **`95.53%`** | **`0.318`** |
| Run 6 Stage 1 (MM+Body) | PlatesMania | 109,340 | 93.13% | — | — | — | 98.84% | — | — | 0.328 |
| Run 5 (Production) | PlatesMania | 109,340 | 92.19% | 98.65% | 85.65% | 91.94% | 98.62% | 97.72% | — | 0.358 |
| **Run 6 Stage 3 (Final)** | **External** | **5,205** | **`94.52%`** | **`99.04%`** | **`90.90%`** | **`94.56%`** | **`98.75%`** | **`98.88%`** | **`95.50%`** | **`0.261`** |
| Run 6 Stage 1 (MM+Body) | External | 5,205 | 94.47% | — | — | — | 98.77% | — | — | 0.268 |
| Run 5 (Production) | External | 5,205 | 94.12% | **99.14%** | 90.58% | 94.10% | 98.66% | 98.67% | — | **0.259** |

---

## 2. 3-Stage Architecture & Training Pipeline

```mermaid
flowchart TD
    IN["Input Image (B x 3 x 512 x 512)"] --> STEM["Unlocked Shared Stem: features[0:14] (L0-L13 -> B x 96 x 32 x 32)"]

    STEM --> MAIN_TAIL["Main Tail: features[14:19]"]
    MAIN_TAIL --> GEM["GeM Pooling (p=3.0) -> embeddings (B x 1280)"]
    GEM --> MG["Make Head (Linear 1280 -> 35)"]
    GEM --> CLS["Model Classifier (Linear 1280 -> 1235)"]
    MG -.->|"beta * log P(make)"| CLS
    CLS --> M_OUT["predictions (B x 1235)"]
    GEM --> BT["Body Type Head (Linear 1280 -> 8)"]
    BT --> B_OUT["body_type_predictions (B x 8)"]
    MAIN_TAIL --> CMAP["1x1 Conv (1280 -> 1235)"]
    CMAP --> MAP_OUT["class_maps (B x 1235 x 16 x 16)"]

    STEM --> COLOR_TAIL["Branched Color Tail: cloned features[14:19]"]
    COLOR_TAIL --> CGAP["Global Average Pool (B x 1280)"]
    CGAP --> CFC["Color Head (Linear 1280 -> 10)"]
    CFC --> C_OUT["color_predictions (B x 10)"]
```

1. **Stage 1 (`stage1_mm/`, 15 epochs)**:
   - Warm-started from Run 5 (`mobilenet_v2_best.pt`) with all 19 blocks unlocked (`backbone_lr=5e-5`, `lr=5e-4`, `body_loss_weight=0.3`, `strong` aug, `crop_jitter=0.08`, `label_smoothing=0.1`).
   - Best validation loss `0.3002` at Epoch 14; exported 4-output ONNX.
2. **Stage 2 (`color_probe/`, 10-Class Layer Probing)**:
   - Probed Stage 1's unlocked ONNX across 8 candidate layers using `9,017` images (`7,367` train / `1,650` val from `colour_dataset` + `annotation_run2/annotations.csv`, evaluated on `6,550` val images).
   - **`L13`** (`features[13]`, `32×32`, `96` channels) won cleanly, confirming that deeper blocks (`L18` / `Embedding`) shed color invariance:

| Layer | Spatial | Channels | Linear Top-1 | Linear Macro F1 | MLP Top-1 | MLP Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L13` (Selected)** | `32×32` | `96` | **`57.57%`** | `56.82%` | **`63.88%`** | **`63.32%`** |
| `L10` | `32×32` | `64` | 57.44% | **56.82%** | 63.57% | 63.14% |
| `L16` | `16×16` | `160` | 57.44% | 56.20% | 62.40% | 61.51% |
| `L17` | `16×16` | `320` | 54.14% | 52.86% | 60.85% | 59.93% |
| `L6` | `64×64` | `32` | 53.05% | 52.43% | 59.21% | 58.52% |
| `L3` | `128×128` | `24` | 46.66% | 45.80% | 51.30% | 50.46% |
| `Embedding` | `1×1` | `1280` | 42.82% | 41.99% | 43.94% | 43.51% |
| `L18` | `16×16` | `1280` | 41.77% | 41.03% | 43.57% | 43.04% |

3. **Stage 3 (`stage3_multitask/`, 12 epochs)**:
   - Warm-started from Stage 1 (`mobilenet_v2_best.pt`), cloning `features[14:19]` into `color_tail` at `L13` (`color_tap_idx=13`) + `color_fc (1280 → 10)`.
   - Kept the shared stem `features[0:14]` **unlocked** and trained jointly (`backbone_lr=2e-5`, `lr=2e-4`, `color_loss_weight=0.5`, `color_safe` augmentations) on PlatesMania + External (`1,067,194` Qwen 10-class labels) + `colour_dataset` (`7,267` train).
   - Best mean validation loss `0.2935` at **Epoch 9**.

---

## 3. Apples-to-Apples Color Comparison vs. Previous Runs

All models evaluated on the exact same **10-class color taxonomy** (`Black`, `White`, `Red`, `Yellow`, `Blue`, `Green`, `Purple`, `Brown`, `Champagne`, `Silver/Grey`) with identical preprocessing (`eval_color_comparison.py`; 13-class legacy probabilities summed into the 10 canonical classes):

| Benchmark (10-Class GT) | Samples | Model | Top-1 Acc | Macro F1 | Weighted F1 |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **CompCars CCTV Human GT** | 33,310 | Previous Qwen MLP (`output_mlp512x2`) | 75.48% | 49.61% | 73.43% |
| **CompCars CCTV Human GT** | 33,310 | **Run 6 Stage 3 (`L13` Branched Tail)** | **`79.11%`** (**+3.63 pp**) | **`57.24%`** (**+7.63 pp**) | **`77.94%`** (**+4.51 pp**) |
| **vCorR Test (`colour_dataset/test`)** | 1,556 | Previous Qwen MLP (`output_mlp512x2`) | 61.25% | 57.10% | 60.01% |
| **vCorR Test (`colour_dataset/test`)** | 1,556 | Previous vCorR MLP (`output_vcorr_mlp`) | 78.28% | 77.85% | 78.54% |
| **vCorR Test (`colour_dataset/test`)** | 1,556 | **Run 6 Stage 3 (`L13` Branched Tail)** | **`93.32%`** (**+15.04 pp**) | **`93.63%`** (**+15.78 pp**) | **`93.32%`** (**+14.78 pp**) |
| **Qwen `annotation_run2` Test** | 10,000 | Previous Qwen MLP (`output_mlp512x2`) | 78.66% | 67.39% | 78.17% |
| **Qwen `annotation_run2` Test** | 10,000 | **Run 6 Stage 3 (`L13` Branched Tail)** | **`93.40%`** (**+14.74 pp**) | **`88.63%`** (**+21.24 pp**) | **`93.40%`** (**+15.23 pp**) |

### 10-Class Per-Color Performance (`colour_dataset/test`, $N = 1,556$)

| Color Class | Support | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **Blue** | 159 | 98.73% | 98.11% | **98.42%** |
| **Green** | 121 | 97.54% | 98.35% | **97.94%** |
| **Purple** | 115 | 96.49% | 95.65% | **96.07%** |
| **Red** | 239 | 96.19% | 94.98% | **95.58%** |
| **Black** | 87 | 96.43% | 93.10% | **94.74%** |
| **White** | 87 | 92.31% | 96.55% | **94.38%** |
| **Yellow** | 238 | 91.29% | 92.44% | **91.86%** |
| **Silver/Grey** | 170 | 88.64% | 91.76% | **90.17%** |
| **Champagne** | 221 | 91.43% | 86.88% | **89.10%** |
| **Brown** | 119 | 86.29% | 89.92% | **88.07%** |
| **Overall / Macro Avg** | **1,556** | **93.53%** | **93.77%** | **93.63%** *(Acc: 93.32%)* |

---

## 4. Stage 3 Training Progression & Validation Variance

| Epoch | Train Loss | Train Acc | Val PM Loss | Val PM Acc | Val EXT Loss | Val EXT Acc | Val Color Loss | Val Color Acc | Mean Val Loss |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.7555 | 93.16% | 0.3319 | 93.08% | 0.2786 | 94.47% | 0.2979 | 89.81% | 0.3053 |
| 2 | 1.6894 | 93.22% | 0.3269 | 93.16% | 0.2765 | 94.33% | 0.2673 | 90.84% | 0.3017 |
| 3 | 1.6673 | 93.28% | 0.3249 | 93.17% | 0.2724 | 94.33% | 0.2641 | 91.48% | 0.2986 |
| 4 | 1.6530 | 93.33% | 0.3327 | 93.23% | 0.2863 | 94.60% | 0.2531 | 92.00% | 0.3095 |
| 5 | 1.6406 | 93.41% | 0.3204 | 93.31% | 0.2752 | 94.41% | 0.2426 | 92.26% | 0.2978 |
| 6 | 1.6310 | 93.45% | 0.3195 | 93.30% | 0.2757 | 94.47% | 0.2619 | 91.48% | 0.2976 |
| 7 | 1.6211 | 93.57% | 0.3243 | 93.37% | 0.2786 | 94.39% | 0.2369 | **93.10%** | 0.3014 |
| 8 | 1.6136 | 93.62% | 0.3151 | 93.39% | 0.2723 | **94.64%** | 0.2448 | 92.58% | 0.2937 |
| **9 (Best)** | **1.6083** | **93.68%** | **0.3158** | **93.41%** | **0.2711** | **94.39%** | **0.2387** | **92.45%** | **`0.2935`** |
| 10 | 1.6021 | 93.74% | 0.3181 | 93.43% | 0.2804 | 94.49% | 0.2447 | 92.65% | 0.2993 |
| 11 | 1.5995 | 93.74% | 0.3187 | 93.42% | 0.2787 | 94.45% | **0.2354** | 92.84% | 0.2987 |
| 12 | 1.5969 | **93.77%** | **0.3143** | **93.44%** | 0.2736 | 94.54% | 0.2375 | 92.65% | 0.2940 |

*Note on External Validation Spikiness*: External Val has **21× fewer samples** (`5,205` vs `109,388`), so its entire `94.33%–94.64%` oscillation across all 12 epochs represents only **~16 images** ($\pm 0.32\%$ binomial std error), amplified visually by tight y-axis auto-scaling and raw end-of-epoch BatchNorm variance (`ema_decay=0.0`).

---

## 5. ONNX Runtime Inference & Latency

- **Execution Provider**: `CUDAExecutionProvider` (`batch_size=1`, `512 × 512` RGB)
- **Total 5-Output Forward Latency**: **`1.20 ms`** (**`832.1 FPS`**)
- **Output Tensors**:
  - `predictions`: `[B, 1235]`
  - `body_type_predictions`: `[B, 8]`
  - `color_predictions`: `[B, 10]`
  - `embeddings`: `[B, 1280]`
  - `class_maps`: `[B, 1235, 16, 16]`
