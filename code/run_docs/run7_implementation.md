# Run 7 Implementation Plan — Unified Per-Image Dataset, Single-Stage Joint Training & Empirical Trial Findings

## 1. Goal Description

**Dataset unification for Run 7 is 100% complete** across all **`1,384,266`** images ([`unified_dataset_1235.csv`](file:///home/researchadmin/Econ-n/main_branch_artifacts/unified_dataset_1235/unified_dataset_1235.csv), `0` nulls across all columns):

| Domain | Total Images | Color (`conf >= 0.75`) | Per-Image Body Type (`conf >= 0.75`) | Both Valid (`>= 0.75`) | `body == class_map` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **External** | `290,765` | **`279,274` (`96.05%`)** *(was `26.30%`)* | **`275,908` (`94.89%`)** | `91.13%` | `83.18%` |
| **PlatesMania** | `1,093,501` | **`1,069,377` (`97.79%`)** | **`1,013,503` (`92.68%`)** | `90.64%` | `78.63%` |
| **Combined** | **`1,384,266`** | **`1,348,651` (`97.43%`)** | **`1,289,411` (`93.15%`)** | **`90.75%`** | `79.59%` |

*(Taxonomy: `35` makes · `1,235` Make/Model classes · `13` colors · `9` body types.)*

In **Run 6 Improved (Fixed Dataset)** ([`run_6_improved_fixed_dataset.md`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/run_docs/run_6_improved_fixed_dataset.md)), **Color** is decoupled via an intermediate fork (`color_tail = features[14:19]` at `L13`, `13`-class supervision `13 → 10` at inference), while **Body Type** (`body_fc`) is attached to the shared Make/Model `embeddings` (`1280`-D) and trained via the outdated class-level lookup [`body_type_map_1235.json`](file:///home/researchadmin/Econ-n/repo-clone/vmmr/code/annotations/body_type/class_wise/data/body_type_map_1235.json). Because `body_type != map_body_type` on **`20.41%`** of all rows (`16.24%` / `224,859` rows even at `body_conf >= 0.75`), Run 6 received contradictory body-type gradients on multi-body trims (e.g., `sedan` vs. `hatchback`/`coupe`/`wagon`).

**Confirmed Run 7 Strategy (Validated by Trials T1–T3)**:
- **Single-Stage Joint Training (`train_mobilenet_v2_run7.py`)** warm-started from Run 6 Stage 3 (`mobilenet_v2_best.pt`), keeping:
  - `color_tail` forked at **`L13`** (`features[14:19]`, `13`-class color supervision),
  - **`body_fc(embeddings)`** (`1280 → 9`) trained with **`CE` loss** on per-image `unified_dataset_1235.csv` labels (`body_conf >= 0.75`, **no** `body_tail` fork, **no** `LDAM-DRW`, **no** motorcycle class-map override),
  - `bfloat16` autocast, `--channels-last`, **`0.0` / `0.0` zero crops** (matching `unified_dataset_1235.csv` body-type & `annotations_color_complete.csv` external annotations), and composite validation checkpoint selection.

---

## 2. Empirical Trial-and-Error Findings (Dec 28–29, 2026)

All ablations were executed on RTX 4090 (24 GB VRAM) using the new `code/run7/` harness:

### 2.1 Phase T1 — Body-Type Layer Probe (`probe_body_type_layer.py`, `18,000` train / `4,500` val)
| Layer | Channels | Linear Top-1 / MF1 | MLP Top-1 / MF1 |
|---|---:|---:|---:|
| `L6` | 32 | `38.80% / 37.77%` | `44.60% / 44.27%` |
| `L10` | 64 | `47.18% / 46.78%` | `53.96% / 53.84%` |
| `L13` | 96 | `53.49% / 53.19%` | `63.18% / 63.00%` |
| `L16` | 160 | `74.96% / 74.95%` | `81.73% / 81.75%` |
| `L17` | 320 | `80.80% / 80.79%` | `86.27% / 86.27%` |
| `L18` | 1280 | `82.60% / 82.56%` | `89.40% / 89.42%` |
| **`Embedding` (GeM)** | **1280** | **`87.56% / 87.53%`** | **`89.78% / 89.78%`** |

- **Decision**: **`Embedding` wins cleanly** (`+8.03 pp` over `L16`, `+3.51 pp` over `L17`, `+0.38 pp` over `L18`). Unlike Color, Body Type aligns monotonically with vehicle geometry up to `Embedding`, so **no `body_tail` fork is needed** (zero extra parameters or latency).

### 2.2 Phase T2 — Frozen-Stub Loss & Crop Ablations (`train_body_branch_run7.py`, `3 × 800` steps, `B=128`)
| Trial | Loss | Crops (PM/EXT) | Val Acc | Val MF1 | Multi-Body Acc | `wagon` F1 | `convertible` F1 |
|---|---|---|---:|---:|---:|---:|---:|
| **`t2a_ce_crop`** | **`CE` (`ls=0.05`)** | `0.15 / 0.05` | **`84.74%`** | **`79.27%`** | `76.81%` | `51.38%` | **`59.66%`** |
| `t2b_ldam_drw` | `LDAM-DRW` (`s=30`) | `0.15 / 0.05` | `81.94%` | `69.58%` | `70.66%` | `9.93%` | `35.48%` |
| `t2d_ce_zerocrop` | `CE` (`ls=0.05`) | `0.00 / 0.00` | `84.66%` | `79.13%` | **`77.92%`** | **`52.75%`** | `57.67%` |

- **Decision**: **Drop `LDAM-DRW`** (`-2.80 pp` Acc, `-9.69 pp` MF1, `wagon` collapsed to `9.93%`), **keep `CE`**. **Use `0.0 / 0.0` zero crops** across all heads (`+1.11 pp` Multi-Body, `+1.37 pp` `wagon` F1, `+7.13 pp` EXT MF1, and matches the zero-crop body-type annotations).

### 2.3 Phase T3 — 2-Epoch Single-Stage Joint Smoke Trial vs. `Run 6 Stage 3` (`eval_run7_full.py`)
Even after just `2 × 1,500`-step epochs (`B=64`, `bfloat16`, `--channels-last`):

| Benchmark | `Run 6 Stage 3` | `T3 Joint Smoke` | Delta |
|---|---:|---:|---:|
| **PM Model / Make** (`109,340`) | `93.31%` / `98.86%` | `93.22%` / `98.81%` | `-0.09 pp` / `-0.05 pp` |
| **PM Per-Image Body Acc / MF1** | `81.67%` / `75.16%` | **`87.62%`** / **`84.80%`** | **`+5.95 pp` / `+9.64 pp`** |
| **PM Multi-Body Trims** | `57.95%` | **`75.32%`** | **`+17.37 pp`** |
| **PM `wagon` / `convertible` F1** | `31.57%` / `56.21%` | **`68.87%` / `72.52%`** | **`+37.30 pp` / `+16.31 pp`** |
| **EXT Model / Make** (`43,462`) | `96.63%` / `98.90%` | `96.56%` / `98.87%` | `-0.07 pp` / `-0.03 pp` |
| **EXT Per-Image Body Acc / MF1** | `85.26%` / `69.79%` | **`89.66%`** / **`82.60%`** | **`+4.40 pp` / `+12.81 pp`** |
| **EXT Multi-Body Trims** | `71.25%` | **`79.68%`** | **`+8.43 pp`** |
| **EXT `wagon` / `convertible` F1** | `32.18%` / `26.81%` | **`70.56%` / `62.56%`** | **`+38.38 pp` / `+35.75 pp`** |
| **Color: CompCars CCTV GT** (`20,516`) | `84.88%` / `67.86%` MF1 | **`86.88%`** / **`69.94%`** MF1 | **`+2.00 pp` / `+2.08 pp`** |
| **Color: vCorR Test** (`1,556`) | `93.19%` / `93.17%` MF1 | `93.12%` / `93.01%` MF1 | `-0.07 pp` / `-0.16 pp` |

### 2.4 Motorcycle Class Audit
- `map_body_type == "motorcycle"` (`41,782` PM rows across `77` classes) matches per-image `body_type` at **`91.40%`** (`92.83%` at `body_conf >= 0.75`).
- Visual contact-sheet audit confirmed the `8.6%` mismatches are street scenes where a car/SUV/van/pickup dominates the frame or mislabeled folder uploads—so **per-image `body_type` is kept without class-map overrides**.

### 2.5 Engineering & Environment Fixes
1. **cuDNN Mismatch Fix (`LD_PRELOAD`)**: `pt-env` (`torch 2.13.0+cu130` + `nvidia-cudnn-cu13 9.20.0.48`) lacks `libcudnn_engines_tensor_ir.so.9`, causing a fallback to system `/lib/x86_64-linux-gnu/libcudnn_engines_tensor_ir.so.9` (`9.27.0`) and `CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH`. Preloading the consistent system `9.27.0` `libcudnn*.so.9` libraries via `LD_PRELOAD` restores both **PyTorch cuDNN** (`1,601.8 img/s` at `B=64`, `+28%` over `cudnn=False`) and **`onnxruntime-gpu` (`CUDAExecutionProvider`)** without modifying `pt-env` packages.
2. **`bfloat16` Autocast**: `fp16` AMP + `GradScaler` overflowed the shared stem at step 195–196; `torch.bfloat16` autocast (with `GradScaler` disabled) eliminated `NaN`s completely.
3. **Zero-Sync `NaN`-Free Loss**: `torch.nan_to_num(F.cross_entropy(..., reduction="mean"))` still backpropagates `NaN` gradients on `vCorR` all-`IGNORE_INDEX` batches; `reduction="sum" / (target != IGNORE_INDEX).sum().clamp_min(1)` is `NaN`-free in both forward and backward with zero CUDA syncs.
4. **DataLoader RAM Budget**: Keep `num_workers=8`, `prefetch_factor=2`, `eval_batch_size=128`, and non-persistent validation loaders to stay safely within 62 GiB host RAM (preventing `exit 137` OOM).

---

## 3. Target Architecture (`VMMRNet` for Run 7)

**ONNX Output Contract (Matches Fixed-Dataset Run 6)**:
`predictions [B, 1235]`, `body_type_predictions [B, 9]`, `color_predictions [B, 13]` (`13 → 10` at inference), `embeddings [B, 1280]`, `class_maps [B, 1235, 16, 16]`.

```mermaid
flowchart TD
    IN["Input Image (B x 3 x 512 x 512)"] --> STEM["Shared Stem (Low LR): features[0:14] (L0-L13 -> B x 96 x 32 x 32)"]

    STEM --> MAIN_TAIL["Main Tail: features[14:19]"]
    MAIN_TAIL --> GEM["GeM Pooling (p=3.0) -> embeddings (B x 1280)"]
    GEM --> MG["Make Head (Linear 1280 -> 35)"]
    GEM --> CLS["Model Classifier (Linear 1280 -> 1235)"]
    MG -.->|"beta * log P(make)"| CLS
    CLS --> M_OUT["predictions (B x 1235)"]
    GEM --> BT["Body Type Head (Linear 1280 -> 9, per-image labels)"]
    BT --> B_OUT["body_type_predictions (B x 9)"]
    MAIN_TAIL --> CMAP["1x1 Conv (1280 -> 1235)"]
    CMAP --> MAP_OUT["class_maps (B x 1235 x 16 x 16)"]

    STEM --> COLOR_TAIL["Branched Color Tail: features[14:19]"]
    COLOR_TAIL --> CGAP["Global Average Pool (B x 1280)"]
    CGAP --> CFC["Color Head (Linear 1280 -> 13)"]
    CFC --> C_OUT["color_predictions (B x 13)"]
```

---

## 4. Code Inventory & Next Steps for Full Run 7

- **Implemented**:
  - `code/train_common.py`: `resize_uint8` early return, `NaN`-free zero-sync `TrainObjective`, `return_body` dataset support, `VMMRNet` body-branch hooks.
  - `code/run7/probe_body_type_layer.py`: Layer probe (`T1`).
  - `code/run7/train/train_body_branch_run7.py`: Frozen-stub ablation trainer (`T2`).
  - `code/run7/train/train_mobilenet_v2_run7.py`: Single-stage joint trainer (`T3` / full Run 7).
  - `code/run7/eval_run7_full.py`: Full multi-task + latency evaluator (`--pt-path` and `--onnx-path`).
- **Remaining for Full Run 7 Launch**:
  1. Add `LD_PRELOAD` for system `libcudnn*.so.9` (`9.27.0`) in `code/bash_scripts/run_train_run7.sh` (and optionally `paths.local.sh`).
  2. Launch full Run 7 (`10–15` epochs, full epoch steps, full validation, `--ema-decay 0.999` or raw, `--output-dir code/run7/output_run7`).
  3. Run `verify_multitask_onnx.py` (with `CUDAExecutionProvider` via `LD_PRELOAD`) and `eval_run7_full.py` against `Run 6 Stage 3`.
