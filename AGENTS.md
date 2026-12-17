# AGENTS.md

Vehicle Make/Model Recognition (VMMR) repository. Active development lives in `code/`; legacy EfficientNet code and archived MobileNet runs (`backup_run1..4`, `annotation/`, `annotation_runs/`) live outside the repo in `/home/researchadmin/Econ-n/archive/`.

## Environment & Paths
- **Python**: `/home/researchadmin/Econ-n/repo-clone/pt-env/bin/python`
- **Hardware**: NVIDIA GeForce RTX 4090 (24 GB VRAM)
- **Single source of truth for paths**: `code/bash_scripts/lib/paths.sh` (sourced by shell runners) and `code/paths.py` (reads `paths.sh` for Python).
  - Per-machine overrides live in `code/bash_scripts/lib/paths.local.sh` (gitignored).
  - Never hardcode `/home/researchadmin/...` paths in scripts; use `paths.sh` / `paths.py` variables (`REPO_ROOT`, `ECON_ROOT`, `PM_IMG_DIR`, `PM_MANIFEST_CSV`, `PM_LABEL_MAP`, `EXT_DATASETS_DIR`, `COLOUR_DATASET_DIR`, `ARCHIVE_DIR`, `ANNOT_OUT_DIR`, `PYTHON_BIN`, `DVC_BIN`).
  - Verify path resolution anytime with:
    ```bash
    /home/researchadmin/Econ-n/repo-clone/pt-env/bin/python code/paths.py --check
    ```

## Repository Layout (`code/`)
- `label_map_1235.json` — Canonical 1,235-class (`0..1234`) Make/Model taxonomy across 35 makes.
- `run3_letters_annotations.csv` — `Qwen3-VL` bfloat16 letters color annotations (gitignored).
- `train_common.py` — Shared datasets, MobileNetV2 builder, ONNX export, GPU augmentation (`augment_batch`), `TrainObjective`, `ModelEMA`, crop jitter.
- `output_analysis.py` — ONNX Runtime evaluation, metrics, confusion matrices, Grad-CAM, t-SNE, calibration.
- `evaluate_mixed.py` / `evaluate_open_set.py` — Cross-domain and open-set OOD benchmarks.
- `run5/` — Single-head / KD-smoothed MobileNetV2 merged pipeline (`train/`, `analysis/`, `splits_1235models/`, `output_run5/`).
- `run6/` — 3-stage 1,235-class multitask pipeline: Make/Model + Body Type + branched Color head (`train/`, `splits_1235models/`, `output_run6/`, `eval_color_comparison.py`).
- `body_type/` — Body-type taxonomy and 1,235-class mapping (`build_body_type_map.py`, `taxonomy.py`, `data/body_type_map_1235.json`).
- `color_distillation/` — Layer probing (`layer_probe.py`), standalone color head distillation (`train_color_head.py`), and multi-task ONNX verification (`verify_multitask_onnx.py`).
- `bash_scripts/` — `tmux`-wrapped runners (`run_train_run6.sh`, `run_stage3_4_run6.sh`, `run_train_merged.sh`, `run_diagnostics.sh`, `run_all_pipeline.sh`, `dvc.sh`, `lib/`).
- `run_docs/` & `error_docs/` — Run reports (`run_1.md`..`run_6.md`), implementation plans, benchmarks, and error trackers.

## Conventions & Contracts
- **ONNX outputs**:
  - Run 5: `predictions` (`[B, 1235]`), `embeddings` (`[B, 1280]`), `class_maps` (`[B, 1235, 16, 16]`).
  - Run 6 multitask: adds `body_type_predictions` and `color_predictions` (10-class color head).
- **Training invariants**:
  - Validation loss is plain cross-entropy; new training options must default to previous behavior via flags.
  - Unreadable images use `IGNORE_INDEX = -100` and are reported, never silently replaced.
  - Frozen backbone blocks keep BatchNorm in eval mode (`set_train_mode`).
  - Evaluation resize must match training (antialiased bilinear).
- **Large artifacts & DVC**:
  - `*.onnx`, `*.pt` checkpoints, and large CSVs are ignored by Git and tracked via DVC (`code/bash_scripts/dvc.sh`) with Google Drive remote (`gdrive-storage`). Pass `DVC_GDRIVE_CLIENT_ID` and `DVC_GDRIVE_CLIENT_SECRET` via environment variables only.
