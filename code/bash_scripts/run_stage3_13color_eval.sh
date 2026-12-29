#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/paths.sh"

cd "${REPO_ROOT}"

STAGE1_DIR="${MOBILENET_DIR}/run6/output_run6/stage1_mm"
PROBE_DIR="${MOBILENET_DIR}/run6/output_run6/color_probe"
STAGE3_DIR="${MOBILENET_DIR}/run6/output_run6/stage3_multitask"
LABEL_MAP_1235="${MOBILENET_DIR}/run5/output_run5/models/label_map.json"
BODY_MAP_1235="${MOBILENET_DIR}/annotations/body_type/class_wise/data/body_type_map_1235.json"
ANNOTATIONS_CSV="${ANNOT_OUT_DIR}/annotation_run3_updated/annotations.csv"
STAGE3_EPOCHS="${STAGE3_EPOCHS:-15}"

echo "=== [1/4] Stage 3 Training (13-class color, no ColorJitter, ${STAGE3_EPOCHS} epochs) ==="
"${PYTHON_BIN}" "${MOBILENET_DIR}/run6/train/train_mobilenet_v2_run6.py" \
  --label-map-path "${LABEL_MAP_1235}" \
  --body-type-map "${BODY_MAP_1235}" \
  --unfreeze-layers 19 \
  --layer-lr-decay 0.85 \
  --pool gem \
  --make-gating per_class \
  --make-loss-weight 0.3 \
  --body-loss-weight 0.3 \
  --color-loss-weight 0.5 \
  --color-classes 13 \
  --no-color-jitter \
  --annotations "${ANNOTATIONS_CSV}" \
  --tap-layer-json "${PROBE_DIR}/best_color_layer.json" \
  --warm-start-pt "${STAGE1_DIR}/models/mobilenet_v2_best.pt" \
  --warm-start-label-map "${LABEL_MAP_1235}" \
  --aug-strength strong \
  --crop-jitter 0.08 \
  --label-smoothing 0.1 \
  --backbone-lr 2e-5 \
  --lr 2e-4 \
  --epochs "${STAGE3_EPOCHS}" \
  --save-pt \
  --resume-auto \
  --output-dir "${STAGE3_DIR}" \
  "$@"

echo "=== [2/4] Stage 4 ONNX Verification (13-class color + body type) ==="
"${PYTHON_BIN}" "${MOBILENET_DIR}/color_distillation/verify_multitask_onnx.py" \
  --onnx-path "${STAGE3_DIR}/models/mobilenet_v2_best.onnx" \
  --base-onnx-path "${STAGE1_DIR}/models/mobilenet_v2_best.onnx" \
  --label-map "${STAGE3_DIR}/models/label_map.json" \
  --annotations "${ANNOTATIONS_CSV}" \
  --num-colors 13 \
  --expect-body-type

echo "=== [3/4] 10-Class Aligned Color Comparison ==="
"${PYTHON_BIN}" "${MOBILENET_DIR}/run6/eval_color_comparison.py"

echo "=== [4/4] Full Run 6 vs MMC_MNv2_1235 Evaluation ==="
"${PYTHON_BIN}" "${MOBILENET_DIR}/run6/eval_run6_improved_full.py"

echo "=== [DONE] All Stage 3 training, verification, and evaluations complete ==="
