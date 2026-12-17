#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/paths.sh"

cd "${REPO_ROOT}"

S1="${MOBILENET_DIR}/run6/output_run6/stage1_mm/models"
PR="${MOBILENET_DIR}/run6/output_run6/color_probe/best_color_layer.json"
S3="${MOBILENET_DIR}/run6/output_run6/stage3_multitask"
LM="${MOBILENET_DIR}/run5/output_run5/models/label_map.json"
BT="${MOBILENET_DIR}/body_type/data/body_type_map_1235.json"
ANNOT="${MOBILENET_DIR}/run3_letters_annotations.csv"

"${PYTHON_BIN}" "${MOBILENET_DIR}/run6/train/train_mobilenet_v2_run6.py" \
  --label-map-path "${LM}" \
  --body-type-map "${BT}" \
  --unfreeze-layers 19 \
  --layer-lr-decay 0.85 \
  --pool gem \
  --make-gating per_class \
  --make-loss-weight 0.3 \
  --body-loss-weight 0.3 \
  --color-loss-weight 0.5 \
  --annotations "${ANNOT}" \
  --tap-layer-json "${PR}" \
  --warm-start-pt "${S1}/mobilenet_v2_best.pt" \
  --warm-start-label-map "${LM}" \
  --aug-strength strong \
  --crop-jitter 0.08 \
  --label-smoothing 0.1 \
  --backbone-lr 2e-5 \
  --lr 2e-4 \
  --epochs 8 \
  --save-pt \
  --output-dir "${S3}" \
  "$@"

"${PYTHON_BIN}" "${MOBILENET_DIR}/color_distillation/verify_multitask_onnx.py" \
  --onnx-path "${S3}/models/mobilenet_v2_best.onnx" \
  --base-onnx-path "${S1}/mobilenet_v2_best.onnx" \
  --label-map "${S3}/models/label_map.json" \
  --annotations "${ANNOT}" \
  --num-colors 10 \
  --expect-body-type
