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
STAGE1_EPOCHS="${STAGE1_EPOCHS:-15}"
STAGE3_EPOCHS="${STAGE3_EPOCHS:-15}"

# Stage 0: Ensure 1,235-class body type map exists
if [[ ! -f "${BODY_MAP_1235}" ]]; then
  "${PYTHON_BIN}" "${MOBILENET_DIR}/annotations/body_type/class_wise/build_body_type_map.py" --label-map "${LABEL_MAP_1235}"
fi

# Stage 1: Train Run 6 MM + Body Type on the exact 1,235-class split (comparable to Run 5)
"${PYTHON_BIN}" "${MOBILENET_DIR}/run6/train/train_mobilenet_v2_run6.py" \
  --label-map-path "${LABEL_MAP_1235}" \
  --body-type-map "${BODY_MAP_1235}" \
  --unfreeze-layers 19 \
  --layer-lr-decay 0.85 \
  --pool gem \
  --make-gating per_class \
  --make-loss-weight 0.3 \
  --body-loss-weight 0.3 \
  --warm-start-pt "${ANNOT_OUT_DIR}/run5/output_run5/models/mobilenet_v2_best.pt" \
  --warm-start-label-map "${LABEL_MAP_1235}" \
  --aug-strength strong \
  --crop-jitter 0.08 \
  --label-smoothing 0.1 \
  --epochs "${STAGE1_EPOCHS}" \
  --save-pt \
  --output-dir "${STAGE1_DIR}" \
  "$@"

# Stage 2: Probe Stage 1's unlocked Run 6 ONNX (10-class colors) to pick the optimal tap block k
"${PYTHON_BIN}" "${MOBILENET_DIR}/color_distillation/layer_probe.py" \
  --annotations "${ANNOTATIONS_CSV}" \
  --model-path "${STAGE1_DIR}/models/mobilenet_v2_best.onnx" \
  --num-colors 10 \
  --out-dir "${PROBE_DIR}" \
  --out-best-layer-json "${PROBE_DIR}/best_color_layer.json"

# Stage 3: Warm-start from Stage 1 and jointly retrain the full unlocked double-branch model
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
  --output-dir "${STAGE3_DIR}"

# Stage 4: Verify native 5-output ONNX
"${PYTHON_BIN}" "${MOBILENET_DIR}/color_distillation/verify_multitask_onnx.py" \
  --onnx-path "${STAGE3_DIR}/models/mobilenet_v2_best.onnx" \
  --base-onnx-path "${STAGE1_DIR}/models/mobilenet_v2_best.onnx" \
  --label-map "${STAGE3_DIR}/models/label_map.json" \
  --annotations "${ANNOTATIONS_CSV}" \
  --num-colors 13 \
  --expect-body-type
