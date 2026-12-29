#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/paths.sh"

cd "${REPO_ROOT}"

# Preload consistent system cuDNN 9.27.0 so PyTorch and ORT CUDAExecutionProvider
# avoid pt-env's 9.20.0/9.27.0 sublibrary version mismatch.
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libcudnn.so.9:/usr/lib/x86_64-linux-gnu/libcudnn_graph.so.9:/usr/lib/x86_64-linux-gnu/libcudnn_ops.so.9:/usr/lib/x86_64-linux-gnu/libcudnn_cnn.so.9:/usr/lib/x86_64-linux-gnu/libcudnn_adv.so.9:/usr/lib/x86_64-linux-gnu/libcudnn_heuristic.so.9:/usr/lib/x86_64-linux-gnu/libcudnn_engines_precompiled.so.9:/usr/lib/x86_64-linux-gnu/libcudnn_engines_runtime_compiled.so.9${LD_PRELOAD:+:${LD_PRELOAD}}"

OUT_DIR="${MOBILENET_DIR}/run7/output_run7"
EPOCHS="${EPOCHS:-12}"

echo "=== [1/3] Run 7 Single-Stage Joint Training (${EPOCHS} epochs, zero crops, bfloat16) ==="
"${PYTHON_BIN}" "${MOBILENET_DIR}/run7/train/train_mobilenet_v2_run7.py" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE:-64}" \
  --eval-batch-size "${EVAL_BATCH_SIZE:-128}" \
  --num-workers "${NUM_WORKERS:-8}" \
  --pm-crop-top-pct 0.0 \
  --ext-crop-bottom-pct 0.0 \
  --max-val-samples 0 \
  --channels-last \
  --aug-strength strong \
  --crop-jitter 0.08 \
  --label-smoothing 0.1 \
  --make-loss-weight 0.3 \
  --body-loss-weight 0.35 \
  --color-loss-weight 0.5 \
  --ema-decay "${EMA_DECAY:-0.999}" \
  --output-dir "${OUT_DIR}" \
  "$@"

echo "=== [2/3] Verify 5-Output ONNX (CUDAExecutionProvider) ==="
"${PYTHON_BIN}" "${MOBILENET_DIR}/color_distillation/verify_multitask_onnx.py" \
  --onnx-path "${OUT_DIR}/models/mobilenet_v2_best.onnx" \
  --label-map "${OUT_DIR}/models/label_map.json" \
  --num-colors 13 \
  --expect-body-type

echo "=== [3/3] Full Evaluation (Make/Model, Body Type, Color, Latency) ==="
"${PYTHON_BIN}" "${MOBILENET_DIR}/run7/eval_run7_full.py" \
  --onnx-path "${OUT_DIR}/models/mobilenet_v2_best.onnx" \
  --label-map "${OUT_DIR}/models/label_map.json" \
  --pm-crop-top 0.0 \
  --ext-crop-bottom 0.0 \
  --out-json "${OUT_DIR}/reports/eval_full.json"
