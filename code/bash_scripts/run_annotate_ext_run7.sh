#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/paths.sh"

cd "${REPO_ROOT}"

export VLLM_USE_FLASHINFER_SAMPLER=0

CHUNK_SIZE="${CHUNK_SIZE:-512}"
PREFETCH_WORKERS="${PREFETCH_WORKERS:-8}"
MAX_SIDE="${MAX_SIDE:-336}"
EXT_CROP_BOTTOM_PCT="${EXT_CROP_BOTTOM_PCT:-0.0}"
OUT_DIR="${ANNOT_OUT_DIR}/annotation_run4_external_complete"

"${PYTHON_BIN}" "${MOBILENET_DIR}/annotations/color/annotate_external_missing.py" \
  --backend vllm \
  --model-id "Qwen/Qwen3-VL-8B-Instruct" \
  --ext-crop-bottom-pct "${EXT_CROP_BOTTOM_PCT}" \
  --max-side "${MAX_SIDE}" \
  --chunk-size "${CHUNK_SIZE}" \
  --prefetch-workers "${PREFETCH_WORKERS}" \
  --out-dir "${OUT_DIR}" \
  --resume \
  "$@"
