#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/paths.sh"

cd "${REPO_ROOT}"

export VLLM_USE_FLASHINFER_SAMPLER=0

"${PYTHON_BIN}" "${MOBILENET_DIR}/annotations/color/reannotate_external_30b.py" \
  --conf-threshold "${CONF_THRESHOLD:-0.98}" \
  --chunk-size "${CHUNK_SIZE:-512}" \
  --prefetch-workers "${PREFETCH_WORKERS:-8}" \
  --resume \
  "$@"
