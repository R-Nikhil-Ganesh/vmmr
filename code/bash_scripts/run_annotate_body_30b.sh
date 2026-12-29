#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/lib/paths.sh"

cd "${REPO_ROOT}"

export VLLM_USE_FLASHINFER_SAMPLER=0

"${PYTHON_BIN}" "${MOBILENET_DIR}/annotations/body_type/annotate_body_type_30b.py" \
  --scope "${SCOPE:-all}" \
  --chunk-size "${CHUNK_SIZE:-512}" \
  --prefetch-workers "${PREFETCH_WORKERS:-8}" \
  --resume \
  "$@"
