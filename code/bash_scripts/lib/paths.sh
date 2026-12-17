# ==============================================================================
# Single source of truth for machine-specific paths (sourced by every runner in bash_scripts/,
# and read by paths.py for the Python scripts).
#
# Moving to a new server:
#   1. Copy nothing. Create  bash_scripts/lib/paths.local.sh  next to this file (it is gitignored) with only
#      the values that differ, e.g.:
#          ECON_ROOT=/data/Econ
#          PYTHON_BIN=/opt/envs/pt-env/bin/python
#   2. Check the result:   python paths.py --check
#
# Every variable can also be overridden for a single run from the shell:
#          ECON_ROOT=/data/Econ bash bash_scripts/run_all_pipeline.sh
# Defaults below are the original server's values, so behavior is unchanged until you override them.
# ==============================================================================

_PATHS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Per-machine overrides (gitignored). Loaded first so ':=' defaults below do not clobber them.
# Precedence: shell environment > paths.local.sh > defaults below.
if [ -f "${_PATHS_DIR}/paths.local.sh" ]; then
    _SAVED=""
    for _k in ECON_ROOT PM_IMG_DIR PM_MANIFEST_CSV PM_LABEL_MAP EXT_DATASETS_DIR COLOUR_DATASET_DIR ARCHIVE_DIR PYTHON_BIN DVC_BIN DVC_SITE_CACHE_DIR AUTO_GIT_PUSH REPO_ROOT ANNOT_OUT_DIR QWEN_MODEL_DIR; do
        if [ -n "${!_k+x}" ]; then _SAVED="${_SAVED} ${_k}=$(printf '%q' "${!_k}")"; fi
    done
    # shellcheck disable=SC1091
    . "${_PATHS_DIR}/paths.local.sh"
    eval "${_SAVED}"   # re-apply anything that was already set in the environment
    unset _SAVED _k
fi

# Repo layout (derived from this file's location, no need to set)
: "${MOBILENET_DIR:=$(cd "${_PATHS_DIR}/../.." && pwd)}"
: "${REPO_ROOT:=$(cd "${_PATHS_DIR}/../../.." && pwd)}"

# Data root: everything below is derived from it unless set explicitly
: "${ECON_ROOT:=/home/researchadmin/Econ}"

# PlatesMania
: "${PM_IMG_DIR:=${ECON_ROOT}/resized_512}"
: "${PM_MANIFEST_CSV:=${ECON_ROOT}/models/dataset_manifests/dataset_1235models_splits.csv}"
: "${PM_LABEL_MAP:=${ECON_ROOT}/models/dataset_manifests/label_map_1235models.json}"

# External datasets (used by run5/prepare_external_1235models.py)
: "${EXT_DATASETS_DIR:=${ECON_ROOT}/external_resized_512}"

# Color dataset (vCorR) and consolidated archive root
if [ -d "$(dirname "${REPO_ROOT}")/colour_dataset" ]; then
    : "${COLOUR_DATASET_DIR:=$(dirname "${REPO_ROOT}")/colour_dataset}"
else
    : "${COLOUR_DATASET_DIR:=${ECON_ROOT}/colour_dataset}"
fi
: "${ARCHIVE_DIR:=$(dirname "$(dirname "${REPO_ROOT}")")/archive}"

# Annotation tool (annotation/): outputs live outside the git tree; Qwen3-VL is a Hugging Face id or a local directory
: "${ANNOT_OUT_DIR:=${MOBILENET_DIR}/annotation_runs}"
: "${QWEN_MODEL_DIR:=Qwen/Qwen3-VL-32B-Instruct}"

# Python interpreter: <repo parent>/pt-env if present, else python3
if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "$(dirname "${REPO_ROOT}")/pt-env/bin/python" ]; then
        PYTHON_BIN="$(dirname "${REPO_ROOT}")/pt-env/bin/python"
    else
        PYTHON_BIN="$(command -v python3 || true)"
    fi
fi

# DVC binary & cache directory
if [ -z "${DVC_BIN:-}" ]; then
    if [ -x "$(dirname "${REPO_ROOT}")/pt-env/bin/dvc" ]; then
        DVC_BIN="$(dirname "${REPO_ROOT}")/pt-env/bin/dvc"
    else
        DVC_BIN="$(command -v dvc || true)"
    fi
fi
export DVC_SITE_CACHE_DIR="${DVC_SITE_CACHE_DIR:-/tmp/dvc-${USER:-shared}}"

# Commit and push results when a runner finishes (1 = on, 0 = off)
: "${AUTO_GIT_PUSH:=1}"

# Hugging Face cache root (defaults to HDD backup to conserve NVMe storage)
: "${HF_HOME:=/mnt/HDD_Backup/hf_cache}"

export MOBILENET_DIR REPO_ROOT ECON_ROOT PM_IMG_DIR PM_MANIFEST_CSV PM_LABEL_MAP EXT_DATASETS_DIR COLOUR_DATASET_DIR ARCHIVE_DIR PYTHON_BIN DVC_BIN DVC_SITE_CACHE_DIR AUTO_GIT_PUSH ANNOT_OUT_DIR QWEN_MODEL_DIR HF_HOME

