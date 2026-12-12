#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export ROOT_DIR=${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}
export DATASETS=${DATASETS:-"hitab fetaqa col_type"}
export SS2D_EXPERIMENTS=${PREFIX_EXPERIMENTS:-"baseline prefix_full prefix_rowcol"}
export OUTPUT_ROOT=${OUTPUT_ROOT:-${ROOT_DIR}/output/minicpm_prefix_lm_baselines}
export GPU_POLL_SECONDS=${GPU_POLL_SECONDS:-5}
if [[ -n ${CUDA_DEVICES:-} ]]; then
    IFS=',' read -r -a GPU_IDS <<< "$CUDA_DEVICES"
    export NPROC_PER_NODE=${#GPU_IDS[@]}
else
    export NPROC_PER_NODE=${NPROC_PER_NODE:-4}
fi
export TABLE_MROPE_ENABLED=False TABBIE_ENABLED=False
exec bash "${SCRIPT_DIR}/run_ss2d.sh" "$@"
