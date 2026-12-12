#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PARALLEL_DATASET=${PARALLEL_DATASET:-hitab}
case "$PARALLEL_DATASET" in hitab|fetaqa|tabfact|col_type) ;; *) echo "Unknown dataset: $PARALLEL_DATASET" >&2; exit 2 ;; esac
# This experiment defaults to four workers; manual GPU lists retain their size.
if [[ -z "${CUDA_DEVICES:-}" ]]; then
    export NPROC_PER_NODE=${NPROC_PER_NODE:-4}
else
    IFS=',' read -r -a PARALLEL_GPU_IDS <<< "$CUDA_DEVICES"
    export NPROC_PER_NODE=${NPROC_PER_NODE:-${#PARALLEL_GPU_IDS[@]}}
fi
INFERENCE_WORKERS_PER_GPU=${INFERENCE_WORKERS_PER_GPU:-4}
if [[ ! "$INFERENCE_WORKERS_PER_GPU" =~ ^[1-9][0-9]*$ ]]; then
    echo "INFERENCE_WORKERS_PER_GPU must be positive" >&2
    exit 2
fi
export INFERENCE_NUM_WORKERS=${INFERENCE_NUM_WORKERS:-$((NPROC_PER_NODE * INFERENCE_WORKERS_PER_GPU))}
export DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG:-${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}/ds_configs/stage2.json}
if [[ ! -f "$DEEPSPEED_CONFIG" ]]; then
    echo "[CONFIG ERROR] Missing DeepSpeed config: $DEEPSPEED_CONFIG. Copy ds_configs/stage2.json to the server or set DEEPSPEED_CONFIG to an existing file." >&2
    exit 2
fi
export SS2D_INJECTION=${SS2D_INJECTION:-attention_parallel}
export SS2D_EXPERIMENTS=ss2d
export SS2D_RESIDUAL_INIT=${SS2D_RESIDUAL_INIT:-1}
export OUTPUT_ROOT=${OUTPUT_ROOT:-${SCRIPT_DIR}/../output/${PARALLEL_DATASET}_ss2d_attention_parallel_alpha_1}
exec bash "${SCRIPT_DIR}/run_${PARALLEL_DATASET}_ss2d.sh" "$@"
