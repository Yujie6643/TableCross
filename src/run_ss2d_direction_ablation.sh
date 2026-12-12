#!/usr/bin/env bash
# 18 controlled runs: six scan directions x three datasets, four idle GPUs/run.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export ROOT_DIR=${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}

# A supplied GPU list restricts the candidate pool; it MUST NOT bypass waiting.
if [[ -n "${CUDA_DEVICES:-}" && -z "${GPU_CANDIDATES:-}" ]]; then
    export GPU_CANDIDATES="$CUDA_DEVICES"
fi
unset CUDA_DEVICES CUDA_VISIBLE_DEVICES
export NPROC_PER_NODE=4
export GPU_POLL_SECONDS=5
export GPU_IDLE_MEMORY_MB=${GPU_IDLE_MEMORY_MB:-1000}
export GPU_IDLE_UTILIZATION=${GPU_IDLE_UTILIZATION:-10}

DATASET_LIST=(hitab fetaqa col_type)
export SS2D_EXPERIMENTS='row_forward row_reverse column_forward column_reverse row_bidir column_bidir'
export SS2D_INJECTION=attention_parallel_even
DEFAULT_DIRECTION_OUTPUT=${OUTPUT_ROOT:-${ROOT_DIR}/output/ss2d_direction_ablation_alpha_0p001_even}
COL_TYPE_DIRECTION_OUTPUT=${OUTPUT_ROOT_COL_TYPE:-${ROOT_DIR}/output/ss2d_direction_ablation_alpha_0p01_even}
if [[ -n "${TEST_DATA:-}" ]]; then
    echo '[CONFIG ERROR] Use HITAB_TEST_DATA/FETAQA_TEST_DATA/COL_TYPE_TEST_DATA for this multi-dataset queue.' >&2
    exit 2
fi
export DEEPSPEED_CONFIG=${DEEPSPEED_CONFIG:-${ROOT_DIR}/ds_configs/stage2.json}
export INFERENCE_NUM_WORKERS=${INFERENCE_NUM_WORKERS:-16}
if [[ ! -f "$DEEPSPEED_CONFIG" ]]; then
    echo "[CONFIG ERROR] Missing DeepSpeed config: $DEEPSPEED_CONFIG" >&2
    exit 2
fi

echo '[DIRECTION ABLATION] 3 datasets x 6 directions = 18 sequential train/inference/score runs'
echo '[MODEL] attention_parallel_even; learnable alpha_init: hitab/fetaqa=0.001, col_type=0.01; original RoPE'
echo '[GPU] wait for 4 idle GPUs in two checks 5 seconds apart; GPU 7 excluded'
for dataset in "${DATASET_LIST[@]}"; do
    export DATASETS="$dataset"
    export SS2D_RESIDUAL_INIT=0.001 OUTPUT_ROOT="$DEFAULT_DIRECTION_OUTPUT"
    if [[ "$dataset" == col_type ]]; then
        export SS2D_RESIDUAL_INIT=0.01 OUTPUT_ROOT="$COL_TYPE_DIRECTION_OUTPUT"
    fi
    echo "[DATASET] $dataset alpha_init=$SS2D_RESIDUAL_INIT output=$OUTPUT_ROOT"
    bash "${SCRIPT_DIR}/run_ss2d.sh" "$@"
done
