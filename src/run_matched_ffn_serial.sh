#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export ROOT_DIR=${ROOT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}
export PREFIX_EXPERIMENTS="causal_ffn rowcol_ffn"
export SS2D_D_STATE=16 SS2D_SSM_RATIO=1.0 SS2D_DT_RANK=auto
export GPU_ALLOW_7=1 NPROC_PER_NODE=${NPROC_PER_NODE:-3}
export OUTPUT_ROOT=${MINICPM_OUTPUT_ROOT:-$ROOT_DIR/output/minicpm_prefix_lm_baselines}
if [[ ${DRY_RUN:-0} != 1 ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate torch212
fi
exec bash "$SCRIPT_DIR/run_minicpm_prefix_lm_baselines.sh" "$@"
