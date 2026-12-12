#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PARALLEL_DATASET=col_type
exec bash "${SCRIPT_DIR}/run_hitab_ss2d_parallel_ablation.sh" "$@"
