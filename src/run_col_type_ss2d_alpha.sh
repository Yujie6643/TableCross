#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# Reuse ss2d's original directory for alpha=0.001; completed runs are skipped.
export SS2D_RESIDUAL_INIT=0.001
export SS2D_EXPERIMENTS=${SS2D_EXPERIMENTS:-ss2d alpha_0 alpha_0p0001 alpha_0p01 alpha_0p1}
exec bash "${SCRIPT_DIR}/run_col_type_ss2d.sh" "$@"
