#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export ROOT_DIR=${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}
export DATASETS=col_type
export OUTPUT_ROOT=${OUTPUT_ROOT:-${ROOT_DIR}/output/col_type_ss2d_original_no_validation}
exec bash "${SCRIPT_DIR}/run_ss2d.sh" "$@"
