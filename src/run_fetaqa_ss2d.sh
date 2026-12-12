#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export ROOT_DIR=${ROOT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}
export DATASETS=fetaqa
export OUTPUT_ROOT=${OUTPUT_ROOT:-${ROOT_DIR}/output/fetaqa_ss2d_original_no_validation}
exec bash "${SCRIPT_DIR}/run_ss2d.sh" "$@"
