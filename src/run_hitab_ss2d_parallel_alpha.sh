#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ALPHA_ROOT=${OUTPUT_ROOT:-${SCRIPT_DIR}/../output/hitab_ss2d_parallel_alpha}
# Compare initial alpha values with independent branches at every decoder layer.
# Alpha remains learnable, matching the original parallel experiment.
read -r -a ALPHA_VALUES <<< "${SS2D_ALPHA_VALUES:-0.2 0.4 0.6 0.8 1.0}"
for alpha in "${ALPHA_VALUES[@]}"; do
    if [[ ! "$alpha" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        echo "Invalid alpha: $alpha; use nonnegative decimals separated by spaces." >&2
        exit 2
    fi
done
for alpha in "${ALPHA_VALUES[@]}"; do
    tag=${alpha/./p}
    echo "[PARALLEL ALPHA] injection=attention_parallel alpha_init=${alpha} (learnable)"
    SS2D_INJECTION=attention_parallel SS2D_RESIDUAL_INIT="$alpha" \
        OUTPUT_ROOT="${ALPHA_ROOT}/alpha_${tag}" \
        bash "${SCRIPT_DIR}/run_hitab_ss2d_parallel.sh" "$@"
done
