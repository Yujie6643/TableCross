#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PARALLEL_DATASET=${PARALLEL_DATASET:-hitab}
case "$PARALLEL_DATASET" in hitab|fetaqa|tabfact|col_type) ;; *) echo "Unknown dataset: $PARALLEL_DATASET" >&2; exit 2 ;; esac
ABLATION_ROOT=${OUTPUT_ROOT:-${SCRIPT_DIR}/../output/${PARALLEL_DATASET}_ss2d_parallel_layer_ablation}
read -r -a VARIANTS <<< "${PARALLEL_EXPERIMENTS:-first_half second_half odd even}"
read -r -a ALPHA_VALUES <<< "${SS2D_ALPHA_VALUES:-${SS2D_RESIDUAL_INIT:-1}}"
for alpha in "${ALPHA_VALUES[@]}"; do
    if [[ ! "$alpha" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        echo "Invalid alpha: $alpha; use nonnegative decimals separated by spaces." >&2
        exit 2
    fi
done
for variant in "${VARIANTS[@]}"; do
    if [[ "$variant" =~ ^(even|front|middle|back|uniform)_count_[0-9]+$ ]]; then continue; fi
    case "$variant" in single|double|first_half|second_half|odd|even) ;; *) echo "Unknown parallel variant: $variant" >&2; exit 2 ;; esac
done
for alpha in "${ALPHA_VALUES[@]}"; do
    # Preserve historical alpha=1 directories for completed experiment reuse.
    case "$alpha" in
        1|1.0) ALPHA_DIR="$ABLATION_ROOT" ;;
        *) ALPHA_DIR="${ABLATION_ROOT}/alpha_${alpha/./p}" ;;
    esac
    for variant in "${VARIANTS[@]}"; do
        echo "[PARALLEL ABLATION] $variant alpha_init=$alpha (learnable)"
        SS2D_INJECTION="attention_parallel_${variant}" SS2D_RESIDUAL_INIT="$alpha" \
            OUTPUT_ROOT="${ALPHA_DIR}/${variant}" \
            bash "${SCRIPT_DIR}/run_hitab_ss2d_parallel.sh" "$@"
    done
done
