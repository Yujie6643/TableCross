#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export ROOT_DIR=${ROOT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}
cd "$ROOT_DIR"
LAYER_ROOT=${OUTPUT_ROOT:-${ROOT_DIR}/output/ss2d_layer_ablation}
read -r -a SCHEDULES <<< "${SS2D_LAYER_EXPERIMENTS:-first_half second_half odd even quarter_1 quarter_2 quarter_3 quarter_4}"
for schedule in "${SCHEDULES[@]}"; do
    case "$schedule" in embedding|all|first_half|second_half|odd|even|quarter_1|quarter_2|quarter_3|quarter_4) ;;
        *) echo "Unknown layer schedule: $schedule" >&2; exit 2 ;;
    esac
done
for schedule in "${SCHEDULES[@]}"; do
    echo "[LAYER EXPERIMENT] schedule=$schedule shared SS2D before selected decoder layers; odd/even are 1-based"
    SS2D_INJECTION="$schedule" SS2D_EXPERIMENTS=ss2d \
    OUTPUT_ROOT="$LAYER_ROOT/$schedule" bash "$SCRIPT_DIR/run_ss2d.sh"
done
