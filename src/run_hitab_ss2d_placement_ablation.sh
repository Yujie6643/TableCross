#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=${ROOT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}
export ROOT_DIR PARALLEL_DATASET=hitab
export GPU_POLL_SECONDS=${GPU_POLL_SECONDS:-5}
export SS2D_ALPHA_VALUES=0.001 SS2D_RESIDUAL_INIT=0.001
export OUTPUT_ROOT=${OUTPUT_ROOT:-$ROOT_DIR/output/hitab_ss2d_placement_ablation}
read -r -a VARIANTS <<< "${SS2D_PLACEMENT_EXPERIMENTS:-front_count_10 middle_count_10 back_count_10 uniform_count_10 uniform_count_5 uniform_count_20}"
export PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}"
CONFIG="$ROOT_DIR/model/MiniCPM-2B-sft-bf16-llama-format/config.json"
# Preflight the entire list before launching any expensive experiment.
python - "$CONFIG" "${DRY_RUN:-0}" "${VARIANTS[@]}" <<'PY'
import json,sys
from pathlib import Path
from circle_rope_hitab.ss2d_layers import selected_layers
p=Path(sys.argv[1]);dry=sys.argv[2]=='1'
if p.exists():depth=json.loads(p.read_text())['num_hidden_layers']
elif dry:
    depth=40
    print('[PLAN ONLY] Model config missing locally; showing the original 40-layer plan')
else:raise SystemExit(f'Missing original backbone config: {p}')
for variant in sys.argv[3:]:
    indices=selected_layers('attention_parallel_'+variant,depth)
    print(f'[PLACEMENT PLAN] depth={depth} variant={variant} count={len(indices)} layers(1-based)={[i+1 for i in indices]}',flush=True)
PY
export PARALLEL_EXPERIMENTS="${VARIANTS[*]}"
exec bash "$SCRIPT_DIR/run_hitab_ss2d_parallel_ablation.sh" "$@"
