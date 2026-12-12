#!/usr/bin/env bash
# Complete training, inference, and scoring for each experiment in order.
set -euo pipefail
bash -n "${BASH_SOURCE[0]}"
ROOT_DIR=${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export ROOT_DIR
cd "$ROOT_DIR"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
MANUAL_CUDA_DEVICES=${CUDA_DEVICES:-}
if [[ -n "$MANUAL_CUDA_DEVICES" ]]; then
    IFS=',' read -r -a GPU_IDS <<< "$MANUAL_CUDA_DEVICES"
    export NPROC_PER_NODE=${NPROC_PER_NODE:-${#GPU_IDS[@]}}
    if [[ "$NPROC_PER_NODE" != "${#GPU_IDS[@]}" ]]; then
        echo 'NPROC_PER_NODE must match CUDA_DEVICES.' >&2
        exit 2
    fi
else
    export NPROC_PER_NODE=${NPROC_PER_NODE:-3}
fi
if [[ ! "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo 'NPROC_PER_NODE must be a positive integer.' >&2
    exit 2
fi
CUSTOM_OUTPUT_ROOT=${OUTPUT_ROOT:-}
OUTPUT_ROOT=${OUTPUT_ROOT:-${ROOT_DIR}/output/circle_baselines}
read -r -a TASKS <<< "${DATASETS:-hitab fetaqa}"
EXPERIMENT_PROFILE=${EXPERIMENT_PROFILE:-baselines}
case "$EXPERIMENT_PROFILE" in
    ss2d)
        read -r -a EXPERIMENTS <<< "${SS2D_EXPERIMENTS:-ss2d}"
        for experiment in "${EXPERIMENTS[@]}"; do
            case "$experiment" in baseline|prefix_full|prefix_rowcol|causal_ffn|rowcol_ffn|ss2d|ssm|row_bidir|column_bidir|row_forward|row_reverse|column_forward|column_reverse|alpha_0|alpha_0p0001|alpha_0p01|alpha_0p1) ;; *) echo 'Unknown SS2D experiment' >&2; exit 2 ;; esac
        done
        ;;
    table_attention)
        if [[ "${TASKS[*]}" != hitab ]]; then echo 'Table attention launcher currently supports HiTab.' >&2; exit 2; fi
        read -r -a EXPERIMENTS <<< "${TDA_EXPERIMENTS:-exp5}"
        for experiment in "${EXPERIMENTS[@]}"; do
            case "$experiment" in baseline|exp1|exp2|exp3|exp4|exp5) ;;
                *) echo "Unknown table attention experiment: $experiment" >&2; exit 2 ;; esac
        done
        ;;
    spdr)
        if [[ "${TASKS[*]}" != hitab ]]; then echo 'SPDR launcher currently supports HiTab.' >&2; exit 2; fi
        read -r -a EXPERIMENTS <<< "${SPDR_EXPERIMENTS:-learnable}"
        for experiment in "${EXPERIMENTS[@]}"; do
            case "$experiment" in baseline|sequence|grid|mixed_0p25|mixed_0p50|mixed_0p75|learnable) ;;
                *) echo "Unknown SPDR experiment: $experiment" >&2; exit 2 ;; esac
        done
        ;;
    spherical)
        read -r -a EXPERIMENTS <<< "${SPHERICAL_EXPERIMENTS:-original spherical}"
        for experiment in "${EXPERIMENTS[@]}"; do
            case "$experiment" in original|spherical) ;; *) echo 'SPHERICAL_EXPERIMENTS accepts original and spherical only.' >&2; exit 2 ;; esac
        done
        ;;
    hitab_offset)
        if [[ "${TASKS[*]}" != hitab ]]; then echo 'hitab_offset requires DATASETS=hitab.' >&2; exit 2; fi
        EXPERIMENTS=(rope2_offset_0 rope2_offset_0p1 rope2_offset_0p3 rope2_offset_1 rope2_offset_0p3_linear)
        ;;
    baselines) EXPERIMENTS=(strategy_4 none original rope_2_circle rope_3_circle rope_4_circle rope_5_circle) ;;
    hitab_geometry)
        if [[ "${TASKS[*]}" != hitab ]]; then
            echo 'hitab_geometry requires DATASETS=hitab.' >&2; exit 2
        fi
        EXPERIMENTS=(rope2_span_0p01 rope2_span_0p1 rope2_span_1 rope2_span_10 rope2_header_aligned rope2_all_table_ring)
        ;;
    *) echo "Unknown EXPERIMENT_PROFILE=$EXPERIMENT_PROFILE" >&2; exit 2 ;;
esac
if [[ ${#TASKS[@]} == 0 ]]; then echo 'DATASETS must not be empty.' >&2; exit 2; fi
for dataset in "${TASKS[@]}"; do
    case "$dataset" in hitab|fetaqa|tabfact|col_type) ;; *) echo "Unsupported dataset: $dataset" >&2; exit 2 ;; esac
    bash -n "${ROOT_DIR}/src/run_${dataset}.sh"
done
bash -n "${ROOT_DIR}/src/inference_circle_baselines.sh"
if [[ ${#TASKS[@]} -gt 1 && -n "${TEST_DATA:-}" ]]; then
    echo 'For multiple datasets, use per-dataset *_TEST_DATA variables instead of TEST_DATA.' >&2
    exit 2
fi
SINGLE_TEST_DATA=${TEST_DATA:-}
if [[ ${#TASKS[@]} -gt 1 && -n "${SINGLE_DATASET_OUTPUT_ROOT:-}" ]]; then
    echo 'SINGLE_DATASET_OUTPUT_ROOT is only supported for one dataset.' >&2
    exit 2
fi
# Check scoring dependencies before spending time on training.
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    for dataset in "${TASKS[@]}"; do
        PYTHONPATH="${ROOT_DIR}/eval_scripts:${PYTHONPATH}" python -c "import eval_${dataset}"
    done
fi
# These baselines use fixed layer layouts, not training-step curricula.
unset ROPE_INITIAL_FRACTION MIXED_INITIAL_FRACTION
if [[ $# != 0 ]]; then
    echo 'Configure training with environment variables; no positional arguments are accepted.' >&2
    exit 2
fi
SS2D_DEFAULT_RESIDUAL_INIT=${SS2D_RESIDUAL_INIT:-0.001}
for dataset in "${TASKS[@]}"; do
export DATASET_NAME="$dataset"
case "$dataset" in
    tabfact) export TEST_DATA="${TABFACT_TEST_DATA:-${SINGLE_TEST_DATA:-${ROOT_DIR}/eval_data/tabfact_test.json}}" ;;
    col_type) export TEST_DATA="${COL_TYPE_TEST_DATA:-${SINGLE_TEST_DATA:-${ROOT_DIR}/eval_data/col_type_test.json}}" ;;
    hitab) export TEST_DATA="${HITAB_TEST_DATA:-${SINGLE_TEST_DATA:-${ROOT_DIR}/eval_data/hitab_test.json}}" ;;
    fetaqa) export TEST_DATA="${FETAQA_TEST_DATA:-${SINGLE_TEST_DATA:-${ROOT_DIR}/eval_data/fetaqa_test.json}}" ;;
esac
if [[ "$dataset" == col_type && -z "${COL_TYPE_TEST_DATA:-}${SINGLE_TEST_DATA:-}" && ! -f "$TEST_DATA" && -f "${ROOT_DIR}/eval_data/coltype_test.json" ]]; then
    export TEST_DATA="${ROOT_DIR}/eval_data/coltype_test.json"
fi
if [[ ! -f "$TEST_DATA" || ! -r "$TEST_DATA" ]]; then
    echo "[DATA ERROR] dataset=${dataset}: test data missing or unreadable: ${TEST_DATA}. Set TEST_DATA (single dataset) or the per-dataset *_TEST_DATA variable." >&2
    exit 2
fi
echo "[test-data] dataset=${dataset} path=${TEST_DATA}"
for experiment in "${EXPERIMENTS[@]}"; do
    mode="$experiment"
    if [[ "$EXPERIMENT_PROFILE" == ss2d ]]; then
        mode=original
        export CIRCLE_TABLE_LAYOUT=body_ring TDA_PROMPT_ORDER=question_first TDA_SERIALIZATION=row
        export SPDR_ENABLED=False TABLE_DECOMPOSED_ATTENTION=False SS2D_ENABLED=True PREFIX_LM_MODE=none
        export SS2D_DIRECTIONS=four SS2D_USE_DWCONV=False ROPE_MODE=checkpoint
        export SS2D_SCAN_TYPE=selective
        export SS2D_RESIDUAL_INIT="$SS2D_DEFAULT_RESIDUAL_INIT"
        case "$experiment" in
            baseline) export SS2D_ENABLED=False ;;
            causal_ffn|rowcol_ffn)
                export SS2D_ENABLED=False PREFIX_LM_MODE="$experiment"
                export SS2D_INJECTION=attention_parallel_even SS2D_RESIDUAL_INIT=0.001
                if [[ $dataset == col_type ]]; then export SS2D_RESIDUAL_INIT=0.01; fi ;;
            prefix_full) export SS2D_ENABLED=False PREFIX_LM_MODE=full ;;
            prefix_rowcol) export SS2D_ENABLED=False PREFIX_LM_MODE=rowcol ;;
            ssm) export SS2D_SCAN_TYPE=ssm ;;
            row_bidir) export SS2D_DIRECTIONS=row ;;
            column_bidir) export SS2D_DIRECTIONS=column ;;
            row_forward|row_reverse|column_forward|column_reverse) export SS2D_DIRECTIONS="$experiment" ;;
            alpha_0) export SS2D_RESIDUAL_INIT=0 ;;
            alpha_0p0001) export SS2D_RESIDUAL_INIT=0.0001 ;;
            alpha_0p01) export SS2D_RESIDUAL_INIT=0.01 ;;
            alpha_0p1) export SS2D_RESIDUAL_INIT=0.1 ;;
        esac
        echo "[SS2D] ${experiment} original question-first row-wise; enabled=$SS2D_ENABLED prefix_lm=$PREFIX_LM_MODE scan_type=$SS2D_SCAN_TYPE directions=$SS2D_DIRECTIONS conv=$SS2D_USE_DWCONV alpha_init=$SS2D_RESIDUAL_INIT (learnable)"
    fi
    if [[ "$EXPERIMENT_PROFILE" == table_attention ]]; then
        mode=original
        export CIRCLE_TABLE_LAYOUT=sequence SPDR_ENABLED=False TABLE_DECOMPOSED_ATTENTION=True
        export TDA_C2C_BIAS=False TDA_Q2C_SHARED_ROPE=False TDA_Q2C_BIAS=False ROPE_MODE=checkpoint
        case "$experiment" in
            baseline) export TABLE_DECOMPOSED_ATTENTION=False ;;
            exp1) export TDA_C2C_BIAS=True ;;
            exp2) export TDA_Q2C_SHARED_ROPE=True ;;
            exp3) export TDA_Q2C_SHARED_ROPE=True TDA_Q2C_BIAS=True ;;
            exp4) export TDA_C2C_BIAS=True TDA_Q2C_SHARED_ROPE=True ;;
            exp5) export TDA_C2C_BIAS=True TDA_Q2C_SHARED_ROPE=True TDA_Q2C_BIAS=True ;;
        esac
        echo "[TDA] experiment=$experiment c2c=$TDA_C2C_BIAS q2c_shared=$TDA_Q2C_SHARED_ROPE q2c_bias=$TDA_Q2C_BIAS order=${TDA_SERIALIZATION:-row}"
    fi
    if [[ "$EXPERIMENT_PROFILE" == spdr ]]; then
        mode=original
        export CIRCLE_TABLE_LAYOUT=sequence SPDR_ENABLED=True SPDR_LAMBDA_MODE=fixed SPDR_LAMBDA_FIXED=0.5
        export ROPE_MODE=checkpoint
        case "$experiment" in
            baseline) export SPDR_ENABLED=False ;;
            sequence) export SPDR_LAMBDA_FIXED=0 ;;
            grid) export SPDR_LAMBDA_FIXED=1 ;;
            mixed_0p25) export SPDR_LAMBDA_FIXED=0.25 ;;
            mixed_0p75) export SPDR_LAMBDA_FIXED=0.75 ;;
            learnable) export SPDR_LAMBDA_MODE=learnable ;;
        esac
        echo "[SPDR] experiment=$experiment enabled=$SPDR_ENABLED lambda_mode=$SPDR_LAMBDA_MODE fixed=$SPDR_LAMBDA_FIXED original_RoPE=True"
    fi
    if [[ "$EXPERIMENT_PROFILE" == spherical ]]; then
        export CIRCLE_TABLE_LAYOUT=spherical_table_rope
        mode=none
        if [[ "$experiment" == original ]]; then mode=original; fi
        echo "[ST-ROPE] experiment=$experiment radius=${CIRCLE_SPHERICAL_RADIUS:-10} phi=${CIRCLE_SPHERICAL_PHI_MAX:-0.5235987755982988} theta=${CIRCLE_SPHERICAL_THETA_MAX:-1.0471975511965976} text_scale=${CIRCLE_SPHERICAL_TEXT_SCALE:-1} sections=${CIRCLE_SPHERICAL_AXIS_SECTIONS:-auto} token_fraction=${CIRCLE_SPHERICAL_TOKEN_FRACTION:-0}"
    fi
    if [[ "$EXPERIMENT_PROFILE" == hitab_offset ]]; then
        mode=rope_2_circle
        export CIRCLE_TABLE_LAYOUT=residual_ring CIRCLE_DISTRIBUTION=column CIRCLE_BETA=0.3 TABLE_HEADER_ROWS=0
        export CIRCLE_STRUCTURE_ALPHA=0 CIRCLE_STRUCTURE_SCHEDULE=fixed
        export CIRCLE_STRUCTURE_START_FRACTION=0.1 CIRCLE_STRUCTURE_END_FRACTION=0.4
        unset CIRCLE_HEADER_RHO CIRCLE_HEADER_RHO_RATIO CIRCLE_SUFFIX_REFERENCE_STEP
        case "$experiment" in
            rope2_offset_0p1) export CIRCLE_STRUCTURE_ALPHA=0.1 ;;
            rope2_offset_0p3) export CIRCLE_STRUCTURE_ALPHA=0.3 ;;
            rope2_offset_1) export CIRCLE_STRUCTURE_ALPHA=1 ;;
            rope2_offset_0p3_linear) export CIRCLE_STRUCTURE_ALPHA=0.3 CIRCLE_STRUCTURE_SCHEDULE=linear ;;
        esac
        echo "[OFFSET] ${experiment}: alpha=${CIRCLE_STRUCTURE_ALPHA} schedule=${CIRCLE_STRUCTURE_SCHEDULE} layers=${mode}"
    fi
    if [[ "$EXPERIMENT_PROFILE" == hitab_geometry ]]; then
        mode=rope_2_circle
        # Fixed geometry across this controlled comparison; no inherited overrides.
        export CIRCLE_BETA=0.3 CIRCLE_RADIUS=32 CIRCLE_RADIUS_MODE=adaptive
        export CIRCLE_DISTRIBUTION=column CIRCLE_SPATIAL_ALPHA=0.5
        export CIRCLE_MIN_DISTANCE=1 CIRCLE_HEADER_HEIGHT=16 TABLE_HEADER_ROWS=0
        export CIRCLE_TOKEN_STEP=0.01 CIRCLE_SUFFIX_REFERENCE_STEP=0.01
        export CIRCLE_TABLE_LAYOUT=body_ring
        unset CIRCLE_HEADER_RHO CIRCLE_HEADER_RHO_RATIO
        case "$experiment" in
            rope2_span_0p1) export CIRCLE_TOKEN_STEP=0.1 ;;
            rope2_span_1) export CIRCLE_TOKEN_STEP=1 ;;
            rope2_span_10) export CIRCLE_TOKEN_STEP=10 ;;
            rope2_header_aligned) export CIRCLE_HEADER_RHO_RATIO=1 ;;
            rope2_all_table_ring) export CIRCLE_TABLE_LAYOUT=all_table_ring ;;
        esac
        echo "[GEOMETRY] experiment=${experiment} mode=${mode} layout=${CIRCLE_TABLE_LAYOUT} span=${CIRCLE_TOKEN_STEP} header_ratio=${CIRCLE_HEADER_RHO_RATIO:-axis} height=${CIRCLE_HEADER_HEIGHT} suffix_reference_step=${CIRCLE_SUFFIX_REFERENCE_STEP}"
    fi
    export AGE_MODE="$mode"
    export OUTPUT_DIR="${SINGLE_DATASET_OUTPUT_ROOT:-${OUTPUT_ROOT}/${dataset}}/${experiment}"
    # Training launchers change cwd to src; keep every stage on the same path.
    OUTPUT_DIR=$(python -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$OUTPUT_DIR")
    export OUTPUT_DIR
    if [[ "$EXPERIMENT_PROFILE" == ss2d ]]; then
        python -m circle_rope_hitab.ss2d_experiment --directory "$OUTPUT_DIR" --dry-run "${DRY_RUN:-0}"
    fi
    if [[ "$EXPERIMENT_PROFILE" == spherical ]]; then
        python -m circle_rope_hitab.spherical_experiment --directory "$OUTPUT_DIR" --mode "$mode" --dry-run "${DRY_RUN:-0}"
    fi
    if [[ "$EXPERIMENT_PROFILE" == spdr ]]; then
        python -m circle_rope_hitab.spdr_experiment --directory "$OUTPUT_DIR" --dry-run "${DRY_RUN:-0}"
    fi
    if [[ "$EXPERIMENT_PROFILE" == table_attention ]]; then
        python -m circle_rope_hitab.table_attention_experiment --directory "$OUTPUT_DIR" --dry-run "${DRY_RUN:-0}"
    fi
    STATUS_CMD=(python "${ROOT_DIR}/src/circle_experiment_status.py"
        --directory "$OUTPUT_DIR" --dataset "$dataset" --mode "$mode" --test-data "$TEST_DATA")
    if [[ "$EXPERIMENT_PROFILE" == baselines && -z "$CUSTOM_OUTPUT_ROOT" && -z "${SINGLE_DATASET_OUTPUT_ROOT:-}" ]]; then
        STATUS_CMD+=(--fallback "${ROOT_DIR}/output/${dataset}_circle_baselines/${mode}"
                     --fallback "${ROOT_DIR}/output/${dataset}_circle_rope_${mode}")
    fi
    STATUS_RESULT=$("${STATUS_CMD[@]}")
    IFS=$'\t' read -r OUTPUT_DIR ACTION <<< "$STATUS_RESULT"
    export OUTPUT_DIR
    if [[ "$ACTION" == done ]]; then
        echo "[SKIP] ${dataset}/${experiment}: evaluation complete; weights not required (${OUTPUT_DIR})"
        continue
    fi
    echo "[RESUME] ${dataset}/${experiment}: next stage=${ACTION} (${OUTPUT_DIR})"
    export SCORE_ONLY=0
    if [[ "$ACTION" == score ]]; then export SCORE_ONLY=1; fi
    export MODEL_PATH="$OUTPUT_DIR"
    export RESULT_DIR="${OUTPUT_DIR}/${dataset}_test"
    export OUTPUT_PATH="${RESULT_DIR}/predictions.json"
    export METRICS_PATH="${RESULT_DIR}/metrics.json"
    export DETAILS_PATH="${RESULT_DIR}/details.json"
    echo "=== ${dataset} ${mode}: train -> inference -> metrics ==="
    if [[ "$ACTION" == score ]]; then
        echo "[SCORE ONLY] No GPU needed"
    elif [[ -n "$MANUAL_CUDA_DEVICES" ]]; then
        export CUDA_DEVICES="$MANUAL_CUDA_DEVICES"
        echo "[GPU MANUAL] GPUs=${CUDA_DEVICES}; bypass idle waiting"
    else
        GPU_WAIT=(python -m circle_rope_hitab.gpu_wait --count "$NPROC_PER_NODE"
            --max-memory "${GPU_IDLE_MEMORY_MB:-1000}"
            --max-utilization "${GPU_IDLE_UTILIZATION:-10}"
            --poll-seconds "${GPU_POLL_SECONDS:-30}")
        if [[ -n "${GPU_CANDIDATES:-}" ]]; then
            GPU_WAIT+=(--candidates "$GPU_CANDIDATES")
        fi
        if [[ "${DRY_RUN:-0}" == 1 ]]; then
            printf '[GPU AUTO, GPU_ALLOW_7=%s] ' "${GPU_ALLOW_7:-0}"; printf '%q ' "${GPU_WAIT[@]}"; printf '\n'
            # Placeholder only: dry runs never query GPUs or wait.
            export CUDA_DEVICES=AUTO_SELECTED_GPUS
            export INFERENCE_NUM_WORKERS="$NPROC_PER_NODE"
        else
            SELECTED_GPUS=$("${GPU_WAIT[@]}")
            export CUDA_DEVICES="$SELECTED_GPUS"
        fi
    fi
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        if [[ "$ACTION" == train ]]; then
            printf 'AGE_MODE=%q OUTPUT_DIR=%q bash %q\n' "$mode" "$OUTPUT_DIR" "${ROOT_DIR}/src/run_${dataset}.sh"
        fi
        bash "${ROOT_DIR}/src/inference_circle_baselines.sh"
    else
        mkdir -p "$OUTPUT_DIR"
        if [[ "$ACTION" == train ]]; then
            bash "${ROOT_DIR}/src/run_${dataset}.sh" 2>&1 | tee "${OUTPUT_DIR}/train.log"
        fi
        bash "${ROOT_DIR}/src/inference_circle_baselines.sh" 2>&1 | tee "${OUTPUT_DIR}/inference_eval.log"
        echo "Completed ${mode}: ${METRICS_PATH}"
    fi
done
done
echo "All requested experiments completed. See the metrics.json paths printed above."
