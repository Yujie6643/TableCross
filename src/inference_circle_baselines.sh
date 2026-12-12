#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR=${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$ROOT_DIR"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
# Use the checkpoint's geometry and layer layout, with whole-table preprocessing.
DATASET_NAME=${DATASET_NAME:-hitab}
case "$DATASET_NAME" in hitab|fetaqa|tabfact|col_type) ;; *) echo "Unsupported dataset: $DATASET_NAME" >&2; exit 2 ;; esac
AGE_MODE=${AGE_MODE:-strategy_4}
MODEL_PATH=${MODEL_PATH:-${ROOT_DIR}/output/${DATASET_NAME}_circle_rope_${AGE_MODE}}
if [[ -z "${TEST_DATA:-}" ]]; then
    TEST_DATA="${ROOT_DIR}/eval_data/${DATASET_NAME}_test.json"
    if [[ "$DATASET_NAME" == col_type && ! -f "$TEST_DATA" && -f "${ROOT_DIR}/eval_data/coltype_test.json" ]]; then
        TEST_DATA="${ROOT_DIR}/eval_data/coltype_test.json"
    fi
fi
if [[ ! -f "$TEST_DATA" || ! -r "$TEST_DATA" ]]; then
    echo "[DATA ERROR] Test data missing or unreadable: ${TEST_DATA}. Set TEST_DATA to the actual test JSON path." >&2
    exit 2
fi
ROPE_MODE=${ROPE_MODE:-checkpoint}
case "$ROPE_MODE" in checkpoint|rope|circle) ;; *) echo "Unsupported ROPE_MODE=$ROPE_MODE" >&2; exit 2 ;; esac
RESULT_SUFFIX=""
if [[ "$ROPE_MODE" != checkpoint ]]; then RESULT_SUFFIX="_${ROPE_MODE}"; fi
RESULT_DIR=${RESULT_DIR:-${MODEL_PATH}/${DATASET_NAME}_test${RESULT_SUFFIX}}
OUTPUT_PATH=${OUTPUT_PATH:-${RESULT_DIR}/predictions.json}
METRICS_PATH=${METRICS_PATH:-${RESULT_DIR}/metrics.json}
DETAILS_PATH=${DETAILS_PATH:-${RESULT_DIR}/details.json}
CUDA_DEVICES=${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-0,1,5}}
IFS=',' read -r -a GPU_IDS <<< "$CUDA_DEVICES"
WORKERS=${INFERENCE_NUM_WORKERS:-${NUM_INFERENCE_WORKERS:-${#GPU_IDS[@]}}}
if [[ "${DEVICE:-cuda}" == cpu ]]; then WORKERS=1; fi
echo "[inference-devices] dataset=${DATASET_NAME} CUDA_VISIBLE_DEVICES=${CUDA_DEVICES} device=${DEVICE:-cuda} workers=${WORKERS} (default: one worker per GPU)"
INFER=(python -m circle_rope_hitab.inference
    --model_name_or_path "$MODEL_PATH" --data_path "$TEST_DATA"
    --output_path "$OUTPUT_PATH" --max_new_tokens "${MAX_NEW_TOKENS:-100}"
    --device "${DEVICE:-cuda}" --num_workers "$WORKERS" --rope_mode "$ROPE_MODE")
if [[ "$DATASET_NAME" == fetaqa ]]; then
    INFER+=(--limit_generation_to_context)
fi
SCORE=(python -m circle_rope_hitab.evaluate_tasks --dataset "$DATASET_NAME"
    --data_path "$TEST_DATA" --pred_file "$OUTPUT_PATH"
    --metrics_path "$METRICS_PATH" --details_path "$DETAILS_PATH")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    if [[ "${SCORE_ONLY:-0}" != 1 ]]; then
        printf 'CUDA_VISIBLE_DEVICES=%q ' "$CUDA_DEVICES"
        printf '%q ' "${INFER[@]}"
        printf '\n'
    fi
    printf '%q ' "${SCORE[@]}"
    printf '\n'
else
    echo "[inference-entry] dataset=${DATASET_NAME} module=circle_rope_hitab.inference model=${MODEL_PATH} rope_mode=${ROPE_MODE}"
    mkdir -p "$(dirname "$OUTPUT_PATH")" "$(dirname "$METRICS_PATH")" "$(dirname "$DETAILS_PATH")"
    if [[ "${SCORE_ONLY:-0}" != 1 ]]; then
        CUDA_VISIBLE_DEVICES="$CUDA_DEVICES" "${INFER[@]}"
    fi
    "${SCORE[@]}"
fi
