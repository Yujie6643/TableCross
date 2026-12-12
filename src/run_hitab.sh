#!/bin/bash

set -euo pipefail

# Validate the entire file before starting a long training run.
bash -n "${BASH_SOURCE[0]}"

ROOT_DIR=${ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "${ROOT_DIR}/src"
echo "[CIRCLE ENTRY] script=${BASH_SOURCE[0]} root=${ROOT_DIR} trainer=${ROOT_DIR}/src/sft_minicpm_block_textmeta.py"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"
export NCCL_DEBUG=WARN
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1

# Whole-table Circle-RoPE. See CIRCLE_ROPE.md.
AGE_MODE=${AGE_MODE:-strategy_4}
OUTPUT_DIR=${OUTPUT_DIR:-${ROOT_DIR}/output/hitab_circle_rope_${AGE_MODE}}
TABLE_HEADER_ROWS=${TABLE_HEADER_ROWS:-0}
VALIDATION_SIZE=${VALIDATION_SIZE:-1}
EVAL_STEPS=${EVAL_STEPS:-9999}
PER_DEVICE_EVAL_BATCH_SIZE=${PER_DEVICE_EVAL_BATCH_SIZE:-2}
EARLY_STOPPING_START_STEP=${EARLY_STOPPING_START_STEP:-9999}
EARLY_STOPPING_PATIENCE=${EARLY_STOPPING_PATIENCE:-5}
MODEL_MAX_LENGTH=${MODEL_MAX_LENGTH:-4096}

TRAIN_ARGS=(
        --seed "${TRAIN_SEED:-42}"
        --data_seed "${TRAIN_SEED:-42}"
        --position_encoding circle_rope
        --table_decomposed_attention "${TABLE_DECOMPOSED_ATTENTION:-False}"
        --tda_c2c_bias "${TDA_C2C_BIAS:-True}"
        --tda_c2c_role_bias "${TDA_C2C_ROLE_BIAS:-True}"
        --tda_q2c_shared_rope "${TDA_Q2C_SHARED_ROPE:-True}"
        --tda_q2c_bias "${TDA_Q2C_BIAS:-True}"
        --tda_max_row_distance "${TDA_MAX_ROW_DISTANCE:-64}"
        --tda_max_col_distance "${TDA_MAX_COL_DISTANCE:-64}"
        --tda_num_roles "${TDA_NUM_ROLES:-4}"
        --tda_header_rows "${TDA_HEADER_ROWS:-1}"
        --tda_row_header_cols "${TDA_ROW_HEADER_COLS:-0}"
        --tda_query_chunk_size "${TDA_QUERY_CHUNK_SIZE:-128}"
        --tda_text_query_scope "${TDA_TEXT_QUERY_SCOPE:-all_text}"
        --tda_use_header_anchor "${TDA_USE_HEADER_ANCHOR:-False}"
        --prefix_lm_mode "${PREFIX_LM_MODE:-none}" \
        --ss2d_enabled "${SS2D_ENABLED:-False}"
        --ss2d_d_state "${SS2D_D_STATE:-16}"
        --ss2d_ssm_ratio "${SS2D_SSM_RATIO:-1.0}"
        --ss2d_dt_rank "${SS2D_DT_RANK:-auto}"
        --ss2d_use_dwconv "${SS2D_USE_DWCONV:-False}"
        --ss2d_residual_init "${SS2D_RESIDUAL_INIT:-0.001}"
        --ss2d_backend "${SS2D_BACKEND:-auto}"
        --ss2d_directions "${SS2D_DIRECTIONS:-four}"
        --ss2d_scan_type "${SS2D_SCAN_TYPE:-selective}"
        --ss2d_injection "${SS2D_INJECTION:-embedding}"
        --tda_serialization "${TDA_SERIALIZATION:-row}"
        --tda_prompt_order "${TDA_PROMPT_ORDER:-question_first}"
        --spdr_enabled "${SPDR_ENABLED:-False}"
        --spdr_lambda_mode "${SPDR_LAMBDA_MODE:-learnable}"
        --spdr_lambda_init "${SPDR_LAMBDA_INIT:-0.5}"
        --spdr_lambda_fixed "${SPDR_LAMBDA_FIXED:-0.5}"
        --spdr_distance_transform "${SPDR_DISTANCE_TRANSFORM:-log1p}"
        --spdr_hidden_dim "${SPDR_HIDDEN_DIM:-32}"
        --spdr_per_layer "${SPDR_PER_LAYER:-True}"
        --spdr_learnable_scale "${SPDR_LEARNABLE_SCALE:-True}"
        --spdr_scale_init "${SPDR_SCALE_INIT:-1}"
        --spdr_query_chunk_size "${SPDR_QUERY_CHUNK_SIZE:-32}"
        --enable_table_blocks False
        --AGE_mode "${AGE_MODE}"
        --circle_beta "${CIRCLE_BETA:-0.3}"
        --circle_radius "${CIRCLE_RADIUS:-32}"
        --circle_radius_mode "${CIRCLE_RADIUS_MODE:-adaptive}"
        --circle_distribution "${CIRCLE_DISTRIBUTION:-column}"
        --circle_table_layout "${CIRCLE_TABLE_LAYOUT:-body_ring}"
        --circle_spherical_radius "${CIRCLE_SPHERICAL_RADIUS:-10}"
        --circle_spherical_phi_max "${CIRCLE_SPHERICAL_PHI_MAX:-0.5235987755982988}"
        --circle_spherical_theta_max "${CIRCLE_SPHERICAL_THETA_MAX:-1.0471975511965976}"
        --circle_spherical_text_scale "${CIRCLE_SPHERICAL_TEXT_SCALE:-1}"
        --circle_spherical_token_fraction "${CIRCLE_SPHERICAL_TOKEN_FRACTION:-0}"
        --circle_spherical_axis_sections "${CIRCLE_SPHERICAL_AXIS_SECTIONS:-}"
        --circle_spherical_unsupported error
        --circle_structure_alpha "${CIRCLE_STRUCTURE_ALPHA:-0.1}"
        --circle_structure_schedule "${CIRCLE_STRUCTURE_SCHEDULE:-fixed}"
        --circle_structure_start_fraction "${CIRCLE_STRUCTURE_START_FRACTION:-0.1}"
        --circle_structure_end_fraction "${CIRCLE_STRUCTURE_END_FRACTION:-0.4}"
        --circle_spatial_alpha "${CIRCLE_SPATIAL_ALPHA:-0.5}"
        --circle_token_step "${CIRCLE_TOKEN_STEP:-0.01}"
        --circle_min_distance "${CIRCLE_MIN_DISTANCE:-1}"
        --circle_header_height "${CIRCLE_HEADER_HEIGHT:-16}"
        # 模型、输出目录和训练数据。
        --model_name_or_path "${ROOT_DIR}/model/MiniCPM-2B-sft-bf16-llama-format"
        --output_dir "${OUTPUT_DIR}"
        --data_path "${ROOT_DIR}/data/hitab_train_7417.json"

        # 精度、上下文长度和加速配置。
        --bf16 True
        --model_max_length "${MODEL_MAX_LENGTH}"
        --use_flash_attn True
        --tf32 True

        --table_header_rows "${TABLE_HEADER_ROWS}"


        # 验证集划分和早停配置。
        --validation_size "${VALIDATION_SIZE}"
        --evaluation_strategy "${EVALUATION_STRATEGY:-steps}"
        --eval_steps "${EVAL_STEPS}"
        --per_device_eval_batch_size "${PER_DEVICE_EVAL_BATCH_SIZE}"
        --save_strategy "${SAVE_STRATEGY:-steps}"
        --save_steps "${EVAL_STEPS}"
        --load_best_model_at_end "${LOAD_BEST_MODEL_AT_END:-True}"
        --metric_for_best_model eval_loss
        --greater_is_better False
        --early_stopping_start_step "${EARLY_STOPPING_START_STEP}"
        --early_stopping_patience "${EARLY_STOPPING_PATIENCE}"
        --save_total_limit 2

        # 训练轮数、batch size、优化器和学习率调度配置。
        --low_rank_training False
        --num_train_epochs "${NUM_TRAIN_EPOCHS:-2}"
        --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE:-2}"
        --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-4}"
        --learning_rate "${LEARNING_RATE:-2e-5}"
        --weight_decay 0.0
        --warmup_ratio 0.03
        --lr_scheduler_type cosine
        --logging_steps 10

        # 分布式训练和 DeepSpeed 配置。
        --deepspeed "${DEEPSPEED_CONFIG:-${ROOT_DIR}/ds_configs/stage2.json}"
)

CUDA_DEVICES=${CUDA_DEVICES:-0,1,5}
NPROC_PER_NODE=${NPROC_PER_NODE:-3}
MASTER_PORT=${MASTER_PORT:-20213}
for name in CIRCLE_HEADER_RHO CIRCLE_HEADER_RHO_RATIO CIRCLE_SUFFIX_REFERENCE_STEP ROPE_INITIAL_FRACTION MIXED_INITIAL_FRACTION; do
    if [[ -n "${!name:-}" ]]; then
        TRAIN_ARGS+=("--${name,,}" "${!name}")
    fi
done

if [[ "${HITAB_GENERATION_VALIDATION:-0}" == 1 ]]; then
    TRAIN_ARGS+=(--hitab_generation_validation True
                 --validation_max_new_tokens "${MAX_NEW_TOKENS:-100}"
                 --metric_for_best_model eval_ACC --greater_is_better True
                 --save_total_limit 1)
fi

# Replace this shell so it cannot resume reading a changed script after training.
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}"
exec torchrun \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --master_port="${MASTER_PORT}" \
    "${ROOT_DIR}/src/sft_minicpm_block_textmeta.py" \
    "${TRAIN_ARGS[@]}" "$@"
