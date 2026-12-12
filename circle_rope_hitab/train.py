"""Run with python -m circle_rope_hitab.train (or torchrun --module)."""
import math
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import torch
from torch.utils.data import random_split
from transformers import AutoTokenizer, HfArgumentParser, LlamaConfig, Trainer, TrainingArguments, set_seed
from .data import SupervisedDataset
from .geometry import validate_geometry, validate_header_geometry
from .model import CircleLlamaForCausalLM
from .layer_schedule import TPE_MODES
from .callbacks import DelayedEarlyStoppingCallback, SuppressSaveBeforeStepCallback, RopeThenCircleCallback
from .callbacks import MixedThenRopeCallback


@dataclass
class ExperimentArguments:
    model_name_or_path: str = ''
    data_path: str = ''
    train_sample_size: Optional[int] = None
    validation_size: int = 1
    validation_task: Optional[str] = None
    validation_data_path: Optional[str] = None
    validation_max_new_tokens: int = 100
    table_header_rows: int = 0
    circle_beta: float = 0.3
    circle_distribution: str = 'column'
    table_mrope_enabled: bool = False
    table_mrope_sections: str = '16,24,24'
    tabbie_enabled: bool = False
    tabbie_width: int = 768
    tabbie_heads: int = 12
    tabbie_depth: int = 12
    tabbie_max_positions: int = 4096
    tabbie_dropout: float = 0.1
    tabbie_residual_init: float = 0.001
    tabbie_checkpoint: bool = True
    prefix_lm_mode: str = 'none'
    ss2d_enabled: bool = False
    ss2d_truncate: bool = False
    ss2d_native_separators: bool = False
    ss2d_d_state: int = 16
    ss2d_ssm_ratio: float = 1.0
    ss2d_dt_rank: str = 'auto'
    ss2d_use_dwconv: bool = False
    ss2d_fusion: str = 'sum'
    ss2d_residual_init: float = 0.001
    ss2d_backend: str = 'auto'
    ss2d_force_fp32: bool = True
    ss2d_directions: str = 'four'
    ss2d_scan_type: str = 'selective'
    ss2d_injection: str = 'embedding'
    table_decomposed_attention: bool = False
    tda_c2c_bias: bool = True
    tda_c2c_role_bias: bool = True
    tda_q2c_shared_rope: bool = True
    tda_q2c_bias: bool = True
    tda_max_row_distance: int = 64
    tda_max_col_distance: int = 64
    tda_num_roles: int = 4
    tda_header_rows: int = 1
    tda_row_header_cols: int = 0
    tda_query_chunk_size: int = 128
    tda_text_query_scope: str = 'all_text'
    tda_use_header_anchor: bool = False
    tda_serialization: str = 'row'
    tda_prompt_order: str = 'question_first'
    spdr_enabled: bool = False
    spdr_lambda_mode: str = 'learnable'
    spdr_lambda_init: float = 0.5
    spdr_lambda_fixed: float = 0.5
    spdr_distance_transform: str = 'log1p'
    spdr_hidden_dim: int = 32
    spdr_per_layer: bool = True
    spdr_learnable_scale: bool = True
    spdr_scale_init: float = 1.0
    spdr_query_chunk_size: int = 32
    circle_table_layout: str = 'body_ring'
    circle_spherical_radius: float = 10.0
    circle_spherical_phi_max: float = 0.5235987755982988
    circle_spherical_theta_max: float = 1.0471975511965976
    circle_spherical_text_scale: float = 1.0
    circle_spherical_token_fraction: float = 0.0
    circle_spherical_axis_sections: str = ''
    circle_spherical_unsupported: str = 'error'
    circle_structure_alpha: float = 0.1
    circle_structure_schedule: str = 'fixed'
    circle_structure_start_fraction: float = 0.1
    circle_structure_end_fraction: float = 0.4
    circle_spatial_alpha: float = 0.5
    circle_radius: float = 32.0
    circle_radius_mode: str = 'adaptive'
    circle_token_step: float = 0.01
    circle_suffix_reference_step: Optional[float] = None
    circle_min_distance: float = 1.0
    AGE_mode: str = 'strategy_4'
    rope_initial_fraction: Optional[float] = None
    mixed_initial_fraction: Optional[float] = None
    circle_rope_version: int = 3
    circle_header_rho: Optional[float] = None
    circle_header_rho_ratio: Optional[float] = None
    circle_header_height: float = 16.0


@dataclass
class TrainArguments(TrainingArguments):
    model_max_length: int = 4096
    cache_dir: Optional[str] = None
    low_rank_training: bool = False
    trainable_params: str = 'embed,norm'
    early_stopping_patience: int = 5
    early_stopping_threshold: float = 0.0
    early_stopping_start_step: int = 9999
    optim: str = 'adamw_torch'


@dataclass
class CircleCollator:
    tokenizer: object

    def __call__(self, instances):
        lengths = [len(x['input_ids']) for x in instances]
        size = max(lengths)
        batch = len(instances)
        input_ids = torch.full((batch, size), self.tokenizer.pad_token_id, dtype=torch.long)
        labels = torch.full((batch, size), -100, dtype=torch.long)
        position_ids = torch.zeros(batch, size, instances[0]['position_ids'].shape[-1], dtype=torch.float32)
        attention_mask = torch.zeros(batch, size, dtype=torch.bool)
        metadata = {}
        if 'table_mask' in instances[0]:
            for key in ('table_mask', 'row_ids', 'col_ids'):
                metadata[key] = torch.full((batch, size), False if key == 'table_mask' else -1,
                                           dtype=torch.bool if key == 'table_mask' else torch.long)
            for key in ('num_rows', 'num_cols'):
                metadata[key] = torch.stack([x[key] for x in instances])
        if 'ss2d_rows' in instances[0]:
            for key in ('ss2d_rows','ss2d_cols'):
                metadata[key]=torch.stack([x[key] for x in instances])
        from .spdr import FIELDS
        if 'role_id' in instances[0]:
            from .table_attention import EXTRA_FIELDS
            FIELDS=FIELDS+EXTRA_FIELDS
        if 'cell_valid' in instances[0]:
            for key in FIELDS:
                metadata[key] = torch.full((batch,size),False if key == 'cell_valid' else -1,
                                           dtype=torch.bool if key == 'cell_valid' else torch.long)
        for i, (item, length) in enumerate(zip(instances, lengths)):
            sl = slice(size-length, size) if getattr(self.tokenizer, 'padding_side', 'right') == 'left' else slice(0, length)
            for key in ('table_mask', 'row_ids', 'col_ids', *FIELDS):
                if key in metadata:
                    metadata[key][i, sl] = item[key]
            input_ids[i, sl] = item['input_ids']
            labels[i, sl] = item['labels']
            position_ids[i, sl] = item['position_ids']
            attention_mask[i, sl] = True
        return dict(input_ids=input_ids, labels=labels, position_ids=position_ids, attention_mask=attention_mask, **metadata)


def main():
    args, training = HfArgumentParser((ExperimentArguments, TrainArguments)).parse_args_into_dataclasses()
    if args.tabbie_enabled:
        if args.ss2d_injection != 'embedding':
            raise ValueError('TABBIE-style uses input embedding fusion, not decoder SS2D injection')
        # Reuse the existing structured data/metadata contract, without SSM modules.
        args.ss2d_enabled = True
    if args.validation_task is not None:
        if args.validation_task != 'col_type' or not args.validation_data_path:
            raise ValueError('Task validation requires col_type and validation_data_path')
        if args.rope_initial_fraction is not None or args.mixed_initial_fraction is not None:
            raise ValueError('Task validation cannot be combined with step curricula')
        if args.validation_max_new_tokens <= 0:
            raise ValueError('validation_max_new_tokens must be positive')
        args.validation_size = 0
        training.metric_for_best_model = 'eval_ACC'
        training.greater_is_better = True
        training.load_best_model_at_end = True
        training.early_stopping_start_step = 0
        training.early_stopping_patience = 3
        training.save_total_limit = 1
    if args.mixed_initial_fraction is not None:
        if args.rope_initial_fraction is not None:
            raise ValueError('Cannot combine two step curricula')
        if not math.isfinite(args.mixed_initial_fraction) or not 0 < args.mixed_initial_fraction < 1:
            raise ValueError('mixed_initial_fraction must be between 0 and 1')
        if args.AGE_mode != 'rope_5_circle':
            raise ValueError('Mixed-to-RoPE curriculum requires AGE_mode=rope_5_circle')
        training.load_best_model_at_end = False
        training.early_stopping_patience = 0
    if args.rope_initial_fraction is not None:
        if not math.isfinite(args.rope_initial_fraction) or not 0 < args.rope_initial_fraction < 1:
            raise ValueError('rope_initial_fraction must be between 0 and 1')
        if args.AGE_mode != 'original':
            raise ValueError('Step curriculum must start with AGE_mode=original')
        # Compare final weights after the complete planned two-phase training.
        training.load_best_model_at_end = False
        training.early_stopping_patience = 0
    from .structure_offset import validate_offset
    validate_offset(args)
    if args.circle_table_layout == 'residual_ring' and args.circle_structure_schedule == 'linear':
        training.load_best_model_at_end = False
        training.early_stopping_patience = 0
    validate_geometry(args.circle_beta, args.circle_radius, args.circle_token_step)
    if args.circle_suffix_reference_step is not None:
        validate_geometry(args.circle_beta, args.circle_radius, args.circle_suffix_reference_step)
    if args.circle_radius_mode not in ('adaptive', 'fixed'):
        raise ValueError('circle_radius_mode must be adaptive or fixed')
    if args.circle_distribution not in ('column', 'github_grid'):
        raise ValueError('circle_distribution must be column or github_grid')
    if args.circle_table_layout == 'spherical_table_rope':
        from .spherical import validate
        validate(args)
    from .table_prefix_lm import validate as validate_prefix
    validate_prefix(args)
    if args.ss2d_enabled:
        from .table_ss2d import validate as validate_ss2d
        validate_ss2d(args)
        if training.low_rank_training:
            raise ValueError('SS2D requires full training in this version')
    if args.table_decomposed_attention:
        from .table_attention import validate as validate_tda
        validate_tda(args)
        if training.low_rank_training:
            raise ValueError('TDA currently requires full-model training')
    if args.spdr_enabled:
        from .spdr import validate as validate_spdr
        validate_spdr(args)
        if training.low_rank_training:
            raise ValueError('SPDR first version requires full training')
    if args.circle_table_layout not in ('body_ring', 'all_table_ring', 'residual_ring', 'spherical_table_rope', 'sequence'):
        raise ValueError('Unknown circle_table_layout')
    if args.circle_table_layout == 'all_table_ring' and (args.circle_distribution != 'column'
            or args.circle_header_rho is not None or args.circle_header_rho_ratio is not None):
        raise ValueError('all_table_ring requires column distribution and no separate header rho')
    if not math.isfinite(args.circle_spatial_alpha) or not 0 <= args.circle_spatial_alpha <= 1:
        raise ValueError('circle_spatial_alpha must be in [0, 1]')
    validate_header_geometry(args.circle_header_rho, args.circle_header_height)
    validate_header_geometry(args.circle_header_rho_ratio, args.circle_header_height)
    if args.circle_header_rho is not None and args.circle_header_rho_ratio is not None:
        raise ValueError('Set either header rho or rho ratio, not both')
    if args.circle_rope_version != 3:
        raise ValueError('New training uses version 3; old checkpoints remain inference-compatible')
    if not math.isfinite(args.circle_min_distance) or args.circle_min_distance <= 0:
        raise ValueError('circle_min_distance must be finite and positive')
    if args.circle_beta == 0:
        raise ValueError('Use beta > 0 to preserve distinct rows with minimum spacing')
    set_seed(training.seed)
    config = LlamaConfig.from_pretrained(args.model_name_or_path, cache_dir=training.cache_dir)
    for name in ('circle_beta', 'circle_radius', 'circle_token_step', 'table_header_rows',
                 'circle_header_rho', 'circle_header_rho_ratio', 'circle_header_height', 'circle_rope_version',
                 'circle_min_distance', 'AGE_mode', 'circle_distribution', 'circle_spatial_alpha', 'circle_radius_mode',
                 'circle_suffix_reference_step', 'circle_table_layout', 'circle_structure_alpha',
                 'circle_structure_schedule', 'circle_structure_start_fraction', 'circle_structure_end_fraction'):
        setattr(config, name, getattr(args, name))
    config.enable_table_blocks = False
    for name, value in vars(args).items():
        if name.startswith(('circle_spherical_', 'spdr_', 'tda_', 'ss2d_', 'tabbie_', 'table_mrope_', 'prefix_lm_')) or name=='table_decomposed_attention':
            setattr(config, name, value)
    if args.AGE_mode in TPE_MODES:
        config.tpe_implementation = 'upstream_token_order_v1'
    config.circle_input_layout = 'whole_table'
    config.circle_model_max_length = training.model_max_length
    if training.model_max_length > config.max_position_embeddings:
        config.rope_scaling = dict(type='linear', factor=float(math.ceil(training.model_max_length / config.max_position_embeddings)))
    config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, cache_dir=training.cache_dir,
                                              model_max_length=training.model_max_length, padding_side='right', use_fast=False)
    dtype = torch.bfloat16 if training.bf16 else torch.float16 if training.fp16 else torch.float32
    model = CircleLlamaForCausalLM.from_pretrained(args.model_name_or_path, config=config, torch_dtype=dtype)
    added = tokenizer.add_special_tokens({'pad_token': '<pad>'}) if tokenizer.pad_token is None else 0
    model.resize_token_embeddings(len(tokenizer))
    if added:
        with torch.no_grad():
            for embedding in (model.get_input_embeddings(), model.get_output_embeddings()):
                embedding.weight[-added:] = embedding.weight[:-added].mean(dim=0, keepdim=True)
    model.config.pad_token_id = tokenizer.pad_token_id
    dataset = SupervisedDataset(args.data_path, tokenizer, args, sample_seed=training.seed)
    if not len(dataset):
        raise ValueError('No usable training samples after baseline filtering')
    eval_dataset = None
    trainer_class, trainer_kwargs = Trainer, {}
    if args.validation_task:
        from .validation import ColTypeValidationTrainer, build_validation_prompts
        records, prompts = build_validation_prompts(args.validation_data_path, tokenizer, args)
        eval_dataset = records
        trainer_class = ColTypeValidationTrainer
        trainer_kwargs = dict(validation_records=records, validation_prompts=prompts,
                              validation_max_new_tokens=args.validation_max_new_tokens)
    if args.validation_size:
        if not 0 < args.validation_size < len(dataset):
            raise ValueError('validation_size must be smaller than retained dataset size')
        dataset, eval_dataset = random_split(dataset, [len(dataset) - args.validation_size, args.validation_size],
                                            generator=torch.Generator().manual_seed(training.seed))
    if training.low_rank_training:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
                                               lora_dropout=0.01, bias='none', task_type='CAUSAL_LM'))
        for name, parameter in model.named_parameters():
            if any(key in name for key in training.trainable_params.split(',')):
                parameter.requires_grad_()
    training.remove_unused_columns = False
    training.report_to = []
    training.logging_first_step = True
    training.logging_steps = 1
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    callbacks = []
    if args.ss2d_enabled:
        from .callbacks import SS2DAlphaLoggingCallback
        callbacks.append(SS2DAlphaLoggingCallback())
    if args.spdr_enabled:
        from .spdr import SPDRLoggingCallback
        callbacks.append(SPDRLoggingCallback())
    if args.circle_table_layout == "residual_ring":
        from .callbacks import StructureOffsetCallback
        callbacks.append(StructureOffsetCallback(model))
    if args.validation_task:
        from .callbacks import FinalValidationCallback, SaveOnlyBestCallback
        callbacks.append(FinalValidationCallback())
        callbacks.append(SaveOnlyBestCallback())
    if args.mixed_initial_fraction is not None:
        callbacks.append(MixedThenRopeCallback(model, args.mixed_initial_fraction))
    if args.rope_initial_fraction is not None:
        callbacks.append(RopeThenCircleCallback(model, args.rope_initial_fraction))
    if training.early_stopping_start_step > 0:
        callbacks.append(SuppressSaveBeforeStepCallback(training.early_stopping_start_step))
    if training.early_stopping_patience > 0:
        if eval_dataset is None or not training.load_best_model_at_end:
            raise ValueError('Early stopping requires validation_size > 0 and load_best_model_at_end=True')
        callbacks.append(DelayedEarlyStoppingCallback(training.early_stopping_patience,
                         training.early_stopping_threshold, training.early_stopping_start_step))
    trainer = trainer_class(model=model, tokenizer=tokenizer, args=training, train_dataset=dataset,
                            eval_dataset=eval_dataset, data_collator=CircleCollator(tokenizer),
                            callbacks=callbacks, **trainer_kwargs)
    trainer.train()
    if args.validation_task:
        # Trainer has restored the best checkpoint before train() returns.
        best_validation_metrics = trainer.evaluate(metric_key_prefix='best_validation')
        trainer.save_metrics('best_validation', best_validation_metrics)
    trainer.save_state()
    trainer.save_model(training.output_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(training.output_dir)
        if args.validation_task:
            Path(training.output_dir, 'validation_selection_summary.json').write_text(json.dumps(dict(
                metric=training.metric_for_best_model, best_metric=trainer.state.best_metric,
                best_model_checkpoint=trainer.state.best_model_checkpoint,
                stopped_step=trainer.state.global_step, patience=training.early_stopping_patience,
                validation_data_path=args.validation_data_path, evaluation_rope_mode='rope'), indent=2), encoding='utf-8')
        Path(training.output_dir,'training_complete.json').write_text('{"complete": true}',encoding='utf-8')


if __name__ == '__main__':
    main()
