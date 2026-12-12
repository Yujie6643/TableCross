"""Circle geometry integration for the existing src training pipeline."""
import math


def prepare_circle(args, training):
    from circle_rope_hitab.table_prefix_lm import validate as validate_prefix
    if validate_prefix(args) != 'none' and getattr(training, 'low_rank_training', False):
        raise ValueError('Prefix-LM comparison requires full-model training')
    from circle_rope_hitab.structure_offset import validate_offset
    validate_offset(args)
    if (getattr(args, 'circle_table_layout', 'body_ring') == 'residual_ring'
            and args.circle_structure_schedule == 'linear'
            and not getattr(args, 'hitab_generation_validation', False)):
        training.load_best_model_at_end = False
        training.early_stopping_patience = 0
    from circle_rope_hitab.geometry import validate_geometry, validate_header_geometry
    from circle_rope_hitab.layer_schedule import TPE_MODES, ROPE_RUNS, BLOCK_MODES
    if args.AGE_mode not in ('none', 'original', 'strategy_4', *TPE_MODES, *ROPE_RUNS, *BLOCK_MODES):
        raise ValueError('Unsupported AGE_mode')
    validate_geometry(args.circle_beta, args.circle_radius, args.circle_token_step)
    if args.circle_beta == 0:
        raise ValueError('circle_beta must be positive')
    if args.circle_suffix_reference_step is not None:
        validate_geometry(args.circle_beta, args.circle_radius, args.circle_suffix_reference_step)
    if args.circle_radius_mode not in ('adaptive', 'fixed'):
        raise ValueError('circle_radius_mode must be adaptive or fixed')
    if args.circle_distribution not in ('column', 'github_grid'):
        raise ValueError('circle_distribution must be column or github_grid')
    layout = getattr(args, 'circle_table_layout', 'body_ring')
    if layout == 'spherical_table_rope':
        from circle_rope_hitab.spherical import validate
        validate(args)
    if getattr(args,'ss2d_enabled',False):
        from circle_rope_hitab.table_ss2d import validate as validate_ss2d
        validate_ss2d(args)
        if getattr(training,'low_rank_training',False):
            raise ValueError('SS2D requires full training in this version')
    if getattr(args,'table_decomposed_attention',False):
        from circle_rope_hitab.table_attention import validate as validate_tda
        validate_tda(args)
        if getattr(training,'low_rank_training',False):
            raise ValueError('TDA currently requires full-model training')
    if getattr(args, 'spdr_enabled', False):
        from circle_rope_hitab.spdr import validate as validate_spdr
        validate_spdr(args)
        if getattr(training,'low_rank_training',False):
            raise ValueError('SPDR first version requires full training (--low_rank_training False)')
    if layout not in ('body_ring', 'all_table_ring', 'residual_ring', 'spherical_table_rope', 'sequence'):
        raise ValueError(f'Unknown circle_table_layout={layout!r}; supported: body_ring, '
                         f'all_table_ring, residual_ring, spherical_table_rope; integration={__file__}')
    if layout == 'all_table_ring' and (args.circle_distribution != 'column'
            or args.circle_header_rho is not None or args.circle_header_rho_ratio is not None):
        raise ValueError('all_table_ring requires column distribution and no separate header rho')
    if not math.isfinite(args.circle_spatial_alpha) or not 0 <= args.circle_spatial_alpha <= 1:
        raise ValueError('circle_spatial_alpha must be in [0, 1]')
    if not math.isfinite(args.circle_min_distance) or args.circle_min_distance <= 0:
        raise ValueError('circle_min_distance must be finite and positive')
    validate_header_geometry(args.circle_header_rho, args.circle_header_height)
    validate_header_geometry(args.circle_header_rho_ratio, args.circle_header_height)
    if args.circle_header_rho is not None and args.circle_header_rho_ratio is not None:
        raise ValueError('Set either header rho or rho ratio, not both')
    if args.circle_rope_version != 3:
        raise ValueError('New Circle training requires version 3')
    if args.rope_initial_fraction is not None and args.mixed_initial_fraction is not None:
        raise ValueError('Cannot combine two step curricula')
    for fraction, mode in ((args.rope_initial_fraction, 'original'),
                           (args.mixed_initial_fraction, 'rope_5_circle')):
        if fraction is not None:
            if not math.isfinite(fraction) or not 0 < fraction < 1 or args.AGE_mode != mode:
                raise ValueError(f'Curriculum requires fraction in (0, 1) and AGE_mode={mode}')
            training.load_best_model_at_end = False
            training.early_stopping_patience = 0
    if args.static_row_column or training.routing_stability_checkpoints:
        raise ValueError('Routing experiments cannot be combined with Circle-RoPE')
    args.enable_table_blocks = False
    args.table_blocks_dump_path = None
    args.table_read_mode = getattr(args,'tda_serialization','row') if layout=='sequence' else 'row'
    args.use_order_moe = False


def configure_circle(config, args, training):
    for name, value in vars(args).items():
        if name.startswith(('circle_', 'spdr_', 'tda_', 'ss2d_', 'prefix_lm_')) or name in ('AGE_mode', 'table_header_rows', 'table_decomposed_attention'):
            setattr(config, name, value)
    config.position_encoding = 'circle_rope'
    if getattr(args,'table_decomposed_attention',False):
        config.position_encoding_type = 'table_decomposed_attention'
    if getattr(args,'spdr_enabled',False):
        config.position_encoding_type = 'spdr'
    if args.circle_table_layout == 'spherical_table_rope':
        config.position_encoding_type = 'spherical_table_rope'
    config.enable_table_blocks = False
    config.circle_input_layout = 'whole_table'
    config.circle_model_max_length = training.model_max_length
    config.use_order_moe = False
    config.adaptive_router_logging = False
    config.table_read_mode = getattr(args,'tda_serialization','row') if args.circle_table_layout=='sequence' else 'row'


def circle_callbacks(model, args):
    from circle_rope_hitab.callbacks import RopeThenCircleCallback, MixedThenRopeCallback
    result = []
    if getattr(args,'ss2d_enabled',False):
        from circle_rope_hitab.callbacks import SS2DAlphaLoggingCallback
        result.append(SS2DAlphaLoggingCallback())
    if getattr(args,'spdr_enabled',False):
        from circle_rope_hitab.spdr import SPDRLoggingCallback
        result.append(SPDRLoggingCallback())
    if getattr(args, "circle_table_layout", "body_ring") == "residual_ring":
        from circle_rope_hitab.callbacks import StructureOffsetCallback
        result.append(StructureOffsetCallback(model))
    if args.rope_initial_fraction is not None:
        result.append(RopeThenCircleCallback(model, args.rope_initial_fraction))
    if args.mixed_initial_fraction is not None:
        result.append(MixedThenRopeCallback(model, args.mixed_initial_fraction))
    return result


def verify_circle_runtime(model, data_module, callbacks):
    """Fail before training if a Circle experiment reaches the legacy pipeline."""
    import logging
    from circle_rope_hitab.model import CircleLlamaForCausalLM
    from circle_rope_hitab.data import SupervisedDataset
    from circle_rope_hitab.train import CircleCollator
    from torch.utils.data import Subset
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    dataset = data_module['train_dataset']
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    if not isinstance(base, CircleLlamaForCausalLM) or not isinstance(dataset, SupervisedDataset):
        raise RuntimeError('Circle experiment loaded a legacy model or dataset')
    if not isinstance(data_module['data_collator'], CircleCollator):
        raise RuntimeError('Circle experiment loaded a legacy collator')
    if base.config.enable_table_blocks or base.config.use_order_moe:
        raise RuntimeError('Circle experiment unexpectedly enabled table blocks or order MoE')
    routing_attributes = ('gate_1', 'gate_2', 'order_router_gate_3', 'row_gate_proj')
    routing_modules = [name for name, module in base.named_modules()
                       if any(getattr(module, attr, None) is not None for attr in routing_attributes)]
    if routing_modules:
        raise RuntimeError(f'Circle experiment contains routing gates: {routing_modules[:5]}')
    names = [c.__name__ if isinstance(c, type) else type(c).__name__ for c in callbacks]
    if any(n in names for n in ('AdaptiveRouterStatsCallback', 'AdaptiveMoeWarmupCallback')):
        raise RuntimeError('Circle experiment unexpectedly enabled routing callbacks')
    logging.warning('[CIRCLE VERIFIED] model=%s dataset=%s AGE_mode=%s blocks=False order_moe=False callbacks=%s',
                    type(base).__name__, type(dataset).__module__, base.config.AGE_mode, ','.join(names))
