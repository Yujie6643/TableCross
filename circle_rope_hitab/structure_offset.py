"""Unit structural offsets added to, rather than replacing, token positions."""
import math


def validate_offset(args):
    if getattr(args, 'circle_table_layout', 'body_ring') != 'residual_ring':
        return
    required = ('circle_structure_alpha', 'circle_structure_schedule',
                'circle_structure_start_fraction', 'circle_structure_end_fraction')
    missing = [name for name in required if not hasattr(args, name)]
    if missing:
        raise ValueError(
            'Outdated training argument schema; missing: ' + ', '.join(missing) +
            '. Sync src/sft_minicpm_block_textmeta.py (DataArguments), '
            'src/run_hitab.sh and circle_rope_hitab/ together. '
            'Do not silently default these fields: that could run the wrong alpha/schedule.')
    if args.circle_distribution != 'column' or args.circle_header_rho is not None or args.circle_header_rho_ratio is not None:
        raise ValueError('residual_ring requires column distribution without header rho overrides')
    from .layer_schedule import TPE_MODES
    if args.AGE_mode in TPE_MODES:
        raise ValueError('residual_ring cannot be combined with grid/TPE modes')
    alpha = getattr(args, 'circle_structure_alpha', 0.1)
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError('circle_structure_alpha must be finite and nonnegative')
    schedule = getattr(args, 'circle_structure_schedule', 'fixed')
    if schedule not in ('fixed', 'linear'):
        raise ValueError('circle_structure_schedule must be fixed or linear')
    start = getattr(args, 'circle_structure_start_fraction', 0.1)
    end = getattr(args, 'circle_structure_end_fraction', 0.4)
    if not 0 <= start < end <= 1:
        raise ValueError('Structure ramp requires 0 <= start < end <= 1')
    if args.rope_initial_fraction is not None or args.mixed_initial_fraction is not None:
        raise ValueError('Do not combine structure offsets with layer-mode curricula')


def alpha_at_step(config, step, total):
    target = config.circle_structure_alpha
    if getattr(config, 'circle_structure_schedule', 'fixed') == 'fixed':
        return target
    if total <= 0:
        raise ValueError('Structure schedule requires a positive total step count')
    start, end = config.circle_structure_start_fraction, config.circle_structure_end_fraction
    return target * min(1.0, max(0.0, (step / total - start) / (end - start)))
