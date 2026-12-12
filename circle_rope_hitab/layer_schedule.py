"""Periodic layer schedules: N original-RoPE layers followed by one Circle."""
ROPE_RUNS = {f'rope_{n}_circle': n for n in (2, 3, 4, 5)}
TPE_RUNS = {f'tpe_{n}_circle': n for n in (2, 3, 4, 5)}
HALF_MODES = ('rope_then_circle_half', 'circle_then_rope_half')
BLOCK_MODES = (*HALF_MODES, 'rope_circle_rope_middle')
TPE_MODES = ('grid_2d', 'grid_2d_circle', *TPE_RUNS)


def uses_circle(mode, layer_index, num_layers=None):
    if mode == 'rope_circle_rope_middle':
        if num_layers is None or num_layers < 4:
            raise ValueError('Middle schedule requires at least four layers')
        # Center floor(N/2) Circle layers; any extra outside layer goes at the end.
        width = num_layers // 2
        start = (num_layers - width) // 2
        return start <= layer_index < start + width
    if mode in HALF_MODES:
        if num_layers is None or num_layers < 2:
            raise ValueError('Half schedules require at least two layers')
        second_half = layer_index >= (num_layers + 1) // 2
        return second_half if mode == 'rope_then_circle_half' else not second_half
    runs = {**ROPE_RUNS, **TPE_RUNS}
    if mode in runs:
        return layer_index % (runs[mode] + 1) == runs[mode]
    raise ValueError(f'Not a periodic Circle schedule: {mode}')
