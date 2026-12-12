"""ST-RoPE geometry. Repository convention is [batch, length, axis], float32."""
import logging
import math
import torch

LAYOUT = 'spherical_table_rope'


def enabled(config):
    return getattr(config, 'circle_table_layout', '') == LAYOUT


def parameters(config):
    return dict(radius=getattr(config, 'circle_spherical_radius', 10.0),
                phi_max=getattr(config, 'circle_spherical_phi_max', math.pi / 6),
                theta_max=getattr(config, 'circle_spherical_theta_max', math.pi / 3),
                text_scale=getattr(config, 'circle_spherical_text_scale', 1.0),
                token_fraction=getattr(config, 'circle_spherical_token_fraction', 0.0))


def axis_sections(value, pairs):
    if not value:
        return [pairs // 4 + (i < pairs % 4) for i in range(4)]
    sections = [int(x) for x in value.split(',')] if isinstance(value, str) else list(value)
    if len(sections) != 4 or any(type(x) is not int or x <= 0 for x in sections) or sum(sections) != pairs:
        raise ValueError(f'ST-RoPE axis_sections must be four positive integers summing to {pairs}')
    return sections


def validate(config, head_dim=None):
    p = parameters(config)
    if not all(math.isfinite(v) and v > 0 for k,v in p.items() if k != 'token_fraction'):
        raise ValueError('ST-RoPE geometry parameters must be finite and positive')
    if not math.isfinite(p['token_fraction']) or not 0 <= p['token_fraction'] < 1:
        raise ValueError('circle_spherical_token_fraction must satisfy 0 <= fraction < 1')
    if p['phi_max'] > math.pi / 2 or p['theta_max'] > math.pi:
        raise ValueError('ST-RoPE requires phi_max <= pi/2 and theta_max <= pi (radians)')
    if getattr(config, 'AGE_mode', 'none') not in ('none', 'original'):
        raise ValueError('ST-RoPE requires AGE_mode=none (all layers) or original (control)')
    if getattr(config, 'circle_spherical_unsupported', 'error') != 'error':
        raise ValueError('ST-RoPE currently supports unsupported-table policy: error')
    if any(getattr(config, key, None) is not None for key in ('rope_initial_fraction', 'mixed_initial_fraction')):
        raise ValueError('ST-RoPE does not support layer curricula')
    if getattr(config, 'partial_rotary_factor', 1.0) != 1.0:
        raise ValueError('This Llama ST-RoPE path requires full rotary dimensions')
    scaling = getattr(config, 'rope_scaling', None) or {}
    if scaling and scaling.get('type', scaling.get('rope_type')) != 'linear':
        raise ValueError('This Llama ST-RoPE path supports original or linear-scaled RoPE only')
    if head_dim is not None:
        if head_dim < 8 or head_dim % 2:
            raise ValueError('ST-RoPE requires even rotary head dimension >= 8')
        sections = axis_sections(getattr(config, 'circle_spherical_axis_sections', ''), head_dim // 2)
        logging.warning('[ST-ROPE] layout=%s AGE_mode=%s geometry=%s rotary_dim=%s sections=%s',
                        LAYOUT, config.AGE_mode, p, head_dim, sections)
        from .geometry import rotary_cos_sin
        t = torch.arange(5).float()[None, :, None]
        original = rotary_cos_sin(t.expand(-1, -1, 3), head_dim,
                                 getattr(config, 'rope_theta', 10000.), scaling.get('factor', 1.))
        spherical = rotary_cos_sin(t.expand(-1, -1, 4), head_dim,
                                  getattr(config, 'rope_theta', 10000.), scaling.get('factor', 1.), sections)
        if not all(torch.equal(x,y) for x,y in zip(original,spherical)):
            raise ValueError('ST-RoPE text phase equivalence failed')
        logging.warning('[ST-ROPE] text phase equivalence at text_scale=1: PASS')
        return sections


def basis():
    return torch.tensor([[1/math.sqrt(2), 1/math.sqrt(6), 1/math.sqrt(12)],
                         [-1/math.sqrt(2), 1/math.sqrt(6), 1/math.sqrt(12)],
                         [0, -2/math.sqrt(6), 1/math.sqrt(12)],
                         [0, 0, -3/math.sqrt(12)]], dtype=torch.float32)


def cell_position(row, col, rows, cols, config, token_index=0, token_count=1):
    """Ordered tokens on a latitude arc, centered inside the column sector.

    Total angular span is token_fraction * (2 * theta_max / cols).
    Missing/zero fraction reproduces historical checkpoint coordinates exactly.
    """
    if not (0 <= row < rows and 0 <= col < cols):
        raise ValueError('ST-RoPE cell index outside rectangular grid')
    if token_count < 1 or not 0 <= token_index < token_count:
        raise ValueError('ST-RoPE token index outside cell')
    p = parameters(config)
    phi = p['phi_max'] * (2 * (row + .5) / rows - 1)
    theta = p['theta_max'] * (2 * (col + .5) / cols - 1)
    if token_count > 1:
        theta += p['token_fraction'] * (2 * p['theta_max'] / cols) * (token_index / (token_count - 1) - .5)
    s = torch.tensor([math.cos(phi)*math.cos(theta), math.cos(phi)*math.sin(theta), math.sin(phi)], dtype=torch.float32)
    return (p['radius'] * (basis() @ s)).tolist()


def validate_table(table, source):
    # Flattened rectangular strings are the repository's common HiTab format.
    if source.count('[TAB]') != 1 or not table or not all(isinstance(r, list) and r for r in table):
        raise ValueError('ST-RoPE supports exactly one nonempty rectangular table; unsupported input')
    if any(isinstance(c, (list, dict, tuple)) for r in table for c in r):
        raise ValueError('ST-RoPE does not support nested/merged-cell objects')


def log_metadata(items):
    mapped = sum(int(x['table_mask'].sum()) for x in items)
    rows = [x['row_ids'][x['table_mask']] for x in items if x['table_mask'].any()]
    cols = [x['col_ids'][x['table_mask']] for x in items if x['table_mask'].any()]
    extent = lambda xs: (int(torch.cat(xs).min()), int(torch.cat(xs).max())) if xs else None
    logging.warning('[ST-ROPE DATA] examples=%d fallback=0 table_tokens=%d rows=%s cols=%s',
                    len(items), mapped, extent(rows), extent(cols))
