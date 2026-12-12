"""Column identity, not image spatial-origin angles, determines the circle."""
import math
import torch


def validate_geometry(beta=0.5, radius=32.0, token_step=0.01):
    if not math.isfinite(beta) or not 0 <= beta < 1:
        raise ValueError("circle_beta must satisfy 0 <= beta < 1 (separate column sectors)")
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("circle_radius must be finite and positive")
    if not math.isfinite(token_step) or token_step < 0:
        raise ValueError("circle_token_step must be finite and nonnegative")


def cell_angle(row, column, rows, columns, beta=0.5):
    if rows < 1 or columns < 1 or not 0 <= row < rows or not 0 <= column < columns:
        raise ValueError("Cell outside the logical body grid")
    offset = 0 if rows == 1 else beta * math.pi / columns * (2 * row / (rows - 1) - 1)
    return 2 * math.pi * column / columns + offset


def spaced_circle_radius(rows, columns, beta, radius, min_distance=1.0):
    """Minimum radius ensuring distinct body cell centers are min_distance apart.

    Uses the smallest angular gap, including the wraparound column boundary.
    This spacing safeguard is a table adaptation, not the original paper's rule.
    """
    if not math.isfinite(min_distance) or min_distance <= 0:
        raise ValueError('circle_min_distance must be finite and positive')
    if rows == 0 or rows * columns <= 1:
        return radius
    if rows > 1 and beta == 0:
        raise ValueError('Positive center spacing requires beta > 0 for multi-row tables')
    angles = sorted(cell_angle(r, c, rows, columns, beta)
                    for r in range(rows) for c in range(columns))
    gaps = [b-a for a, b in zip(angles, angles[1:])]
    gaps.append(angles[0] + 2*math.pi - angles[-1])
    return max(radius, min_distance / (2*math.sin(min(gaps)/2)))


def axis_position(t):
    # Diagonal normal preserves ordinary 1D RoPE for text on all three bands.
    return [float(t)] * 3


def validate_header_geometry(rho=None, height=16.0):
    if rho is not None and (not math.isfinite(rho) or rho < 0):
        raise ValueError('circle_header_rho must be finite and nonnegative, or None for legacy layout')
    if not math.isfinite(height) or height < 0:
        raise ValueError('circle_header_height must be finite and nonnegative')


def header_position(column, columns, anchor, rho, height, token_offset=0.0):
    """Local (rho*cos(theta_col), rho*sin(theta_col), height) -> model XYZ.

    Height and token_offset are physical distances along UNIT normal n, unlike
    the legacy axis sequence parameter t. No body-row angle offset is applied.
    """
    if columns < 1 or not 0 <= column < columns:
        raise ValueError('Header column outside the table')
    theta = 2 * math.pi * column / columns
    a = rho * math.cos(theta) / math.sqrt(2)
    b = rho * math.sin(theta) / math.sqrt(6)
    t = anchor + (height + token_offset) / math.sqrt(3)
    return [t + a + b, t - a + b, t - 2 * b]


def cell_position(row, column, rows, columns, anchor, beta=0.5, radius=32.0,
                  token_offset=0.0, theta=None):
    theta = cell_angle(row, column, rows, columns, beta) if theta is None else theta
    # u=(1,-1,0)/sqrt(2), v=(1,1,-2)/sqrt(6), n=(1,1,1)/sqrt(3).
    a = radius * math.cos(theta) / math.sqrt(2)
    b = radius * math.sin(theta) / math.sqrt(6)
    t = anchor + token_offset
    return [t + a + b, t - a + b, t - 2 * b]


def github_grid_angles(rows, columns, alpha=0.5):
    """Upstream map_to_circle angle rule with move_to_origin=True.

    Reference: lose4578/CircleRoPE, code/circle_rope.py (map_to_circle).
    Cell column is x, body row is y; the single temporal coordinate is zero.
    Keep our existing radius and plane basis so only angular placement changes.
    """
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('circle_spatial_alpha must be in [0, 1]')
    if rows < 0 or columns < 1:
        raise ValueError('Invalid table shape')
    if rows == 0:
        return []
    spatial = [math.atan2(r - (rows - 1) / 2, c - (columns - 1) / 2)
               for r in range(rows) for c in range(columns)]
    low, high = min(spatial), max(spatial)
    normalized = [(a - low) * 2 * math.pi / (high - low) for a in spatial] if high > low else spatial
    return [alpha * a + (1 - alpha) * 2 * math.pi * i / (rows * columns)
            for i, a in enumerate(normalized)]


def rotary_cos_sin(position_ids, head_dim, base=10000.0, scaling_factor=1.0, axis_sections=None):
    """Float32 multi-axis phases; contiguous frequency bands, no integer lookup table."""
    if head_dim < 6 or head_dim % 2:
        raise ValueError("CircleRoPE requires an even head_dim >= 6")
    if position_ids.ndim != 3 or position_ids.shape[-1] not in (2, 3, 4):
        raise ValueError("position_ids must have shape [batch, sequence, 2, 3 or 4]")
    device = position_ids.device
    with torch.autocast(device_type=device.type, enabled=False):
        half = head_dim // 2
        inv_freq = base ** (-torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
        dimensions = position_ids.shape[-1]
        sizes = axis_sections or [half // dimensions + (i < half % dimensions) for i in range(dimensions)]
        if len(sizes) != dimensions or sum(sizes) != half or any(x < 0 for x in sizes):
            raise ValueError("Invalid rotary axis allocation")
        axes = torch.repeat_interleave(torch.arange(dimensions, device=device), torch.tensor(sizes, device=device))
        phases = position_ids.float()[..., axes] * inv_freq / scaling_factor
        phases = torch.cat([phases, phases], dim=-1)
        return phases.cos().unsqueeze(1), phases.sin().unsqueeze(1)


def apply_circle_rotary(q, k, cos, sin):
    def rotate(x):
        first, second = x.chunk(2, dim=-1)
        return torch.cat([-second, first], dim=-1)
    return (q * cos.to(q.dtype) + rotate(q) * sin.to(q.dtype),
            k * cos.to(k.dtype) + rotate(k) * sin.to(k.dtype))
