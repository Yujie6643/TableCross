"""Pure helpers for paired checkpoint routing comparisons."""
import math
import numpy as np


def late_checkpoint_steps(total_steps, count=5, start_fraction=0.8):
    if count < 2 or not 0 <= start_fraction < 1 or total_steps < 2:
        raise ValueError("Require count >= 2, total_steps >= 2, 0 <= start_fraction < 1")
    start = max(1, math.ceil(total_steps * start_fraction))
    steps = sorted({round(start + i * (total_steps - start) / (count - 1)) for i in range(count)})
    if len(steps) < 2:
        raise ValueError("Late training interval is too short for two checkpoints")
    return steps


def topk_agreement(left, right, candidates):
    """Inputs: [tokens, heads, K]; compare sets, not the order within Top-K."""
    if left.shape != right.shape or left.ndim != 3:
        raise ValueError("Aligned [tokens, heads, K] shapes required")
    k = left.shape[-1]
    if not 1 <= k <= candidates:
        raise ValueError("Invalid K/candidate count")
    for array in (left, right):
        if np.any(array < 0) or np.any(array >= candidates):
            raise ValueError("Expert indices outside the candidate set")
        if k > 1 and np.any(np.diff(np.sort(array, axis=-1), axis=-1) == 0):
            raise ValueError("Top-K indices must be unique")
    intersection = (left[..., :, None] == right[..., None, :]).any(axis=-1).sum(axis=-1)
    return intersection / k, intersection / (2 * k - intersection), intersection == k
