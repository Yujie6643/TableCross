"""Llama 3 native RoPE and aligned SS2D context truncation."""
import torch


def llama3_rotary(config, position_ids):
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    inv_freq, factor = ROPE_INIT_FUNCTIONS['llama3'](config, position_ids.device)
    with torch.autocast(device_type=position_ids.device.type, enabled=False):
        phases = position_ids.float()[..., None] * inv_freq.float()
        phases = torch.cat([phases, phases], dim=-1)
        return (phases.cos() * factor).unsqueeze(1), (phases.sin() * factor).unsqueeze(1)


def truncate_example(ids, labels, positions, metadata, prefix_length, suffix_length, target_length, limit):
    """Retain question/answer first; crop table tokens and all coordinates together.

    A partially retained last row has zero-pooled missing cells, as for empty cells.
    Fully removed trailing rows do not enter the scan. No labels enter the SS2D grid.
    """
    if limit < 2:
        raise ValueError('SS2D context must be at least 2 tokens')
    if len(ids) <= limit:
        return ids, labels, positions, metadata
    size = len(ids)
    # Reserve a prompt token and EOS even for an exceptionally long answer.
    target_start = size - target_length
    target = list(range(target_start, min(size - 1, target_start + limit - 2))) + [size - 1]
    budget = limit - len(target)
    table_end = size - suffix_length
    non_table = list(range(prefix_length)) + list(range(table_end, target_start))
    if len(non_table) > budget:
        prompt = [0] + (non_table[-(budget - 1):] if budget > 1 else [])
    else:
        table = list(range(prefix_length, min(table_end, prefix_length + budget - len(non_table))))
        prompt = list(range(prefix_length)) + table + list(range(table_end, target_start))
    keep = prompt + target
    index = torch.tensor(keep, dtype=torch.long)
    result = {k: (v[index] if v.ndim else v.clone()) for k, v in metadata.items()}
    valid = result['cell_valid'].bool()
    # Remove wholly omitted trailing rows; preserve column identities.
    rows = int(result['row_id'][valid].max()) + 1 if valid.any() else 1
    result['ss2d_rows'] = torch.tensor(rows)
    new_labels = [labels[i] for i in keep]
    if len(keep) > limit or any(new_labels[j] != -100 for j in valid.nonzero().flatten().tolist()):
        raise ValueError('Invalid truncated SS2D length or label alignment')
    # This truncation policy is used with original sequential RoPE only.
    new_positions = [[float(i)] * len(positions[0]) for i in range(len(keep))]
    return [ids[i] for i in keep], new_labels, new_positions, result
