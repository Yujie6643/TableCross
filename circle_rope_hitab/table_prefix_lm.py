"""Table-only Prefix-LM masks; no additional trainable parameters."""
import torch


def validate(config):
    mode = getattr(config, 'prefix_lm_mode', 'none')
    if mode in ('causal_ffn', 'rowcol_ffn'):
        if getattr(config, 'ss2d_injection', '') != 'attention_parallel_even':
            raise ValueError('Parameter matching requires the even-layer parallel schedule')
        if (getattr(config, 'ss2d_directions', 'four') != 'four' or
                getattr(config, 'ss2d_scan_type', 'selective') != 'selective' or
                getattr(config, 'ss2d_use_dwconv', False)):
            raise ValueError('Reference must use four selective directions without convolution')
    elif mode not in ('none', 'full', 'rowcol'):
        raise ValueError('prefix_lm_mode must be none/full/rowcol/causal_ffn/rowcol_ffn')
    if mode == 'none':
        return mode
    if any(getattr(config, name, False) for name in (
            'ss2d_enabled', 'spdr_enabled', 'table_decomposed_attention',
            'table_mrope_enabled', 'tabbie_enabled')):
        raise ValueError('Prefix-LM baseline cannot be combined with other table modules')
    from .table_ss2d import validate as validate_layout
    validate_layout(config)
    return mode


def table_mask(causal, mode, cell_valid, row_id, col_id, table_id,
               batch, length, past_length=0, labels=None):
    """Replace only same-table query/key relations; all other edges stay causal.

    Entire table must be prefetched in one call. Cached calls decode non-table
    tokens only, since already cached table states cannot be updated retroactively.
    """
    fields = (cell_valid, row_id, col_id, table_id)
    if any(x is None or x.shape != (batch, length) for x in fields):
        raise ValueError('Prefix-LM requires aligned cell_valid/row_id/col_id/table_id')
    valid, row, col, table = [x.to(causal.device) for x in fields]
    valid = valid.bool()
    if ((row < 0) | (col < 0) | (table < 0))[valid].any():
        raise ValueError('Table tokens require nonnegative row/column/table IDs')
    if past_length:
        if valid.any():
            raise ValueError('Prefix-LM needs the complete table in the initial prefill')
        return causal
    if labels is not None:
        supervised = labels.to(causal.device) != -100
        if (valid & (supervised.long().cumsum(-1) > 0)).any():
            raise ValueError('Table prefix must precede every supervised answer token')
    same_table = valid[:, :, None] & valid[:, None, :] & (table[:, :, None] == table[:, None, :])
    relations = torch.ones_like(same_table) if mode == 'full' else (
        (row[:, :, None] == row[:, None, :]) | (col[:, :, None] == col[:, None, :]))
    return torch.where(same_table[:, None], relations[:, None], causal)
