"""Table adaptation of Qwen2-VL M-RoPE, retaining the Llama backbone frequencies.

Axes: within-cell token offset, row, column. This is not original visual M-RoPE.
"""
import torch


def sections(config):
    value=getattr(config,'table_mrope_sections','16,24,24')
    values=[int(x) for x in value.split(',')] if isinstance(value,str) else list(value)
    head_dim=getattr(config,'head_dim',config.hidden_size//config.num_attention_heads)
    if len(values)!=3 or any(type(x) is not int or x<1 for x in values) or sum(values)*2!=head_dim:
        raise ValueError(f'table_mrope_sections must be 3 positive sizes summing to head_dim/2={head_dim//2}')
    return values


def validate(config):
    sections(config)
    if getattr(config,'AGE_mode','original')!='original':
        raise ValueError('Table M-RoPE requires AGE_mode=original')
    if any(getattr(config,k,False) for k in ('ss2d_enabled','tabbie_enabled','spdr_enabled','table_decomposed_attention')):
        raise ValueError('Standalone Table M-RoPE cannot enable SS2D/TABBIE/SPDR/TDA')
    if getattr(config,'circle_table_layout','body_ring')!='body_ring':
        raise ValueError('Table M-RoPE requires body_ring preprocessing metadata')
    if any(getattr(config,k,None) is not None for k in ('rope_initial_fraction','mixed_initial_fraction')):
        raise ValueError('Table M-RoPE does not support position-encoding curricula')


def position_ids(metadata, labels=None):
    valid=metadata['cell_valid'].bool()
    rows=metadata['row_id'];cols=metadata['col_id']
    if labels is not None and any(labels[i]!=-100 for i in valid.nonzero().flatten().tolist()):
        raise ValueError('Supervised answer tokens must not carry table coordinates')
    if ((rows[valid]<0)|(cols[valid]<0)).any():
        raise ValueError('Invalid table coordinates')
    indices=valid.nonzero().flatten()
    base=int(indices[0]) if len(indices) else 0
    cursor=0;offsets={};result=[]
    for i,is_cell in enumerate(valid.tolist()):
        if is_cell:
            cell=(int(rows[i]),int(cols[i]));offset=offsets.get(cell,0)
            xyz=[base+offset,base+cell[0],base+cell[1]]
            offsets[cell]=offset+1
            cursor=max(cursor,max(xyz)+1)
        else:
            xyz=[cursor]*3;cursor+=1
        result.append(xyz)
    return result


def rotary(config, positions):
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    if positions.ndim!=3 or positions.shape[-1]!=3:
        raise ValueError('Table M-RoPE expects [batch, length, 3] coordinates')
    sizes=sections(config)
    scaling=config.rope_scaling or {}
    kind=scaling.get('rope_type',scaling.get('type','default'))
    if kind not in ('default','linear','llama3'):
        raise ValueError(f'Unsupported backbone RoPE type: {kind}')
    inv_freq,factor=ROPE_INIT_FUNCTIONS[kind](config,positions.device)
    axes=torch.repeat_interleave(torch.arange(3,device=positions.device),
                                torch.tensor(sizes,device=positions.device))
    with torch.autocast(device_type=positions.device.type,enabled=False):
        phases=positions.float()[...,axes]*inv_freq.float()
        phases=torch.cat([phases,phases],dim=-1)
        return (phases.cos()*factor).unsqueeze(1),(phases.sin()*factor).unsqueeze(1)
