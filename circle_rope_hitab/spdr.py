"""Sequence-preserving distance bias; no geometry or RoPE modification.

Packed metadata [B,L,6]: valid, cell, row, column, cell_order, table.
MLPs are independent per query head, not per KV head.
"""
import json
import logging
import math
from contextlib import nullcontext
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import TrainerCallback

FIELDS = ('cell_valid', 'cell_id', 'row_id', 'col_id', 'cell_order_id', 'table_id')


def validate_table_input(table, source):
    if source.count('[TAB]') != 1 or not table or not all(isinstance(row,list) and row for row in table):
        raise ValueError('SPDR serializer supports one nonempty flat table per example')
    if any(isinstance(cell,(list,tuple,dict)) for row in table for cell in row):
        raise ValueError('SPDR needs explicit flat cell spans; nested/merged cell objects unsupported')


def validate(config):
    if getattr(config, 'AGE_mode', 'original') != 'original' or getattr(config, 'circle_table_layout', 'sequence') != 'sequence':
        raise ValueError('SPDR requires AGE_mode=original and circle_table_layout=sequence')
    if getattr(config, 'spdr_lambda_mode', 'learnable') not in ('learnable', 'fixed'):
        raise ValueError('spdr_lambda_mode must be learnable or fixed')
    initial = getattr(config, 'spdr_lambda_init', .5)
    fixed = getattr(config, 'spdr_lambda_fixed', .5)
    if not math.isfinite(initial) or not 0 < initial < 1:
        raise ValueError('spdr_lambda_init must be in (0,1)')
    if not math.isfinite(fixed) or not 0 <= fixed <= 1:
        raise ValueError('spdr_lambda_fixed must be in [0,1]')
    if getattr(config, 'spdr_distance_transform', 'log1p') not in ('log1p', 'linear'):
        raise ValueError('SPDR supports log1p or linear distance transform')
    for key, default in [('spdr_hidden_dim',32),('spdr_query_chunk_size',32)]:
        value=getattr(config,key,default)
        if type(value) is not int or value <= 0:
            raise ValueError(f'{key} must be a positive integer')
    scale=getattr(config,'spdr_scale_init',1.)
    if not math.isfinite(scale) or scale == 0:
        raise ValueError('spdr_scale_init must be finite and nonzero with zero-output initialization')
    if any(getattr(config,k,None) is not None for k in ('rope_initial_fraction','mixed_initial_fraction')):
        raise ValueError('SPDR requires a fixed original-RoPE layer layout')


def pack_metadata(values, shape, device, attention_mask=None):
    if any(x is None for x in values):
        raise ValueError('SPDR requires all six explicit token-to-cell metadata fields')
    if any(x.shape != shape for x in values):
        raise ValueError('SPDR metadata must match current input [batch, length]')
    result=torch.stack([x.to(device=device,dtype=torch.long) for x in values],-1)
    if attention_mask is not None:
        result[...,0] &= attention_mask[:,-shape[1]:].to(device).long()
    valid=result[...,0].bool()
    if ((result[...,1:] < 0) & valid[...,None]).any():
        raise ValueError('Valid SPDR cells need nonnegative cell/row/column/order/table IDs')
    return torch.where(valid[...,None],result,torch.full_like(result,-1)).masked_fill(
        (~valid)[...,None] & (torch.arange(6,device=device)==0),0)


def distances(query, key):
    """Pair mask and signed cell-order distance; invalid coordinates sanitized FIRST."""
    qvalid=query[...,0].bool(); kvalid=key[...,0].bool()
    q=torch.where(qvalid[...,None],query,torch.zeros_like(query))
    k=torch.where(kvalid[...,None],key,torch.zeros_like(key))
    mask=qvalid[:,:,None] & kvalid[:,None,:] & (q[:,:,None,5]==k[:,None,:,5])
    delta=(q[:,:,None,4]-k[:,None,:,4]).float()
    grid=((q[:,:,None,2]-k[:,None,:,2]).abs()+(q[:,:,None,3]-k[:,None,:,3]).abs()).float()
    return delta.masked_fill(~mask,0),grid.masked_fill(~mask,0),mask


def prepare_bias_plan(query, key):
    """Deduplicate cells, then identical (signed sequence, grid, valid) distances.

    Only metadata is shared across layers. Learned bias values are never cached
    across optimizer steps. Batch-local cell IDs and table IDs cannot collide.
    """
    queries,keys,triples,widths,offsets=[],[],[],[],[]
    offset=0
    for qm,km in zip(query,key):
        combined=torch.cat([qm,km],0)
        combined=torch.where(combined[:,:1].bool(),combined,torch.zeros_like(combined))
        cells,inverse=torch.unique(combined,dim=0,return_inverse=True)
        delta,grid,valid=distances(cells[None],cells[None])
        triples.append(torch.stack([delta.long(),grid.long(),valid.long()],-1).reshape(-1,3))
        queries.append(inverse[:len(qm)]);keys.append(inverse[len(qm):])
        widths.append(len(cells));offsets.append(offset);offset+=len(cells)**2
    pairs,lookup=torch.unique(torch.cat(triples),dim=0,return_inverse=True)
    return (pairs,torch.stack(queries),torch.stack(keys),lookup,
            torch.tensor(widths,device=query.device),torch.tensor(offsets,device=query.device))


def expand_bias(values, qindex, kindex, lookup, widths, offsets):
    """Gather only the current token query block, preserving gradient multiplicities."""
    flat=offsets[:,None,None]+qindex[:,:,None]*widths[:,None,None]+kindex[:,None,:]
    return values[:,lookup[flat]].permute(1,0,2,3)


class SPDRBias(nn.Module):
    def __init__(self, config):
        super().__init__()
        validate(config)
        self.heads=config.num_attention_heads
        self.hidden=getattr(config,'spdr_hidden_dim',32)
        self.mode=getattr(config,'spdr_lambda_mode','learnable')
        self.initial=getattr(config,'spdr_lambda_init',.5)
        self.fixed=getattr(config,'spdr_lambda_fixed',.5)
        self.transform=getattr(config,'spdr_distance_transform','log1p')
        self.scale_initial=getattr(config,'spdr_scale_init',1.)
        self.chunk=getattr(config,'spdr_query_chunk_size',32)
        self.a=nn.Parameter(torch.empty(self.heads),requires_grad=self.mode=='learnable')
        self.eta=nn.Parameter(torch.empty(self.heads),requires_grad=getattr(config,'spdr_learnable_scale',True))
        self.w1=nn.Parameter(torch.empty(self.heads,self.hidden))
        self.b1=nn.Parameter(torch.empty(self.heads,self.hidden))
        self.w2=nn.Parameter(torch.empty(self.heads,self.hidden))
        self.b2=nn.Parameter(torch.empty(self.heads))
        self.reset_parameters()
        self._logged=False
        logging.warning('[SPDR] enabled=True lambda_mode=%s lambda_initial=%s transform=%s per_layer=%s scale_initial=%s query_heads=%d',
                        self.mode,self.initial if self.mode=='learnable' else self.fixed,self.transform,
                        getattr(config,'spdr_per_layer',True),self.scale_initial,self.heads)

    def reset_parameters(self):
        nn.init.constant_(self.a,math.log(self.initial/(1-self.initial)))
        nn.init.constant_(self.eta,self.scale_initial)
        nn.init.normal_(self.w1,std=.02)
        nn.init.zeros_(self.b1);nn.init.zeros_(self.w2);nn.init.zeros_(self.b2)

    def lambdas(self):
        return self.a.float().sigmoid() if self.mode=='learnable' else torch.full_like(self.a.float(),self.fixed)

    def transformed_distance(self, query, key):
        delta,grid,mask=distances(query,key)
        lam=self.lambdas()[None,:,None,None]
        effective=(1-lam)*delta.abs()[:,None]+lam*grid[:,None]
        x=effective.log1p() if self.transform=='log1p' else effective
        return delta.sign()[:,None]*x,mask

    def forward(self, query, key):
        plan=prepare_bias_plan(query,key)
        return expand_bias(self.pair_values(plan[0]),*plan[1:])

    def pair_values(self,pairs):
        """Evaluate G_h once per distinct distance, vectorizing every head."""
        def evaluate(part):
            with torch.autocast(device_type=part.device.type,enabled=False):
                delta=part[:,0].float()[None,:];grid=part[:,1].float()[None,:]
                lam=self.lambdas()[:,None]
                effective=(1-lam)*delta.abs()+lam*grid
                x=delta.sign()*(effective.log1p() if self.transform=='log1p' else effective)
                hidden=F.gelu(x[...,None]*self.w1.float()[:,None,:]+self.b1.float()[:,None,:])
                value=(hidden*self.w2.float()[:,None,:]).sum(-1)+self.b2.float()[:,None]
                return (self.eta.float()[:,None]*value).masked_fill(~part[:,2].bool()[None,:],0)
        # Bound intermediate H * pair_chunk * hidden_dim to about 4 MiB FP32.
        size=max(1,1048576//(self.heads*self.hidden))
        return torch.cat([checkpoint(evaluate,part,use_reentrant=False)
                          if self.training and torch.is_grad_enabled() else evaluate(part)
                          for part in pairs.split(size)],dim=1)

    def attend(self,q,k,v,mask,qmeta,kmeta,plan=None):
        # Generated answer queries have zero bias. This path preserves the old cache behavior.
        if not self.training and not qmeta[...,0].bool().any():
            return F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
        plan=prepare_bias_plan(qmeta,kmeta) if plan is None else plan
        pairs,qindex,kindex,lookup,widths,offsets=plan
        values=self.pair_values(pairs)
        if not self._logged:
            logging.warning('[SPDR ATTENTION] implementation=distance-lookup-v2 backend=SDPA-math Q=%d K=%d heads=%d query_chunk=%d params=%d dense_bias_block_elements=%d unique_distance_pairs=%d',
                q.shape[2],k.shape[2],self.heads,self.chunk,sum(p.numel() for p in self.parameters()),
                q.shape[0]*self.heads*min(self.chunk,q.shape[2])*k.shape[2],len(pairs))
            self._logged=True
        def block(qb,kb,vb,mb,table,qi,ki,indices,counts,starts):
            bias=expand_bias(table,qi,ki,indices,counts,starts).to(qb.dtype).masked_fill(~mb,float('-inf'))
            # Torch 2.1 CUDA fused kernels do not uniformly support trainable bias.
            # Explicit math backend preserves its gradients; query blocks bound memory.
            context=(torch.backends.cuda.sdp_kernel(enable_flash=False,enable_math=True,enable_mem_efficient=False)
                     if qb.is_cuda else nullcontext())
            with context:
                return F.scaled_dot_product_attention(qb,kb,vb,attn_mask=bias,dropout_p=0.)
        outputs=[]
        for start in range(0,q.shape[2],self.chunk):
            end=start+self.chunk
            inputs=(q[:,:,start:end],k,v,mask[:,:,start:end],values,qindex[:,start:end],kindex,lookup,widths,offsets)
            # Recompute bias/SDPA blocks in backward instead of retaining O(H L^2 D) activations.
            outputs.append(checkpoint(block,*inputs,use_reentrant=False) if self.training and torch.is_grad_enabled()
                           else block(*inputs))
        return torch.cat(outputs,2)


class SPDRLoggingCallback(TrainerCallback):
    def on_log(self,args,state,control,model=None,**kwargs):
        if not state.is_world_process_zero or model is None:
            return
        layers={name:dict(lambda_values=m.lambdas().detach().cpu().tolist(),
                          scale=m.eta.detach().float().cpu().tolist(),lambda_mode=m.mode,
                          distance_transform=m.transform)
                for name,m in model.named_modules() if isinstance(m,SPDRBias)}
        if layers:
            path=Path(args.output_dir)/'spdr_parameters.jsonl'
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('a',encoding='utf-8') as f:
                f.write(json.dumps(dict(step=state.global_step,layers=layers))+'\n')
