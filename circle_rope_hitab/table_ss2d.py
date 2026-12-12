"""Embedding-only table SS2D. Cross-scan conventions match VMamba.

Reference recurrence uses Mamba's delta*B*u input discretization.
No attention or token-order changes; complete observed tables only.
"""
import logging
import math
import torch
from torch import nn
from torch.nn import functional as F

FIELDS=('ss2d_rows','ss2d_cols')
DIRECTIONS={'four':(0,1,2,3),'row':(0,2),'column':(1,3),
            'row_forward':(0,),'row_reverse':(2,),
            'column_forward':(1,),'column_reverse':(3,)}


def validate(config):
    if getattr(config,'ss2d_scan_type','selective') not in ('selective','ssm'):
        raise ValueError('ss2d_scan_type must be selective/ssm')
    if getattr(config,'AGE_mode','original')!='original':
        raise ValueError('SS2D requires original RoPE')
    if getattr(config,'tda_prompt_order','question_first')!='question_first' or getattr(config,'circle_table_layout','body_ring')!='body_ring':
        raise ValueError('SS2D preserves the legacy original body_ring preprocessing and question-first prompt')
    if getattr(config,'spdr_enabled',False) or getattr(config,'table_decomposed_attention',False):
        raise ValueError('SS2D cannot be combined with SPDR/TDA')
    if getattr(config,'ss2d_backend','auto') not in ('auto','reference','cuda'):
        raise ValueError('ss2d_backend must be auto/reference/cuda')
    if getattr(config,'ss2d_d_state',16)<1 or getattr(config,'ss2d_ssm_ratio',1.)<=0:
        raise ValueError('SS2D dimensions must be positive')
    if getattr(config,'ss2d_directions','four') not in DIRECTIONS:
        raise ValueError(f'ss2d_directions must be one of {tuple(DIRECTIONS)}')
    if getattr(config,'ss2d_fusion','sum')!='sum' or not getattr(config,'ss2d_force_fp32',True):
        raise ValueError('SS2D requires sum merge and FP32 scan states')
    if getattr(config,'tda_serialization','row')!='row':
        raise ValueError('SS2D keeps the original row-wise serialization')
    if any(getattr(config,k,None) is not None for k in ('rope_initial_fraction','mixed_initial_fraction')):
        raise ValueError('SS2D requires fixed original RoPE, without layer curricula')


def cross_scan(x):
    row=x.flatten(0,1);col=x.transpose(0,1).flatten(0,1)
    return (row,col,row.flip(0),col.flip(0))


def inverse_scan(x,r,c,direction):
    if direction>=2:x=x.flip(0)
    return x.reshape(r,c,-1) if direction%2==0 else x.reshape(c,r,-1).transpose(0,1)


def reference_scan(u,dt,a,b,c,skip):
    # u/dt [L,H], B/C [L,N], A [H,N]; state always float32.
    state=u.new_zeros(a.shape);out=[]
    for t in range(u.shape[0]):
        state=torch.exp(dt[t,:,None]*a)*state+dt[t,:,None]*b[t,None,:]*u[t,:,None]
        out.append((state*c[t,None,:]).sum(-1)+skip*u[t])
    return torch.stack(out)


class SelectiveDirection(nn.Module):
    def __init__(self,h,n,rank,backend,scan_type='selective'):
        super().__init__();self.n=n;self.rank=rank;self.backend=backend;self.logged=False
        self.scan_type=scan_type
        if scan_type=='selective':
            self.x_proj=nn.Linear(h,rank+2*n,bias=False)
            self.dt_proj=nn.Linear(rank,h)
        else:
            self.dt_bias=nn.Parameter(torch.empty(h))
            self.B=nn.Parameter(torch.empty(n))
            self.C=nn.Parameter(torch.empty(n))
        self.A_log=nn.Parameter(torch.zeros(h,n));self.D=nn.Parameter(torch.ones(h))
        self.reset_scan_parameters()

    def reset_scan_parameters(self):
        with torch.no_grad():
            self.A_log.copy_(torch.arange(1,self.n+1).float().log().expand_as(self.A_log))
            self.D.fill_(1.)
            if self.scan_type=='selective':
                nn.init.uniform_(self.dt_proj.weight,-self.rank**-.5,self.rank**-.5)
                bias=self.dt_proj.bias
            else:
                bias=self.dt_bias
                nn.init.normal_(self.B,std=self.n**-.5)
                nn.init.normal_(self.C,std=self.n**-.5)
            dt=torch.exp(torch.empty_like(bias).uniform_(math.log(.001),math.log(.1)))
            bias.copy_(dt+torch.log(-torch.expm1(-dt)))

    def forward(self,u):
        original=u.dtype
        with torch.autocast(device_type=u.device.type,enabled=False):
            u=u.float()
            if self.scan_type=='selective':
                p=F.linear(u,self.x_proj.weight.float())
                d,b,c=torch.split(p,[self.rank,self.n,self.n],-1)
                dt=F.softplus(F.linear(d,self.dt_proj.weight.float(),self.dt_proj.bias.float()))
            else:
                dt=F.softplus(self.dt_bias.float()).expand(len(u),-1)
                b=self.B.float().expand(len(u),-1)
                c=self.C.float().expand(len(u),-1)
            a=-self.A_log.float().exp();fn=None
            if self.backend!='reference' and u.is_cuda:
                try:
                    import selective_scan_cuda
                    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
                    fn=selective_scan_fn
                except (ImportError,OSError):
                    if self.backend=='cuda':raise RuntimeError('SS2D CUDA selective scan extension is unavailable')
            elif self.backend=='cuda':raise RuntimeError('SS2D cuda backend requires CUDA tensors')
            if not self.logged:
                logging.warning('[SS2D] scan_type=%s backend=%s cells=%d',self.scan_type, 'cuda' if fn else 'reference',len(u));self.logged=True
            if fn:
                y=fn(u.T[None].contiguous(),dt.T[None].contiguous(),a,
                     b.T[None].contiguous(),c.T[None].contiguous(),self.D.float(),delta_softplus=False)[0].T
            else:y=reference_scan(u,dt,a,b,c,self.D.float())
        return y.to(original)


class TableSS2D(nn.Module):
    def __init__(self,config):
        super().__init__();validate(config)
        dim=config.hidden_size;h=max(1,int(dim*getattr(config,'ss2d_ssm_ratio',1.)))
        rank=getattr(config,'ss2d_dt_rank','auto');rank=math.ceil(dim/16) if str(rank)=='auto' else int(rank)
        if rank<1:raise ValueError('ss2d_dt_rank must be positive')
        self.in_proj=nn.Linear(dim,2*h,bias=False)
        directions=getattr(config,'ss2d_directions','four')
        self.indices=DIRECTIONS[directions]
        n = getattr(config, 'ss2d_d_state', 16)
        if isinstance(self, MatchedCellFFN):
            # Four directions have 4*h*(2*rank+3*n+2) parameters in total.
            width = 2*(2*rank+3*n+2)
            self.ffn = nn.Sequential(nn.Linear(h,width,bias=False), nn.SiLU(),
                                     nn.Linear(width,h,bias=False))
        else:
            self.scans=nn.ModuleList([SelectiveDirection(h,n,rank,
                                      getattr(config,'ss2d_backend','auto'),getattr(config,'ss2d_scan_type','selective')) for _ in self.indices])
        self.conv=nn.Conv2d(h,h,3,padding=1,groups=h) if getattr(config,'ss2d_use_dwconv',False) else None
        self.norm=nn.LayerNorm(h);self.out_proj=nn.Linear(h,dim,bias=False)
        self.initial_alpha=getattr(config,'ss2d_residual_init',.001)
        self.alpha=nn.Parameter(torch.tensor(self.initial_alpha))

    def forward(self,grid,return_direction_outputs=False):
        if grid.ndim==4:
            outputs=[self.forward(x,return_direction_outputs) for x in grid]
            return {k:torch.stack([o[k] for o in outputs]) for k in outputs[0]} if return_direction_outputs else torch.stack(outputs)
        r,c,_=grid.shape
        x,z=self.in_proj(grid).chunk(2,-1)
        if self.conv is not None:x=self.conv(x.permute(2,0,1)[None])[0].permute(1,2,0)
        x=F.silu(x);paths=cross_scan(x)
        names=('row_forward','column_forward','row_reverse','column_reverse')
        directions={names[i]:inverse_scan(scan(paths[i]),r,c,i) for i,scan in zip(self.indices,self.scans)}
        y=sum(directions.values())
        enhanced=self.out_proj(self.norm(y)*F.silu(z))
        if return_direction_outputs:
            # merged is the true pre-normalization SUM, not average sensitivity.
            return dict(directions,merged=y,enhanced=enhanced)
        return enhanced

    def enhance(self,embeddings,valid,rows,cols,shapes_r,shapes_c,attention_mask=None,return_delta=False):
        if any(x is None for x in (valid,rows,cols,shapes_r,shapes_c)):
            raise ValueError('SS2D needs cell coordinates and full table dimensions')
        outputs=[]
        for b,e in enumerate(embeddings):
            r=int(shapes_r[b]);c=int(shapes_c[b]);keep=valid[b].bool()
            if attention_mask is not None:keep=keep & attention_mask[b].bool()
            if r<1 or c<1:raise ValueError('Invalid table shape')
            rr=rows[b,keep];cc=cols[b,keep]
            if ((rr<0)|(rr>=r)|(cc<0)|(cc>=c)).any():raise ValueError('SS2D coordinates outside table')
            indices=rr*c+cc
            # Accumulate in FP32; zero-token REAL cells stay in the grid.
            pooled=e.float().new_zeros(r*c,e.shape[-1]).index_add(0,indices,e[keep].float())
            count=e.float().new_zeros(r*c).index_add(0,indices,torch.ones_like(indices,dtype=torch.float32))
            grid=(pooled/count.clamp_min(1)[:,None]).reshape(r,c,-1).to(e.dtype)
            features=self(grid).reshape(r*c,-1)
            delta=torch.zeros_like(e).index_copy(0,keep.nonzero().flatten(),features[indices])
            update=self.alpha.to(e.dtype)*delta
            outputs.append(update if return_delta else e+update)
        return torch.stack(outputs)


class MatchedCellFFN(TableSS2D):
    """Same pooling/gate/broadcast, with a pointwise MLP instead of all scans."""
    def forward(self, grid, return_direction_outputs=False):
        if return_direction_outputs:
            raise ValueError('Cell FFN has no scan directions')
        x, z = self.in_proj(grid).chunk(2, -1)
        y = self.ffn(F.silu(x))
        return self.out_proj(self.norm(y) * F.silu(z))
