"""Table-aware decomposed attention on original 1D RoPE.

Metadata: [valid, cell, row, col, order, table, role, table_start_position].
Queries are partitioned, never the key normalization domain: each query has
one softmax over ALL permitted keys. Cell->text remains original attention.
"""
import logging
from contextlib import nullcontext
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .geometry import rotary_cos_sin, apply_circle_rotary

EXTRA_FIELDS=('role_id','table_start_position')


def validate(config):
    if getattr(config,'tda_prompt_order','question_first') not in ('question_first','table_first'):
        raise ValueError('Unsupported tda_prompt_order')
    if getattr(config,'spdr_enabled',False):
        raise ValueError('TDA is an independent experiment; disable SPDR')
    if getattr(config,'AGE_mode','original')!='original' or getattr(config,'circle_table_layout','sequence')!='sequence':
        raise ValueError('TDA requires AGE_mode=original and circle_table_layout=sequence')
    if getattr(config,'tda_text_query_scope','all_text')!='all_text':
        raise ValueError('question_only requires reliable question-token spans; only all_text is supported')
    if getattr(config,'tda_use_header_anchor',False):
        raise ValueError('Header anchors require explicit dataset links; they are not inferred from text')
    if getattr(config,'tda_serialization','row') not in ('row','column','snake','hilbert','spiral'):
        raise ValueError('Unsupported tda_serialization')
    if getattr(config,'tda_num_roles',4)<4:
        raise ValueError('tda_num_roles must be >=4: body/header/row-header/corner')
    for name,default in [('tda_max_row_distance',64),('tda_max_col_distance',64),('tda_query_chunk_size',128)]:
        if type(getattr(config,name,default)) is not int or getattr(config,name,default)<1:
            raise ValueError(f'{name} must be a positive integer')
    for name,default in [('tda_header_rows',1),('tda_row_header_cols',0)]:
        if type(getattr(config,name,default)) is not int or getattr(config,name,default)<0:
            raise ValueError(f'{name} must be a nonnegative integer')
    if any(getattr(config,k,None) is not None for k in ('rope_initial_fraction','mixed_initial_fraction')):
        raise ValueError('TDA does not support layer curricula')


def add_metadata(metadata, mapping, table, table_start, config, example):
    """Use declared header boundaries or explicit role grid; no text heuristics."""
    explicit=example.get('table_role_ids')
    if explicit is not None and (len(explicit)!=len(table) or any(len(x)!=len(table[0]) for x in explicit)):
        raise ValueError('table_role_ids must match the rectangular table')
    roles=[]
    for r,c in mapping:
        if r<0:
            roles.append(-1);continue
        if explicit is not None:
            role=explicit[r][c]
        else:
            header=r<getattr(config,'tda_header_rows',1)
            rowheader=c<getattr(config,'tda_row_header_cols',0)
            role=3 if header and rowheader else 1 if header else 2 if rowheader else 0
        if type(role) is not int or not 0<=role<getattr(config,'tda_num_roles',4):
            raise ValueError('Invalid explicit cell role')
        roles.append(role)
    metadata['role_id']=torch.tensor(roles)
    metadata['table_start_position']=torch.where(metadata['cell_valid'],table_start,-1)


def pack_roles(base,roles,starts,config):
    if roles is None or starts is None or roles.shape!=base.shape[:2] or starts.shape!=base.shape[:2]:
        raise ValueError('TDA needs aligned role_id and table_start_position metadata')
    roles=roles.to(device=base.device,dtype=torch.long)
    starts=starts.to(device=base.device,dtype=torch.long)
    valid=base[...,0].bool()
    if (valid & ((roles<0)|(roles>=getattr(config,'tda_num_roles',4))|(starts<0))).any():
        raise ValueError('TDA cell role/reference position outside valid range')
    return torch.cat([base,roles.masked_fill(~valid,-1)[...,None],starts.masked_fill(~valid,-1)[...,None]],-1)


class TableAttention(nn.Module):
    def __init__(self,config):
        super().__init__();validate(config)
        self.heads=config.num_attention_heads
        self.dim=config.hidden_size//self.heads
        self.theta=config.rope_theta
        scaling=config.rope_scaling or {}
        if scaling and scaling.get('type',scaling.get('rope_type'))!='linear':
            raise ValueError('TDA supports original or linear-scaled Llama RoPE')
        self.factor=scaling.get('factor',1.)
        self.c2c=getattr(config,'tda_c2c_bias',True)
        self.role=getattr(config,'tda_c2c_role_bias',True) and self.c2c
        self.shared=getattr(config,'tda_q2c_shared_rope',True)
        self.q2c=getattr(config,'tda_q2c_bias',True)
        self.maxrow=getattr(config,'tda_max_row_distance',64)
        self.maxcol=getattr(config,'tda_max_col_distance',64)
        self.roles=getattr(config,'tda_num_roles',4)
        self.chunk=getattr(config,'tda_query_chunk_size',128)
        self.row=nn.Parameter(torch.zeros(2*self.maxrow+1,self.heads),requires_grad=self.c2c)
        self.col=nn.Parameter(torch.zeros(2*self.maxcol+1,self.heads),requires_grad=self.c2c)
        self.role_pair=nn.Parameter(torch.zeros(self.roles*self.roles,self.heads),requires_grad=self.role)
        self.absrow=nn.Parameter(torch.zeros(self.maxrow+1,self.heads),requires_grad=self.q2c)
        self.abscol=nn.Parameter(torch.zeros(self.maxcol+1,self.heads),requires_grad=self.q2c)
        self.absrole=nn.Parameter(torch.zeros(self.roles,self.heads),requires_grad=self.q2c)
        self._logged=False

    def reset_parameters(self):
        for p in self.parameters():nn.init.zeros_(p)

    def shared_keys(self,raw_key,seq_key,metadata):
        if not self.shared:return seq_key
        positions=metadata[...,7].clamp_min(0).float()[...,None].expand(-1,-1,3)
        cos,sin=rotary_cos_sin(positions,self.dim,self.theta,self.factor)
        shared,_=apply_circle_rotary(raw_key,raw_key,cos,sin)
        return torch.where(metadata[:,None,:,0:1].bool(),shared,seq_key)

    def bias(self,query,key,cell_queries):
        """[B,H,Q,K] lookup bias; zero for invalid or wrong relation types."""
        validkey=key[...,0].bool()
        rowk=key[...,2].clamp_min(0);colk=key[...,3].clamp_min(0);rolek=key[...,6].clamp_min(0)
        if cell_queries:
            if not self.c2c:return None
            dr=(query[:,:,None,2]-rowk[:,None,:]).clamp(-self.maxrow,self.maxrow)+self.maxrow
            dc=(query[:,:,None,3]-colk[:,None,:]).clamp(-self.maxcol,self.maxcol)+self.maxcol
            out=F.embedding(dr,self.row)+F.embedding(dc,self.col)
            if self.role:
                index=query[:,:,None,6].clamp_min(0)*self.roles+rolek[:,None,:]
                out=out+F.embedding(index,self.role_pair)
            valid=query[:,:,None,0].bool() & validkey[:,None,:] & (query[:,:,None,5]==key[:,None,:,5])
            return out.masked_fill(~valid[...,None],0).permute(0,3,1,2)
        if not self.q2c:return None
        out=(F.embedding(rowk.clamp_max(self.maxrow),self.absrow)
             +F.embedding(colk.clamp_max(self.maxcol),self.abscol)+F.embedding(rolek,self.absrole))
        valid=(~query[:,:,None,0].bool()) & validkey[:,None,:]
        return out[:,None,:,:].expand(-1,query.shape[1],-1,-1).masked_fill(~valid[...,None],0).permute(0,3,1,2)

    def attend(self,q,kseq,kmixed,v,mask,qmeta,kmeta):
        if not self._logged:
            logging.warning('[TDA] grouped-query SDPA; one softmax over all keys per query; c2c=%s role=%s q2c_shared=%s q2c_bias=%s Q=%d K=%d heads=%d query_chunk=%d max_bias_block_bytes=%d',
                            self.c2c,self.role,self.shared,self.q2c,q.shape[2],kseq.shape[2],self.heads,self.chunk,
                            self.heads*min(self.chunk,q.shape[2])*kseq.shape[2]*4)
            self._logged=True
        def block(qb,kb,vb,mb,qm,km,cell_queries):
            bias=self.bias(qm,km,cell_queries)
            if bias is None:
                return F.scaled_dot_product_attention(qb,kb,vb,attn_mask=mb,dropout_p=0.)
            additive=bias.to(qb.dtype).masked_fill(~mb,float('-inf'))
            context=(torch.backends.cuda.sdp_kernel(enable_flash=False,enable_math=True,enable_mem_efficient=False)
                     if qb.is_cuda else nullcontext())
            with context:
                return F.scaled_dot_product_attention(qb,kb,vb,attn_mask=additive,dropout_p=0.)
        batches=[]
        for b in range(q.shape[0]):
            output=torch.zeros_like(q[b:b+1])
            for cell_queries in (True,False):
                indices=torch.nonzero(qmeta[b,:,0].bool()==cell_queries,as_tuple=False).flatten()
                if not len(indices):continue
                key=kseq if cell_queries else kmixed
                for part in indices.split(self.chunk):
                    allowed=mask[b:b+1] if mask.shape[0]>1 else mask
                    values=(q[b:b+1].index_select(2,part),key[b:b+1],v[b:b+1],allowed.index_select(2,part),
                            qmeta[b:b+1].index_select(1,part),kmeta[b:b+1],cell_queries)
                    result=checkpoint(block,*values,use_reentrant=False) if self.training and torch.is_grad_enabled() else block(*values)
                    output=output.index_copy(2,part,result)
            batches.append(output)
        return torch.cat(batches,0)
