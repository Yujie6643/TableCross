"""TABBIE-style row/column cell encoder adapted to Llama (not pretrained TABBIE).

Original architecture: https://aclanthology.org/2021.naacl-main.270/
Llama cell-token mean pooling replaces the original frozen BERT CLS encoder.
The shared enhance interface only pools/broadcasts coordinates; no SSM is used.
"""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .table_ss2d import TableSS2D


class RowColumnBlock(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        def layer():
            return nn.TransformerEncoderLayer(width, heads, dim_feedforward=4*width,
                dropout=dropout, activation='gelu', batch_first=True,
                norm_first=False, layer_norm_eps=1e-12)
        self.row = layer()
        self.column = layer()

    def forward(self, cells, row_cls, col_cls):
        # Both branches read the SAME previous-layer grid.
        row = self.row(torch.cat([row_cls, cells], dim=1))
        col = self.column(torch.cat([col_cls, cells.transpose(0,1)], dim=1))
        return (row[:,1:] + col[:,1:].transpose(0,1)) * .5, row[:,:1], col[:,:1]


class TabbieCellEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width=getattr(config,'tabbie_width',768)
        heads=getattr(config,'tabbie_heads',12)
        depth=getattr(config,'tabbie_depth',12)
        positions=getattr(config,'tabbie_max_positions',4096)
        if min(width,heads,depth,positions)<1 or width % heads:
            raise ValueError('TABBIE dimensions must be positive; width divisible by heads')
        self.initial_alpha=getattr(config,'tabbie_residual_init',.001)
        self.alpha=nn.Parameter(torch.tensor(float(self.initial_alpha)))
        self.in_proj=nn.Linear(config.hidden_size,width,bias=False)
        self.out_proj=nn.Linear(width,config.hidden_size,bias=False)
        self.row_position=nn.Embedding(positions,width)
        self.col_position=nn.Embedding(positions,width)
        self.row_cls=nn.Parameter(torch.empty(1,1,width))
        self.col_cls=nn.Parameter(torch.empty(1,1,width))
        self.blocks=nn.ModuleList([RowColumnBlock(width,heads,getattr(config,'tabbie_dropout',.1))
                                  for _ in range(depth)])
        self.norm=nn.LayerNorm(width)
        self.checkpoint_layers=getattr(config,'tabbie_checkpoint',True)
        self.reset_nonstandard_parameters()

    def reset_nonstandard_parameters(self):
        # HF's Llama initializer does not initialize packed MHA parameters or LayerNorm.
        with torch.no_grad():
            self.alpha.fill_(self.initial_alpha)
            nn.init.normal_(self.row_cls,std=.02)
            nn.init.normal_(self.col_cls,std=.02)
            for module in self.modules():
                if isinstance(module,nn.MultiheadAttention):
                    nn.init.xavier_uniform_(module.in_proj_weight)
                    if module.in_proj_bias is not None:nn.init.zeros_(module.in_proj_bias)
                elif isinstance(module,nn.LayerNorm):
                    nn.init.ones_(module.weight);nn.init.zeros_(module.bias)

    def forward(self, grid):
        if grid.ndim!=3:raise ValueError('Expected a [rows, columns, hidden] cell grid')
        r,c,_=grid.shape
        if max(r,c)>self.row_position.num_embeddings:
            raise ValueError('Table exceeds tabbie_max_positions; raise its configured limit')
        cells=self.in_proj(grid)
        cells=cells+self.row_position(torch.arange(r,device=grid.device))[:,None]
        cells=cells+self.col_position(torch.arange(c,device=grid.device))[None,:]
        row_cls=self.row_cls.expand(r,-1,-1)
        col_cls=self.col_cls.expand(c,-1,-1)
        for block in self.blocks:
            if self.training and self.checkpoint_layers and torch.is_grad_enabled():
                cells,row_cls,col_cls=checkpoint(block,cells,row_cls,col_cls,use_reentrant=False)
            else:
                cells,row_cls,col_cls=block(cells,row_cls,col_cls)
        return self.out_proj(self.norm(cells))

    # Reuse coordinate pooling and residual broadcast, NOT SS2D's forward/scan.
    enhance = TableSS2D.enhance
