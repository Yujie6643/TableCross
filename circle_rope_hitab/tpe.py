"""2D-TPE row/column token-order attention, adapted to PyTorch SDPA.

Reference: JinaLeejnl/2D-TPE, TPE-Llama/modeling_llama.py,
LlamaFlashAttention2Ours. Full-head RoPE per order, two causal streams,
and the original per-token/per-head gated fusion. No auxiliary router loss.
"""
import torch
from torch import nn
from torch.nn import functional as F
from transformers.activations import ACT2FN
from .geometry import apply_circle_rotary


def table_token_orders(encoded, start):
    """Return row/column traversal ranks in the unchanged raster token stream."""
    columns = {}
    count = start
    for j in range(len(encoded[0])):
        for i in range(len(encoded)):
            tokens = encoded[i][j]
            columns[i, j] = list(range(count, count + len(tokens)))
            count += len(tokens)
    result = []
    count = start
    for i, row in enumerate(encoded):
        for j, tokens in enumerate(row):
            result.extend([[count + k, col] for k, col in enumerate(columns[i, j])])
            count += len(tokens)
    return result


class TPEAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads, self.kv_heads = config.num_attention_heads, config.num_key_value_heads
        self.dim = config.hidden_size // self.heads
        bias = getattr(config, 'attention_bias', False)
        self.q_proj = nn.Linear(config.hidden_size, self.heads*self.dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads*self.dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads*self.dim, bias=bias)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=bias)
        self.gate_1 = nn.Linear(self.dim, 4*self.dim)
        self.gate_2 = nn.Linear(self.dim, 4*self.dim)
        self.gate_3 = nn.Linear(4*self.dim, 2)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden, cos, sin, mask, past=None, use_cache=False):
        if isinstance(cos, torch.Tensor):
            # Evaluation-only all-1D/all-Circle ablation uses trained projections,
            # bypasses gates and keeps a standard (K,V) cache in every layer.
            from .model import CircleAttention
            return CircleAttention.forward(self, hidden, cos, sin, mask, past, use_cache)
        batch, length, _ = hidden.shape
        orders, key_valid = mask
        def project(layer, heads):
            return layer(hidden).view(batch, length, heads, self.dim).transpose(1, 2)
        q, k = project(self.q_proj, self.heads), project(self.k_proj, self.kv_heads)
        v = project(self.v_proj, self.kv_heads)
        qx, kx = apply_circle_rotary(q, k, cos[0], sin[0])
        qy, ky = apply_circle_rotary(q, k, cos[1], sin[1])
        key_orders = orders
        if past is not None:
            kx, ky, v = [torch.cat([old, new], dim=2) for old, new in zip(past[:3], (kx, ky, v))]
            key_orders = torch.cat([past[3], orders], dim=1)
        present = (kx, ky, v, key_orders) if use_cache else None
        repeats = self.heads // self.kv_heads
        values = v.repeat_interleave(repeats, dim=1)
        outputs = []
        for axis, query, keys in ((0, qx, kx), (1, qy, ky)):
            # Equivalent to sort -> causal attention -> inverse permutation.
            allowed = key_orders[:, None, :, axis] <= orders[:, :, None, axis]
            allowed = allowed[:, None] & key_valid[:, None, None, :]
            allowed = allowed | (~allowed.any(-1, keepdim=True) &
                (torch.arange(keys.shape[2], device=hidden.device) == 0)[None,None,None,:])
            outputs.append(F.scaled_dot_product_attention(query, keys.repeat_interleave(repeats, dim=1),
                                                           values, attn_mask=allowed, dropout_p=0.0))
        router_input = hidden.view(batch, length, self.heads, self.dim)
        weights = self.gate_3(self.act_fn(self.gate_1(router_input))*self.gate_2(router_input))
        weights = weights.float().softmax(-1).to(hidden.dtype).permute(0,2,1,3)
        fused = outputs[0]*weights[...,0,None] + outputs[1]*weights[...,1,None]
        return self.o_proj(fused.transpose(1,2).reshape(batch,length,-1)), present
