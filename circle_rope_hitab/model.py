"""Circle attention plus an opt-in official-style 2D-TPE branch."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import LlamaConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.llama.modeling_llama import LlamaPreTrainedModel, LlamaRMSNorm, LlamaMLP
from .geometry import rotary_cos_sin, apply_circle_rotary, validate_geometry, validate_header_geometry
from .tpe import TPEAttention
from .layer_schedule import BLOCK_MODES, ROPE_RUNS, TPE_RUNS, TPE_MODES, uses_circle


class CircleAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.dim = config.hidden_size // self.heads
        if config.hidden_size % self.heads or self.heads % self.kv_heads:
            raise ValueError('Invalid attention head dimensions')
        bias = getattr(config, 'attention_bias', False)
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.dim, bias=bias)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=bias)
        self.tda = None
        if getattr(config,'table_decomposed_attention',False):
            from .table_attention import TableAttention
            self.tda = TableAttention(config)
        self.spdr = None
        if getattr(config,'spdr_enabled',False) and getattr(config,'spdr_per_layer',True):
            from .spdr import SPDRBias
            self.spdr = SPDRBias(config)

    def forward(self, hidden, cos, sin, mask, past=None, use_cache=False, cell_metadata=None, spdr_plan=None):
        batch, length, _ = hidden.shape
        def project(layer, heads):
            return layer(hidden).view(batch, length, heads, self.dim).transpose(1, 2)
        q = project(self.q_proj, self.heads)
        k, v = project(self.k_proj, self.kv_heads), project(self.v_proj, self.kv_heads)
        raw_key = k
        q, k = apply_circle_rotary(q, k, cos, sin)
        if self.tda is not None:
            if cell_metadata is None or cell_metadata.shape[-1]!=8:
                raise ValueError('TDA requires explicit cell/role/reference metadata')
            mixed = self.tda.shared_keys(raw_key,k,cell_metadata)
            key_metadata = cell_metadata
            if past is not None:
                if len(past)!=4:
                    raise ValueError('TDA cache needs sequence K, V, metadata and shared K')
                k,v = torch.cat([past[0],k],2),torch.cat([past[1],v],2)
                key_metadata=torch.cat([past[2],cell_metadata],1)
                mixed=torch.cat([past[3],mixed],2)
            present=(k,v,key_metadata,mixed) if use_cache else None
            repeats=self.heads//self.kv_heads
            result=self.tda.attend(q,k.repeat_interleave(repeats,1),mixed.repeat_interleave(repeats,1),
                v.repeat_interleave(repeats,1),mask,cell_metadata,key_metadata)
            return self.o_proj(result.transpose(1,2).contiguous().view(batch,length,-1)),present
        if past is not None:
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        key_metadata = cell_metadata
        if self.spdr is not None:
            if cell_metadata is None:
                raise ValueError('SPDR attention received no cell metadata')
            if past is not None:
                if len(past) != 3:
                    raise ValueError('SPDR KV cache is missing key cell metadata')
                key_metadata = torch.cat([past[2], cell_metadata], dim=1)
        present = ((k,v,key_metadata) if self.spdr is not None else (k,v)) if use_cache else None
        repeats = self.heads // self.kv_heads
        k, v = k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)
        # SDPA selects a supported CUDA kernel; CPU is also supported.
        result = (self.spdr.attend(q,k,v,mask,cell_metadata,key_metadata,spdr_plan) if self.spdr is not None
                  else F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0))
        return self.o_proj(result.transpose(1, 2).contiguous().view(batch, length, -1)), present


class CircleDecoderLayer(nn.Module):
    def __init__(self, config, index=0):
        super().__init__()
        mode = getattr(config, 'AGE_mode', 'none')
        use_tpe = mode == 'grid_2d' or (mode == 'grid_2d_circle' and index % 2 == 1)
        if mode in TPE_RUNS:
            use_tpe = not uses_circle(mode, index)
        self.self_attn = TPEAttention(config) if use_tpe else CircleAttention(config)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.parallel_ss2d = None
        if getattr(config, 'prefix_lm_mode', 'none') in ('causal_ffn', 'rowcol_ffn') and index % 2 == 1:
            from .table_ss2d import MatchedCellFFN
            self.parallel_ss2d = MatchedCellFFN(config)
        if getattr(config, "ss2d_enabled", False) and getattr(config, "ss2d_injection", "embedding").startswith("attention_parallel"):
            from .table_ss2d import TableSS2D
            from .ss2d_layers import selected_layers
            if index in selected_layers(config.ss2d_injection, config.num_hidden_layers):
                self.parallel_ss2d = TableSS2D(config)

    def forward(self, hidden, cos, sin, mask, past=None, use_cache=False, cell_metadata=None, spdr_plan=None, ss2d_metadata=None):
        extra = dict(cell_metadata=cell_metadata,spdr_plan=spdr_plan) if cell_metadata is not None else {}
        normalized = self.input_layernorm(hidden)
        attn, present = self.self_attn(normalized, cos, sin, mask, past, use_cache, **extra)
        update = 0
        if self.parallel_ss2d is not None and past is None:
            if ss2d_metadata is None:
                raise ValueError('Parallel SS2D requires table metadata during prefill')
            update = self.parallel_ss2d.enhance(normalized, *ss2d_metadata, return_delta=True)
        hidden = hidden + attn + update
        return hidden + self.mlp(self.post_attention_layernorm(hidden)), present


class CircleBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList([CircleDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        if getattr(config,'spdr_enabled',False) and not getattr(config,'spdr_per_layer',True):
            from .spdr import SPDRBias
            self.spdr_shared = SPDRBias(config)
            for layer in self.layers:
                # Register once on backbone; avoid duplicate shared weights in safetensors.
                object.__setattr__(layer.self_attn,'spdr',self.spdr_shared)
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False


class CircleLlamaForCausalLM(LlamaPreTrainedModel):
    config_class = LlamaConfig
    _tied_weights_keys = ['lm_head.weight']
    _no_split_modules = ['CircleDecoderLayer']

    def __init__(self, config):
        super().__init__(config)
        validate_geometry(getattr(config, 'circle_beta', 0.5), getattr(config, 'circle_radius', 32.0),
                          getattr(config, 'circle_token_step', 0.01))
        validate_header_geometry(getattr(config, 'circle_header_rho', None),
                                 getattr(config, 'circle_header_height', 16.0))
        config.circle_rope_version = getattr(config, 'circle_rope_version', 1)
        if getattr(config, 'AGE_mode', 'none') in TPE_MODES:
            config.tpe_implementation = 'upstream_token_order_v1'
        if getattr(config, 'AGE_mode', 'none') not in ('none', 'strategy_4', 'original', *TPE_MODES, *ROPE_RUNS, *BLOCK_MODES):
            raise ValueError('Unsupported AGE_mode')
        from .spherical import enabled, validate
        self.spherical = enabled(config)
        self.spherical_sections = validate(config, config.hidden_size // config.num_attention_heads) if self.spherical else None
        if self.spherical:
            config.circle_spherical_effective_axis_sections = self.spherical_sections
            config.position_encoding_type = 'spherical_table_rope'
        config.table_read_mode = getattr(config,'tda_serialization','row') if getattr(config,'circle_table_layout','')=='sequence' else 'row'
        self.table_mrope_enabled = getattr(config,'table_mrope_enabled',False)
        if self.table_mrope_enabled:
            from .table_mrope import validate as validate_mrope
            validate_mrope(config)
            config.position_encoding_type='table_mrope'
            config.table_mrope_axis_order=['cell_token','row','column']
        self.tda_enabled = getattr(config,'table_decomposed_attention',False)
        if self.tda_enabled:
            from .table_attention import validate as validate_tda
            validate_tda(config)
            config.position_encoding_type = 'table_decomposed_attention'
        self.spdr_enabled = getattr(config,'spdr_enabled',False)
        if self.spdr_enabled:
            from .spdr import validate as validate_spdr
            validate_spdr(config)
            config.position_encoding_type = 'spdr'
        if getattr(config,'tabbie_enabled',False):
            if getattr(config,'ss2d_injection','embedding') != 'embedding':
                raise ValueError('TABBIE-style supports input embedding fusion only')
            config.ss2d_enabled=True  # structured metadata compatibility flag
            config.table_encoder_type='tabbie_style'
        from .table_prefix_lm import validate as validate_prefix
        self.prefix_lm_mode = validate_prefix(config)
        self.matched_ffn = self.prefix_lm_mode in ('causal_ffn', 'rowcol_ffn')
        self.ss2d_enabled=getattr(config,'ss2d_enabled',False)
        if self.ss2d_enabled:
            from .table_ss2d import TableSS2D
            if not getattr(config,"ss2d_injection","embedding").startswith("attention_parallel"):
                if getattr(config,'tabbie_enabled',False):
                    from .table_tabbie import TabbieCellEncoder
                    self.table_ss2d=TabbieCellEncoder(config)
                else:
                    self.table_ss2d=TableSS2D(config)
            from .ss2d_layers import selected_layers
            self.ss2d_injection = getattr(config,'ss2d_injection','embedding')
            self.ss2d_layer_indices = selected_layers(self.ss2d_injection,config.num_hidden_layers)
            import logging
            logging.warning('[%s injection] schedule=%s layers(1-based)=%s shared_module=%s',
                            'TABBIE-style' if getattr(config,'tabbie_enabled',False) else 'SS2D', self.ss2d_injection,[i+1 for i in self.ss2d_layer_indices], not self.ss2d_injection.startswith("attention_parallel"))
        self.model = CircleBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module):
        from .spdr import SPDRBias
        from .table_attention import TableAttention
        from .table_ss2d import SelectiveDirection, TableSS2D
        from .table_tabbie import TabbieCellEncoder
        if isinstance(module,TabbieCellEncoder):
            module.reset_nonstandard_parameters()
        elif isinstance(module,SelectiveDirection):
            module.reset_scan_parameters()
        elif isinstance(module,TableSS2D):
            # Llama's initializer does not cover nn.LayerNorm/Conv2d. Explicitly
            # initialize these when loading an original checkpoint with no SS2D.
            with torch.no_grad():
                module.alpha.fill_(module.initial_alpha)
                module.norm.weight.fill_(1.)
                module.norm.bias.zero_()
                if module.conv is not None:module.conv.reset_parameters()
        elif isinstance(module, (SPDRBias,TableAttention)):
            module.reset_parameters()
        else:
            super()._init_weights(module)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        # Older Transformers only recognize their own LlamaModel type in the
        # inherited hook. Explicitly enable our independent backbone as well.
        self.model.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.model.gradient_checkpointing = False

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, labels=None,
                past_key_values=None, inputs_embeds=None, use_cache=None,
                output_attentions=False, output_hidden_states=False, return_dict=None,
                table_mask=None, row_ids=None, col_ids=None, num_rows=None, num_cols=None,
                cell_valid=None, cell_id=None, row_id=None, col_id=None, cell_order_id=None, table_id=None,
                role_id=None, table_start_position=None, ss2d_rows=None, ss2d_cols=None, **kwargs):
        if output_attentions:
            raise ValueError('SDPA attention weights are not materialized')
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError('Supply exactly one of input_ids and inputs_embeds')
        hidden = self.model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        batch, length, _ = hidden.shape
        past_length = past_key_values[0][0].shape[2] if past_key_values else 0
        if position_ids is None:
            raise ValueError('Explicit float XYZ position_ids are required; use the CircleRoPE data encoder')
        grid_mode = getattr(self.config, 'AGE_mode', 'none') in TPE_MODES
        residual = getattr(self.config, 'circle_table_layout', 'body_ring') == 'residual_ring'
        effective_mode = getattr(self, 'evaluation_rope_mode', None) or getattr(self.config, 'AGE_mode', 'none')
        if self.prefix_lm_mode != 'none' and effective_mode != 'original':
            raise ValueError('Prefix-LM baseline requires original RoPE at inference')
        if self.table_mrope_enabled and effective_mode!='original':
            raise ValueError('Cannot override Table M-RoPE with another evaluation mode')
        if self.matched_ffn and not past_key_values:
            if cell_valid is None or (labels is not None and (cell_valid.bool() & labels.ne(-100).long().cumsum(-1).gt(0)).any()):
                raise ValueError('Matched cell FFN requires table metadata before answer tokens')
        if self.ss2d_enabled:
            if effective_mode!='original':raise ValueError('SS2D requires original RoPE at inference')
            if not past_key_values:
                if labels is not None and cell_valid is not None and (cell_valid.bool() & labels.ne(-100)).any():
                    raise ValueError('SS2D refuses supervised cell tokens: target leakage risk')
                if self.ss2d_injection == 'embedding':
                    hidden=self.table_ss2d.enhance(hidden,cell_valid,row_id,col_id,ss2d_rows,ss2d_cols,attention_mask)
            elif cell_valid is not None and cell_valid.any():
                raise ValueError('SS2D requires the complete table in the initial prefill')
        cell_metadata = None
        spdr_plan = None
        if self.spdr_enabled:
            if effective_mode != 'original':
                raise ValueError('SPDR inference cannot override original RoPE with a geometric mode')
            from .spdr import pack_metadata
            cell_metadata = pack_metadata((cell_valid,cell_id,row_id,col_id,cell_order_id,table_id),
                                          (batch,length),hidden.device,attention_mask)
            if self.training or cell_metadata[...,0].bool().any():
                from .spdr import prepare_bias_plan
                if past_key_values and len(past_key_values[0]) != 3:
                    raise ValueError('SPDR KV cache is missing key cell metadata')
                key_metadata = torch.cat([past_key_values[0][2],cell_metadata],1) if past_key_values else cell_metadata
                spdr_plan = prepare_bias_plan(cell_metadata,key_metadata)
        if self.tda_enabled:
            if effective_mode != 'original':
                raise ValueError('TDA requires original global RoPE')
            from .spdr import pack_metadata
            from .table_attention import pack_roles
            cell_metadata=pack_metadata((cell_valid,cell_id,row_id,col_id,cell_order_id,table_id),
                                        (batch,length),hidden.device,attention_mask)
            cell_metadata=pack_roles(cell_metadata,role_id,table_start_position,self.config)
        if position_ids.shape != (batch, length, 4 if (residual or self.spherical) else 5 if grid_mode else 3):
            raise ValueError('position_ids must align with input; grid modes require [circle XYZ, row, column]')
        if self.spherical and table_mask is not None:
            if any(x is None for x in (row_ids, col_ids, num_rows, num_cols)):
                raise ValueError('ST-RoPE table metadata is incomplete')
            if any(x.shape != (batch, length) for x in (table_mask, row_ids, col_ids)):
                raise ValueError('ST-RoPE table metadata must align with input_ids')
            invalid = (row_ids < 0) | (col_ids < 0) | (row_ids >= num_rows[:, None]) | (col_ids >= num_cols[:, None])
            if (table_mask & invalid).any():
                raise ValueError('ST-RoPE row/column metadata outside table bounds')
        scaling = self.config.rope_scaling or {}
        llama3 = scaling.get('rope_type', scaling.get('type')) == 'llama3'
        if llama3 and effective_mode != 'original':
            raise ValueError('Llama3 RoPE currently requires AGE_mode=original')
        if scaling and not llama3 and scaling.get('type', scaling.get('rope_type')) != 'linear':
            raise ValueError('Supported RoPE scaling: linear, or llama3 with original attention')
        xyz = position_ids[..., :3].to(hidden.device)
        if self.spherical:
            xyz = position_ids.to(hidden.device).float()
        if residual:
            alpha = getattr(self.config, 'circle_structure_current_alpha', self.config.circle_structure_alpha)
            xyz = position_ids[..., :1].to(hidden.device).float() + alpha * position_ids[..., 1:4].to(hidden.device).float()
        cos, sin = rotary_cos_sin(xyz, self.config.hidden_size // self.config.num_attention_heads,
                                 self.config.rope_theta, scaling.get('factor', 1.0), self.spherical_sections)
        total = past_length + length
        original_cos, original_sin = cos, sin
        if effective_mode in ('strategy_4', 'original', *ROPE_RUNS, *BLOCK_MODES):
            if attention_mask is None:
                original_ids = torch.arange(past_length, total, device=hidden.device)[None, :].expand(batch, -1)
            else:
                original_ids = attention_mask.to(hidden.device).long().cumsum(-1) - 1
                original_ids = original_ids.masked_fill(~attention_mask.to(hidden.device).bool(), 0)[:, -length:]
            original_xyz = original_ids[..., None].expand(-1, -1, 3)
            original_cos, original_sin = rotary_cos_sin(original_xyz,
                self.config.hidden_size // self.config.num_attention_heads,
                self.config.rope_theta, scaling.get('factor', 1.0))
        if llama3:
            from .llama32_context import llama3_rotary
            original_cos, original_sin = llama3_rotary(self.config, original_ids)
        if self.table_mrope_enabled:
            from .table_mrope import rotary as table_rotary
            original_cos, original_sin = table_rotary(self.config, xyz)
        if effective_mode == 'original':
            cos, sin = original_cos, original_sin
        if grid_mode and effective_mode in TPE_MODES:
            phases = [rotary_cos_sin(position_ids[..., axis:axis+1].expand(-1,-1,3).to(hidden.device),
                self.config.hidden_size // self.config.num_attention_heads,
                self.config.rope_theta, scaling.get('factor', 1.0)) for axis in (3, 4)]
            grid_cos, grid_sin = tuple(p[0] for p in phases), tuple(p[1] for p in phases)
            original_cos, original_sin = grid_cos, grid_sin
            if self.config.AGE_mode == 'grid_2d':
                cos, sin = grid_cos, grid_sin
        allowed = torch.arange(total, device=hidden.device)[None, :] <= (
            past_length + torch.arange(length, device=hidden.device)[:, None])
        mask = allowed[None, None, :, :]
        if self.prefix_lm_mode not in ('none', 'causal_ffn'):
            from .table_prefix_lm import table_mask
            mask = table_mask(mask, "rowcol" if self.matched_ffn else self.prefix_lm_mode, cell_valid, row_id, col_id,
                              table_id, batch, length, past_length, labels)
        if attention_mask is not None:
            if attention_mask.shape != (batch, total):
                raise ValueError('attention_mask must cover cached and current tokens')
            mask = mask & attention_mask[:, None, None, :].to(device=hidden.device, dtype=torch.bool)
        # Torch 2.1 SDPA can return NaN for fully masked left-padding queries.
        # Give only those unused query rows one finite entry. Real queries still
        # cannot attend to padded keys; padding never becomes visible to text.
        mask = mask | (~mask.any(dim=-1, keepdim=True) &
                       (torch.arange(total, device=hidden.device) == 0)[None, None, None, :])
        use_cache = self.config.use_cache if use_cache is None else use_cache
        checkpointing = self.model.gradient_checkpointing and self.training
        if checkpointing:
            use_cache = False
        cache, states = [], []
        for index, layer in enumerate(self.model.layers):
            if self.ss2d_enabled and not self.ss2d_injection.startswith("attention_parallel") and index in self.ss2d_layer_indices and not past_key_values:
                enhance_args=(hidden,cell_valid,row_id,col_id,ss2d_rows,ss2d_cols,attention_mask)
                if checkpointing:
                    hidden=checkpoint(self.table_ss2d.enhance,*enhance_args,use_reentrant=False)
                else:
                    hidden=self.table_ss2d.enhance(*enhance_args)
            # Retain each layer's coordinate system during cached decoding too.
            # Switching cached original-RoPE keys to circle queries is inconsistent.
            layer_cos, layer_sin = (cos, sin) if index % 2 == 0 else (original_cos, original_sin)
            if getattr(self.config, 'AGE_mode', 'none') in (*ROPE_RUNS, *BLOCK_MODES):
                layer_cos, layer_sin = (cos, sin) if uses_circle(self.config.AGE_mode, index, self.config.num_hidden_layers) else (original_cos, original_sin)
            if effective_mode in TPE_MODES:
                layer_cos, layer_sin = (grid_cos, grid_sin) if isinstance(layer.self_attn, TPEAttention) else (cos, sin)
            if effective_mode == 'original':
                layer_cos, layer_sin = original_cos, original_sin
            elif effective_mode == 'none':
                layer_cos, layer_sin = cos, sin
            layer_mask = mask
            if isinstance(layer.self_attn, TPEAttention) and effective_mode in TPE_MODES:
                valid = torch.ones(batch, total, device=hidden.device, dtype=torch.bool) if attention_mask is None else attention_mask.to(hidden.device).bool()
                layer_mask = (position_ids[..., 3:].to(hidden.device), valid)
            if output_hidden_states:
                states.append(hidden)
            past = past_key_values[index] if past_key_values else None
            parallel_metadata = (cell_valid,row_id,col_id,ss2d_rows,ss2d_cols,attention_mask) if self.matched_ffn or (self.ss2d_enabled and self.ss2d_injection.startswith("attention_parallel")) else None
            if checkpointing:
                hidden, present = checkpoint(layer, hidden, layer_cos, layer_sin, layer_mask, past, False, cell_metadata, spdr_plan, parallel_metadata, use_reentrant=False)
            else:
                hidden, present = layer(hidden, layer_cos, layer_sin, layer_mask, past, use_cache, cell_metadata, spdr_plan, parallel_metadata)
            if use_cache:
                cache.append(present)
        hidden = self.model.norm(hidden)
        if output_hidden_states:
            states.append(hidden)
        logits = self.lm_head(hidden).float()
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].contiguous().view(-1, self.config.vocab_size),
                                   labels[:, 1:].contiguous().reshape(-1).to(logits.device), ignore_index=-100)
        result = CausalLMOutputWithPast(loss=loss, logits=logits,
                                       past_key_values=tuple(cache) if use_cache else None,
                                       hidden_states=tuple(states) if output_hidden_states else None)
        return result if (self.config.use_return_dict if return_dict is None else return_dict) else result.to_tuple()

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None,
                                      position_ids=None, **kwargs):
        if position_ids is None:
            raise ValueError('Generation needs encoded prompt XYZ position_ids')
        # HF keeps the original prompt coordinates in model_kwargs. Extend only
        # generated answer tokens on the normal; cached keys are never rerotated.
        extra = input_ids.shape[1] - position_ids.shape[1]
        if self.table_mrope_enabled and attention_mask is not None and past_key_values is None:
            if not attention_mask[:,-1].bool().all():
                raise ValueError('Table M-RoPE generation requires left padding')
        if self.spherical and attention_mask is not None and past_key_values is None:
            if not attention_mask[:, -1].bool().all():
                raise ValueError('ST-RoPE generation requires left padding (right padding is supported for training/forward only)')
        if self.spherical and extra > 0:
            # Count valid serialized tokens, never inspect spherical extrema.
            scale = getattr(self.config, 'circle_spherical_text_scale', 1.0)
            if attention_mask is None:
                logical = torch.arange(position_ids.shape[1], input_ids.shape[1], device=position_ids.device)[None].expand(input_ids.shape[0], -1)
            else:
                logical = (attention_mask.to(position_ids.device).long().cumsum(-1) - 1)[:, -extra:]
            generated = (logical.float() * scale)[..., None].expand(-1, -1, 4)
            position_ids = torch.cat([position_ids, generated], dim=1)
        elif extra > 0:
            if attention_mask is None:
                last = position_ids[:, -1:, :]
            else:
                prompt_mask = attention_mask[:, :position_ids.shape[1]].bool()
                indices = torch.arange(position_ids.shape[1], device=position_ids.device)[None, :]
                last_index = indices.masked_fill(~prompt_mask, -1).max(dim=1).values
                last = position_ids[torch.arange(input_ids.shape[0], device=position_ids.device), last_index][:, None, :]
            delta = torch.arange(1, extra + 1, device=position_ids.device)[None, :, None]
            if self.table_mrope_enabled:
                coordinates = position_ids
                if attention_mask is not None:
                    coordinates = coordinates.masked_fill(~attention_mask[:, :position_ids.shape[1], None].bool(), -1)
                last = coordinates.amax(dim=(1,2))[:,None,None]
                position_ids = torch.cat([position_ids,(last+delta).expand(-1,-1,3)],dim=1)
            elif getattr(self.config, 'circle_table_layout', 'body_ring') == 'residual_ring':
                generated = torch.zeros(input_ids.shape[0], extra, 4, device=position_ids.device, dtype=position_ids.dtype)
                generated[..., :1] = last[..., :1] + delta
                position_ids = torch.cat([position_ids, generated], dim=1)
            else:
                position_ids = torch.cat([position_ids, last + delta], dim=1)
        spdr_fields = {}
        if self.spdr_enabled or self.tda_enabled or self.ss2d_enabled or self.prefix_lm_mode != 'none':
            from .spdr import FIELDS
            if self.tda_enabled:
                from .table_attention import EXTRA_FIELDS
                FIELDS=FIELDS+EXTRA_FIELDS
            if attention_mask is not None and not attention_mask[:,-1].bool().all() and past_key_values is None:
                raise ValueError('Structured attention generation requires left padding')
            for field in FIELDS:
                value = kwargs.get(field)
                if value is None:
                    raise ValueError(f'SPDR generation needs {field}')
                missing = input_ids.shape[1] - value.shape[1]
                if missing < 0:
                    raise ValueError('SPDR generation metadata longer than input')
                if missing:
                    padding = torch.full((value.shape[0],missing),False if field=='cell_valid' else -1,
                                         dtype=value.dtype,device=value.device)
                    value = torch.cat([value,padding],1)
                start = past_key_values[0][0].shape[2] if past_key_values else 0
                spdr_fields[field] = value[:,start:]
        if self.ss2d_enabled or self.matched_ffn:
            for field in ('ss2d_rows','ss2d_cols'):
                spdr_fields[field]=kwargs.get(field)
        if past_key_values:
            start = past_key_values[0][0].shape[2]
            input_ids, position_ids = input_ids[:, start:], position_ids[:, start:]
        return dict(input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask,
                    past_key_values=past_key_values, use_cache=kwargs.get('use_cache', True), **spdr_fields)

    @staticmethod
    def _reorder_cache(past_key_values, beam_idx):
        return tuple(tuple(state.index_select(0, beam_idx.to(state.device)) for state in layer)
                     for layer in past_key_values)
