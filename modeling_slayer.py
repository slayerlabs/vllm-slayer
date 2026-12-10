"""Bit-exact Hugging Face PreTrainedModel port of Slayer1B (train_gpt_ref_r23.py).

Supports:
  - AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)
  - DynamicCache / past_key_values for fast HF .generate()
  - Exact QK-norm, interleaved RoPE, value residual (v = v + vr_lambda * v0), SwiGLU, tied embeddings
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_slayer import SlayerConfig


class SlayerRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


def apply_interleaved_rope(x: torch.Tensor, position_ids: torch.Tensor, theta: float) -> torch.Tensor:
    """Interleaved RoPE on x: [B, H, T, D], position_ids: [B, T]."""
    dim = x.shape[-1]
    freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim))
    ang = position_ids.float().unsqueeze(-1) * freq  # [B, T, D/2]
    cos = ang.cos().to(x.dtype).unsqueeze(1)  # [B, 1, T, D/2]
    sin = ang.sin().to(x.dtype).unsqueeze(1)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class SlayerSwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SlayerDecoderLayer(nn.Module):
    def __init__(self, config: SlayerConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.rope_theta = config.rope_theta
        self.qk_norm = config.qk_norm
        self.value_residual = config.value_residual

        self.input_layernorm = SlayerRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.qkv_proj = nn.Linear(config.hidden_size, config.hidden_size + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        if config.qk_norm:
            self.q_norm = SlayerRMSNorm(self.head_dim, config.rms_norm_eps)
            self.k_norm = SlayerRMSNorm(self.head_dim, config.rms_norm_eps)
        if config.value_residual and layer_idx > 0:
            self.vr_lambda = nn.Parameter(torch.zeros(1))
        self.post_attention_layernorm = SlayerRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = SlayerSwiGLU(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        v0: torch.Tensor | None = None,
        past_key_value: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T, D = hidden_states.shape
        h = self.input_layernorm(hidden_states)
        q, k, v = self.qkv_proj(h).split([self.hidden_size, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_interleaved_rope(q, position_ids, self.rope_theta)
        k = apply_interleaved_rope(k, position_ids, self.rope_theta)

        if self.value_residual:
            if self.layer_idx == 0:
                v0 = v
            else:
                v = v + self.vr_lambda * v0

        if past_key_value is not None:
            k, v = past_key_value.update(k, v, self.layer_idx)

        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k_attn = k.repeat_interleave(rep, dim=1)
            v_attn = v.repeat_interleave(rep, dim=1)
        else:
            k_attn, v_attn = k, v

        is_causal = (attention_mask is None) and (T > 1)
        y = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attention_mask, is_causal=is_causal)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        hidden_states = hidden_states + self.o_proj(y)
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, v0


class SlayerModel(PreTrainedModel):
    config_class = SlayerConfig

    def __init__(self, config: SlayerConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([SlayerDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = SlayerRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = None,
    ):
        B, T = input_ids.shape
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        if position_ids is None:
            position_ids = torch.arange(past_len, past_len + T, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(B, -1)

        sdpa_mask = None
        if attention_mask is not None and attention_mask.ndim == 2:
            # Build causal + padding mask for SDPA
            total_k = past_len + T
            if T > 1:
                q_pos = torch.arange(past_len, past_len + T, device=input_ids.device).view(1, 1, T, 1)
                k_pos = torch.arange(total_k, device=input_ids.device).view(1, 1, 1, total_k)
                causal = k_pos <= q_pos
                pad_m = attention_mask[:, :total_k].bool().view(B, 1, 1, total_k)
                sdpa_mask = causal & pad_m
            else:
                sdpa_mask = attention_mask[:, :total_k].bool().view(B, 1, 1, total_k)

        x = self.embed_tokens(input_ids)
        v0 = None
        for layer in self.layers:
            x, v0 = layer(x, position_ids=position_ids, v0=v0, past_key_value=past_key_values, attention_mask=sdpa_mask)
        x = self.norm(x)
        return x, past_key_values


class SlayerForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = SlayerConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: SlayerConfig):
        super().__init__(config)
        self.model = SlayerModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        hidden, past_kv = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=past_kv)
