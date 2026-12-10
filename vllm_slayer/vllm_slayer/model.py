"""vLLM PagedAttention model implementation for Slayer1B (QK-norm, interleaved RoPE, value residual)."""
from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
try:
    from vllm.model_executor.layers.attention import Attention
except ImportError:
    from vllm.attention import Attention
from vllm.config import VllmConfig
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.model_loader.weight_utils import default_weight_loader


class SlayerMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, quant_config=None):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size, [intermediate_size, intermediate_size], bias=False, quant_config=quant_config
        )
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size, bias=False, quant_config=quant_config)
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class SlayerAttention(nn.Module):
    def __init__(self, config, layer_idx: int, cache_config=None, quant_config=None, prefix: str = ""):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.num_heads,
            self.num_kv_heads,
            bias=False,
            quant_config=quant_config,
        )
        self.o_proj = RowParallelLinear(self.q_size, self.hidden_size, bias=False, quant_config=quant_config)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps) if config.qk_norm else None
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters={"rope_type": "default", "rope_theta": config.rope_theta},
            is_neox_style=False,  # interleaved RoPE!
        )
        self.value_residual = bool(getattr(config, "value_residual", True))
        if self.value_residual and layer_idx > 0:
            self.vr_lambda = nn.Parameter(torch.zeros(1))
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        v0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.q_norm is not None:
            q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(-1, self.q_size)
            k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(-1, self.kv_size)
        q, k = self.rotary_emb(positions, q, k)
        if self.value_residual:
            if self.layer_idx == 0:
                v0 = v
            else:
                v = v + self.vr_lambda * v0
        attn_out = self.attn(q, k, v)
        output, _ = self.o_proj(attn_out)
        return output, v0


class SlayerDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int, cache_config=None, quant_config=None, prefix: str = ""):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = SlayerAttention(config, layer_idx, cache_config=cache_config, quant_config=quant_config, prefix=f"{prefix}.self_attn")
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SlayerMLP(config.hidden_size, config.intermediate_size, quant_config=quant_config)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, v0: torch.Tensor | None = None):
        h = self.input_layernorm(hidden_states)
        attn_out, v0 = self.self_attn(positions, h, v0=v0)
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, v0


class SlayerForCausalLM(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [SlayerDecoderLayer(config, i, cache_config=cache_config, quant_config=quant_config, prefix=f"{prefix}.layers.{i}") for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.logits_processor = LogitsProcessor(config.vocab_size)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        v0 = None
        for layer in self.layers:
            x, v0 = layer(positions, x, v0=v0)
        return self.norm(x)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.embed_tokens, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, loaded_weight in weights:
            if name == "lm_head.weight":
                continue  # tied to embed_tokens
            # Strip leading "model." from HF weight names
            key = name[6:] if name.startswith("model.") else name
            if ".mlp.gate_proj." in key:
                p = params_dict[key.replace(".mlp.gate_proj.", ".mlp.gate_up_proj.")]
                p.weight_loader(p, loaded_weight, 0)
                loaded.add(key.replace(".mlp.gate_proj.", ".mlp.gate_up_proj."))
                continue
            if ".mlp.up_proj." in key:
                p = params_dict[key.replace(".mlp.up_proj.", ".mlp.gate_up_proj.")]
                p.weight_loader(p, loaded_weight, 1)
                loaded.add(key.replace(".mlp.up_proj.", ".mlp.gate_up_proj."))
                continue
            # Attention weights live under self_attn.*
            for sub in ("qkv_proj.", "o_proj.", "q_norm.", "k_norm.", "vr_lambda"):
                if f".{sub}" in key and ".self_attn." not in key:
                    key = key.replace(f".{sub}", f".self_attn.{sub}")
            if key not in params_dict:
                continue
            param = params_dict[key]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)
            loaded.add(key)
        return loaded
