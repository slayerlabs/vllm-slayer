"""Hugging Face PretrainedConfig for Slayer1B (SwiGLU, RMSNorm, QK-norm, interleaved RoPE, value residual)."""
from __future__ import annotations

from transformers import PretrainedConfig


class SlayerConfig(PretrainedConfig):
    model_type = "slayer"

    def __init__(
        self,
        vocab_size: int = 32768,
        hidden_size: int = 2048,
        intermediate_size: int = 5462,
        num_hidden_layers: int = 20,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 16,
        max_position_embeddings: int = 4096,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 500000.0,
        qk_norm: bool = True,
        value_residual: bool = True,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 0,
        eos_token_id: int = 2,
        pad_token_id: int = 0,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.qk_norm = qk_norm
        self.value_residual = value_residual
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
