"""Register SlayerForCausalLM as an out-of-tree vLLM model plugin."""
from __future__ import annotations


def register():
    from vllm import ModelRegistry

    if "SlayerForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model("SlayerForCausalLM", "vllm_slayer.model:SlayerForCausalLM")
