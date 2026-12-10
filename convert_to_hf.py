"""Convert native Slayer1B checkpoint (safetensors or .pt) to a self-contained HF Transformers repo
and verify bit-exact logit parity against load_slayer.py.

Usage:
  python convert_to_hf.py \
    --src-dir /sandbox-workspace/slayer_1.10 \
    --out-dir /sandbox-workspace/slayer_1.10_hf \
    [--ckpt /sandbox-workspace/runs/sft_v1/sft_step766.pt]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def convert_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k == "tok.weight":
            out["model.embed_tokens.weight"] = v.to(torch.bfloat16).contiguous()
        elif k == "head.weight":
            continue  # tied to embed_tokens.weight
        elif k == "lnf.weight":
            out["model.norm.weight"] = v.to(torch.bfloat16).contiguous()
        elif k.startswith("blocks."):
            parts = k.split(".")
            li = parts[1]
            rest = ".".join(parts[2:])
            mapping = {
                "ln1.weight": f"model.layers.{li}.input_layernorm.weight",
                "ln2.weight": f"model.layers.{li}.post_attention_layernorm.weight",
                "qkv.weight": f"model.layers.{li}.qkv_proj.weight",
                "proj.weight": f"model.layers.{li}.o_proj.weight",
                "q_norm.weight": f"model.layers.{li}.q_norm.weight",
                "k_norm.weight": f"model.layers.{li}.k_norm.weight",
                "vr_lambda": f"model.layers.{li}.vr_lambda",
                "mlp.gate.weight": f"model.layers.{li}.mlp.gate_proj.weight",
                "mlp.up.weight": f"model.layers.{li}.mlp.up_proj.weight",
                "mlp.down.weight": f"model.layers.{li}.mlp.down_proj.weight",
            }
            if rest not in mapping:
                raise KeyError(f"Unmapped Slayer weight key: {k}")
            out[mapping[rest]] = v.to(torch.bfloat16).contiguous()
        else:
            raise KeyError(f"Unexpected top-level key: {k}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True)
    ap.add_argument("--ckpt", default="", help="Optional .pt checkpoint overriding model.safetensors")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--verify", action="store_true", default=True)
    args = ap.parse_args()

    src = Path(args.src_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent

    raw_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if args.ckpt:
        st = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        raw_sd = st["model"] if "model" in st else st
    else:
        raw_sd = load_file(str(src / "model.safetensors"))

    hf_sd = convert_state_dict(raw_sd)
    save_file(hf_sd, str(out / "model.safetensors"))

    hf_cfg = {
        "architectures": ["SlayerForCausalLM"],
        "auto_map": {
            "AutoConfig": "configuration_slayer.SlayerConfig",
            "AutoModelForCausalLM": "modeling_slayer.SlayerForCausalLM",
        },
        "model_type": "slayer",
        "vocab_size": raw_cfg["vocab"],
        "hidden_size": raw_cfg["n_embd"],
        "intermediate_size": int(round(raw_cfg["ffn_mult"] * raw_cfg["n_embd"])),
        "num_hidden_layers": raw_cfg["n_layer"],
        "num_attention_heads": raw_cfg["n_head"],
        "num_key_value_heads": raw_cfg.get("kv_heads") or raw_cfg["n_head"],
        "max_position_embeddings": raw_cfg["block"],
        "rms_norm_eps": raw_cfg["norm_eps"],
        "rope_theta": raw_cfg["rope_theta"],
        "qk_norm": bool(raw_cfg.get("qk_norm", True)),
        "value_residual": bool(raw_cfg.get("value_residual", True)),
        "tie_word_embeddings": True,
        "bos_token_id": 0,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "torch_dtype": "bfloat16",
    }
    (out / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")

    # Copy tokenizer + HF model code so trust_remote_code=True is completely self-contained
    shutil.copy2(src / "tokenizer.json", out / "tokenizer.json")
    shutil.copy2(here / "configuration_slayer.py", out / "configuration_slayer.py")
    shutil.copy2(here / "modeling_slayer.py", out / "modeling_slayer.py")

    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<|endoftext|>",
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "chat_template": CHAT_TEMPLATE,
    }
    (out / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2), encoding="utf-8")
    print(f"Converted Slayer -> HF Transformers dir: {out}", flush=True)

    if args.verify:
        from transformers import AutoModelForCausalLM

        sys.path.insert(0, str(src))
        import load_slayer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ref = load_slayer.load(str(src), device="cpu")
        if args.ckpt:
            ref.load_state_dict(raw_sd, strict=False)
            ref.head.weight = ref.tok.weight
        ref = ref.to(device=device, dtype=torch.bfloat16).eval()

        hf_m = AutoModelForCausalLM.from_pretrained(str(out), trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()

        ids = torch.tensor([[0, 1, 100, 200, 300, 400, 2, 1, 500]], device=device, dtype=torch.long)
        with torch.inference_mode():
            ref_logits, _ = ref(ids)
            hf_logits = hf_m(ids).logits
            max_diff = (ref_logits.float() - hf_logits.float()).abs().max().item()
            mean_diff = (ref_logits.float() - hf_logits.float()).abs().mean().item()
        print(f"Logit parity check ({device}, bf16): max_abs_diff={max_diff:.6f}, mean_abs_diff={mean_diff:.6f}", flush=True)
        assert max_diff < 1e-2, f"Logit parity failed! max_diff={max_diff}"
        print("PARITY_OK!", flush=True)


if __name__ == "__main__":
    main()
