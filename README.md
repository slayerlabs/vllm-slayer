# vllm-slayer

An out-of-tree vLLM plugin for Slayer1B. The repository includes a converter for native Slayer checkpoints and the Hugging Face model and configuration classes it uses.

## Run on a GPU

In an environment with vLLM 0.35.0 installed, run these commands from the repository root. Supply the native model directory containing the weights, config, and tokenizer.

```sh
python -m pip install ./vllm_slayer
python convert_to_hf.py --src-dir /path/to/slayer_1.10 --out-dir /path/to/slayer_hf
```

To convert a fine-tuned checkpoint, add `--ckpt /path/to/sft_step300.pt` to the conversion command.

```python
from vllm import LLM, SamplingParams

model = LLM(
    model="/path/to/slayer_hf",
    trust_remote_code=True,
    enforce_eager=True,
    max_model_len=512,
)
output = model.generate(["The capital of Poland is"], SamplingParams(temperature=0, max_tokens=8))
print(output[0].outputs[0].text)
```

## Verification

On one A100 with vLLM 0.35.0 and Slayer1B-1.10 Instruct, the example prompt produced the same eight-token greedy continuation as the native runner. This check covered eager generation with the converted starting weights.
