# 4-bit QLoRA Inference

> Load and run inference on large language models in 4-bit precision using bitsandbytes NF4/FP4 quantization, reducing GPU memory by ~75%.

## Overview

### What is this?

This workflow loads a pretrained language model (like Llama 2, Mistral, or OPT) and compresses its weights to 4 bits per parameter using the QLoRA quantization algorithm. The quantized model can then generate text while using roughly one-quarter of the GPU memory that the full-precision model would require.

### Why use this?

Large language models with 7B+ parameters typically require 14+ GB of GPU memory in FP16. 4-bit quantization reduces this to ~4 GB, making it possible to run these models on consumer GPUs (RTX 3060, RTX 4070, etc.) that otherwise couldn't fit them. The quality loss from NF4 quantization is minimal for inference tasks.

### When to use this?

Use this workflow when you need to:

- Run a model that's too large for your GPU in full precision
- Deploy an LLM on consumer hardware with limited VRAM
- Prototype with large models before investing in higher-end hardware

**Example use cases:**
- Running Llama 2 7B on a 8GB GPU for text generation
- Local inference with Mistral 7B on a laptop with a discrete GPU
- Benchmarking quantized vs. full-precision model quality

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (Ampere or newer recommended for bfloat16 support)
- CUDA toolkit 11.8+ installed

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-bitsandbytes-foundation-bitsandbytes-4bit-qlora-inference.git
cd workflow-bitsandbytes-foundation-bitsandbytes-4bit-qlora-inference
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run with the default small model (facebook/opt-350m)
python scripts/run_inference.py

# Run with a custom prompt
python scripts/run_inference.py --prompt "Tell me about black holes."

# Run with a specific config file
python scripts/run_inference.py --config config/default.yaml

# Run a larger model
python scripts/run_inference.py --model-id meta-llama/Llama-2-7b-chat-hf --max-new-tokens 256
```

---

## Project Structure

```
workflow-bitsandbytes-foundation-bitsandbytes-4bit-qlora-inference/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default config (small model, safe defaults)
│   └── large_model.yaml          # Config for 7B+ parameter models
├── src/
│   ├── __init__.py
│   ├── quantization/
│   │   ├── __init__.py
│   │   └── config.py             # Step 1: BitsAndBytesConfig creation
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py             # Steps 2-3: Model loading & lazy quantization
│   └── inference/
│       ├── __init__.py
│       └── predictor.py          # Steps 4-6: Tokenization, forward pass, generation
└── scripts/
    ├── run_inference.py           # Main entry point
    └── benchmark.py               # Performance benchmarking
```

**Why this structure?** The code is organized to mirror the six steps of the inference workflow. Quantization configuration, model loading, and inference prediction are separated into distinct modules so each can be understood and modified independently. The `scripts/` directory provides runnable entry points, while `config/` externalizes parameters that users are most likely to change.

---

## Configuration

Configuration can be provided via YAML files, CLI arguments, or a combination (CLI overrides YAML).

### YAML Config

```yaml
model:
  model_id: "facebook/opt-350m"
  torch_dtype: "bfloat16"
  device_map: "auto"

quantization:
  load_in_4bit: true
  bnb_4bit_quant_type: "nf4"
  bnb_4bit_compute_dtype: "bfloat16"
  bnb_4bit_use_double_quant: true

generation:
  max_new_tokens: 128
  temperature: 0.7
  do_sample: true
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_id` | HuggingFace model ID or local path | `facebook/opt-350m` |
| `bnb_4bit_quant_type` | Quantization type: `nf4` (recommended) or `fp4` | `nf4` |
| `bnb_4bit_compute_dtype` | Dtype for dequantized matmul operations | `bfloat16` |
| `bnb_4bit_use_double_quant` | Nested quantization for extra memory savings | `true` |
| `max_new_tokens` | Maximum tokens to generate | `128` |
| `temperature` | Sampling temperature (higher = more random) | `0.7` |
| `device_map` | Device placement strategy | `auto` |

---

## Detailed Usage

### How the Workflow Operates

The inference pipeline follows six steps:

1. **Configure Quantization** (`src/quantization/config.py`): Creates a `BitsAndBytesConfig` specifying NF4 or FP4 quantization type, compute dtype, and whether to use double quantization.

2. **Load Model** (`src/models/loader.py`): Loads the pretrained model from HuggingFace Hub. The loader replaces standard `nn.Linear` layers with bitsandbytes `Linear4bit` layers, wrapping weights in `Params4bit` parameter objects. Weights remain in original precision at this stage.

3. **Device Transfer / Lazy Quantization** (`src/models/loader.py`): When weights are moved to GPU (via `device_map="auto"`), `Params4bit._quantize()` is triggered. Each weight tensor is divided into blocks of 64 elements, normalized by per-block absolute maximums, and mapped to the nearest 4-bit level. The packed result and a `QuantState` metadata object are stored.

4. **Tokenize Input** (`src/inference/predictor.py`): Input text is tokenized and moved to the model's device.

5. **Forward Pass** (`src/inference/predictor.py`): Each `Linear4bit` layer dequantizes weights on-the-fly via `bnb.matmul_4bit()`. Packed 4-bit weights are unpacked, scaled by absmax values, cast to compute dtype, multiplied with activations, and cast back. No full-precision weights are stored persistently.

6. **Generate Output** (`src/inference/predictor.py`): `model.generate()` runs autoregressive decoding, repeating the dequantize-matmul cycle for every layer on every step.

### CLI Reference

```bash
python scripts/run_inference.py --help
```

Key flags:

| Flag | Description |
|------|-------------|
| `--config PATH` | YAML config file (CLI args override) |
| `--model-id ID` | HuggingFace model ID |
| `--prompt TEXT` | Input prompt for generation |
| `--quant-type {nf4,fp4}` | Quantization type |
| `--compute-dtype {float16,bfloat16,float32}` | Compute dtype |
| `--no-double-quant` | Disable double quantization |
| `--max-new-tokens N` | Max tokens to generate |
| `--greedy` | Use greedy decoding |
| `--temperature F` | Sampling temperature |

### Benchmarking

```bash
# Run benchmark with default model
python scripts/benchmark.py

# Benchmark a specific model
python scripts/benchmark.py --model-id facebook/opt-350m --num-runs 5

# Compare NF4 vs FP4
python scripts/benchmark.py --quant-type nf4
python scripts/benchmark.py --quant-type fp4
```

---

## References

- [bitsandbytes repository](https://github.com/bitsandbytes-foundation/bitsandbytes) - The quantization library
- [QLoRA paper (Dettmers et al., 2023)](https://arxiv.org/abs/2305.14314) - The research behind NF4 quantization
- [bitsandbytes documentation](https://huggingface.co/docs/bitsandbytes/main) - Official docs
- [Transformers BnB integration](https://huggingface.co/docs/transformers/quantization/bitsandbytes) - HuggingFace integration guide

---

## License

This project is provided under the MIT License.
