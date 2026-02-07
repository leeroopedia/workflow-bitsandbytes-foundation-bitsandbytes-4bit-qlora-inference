"""
Model loading with 4-bit quantization.

This module handles Steps 2 and 3 of the workflow:
- Step 2: Loading the pretrained model with quantization config, which replaces
  standard nn.Linear layers with bitsandbytes Linear4bit layers containing
  Params4bit weight parameters.
- Step 3: Device transfer triggers lazy quantization. When weights move to GPU
  via device_map="auto" or explicit .to(device), Params4bit._quantize() calls
  bitsandbytes.functional.quantize_4bit() to compress weights block-wise into
  4-bit values with per-block absmax scaling factors stored in a QuantState.
"""

import logging
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

logger = logging.getLogger(__name__)

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def load_tokenizer(model_id: str, trust_remote_code: bool = False) -> AutoTokenizer:
    """Load the tokenizer for a given model.

    Args:
        model_id: HuggingFace model ID or local path.
        trust_remote_code: Whether to trust remote code in model repos.

    Returns:
        The loaded tokenizer.
    """
    logger.info("Loading tokenizer for '%s'", model_id)
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_quantized_model(
    model_id: str,
    quantization_config: BitsAndBytesConfig,
    torch_dtype: str = "bfloat16",
    device_map: str = "auto",
    trust_remote_code: bool = False,
    max_memory: Optional[dict] = None,
) -> AutoModelForCausalLM:
    """Load a causal LM with 4-bit quantization.

    This replaces the model's nn.Linear layers with bitsandbytes Linear4bit
    layers. Weights are initially loaded in their original precision on CPU,
    then quantized lazily when transferred to GPU via the device_map placement.

    The quantization process for each Linear4bit layer:
    1. Params4bit.to(device) is called during device placement
    2. This triggers Params4bit._quantize(device)
    3. Which calls bitsandbytes.functional.quantize_4bit() to:
       - Divide the weight tensor into blocks (default 64 elements)
       - Compute per-block absolute maximum values
       - Map each value to the nearest 4-bit quantization level (NF4 or FP4)
       - Pack two 4-bit values per byte into the output tensor
       - Store metadata in a QuantState object

    Args:
        model_id: HuggingFace model ID or local path.
        quantization_config: BitsAndBytesConfig from create_quantization_config().
        torch_dtype: Data type for non-quantized parameters (embeddings, layernorms).
        device_map: Device placement strategy. "auto" distributes layers across
            available GPUs and CPU as needed.
        trust_remote_code: Whether to trust remote code in model repos.
        max_memory: Optional dict mapping device IDs to max memory strings,
            e.g. {0: "10GiB", "cpu": "30GiB"}.

    Returns:
        The quantized model ready for inference.
    """
    if torch_dtype not in DTYPE_MAP:
        raise ValueError(f"torch_dtype must be one of {list(DTYPE_MAP.keys())}, got '{torch_dtype}'")

    resolved_dtype = DTYPE_MAP[torch_dtype]

    logger.info("Loading model '%s' with 4-bit quantization", model_id)
    logger.info("  device_map=%s, torch_dtype=%s", device_map, torch_dtype)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quantization_config,
        torch_dtype=resolved_dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        max_memory=max_memory,
    )

    model.eval()

    param_count = sum(p.numel() for p in model.parameters())
    logger.info("Model loaded: %d parameters", param_count)

    return model
