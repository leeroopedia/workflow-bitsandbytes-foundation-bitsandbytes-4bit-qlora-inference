"""
Quantization configuration for 4-bit inference.

This module handles Step 1 of the workflow: configuring the BitsAndBytesConfig
that controls how model weights are quantized to 4-bit precision.

The bitsandbytes library supports two 4-bit quantization types:
- NF4 (NormalFloat4): Optimized for normally-distributed weights (recommended)
- FP4 (FloatingPoint4): Simpler 4-bit float representation

Double quantization (nested quantization) further compresses the per-block
absmax scaling statistics, reducing memory overhead by ~0.4 bits per parameter.
"""

import logging
from typing import Any

import torch
from transformers import BitsAndBytesConfig

logger = logging.getLogger(__name__)

DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

VALID_QUANT_TYPES = ("nf4", "fp4")


def create_quantization_config(
    quant_type: str = "nf4",
    compute_dtype: str = "bfloat16",
    use_double_quant: bool = True,
) -> BitsAndBytesConfig:
    """Create a BitsAndBytesConfig for 4-bit quantization.

    This configures how model weights will be quantized when loaded. The actual
    quantization happens lazily when weights are transferred to a CUDA device
    (Step 3 of the workflow).

    Args:
        quant_type: Quantization data type. "nf4" for NormalFloat4 (recommended
            for most use cases) or "fp4" for standard 4-bit float.
        compute_dtype: Data type for dequantized matrix multiplications. "bfloat16"
            is recommended for Ampere+ GPUs (RTX 30xx, A100, etc.). "float16" is
            an alternative for older GPUs.
        use_double_quant: Whether to apply nested quantization to the per-block
            absmax statistics. Saves ~0.4 bits/param with minimal overhead.

    Returns:
        A BitsAndBytesConfig instance ready to pass to model loading.

    Raises:
        ValueError: If quant_type or compute_dtype is not recognized.
    """
    if quant_type not in VALID_QUANT_TYPES:
        raise ValueError(f"quant_type must be one of {VALID_QUANT_TYPES}, got '{quant_type}'")

    if compute_dtype not in DTYPE_MAP:
        raise ValueError(f"compute_dtype must be one of {list(DTYPE_MAP.keys())}, got '{compute_dtype}'")

    torch_compute_dtype = DTYPE_MAP[compute_dtype]

    logger.info(
        "Creating 4-bit quantization config: quant_type=%s, compute_dtype=%s, double_quant=%s",
        quant_type,
        compute_dtype,
        use_double_quant,
    )

    config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_compute_dtype=torch_compute_dtype,
        bnb_4bit_use_double_quant=use_double_quant,
    )

    return config


def describe_config(config: BitsAndBytesConfig) -> dict[str, Any]:
    """Return a human-readable summary of a quantization config.

    Args:
        config: The BitsAndBytesConfig to describe.

    Returns:
        Dictionary with config details for logging/display.
    """
    return {
        "load_in_4bit": config.load_in_4bit,
        "quant_type": config.bnb_4bit_quant_type,
        "compute_dtype": str(config.bnb_4bit_compute_dtype),
        "double_quant": config.bnb_4bit_use_double_quant,
    }
