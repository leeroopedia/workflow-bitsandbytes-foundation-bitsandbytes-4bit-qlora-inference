#!/usr/bin/env python3
"""
Run 4-bit QLoRA inference on a quantized language model.

This is the main entry point for the inference workflow. It loads a pretrained
language model in 4-bit precision (NF4/FP4) using bitsandbytes and generates
text from one or more prompts.

Usage:
    # Run with default config (facebook/opt-350m)
    python scripts/run_inference.py

    # Run with a specific config
    python scripts/run_inference.py --config config/large_model.yaml

    # Run with a custom prompt
    python scripts/run_inference.py --prompt "Tell me about black holes."

    # Run with custom model and parameters
    python scripts/run_inference.py \\
        --model-id meta-llama/Llama-2-7b-chat-hf \\
        --quant-type nf4 \\
        --compute-dtype bfloat16 \\
        --max-new-tokens 256

    # Show all options
    python scripts/run_inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.inference.predictor import GenerationConfig, InferencePredictor
from src.models.loader import load_quantized_model, load_tokenizer
from src.quantization.config import create_quantization_config, describe_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_yaml_config(config_path: str) -> dict:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        return yaml.safe_load(f)


def build_args_from_config(config: dict) -> argparse.Namespace:
    """Convert a YAML config dict into an argparse Namespace.

    Args:
        config: Parsed YAML configuration.

    Returns:
        Namespace with flattened config values.
    """
    model_cfg = config.get("model", {})
    quant_cfg = config.get("quantization", {})
    gen_cfg = config.get("generation", {})

    return argparse.Namespace(
        model_id=model_cfg.get("model_id", "facebook/opt-350m"),
        torch_dtype=model_cfg.get("torch_dtype", "bfloat16"),
        device_map=model_cfg.get("device_map", "auto"),
        trust_remote_code=model_cfg.get("trust_remote_code", False),
        quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
        compute_dtype=quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16"),
        use_double_quant=quant_cfg.get("bnb_4bit_use_double_quant", True),
        max_new_tokens=gen_cfg.get("max_new_tokens", 128),
        temperature=gen_cfg.get("temperature", 0.7),
        top_p=gen_cfg.get("top_p", 0.9),
        top_k=gen_cfg.get("top_k", 50),
        do_sample=gen_cfg.get("do_sample", True),
        repetition_penalty=gen_cfg.get("repetition_penalty", 1.1),
        prompts=config.get("prompts", []),
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Config file
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file. CLI args override config file values.",
    )

    # Model arguments
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="HuggingFace model ID or local path (default: facebook/opt-350m)",
    )
    parser.add_argument(
        "--torch-dtype",
        type=str,
        choices=["float16", "bfloat16", "float32"],
        default=None,
        help="Data type for non-quantized parameters (default: bfloat16)",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default=None,
        help="Device placement: 'auto', 'cpu', 'cuda:0', etc. (default: auto)",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=None,
        help="Trust remote code from model repos",
    )

    # Quantization arguments
    parser.add_argument(
        "--quant-type",
        type=str,
        choices=["nf4", "fp4"],
        default=None,
        help="4-bit quantization type: nf4 (recommended) or fp4 (default: nf4)",
    )
    parser.add_argument(
        "--compute-dtype",
        type=str,
        choices=["float16", "bfloat16", "float32"],
        default=None,
        help="Compute dtype for dequantized matmul (default: bfloat16)",
    )
    parser.add_argument(
        "--no-double-quant",
        action="store_true",
        help="Disable double quantization of absmax statistics",
    )

    # Generation arguments
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Maximum number of tokens to generate (default: 128)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (default: 0.7)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling probability (default: 0.9)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-k sampling parameter (default: 50)",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Use greedy decoding instead of sampling",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help="Repetition penalty (default: 1.1)",
    )

    # Input
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Input prompt for generation. Overrides prompts from config file.",
    )

    return parser.parse_args()


def merge_args(cli_args: argparse.Namespace, config_args: argparse.Namespace) -> argparse.Namespace:
    """Merge CLI arguments with config file arguments. CLI takes precedence.

    Args:
        cli_args: Arguments from the command line.
        config_args: Arguments from the YAML config file.

    Returns:
        Merged arguments namespace.
    """
    merged = argparse.Namespace(**vars(config_args))

    for key, value in vars(cli_args).items():
        if key == "config":
            continue
        if value is not None:
            setattr(merged, key, value)

    return merged


def main():
    cli_args = parse_args()

    # Load config file defaults if provided
    defaults = argparse.Namespace(
        model_id="facebook/opt-350m",
        torch_dtype="bfloat16",
        device_map="auto",
        trust_remote_code=False,
        quant_type="nf4",
        compute_dtype="bfloat16",
        use_double_quant=True,
        max_new_tokens=128,
        temperature=0.7,
        top_p=0.9,
        top_k=50,
        do_sample=True,
        repetition_penalty=1.1,
        prompts=[],
    )

    if cli_args.config:
        config = load_yaml_config(cli_args.config)
        defaults = build_args_from_config(config)

    args = merge_args(cli_args, defaults)

    # Handle --greedy and --no-double-quant flags
    if cli_args.greedy:
        args.do_sample = False
    if cli_args.no_double_quant:
        args.use_double_quant = False

    # Determine prompts
    if cli_args.prompt:
        prompts = [cli_args.prompt]
    elif hasattr(args, "prompts") and args.prompts:
        prompts = args.prompts
    else:
        prompts = ["Explain quantum computing in simple terms."]

    # Step 1: Configure quantization
    logger.info("=" * 60)
    logger.info("4-bit QLoRA Inference")
    logger.info("=" * 60)

    quant_config = create_quantization_config(
        quant_type=args.quant_type,
        compute_dtype=args.compute_dtype,
        use_double_quant=args.use_double_quant,
    )
    config_summary = describe_config(quant_config)
    logger.info("Quantization config: %s", config_summary)

    # Step 2 & 3: Load model (quantization triggered on device transfer)
    tokenizer = load_tokenizer(
        args.model_id,
        trust_remote_code=args.trust_remote_code,
    )
    model = load_quantized_model(
        model_id=args.model_id,
        quantization_config=quant_config,
        torch_dtype=args.torch_dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )

    # Configure generation
    gen_config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        do_sample=args.do_sample,
        repetition_penalty=args.repetition_penalty,
    )

    # Steps 4-6: Inference
    predictor = InferencePredictor(model, tokenizer, gen_config)
    results = predictor.generate_batch(prompts)

    # Print results
    logger.info("=" * 60)
    logger.info("Results")
    logger.info("=" * 60)

    for i, result in enumerate(results):
        print(f"\n{'='*60}")
        print(f"Prompt {i+1}: {result.prompt}")
        print(f"{'='*60}")
        print(f"\n{result.generated_text}\n")
        print(f"--- {result.num_generated_tokens} tokens in {result.generation_time_seconds:.2f}s "
              f"({result.tokens_per_second:.1f} tok/s) ---")


if __name__ == "__main__":
    main()
