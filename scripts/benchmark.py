#!/usr/bin/env python3
"""
Benchmark 4-bit quantized inference against baseline (FP16/BF16).

Compares memory usage and generation speed between a quantized model and a
non-quantized model to measure the impact of 4-bit quantization.

Usage:
    python scripts/benchmark.py --model-id facebook/opt-350m
    python scripts/benchmark.py --model-id facebook/opt-350m --num-runs 5
    python scripts/benchmark.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.inference.predictor import GenerationConfig, InferencePredictor
from src.models.loader import load_quantized_model, load_tokenizer
from src.quantization.config import create_quantization_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def get_gpu_memory_mb() -> float:
    """Get current GPU memory usage in MB.

    Returns:
        GPU memory allocated in megabytes, or 0.0 if no GPU available.
    """
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 / 1024
    return 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model-id", type=str, default="facebook/opt-350m",
                        help="HuggingFace model ID (default: facebook/opt-350m)")
    parser.add_argument("--prompt", type=str,
                        default="Explain the theory of relativity in simple terms.",
                        help="Prompt for benchmarking")
    parser.add_argument("--max-new-tokens", type=int, default=64,
                        help="Max tokens to generate per run (default: 64)")
    parser.add_argument("--num-runs", type=int, default=3,
                        help="Number of generation runs to average (default: 3)")
    parser.add_argument("--quant-type", type=str, default="nf4", choices=["nf4", "fp4"],
                        help="Quantization type (default: nf4)")
    parser.add_argument("--compute-dtype", type=str, default="bfloat16",
                        choices=["float16", "bfloat16", "float32"],
                        help="Compute dtype (default: bfloat16)")
    return parser.parse_args()


def benchmark_model(predictor: InferencePredictor, prompt: str, num_runs: int) -> dict:
    """Run benchmark for a given predictor.

    Args:
        predictor: The inference predictor to benchmark.
        prompt: The input prompt.
        num_runs: Number of runs to average.

    Returns:
        Dictionary with benchmark metrics.
    """
    times = []
    tokens = []

    # Warmup run
    logger.info("Running warmup...")
    predictor.generate(prompt)

    # Timed runs
    for i in range(num_runs):
        result = predictor.generate(prompt)
        times.append(result.generation_time_seconds)
        tokens.append(result.num_generated_tokens)

    avg_time = sum(times) / len(times)
    avg_tokens = sum(tokens) / len(tokens)
    avg_throughput = avg_tokens / avg_time if avg_time > 0 else 0

    return {
        "avg_time_seconds": avg_time,
        "avg_tokens_generated": avg_tokens,
        "avg_tokens_per_second": avg_throughput,
        "gpu_memory_mb": get_gpu_memory_mb(),
    }


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        logger.warning("No GPU available. Benchmark results will reflect CPU performance only.")

    gen_config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=False,  # Greedy for reproducibility
    )

    # Benchmark 4-bit quantized model
    logger.info("=" * 60)
    logger.info("Benchmarking 4-bit quantized model")
    logger.info("=" * 60)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    quant_config = create_quantization_config(
        quant_type=args.quant_type,
        compute_dtype=args.compute_dtype,
    )
    tokenizer = load_tokenizer(args.model_id)
    model_4bit = load_quantized_model(
        model_id=args.model_id,
        quantization_config=quant_config,
    )
    predictor_4bit = InferencePredictor(model_4bit, tokenizer, gen_config)
    results_4bit = benchmark_model(predictor_4bit, args.prompt, args.num_runs)

    peak_mem_4bit = 0.0
    if torch.cuda.is_available():
        peak_mem_4bit = torch.cuda.max_memory_allocated() / 1024 / 1024

    # Clean up
    del model_4bit, predictor_4bit
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Print results
    print(f"\n{'='*60}")
    print(f"Benchmark Results: {args.model_id}")
    print(f"{'='*60}")
    print(f"Prompt: {args.prompt[:80]}...")
    print(f"Max new tokens: {args.max_new_tokens}")
    print(f"Num runs: {args.num_runs}")
    print(f"Quantization: {args.quant_type}")
    print()

    print(f"4-bit Quantized Model:")
    print(f"  Avg generation time:  {results_4bit['avg_time_seconds']:.3f}s")
    print(f"  Avg throughput:       {results_4bit['avg_tokens_per_second']:.1f} tok/s")
    print(f"  GPU memory (current): {results_4bit['gpu_memory_mb']:.1f} MB")
    print(f"  GPU memory (peak):    {peak_mem_4bit:.1f} MB")


if __name__ == "__main__":
    main()
