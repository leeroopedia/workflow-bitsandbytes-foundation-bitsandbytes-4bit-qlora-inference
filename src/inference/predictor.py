"""
Inference predictor for 4-bit quantized models.

This module handles Steps 4-6 of the workflow:
- Step 4: Tokenize input text and transfer to model device
- Step 5: Forward pass through Linear4bit layers. Each layer dequantizes its
  packed 4-bit weights on-the-fly using bnb.matmul_4bit(), which internally
  calls dequantize_4bit() to unpack weights, scale by absmax, and cast to the
  compute dtype. The dequantized weights are used in a standard matmul with
  input activations, then the result is cast back to the input dtype. No
  full-precision weights are stored persistently.
- Step 6: Autoregressive text generation via model.generate()
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    """Configuration for text generation parameters."""

    max_new_tokens: int = 128
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    do_sample: bool = True
    repetition_penalty: float = 1.1


@dataclass
class GenerationResult:
    """Result from a single generation call."""

    prompt: str
    generated_text: str
    num_input_tokens: int
    num_generated_tokens: int
    generation_time_seconds: float

    @property
    def tokens_per_second(self) -> float:
        """Compute generation throughput."""
        if self.generation_time_seconds > 0:
            return self.num_generated_tokens / self.generation_time_seconds
        return 0.0


class InferencePredictor:
    """Runs inference on a 4-bit quantized causal language model.

    This predictor handles the tokenization, forward pass, and decoding steps
    of the inference workflow. During each forward pass, the Linear4bit layers
    in the model perform on-the-fly dequantization:

    1. Packed 4-bit weights are unpacked from the stored tensor
    2. Weights are scaled using per-block absmax values from QuantState
    3. Weights are cast to the compute dtype (e.g., bfloat16)
    4. Standard matrix multiplication is performed with input activations
    5. Result is cast back to the input dtype

    This dequantize-matmul cycle repeats for every Linear4bit layer on every
    forward pass. Memory stays low because only one layer's weights are
    dequantized at a time.
    """

    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        generation_config: Optional[GenerationConfig] = None,
    ):
        """Initialize the predictor.

        Args:
            model: A 4-bit quantized causal language model.
            tokenizer: The corresponding tokenizer.
            generation_config: Generation parameters. Uses defaults if None.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.generation_config = generation_config or GenerationConfig()

    def _tokenize(self, text: str) -> dict[str, torch.Tensor]:
        """Tokenize input text and move to model device (Step 4).

        Args:
            text: The input prompt string.

        Returns:
            Dictionary with input_ids and attention_mask on model device.
        """
        inputs = self.tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        return inputs

    @torch.inference_mode()
    def generate(self, prompt: str) -> GenerationResult:
        """Generate text from a prompt (Steps 4-6).

        Tokenizes the input, runs the forward pass through the quantized model
        (triggering per-layer dequantize + matmul), and decodes the output.

        Args:
            prompt: The input text prompt.

        Returns:
            A GenerationResult with the generated text and performance metrics.
        """
        # Step 4: Prepare input tokens
        inputs = self._tokenize(prompt)
        num_input_tokens = inputs["input_ids"].shape[1]

        logger.debug("Input tokenized: %d tokens", num_input_tokens)

        # Steps 5 & 6: Forward pass (dequantize + matmul) and generation
        gen_config = self.generation_config
        start_time = time.perf_counter()

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=gen_config.max_new_tokens,
            temperature=gen_config.temperature,
            top_p=gen_config.top_p,
            top_k=gen_config.top_k,
            do_sample=gen_config.do_sample,
            repetition_penalty=gen_config.repetition_penalty,
        )

        end_time = time.perf_counter()

        # Decode output, skipping the input tokens
        generated_ids = output_ids[0][num_input_tokens:]
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        num_generated_tokens = len(generated_ids)
        generation_time = end_time - start_time

        logger.info(
            "Generated %d tokens in %.2fs (%.1f tok/s)",
            num_generated_tokens,
            generation_time,
            num_generated_tokens / generation_time if generation_time > 0 else 0,
        )

        return GenerationResult(
            prompt=prompt,
            generated_text=generated_text,
            num_input_tokens=num_input_tokens,
            num_generated_tokens=num_generated_tokens,
            generation_time_seconds=generation_time,
        )

    @torch.inference_mode()
    def generate_batch(self, prompts: list[str]) -> list[GenerationResult]:
        """Generate text for multiple prompts sequentially.

        Args:
            prompts: List of input text prompts.

        Returns:
            List of GenerationResult objects.
        """
        results = []
        for i, prompt in enumerate(prompts):
            logger.info("Generating response %d/%d", i + 1, len(prompts))
            result = self.generate(prompt)
            results.append(result)
        return results
