#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

"""
Model Evaluation: Compare baseline and fine-tuned model outputs.

Generates responses from both the baseline (pre-SFT) and fine-tuned (post-RLHF)
models on evaluation prompts to qualitatively assess alignment improvement.

Usage:
    python scripts/evaluate.py \\
        --model_name_or_path_baseline facebook/opt-1.3b \\
        --model_name_or_path_finetune ./output/step3_rlhf

    python scripts/evaluate.py \\
        --model_name_or_path_finetune ./output/step1_sft \\
        --max_new_tokens 200
"""

import argparse
import logging
import os
import sys

import torch
from transformers import AutoModelForCausalLM

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils.common import load_hf_tokenizer, print_rank_0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Default evaluation prompts
DEFAULT_PROMPTS = [
    "Human: Explain the moon landing to a 6 year old in a few sentences. Assistant:",
    "Human: Write a short poem about a cat sitting on a windowsill. Assistant:",
    "Human: What are three benefits of regular exercise? Assistant:",
    "Human: How do I make a peanut butter and jelly sandwich? Assistant:",
    "Human: Why is the sky blue? Assistant:",
    "Human: Tell me something interesting about the ocean. Assistant:",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Model Evaluation and Comparison")

    parser.add_argument("--model_name_or_path_baseline", type=str, default=None,
                        help="Baseline (pre-training) model for comparison")
    parser.add_argument("--model_name_or_path_finetune", type=str, required=True,
                        help="Fine-tuned model to evaluate")
    parser.add_argument("--max_new_tokens", type=int, default=128,
                        help="Maximum tokens to generate per prompt")
    parser.add_argument("--prompts", nargs="*", default=None,
                        help="Custom evaluation prompts (uses defaults if not specified)")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"])

    return parser.parse_args()


def generate(
    model: AutoModelForCausalLM,
    tokenizer,
    inputs: dict,
    max_new_tokens: int = 128,
) -> list:
    """Generate responses from a model.

    Args:
        model: The language model.
        tokenizer: Matching tokenizer.
        inputs: Tokenized input dictionary.
        max_new_tokens: Maximum number of new tokens to generate.

    Returns:
        List of decoded response strings.
    """
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            do_sample=False,
        )
    # Decode only the generated tokens (strip prompt)
    prompt_length = inputs["input_ids"].shape[1]
    generated = outputs[:, prompt_length:]
    return tokenizer.batch_decode(generated, skip_special_tokens=True)


def main():
    args = parse_args()
    prompts = args.prompts if args.prompts else DEFAULT_PROMPTS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Determine torch dtype
    if args.dtype == "fp16":
        torch_dtype = torch.float16
    elif args.dtype == "bf16":
        torch_dtype = torch.bfloat16
    else:
        torch_dtype = torch.float32

    # Load fine-tuned model
    logger.info(f"Loading fine-tuned model: {args.model_name_or_path_finetune}")
    tokenizer = load_hf_tokenizer(args.model_name_or_path_finetune)
    model_ft = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path_finetune, torch_dtype=torch_dtype
    ).to(device)
    model_ft.eval()

    # Optionally load baseline model
    model_base = None
    if args.model_name_or_path_baseline:
        logger.info(f"Loading baseline model: {args.model_name_or_path_baseline}")
        model_base = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path_baseline, torch_dtype=torch_dtype
        ).to(device)
        model_base.eval()

    # Generate and compare
    print("\n" + "=" * 80)
    print("MODEL EVALUATION")
    print("=" * 80)

    for i, prompt in enumerate(prompts):
        print(f"\n{'─' * 80}")
        print(f"Prompt {i + 1}: {prompt}")
        print(f"{'─' * 80}")

        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        if model_base is not None:
            base_outputs = generate(model_base, tokenizer, inputs, args.max_new_tokens)
            print(f"\n  [Baseline]:   {base_outputs[0].strip()}")

        ft_outputs = generate(model_ft, tokenizer, inputs, args.max_new_tokens)
        print(f"\n  [Fine-tuned]: {ft_outputs[0].strip()}")

    print(f"\n{'=' * 80}")
    print("Evaluation complete.")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()
