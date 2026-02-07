#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

"""
End-to-End RLHF Training Pipeline Orchestrator

Runs all three training steps sequentially:
  Step 1: Supervised Fine-Tuning (SFT)
  Step 2: Reward Model Training
  Step 3: RLHF/PPO Training

Each step is launched as a subprocess using DeepSpeed.

Usage:
    python scripts/run_e2e.py \\
        --actor_model facebook/opt-1.3b \\
        --reward_model facebook/opt-350m \\
        --output_dir ./output

    # Skip step 1 (use existing SFT checkpoint)
    python scripts/run_e2e.py \\
        --step1_checkpoint ./output/step1_sft \\
        --reward_model facebook/opt-350m \\
        --output_dir ./output
"""

import argparse
import logging
import os
import subprocess
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-End RLHF Training Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--actor_model", type=str, default="facebook/opt-1.3b",
                        help="Base model for actor (SFT starting point)")
    parser.add_argument("--reward_model", type=str, default="facebook/opt-350m",
                        help="Base model for reward model")
    parser.add_argument("--data_path", nargs="*", default=["Dahoas/rm-static"])
    parser.add_argument("--data_split", type=str, default="2,4,4")
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--output_dir", type=str, default="./output",
                        help="Root output directory")

    # Skip options
    parser.add_argument("--step1_checkpoint", type=str, default=None,
                        help="Skip Step 1 and use this existing SFT checkpoint")
    parser.add_argument("--step2_checkpoint", type=str, default=None,
                        help="Skip Step 2 and use this existing reward checkpoint")

    # DeepSpeed
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--zero_stage", type=int, default=0)
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16"])

    # Training params
    parser.add_argument("--sft_epochs", type=int, default=1)
    parser.add_argument("--reward_epochs", type=int, default=1)
    parser.add_argument("--rlhf_epochs", type=int, default=1)
    parser.add_argument("--sft_lr", type=float, default=9.65e-6)
    parser.add_argument("--reward_lr", type=float, default=5e-5)
    parser.add_argument("--actor_lr", type=float, default=9.65e-6)
    parser.add_argument("--critic_lr", type=float, default=5e-6)

    return parser.parse_args()


def run_step(step_name: str, cmd: list) -> None:
    """Run a training step as a subprocess.

    Args:
        step_name: Display name for logging.
        cmd: Command-line arguments to execute.
    """
    logger.info(f"{'=' * 60}")
    logger.info(f"Starting {step_name}")
    logger.info(f"Command: {' '.join(cmd)}")
    logger.info(f"{'=' * 60}")

    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        logger.error(f"{step_name} failed with return code {result.returncode}")
        sys.exit(result.returncode)

    logger.info(f"{step_name} completed successfully")


def main():
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))

    step1_output = os.path.join(args.output_dir, "step1_sft")
    step2_output = os.path.join(args.output_dir, "step2_reward")
    step3_output = os.path.join(args.output_dir, "step3_rlhf")

    data_args = []
    for d in args.data_path:
        data_args.extend(["--data_path", d])

    # ─── Step 1: SFT ─────────────────────────────────────────
    if args.step1_checkpoint:
        logger.info(f"Skipping Step 1, using checkpoint: {args.step1_checkpoint}")
        step1_output = args.step1_checkpoint
    else:
        sft_cmd = [
            "deepspeed", f"--num_gpus={args.num_gpus}",
            os.path.join(script_dir, "run_sft.py"),
            "--model_name_or_path", args.actor_model,
            *data_args,
            "--data_split", args.data_split,
            "--max_seq_len", str(args.max_seq_len),
            "--num_train_epochs", str(args.sft_epochs),
            "--learning_rate", str(args.sft_lr),
            "--zero_stage", str(args.zero_stage),
            "--dtype", args.dtype,
            "--output_dir", step1_output,
        ]
        run_step("Step 1: Supervised Fine-Tuning", sft_cmd)

    # ─── Step 2: Reward Model ────────────────────────────────
    if args.step2_checkpoint:
        logger.info(f"Skipping Step 2, using checkpoint: {args.step2_checkpoint}")
        step2_output = args.step2_checkpoint
    else:
        reward_cmd = [
            "deepspeed", f"--num_gpus={args.num_gpus}",
            os.path.join(script_dir, "run_reward.py"),
            "--model_name_or_path", args.reward_model,
            *data_args,
            "--data_split", args.data_split,
            "--max_seq_len", str(args.max_seq_len),
            "--num_train_epochs", str(args.reward_epochs),
            "--learning_rate", str(args.reward_lr),
            "--zero_stage", str(args.zero_stage),
            "--dtype", args.dtype,
            "--output_dir", step2_output,
        ]
        run_step("Step 2: Reward Model Training", reward_cmd)

    # ─── Step 3: RLHF/PPO ───────────────────────────────────
    rlhf_cmd = [
        "deepspeed", f"--num_gpus={args.num_gpus}",
        os.path.join(script_dir, "run_rlhf.py"),
        "--actor_model_name_or_path", step1_output,
        "--critic_model_name_or_path", step2_output,
        *data_args,
        "--data_split", args.data_split,
        "--max_prompt_seq_len", str(args.max_seq_len),
        "--max_answer_seq_len", str(args.max_seq_len),
        "--num_train_epochs", str(args.rlhf_epochs),
        "--actor_learning_rate", str(args.actor_lr),
        "--critic_learning_rate", str(args.critic_lr),
        "--actor_zero_stage", str(args.zero_stage),
        "--critic_zero_stage", str(args.zero_stage),
        "--dtype", args.dtype,
        "--output_dir", step3_output,
    ]
    run_step("Step 3: RLHF/PPO Training", rlhf_cmd)

    logger.info(f"{'=' * 60}")
    logger.info("End-to-end RLHF pipeline completed successfully!")
    logger.info(f"Final model saved to: {step3_output}")
    logger.info(f"{'=' * 60}")


if __name__ == "__main__":
    main()
