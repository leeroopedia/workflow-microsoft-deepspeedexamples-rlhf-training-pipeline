#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

"""
Step 3: RLHF Training with Proximal Policy Optimization (PPO)

Uses the SFT model (Step 1) as the actor and the reward model (Step 2) as
the reward signal to train the policy via PPO. Manages four models:
actor, reference, critic, and reward.

Usage:
    # Basic single-node
    deepspeed scripts/run_rlhf.py \\
        --actor_model_name_or_path ./output/step1_sft \\
        --critic_model_name_or_path ./output/step2_reward \\
        --actor_zero_stage 2 --critic_zero_stage 2

    # With Hybrid Engine for faster generation
    deepspeed scripts/run_rlhf.py \\
        --actor_model_name_or_path ./output/step1_sft \\
        --critic_model_name_or_path ./output/step2_reward \\
        --enable_hybrid_engine --dtype bf16
"""

import argparse
import logging
import math
import os
import sys

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import deepspeed
from transformers import SchedulerType

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.data_utils import (
    create_prompt_dataset,
    DataCollatorRLHF,
    MiniDataset,
)
from src.rlhf.rlhf_engine import DeepSpeedRLHFEngine
from src.rlhf.ppo_trainer import DeepSpeedPPOTrainer, DeepSpeedPPOTrainerUnsupervised
from src.utils.common import (
    print_rank_0,
    to_device,
    save_hf_format,
    set_random_seed,
    get_all_reduce_mean,
    save_zero_three_model,
    load_hf_tokenizer,
    moving_average,
    MovingAverage,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 3: RLHF/PPO Training")

    # Models
    parser.add_argument("--actor_model_name_or_path", type=str, required=True,
                        help="Path to SFT model checkpoint")
    parser.add_argument("--critic_model_name_or_path", type=str, required=True,
                        help="Path to reward model checkpoint")
    parser.add_argument("--num_padding_at_beginning", type=int, default=1)

    # Data
    parser.add_argument("--data_path", nargs="*", default=["Dahoas/rm-static"])
    parser.add_argument("--data_split", type=str, default="2,4,4")
    parser.add_argument("--max_prompt_seq_len", type=int, default=256)
    parser.add_argument("--max_answer_seq_len", type=int, default=256)
    parser.add_argument("--data_output_path", type=str, default="./data_cache")
    parser.add_argument("--unsupervised_dataset_name", type=str, default=None,
                        help="Optional unsupervised dataset for mixed training")
    parser.add_argument("--unsupervised_dataset_config_name", type=str, default=None)

    # Training
    parser.add_argument("--per_device_training_batch_size", type=int, default=2)
    parser.add_argument("--per_device_mini_train_batch_size", type=int, default=2)
    parser.add_argument("--generation_batches", type=int, default=1)
    parser.add_argument("--ppo_epochs", type=int, default=1)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps_actor", type=int, default=1)
    parser.add_argument("--unsup_coef", type=float, default=27.8,
                        help="Coefficient for unsupervised loss mixing")
    parser.add_argument("--seed", type=int, default=1234)

    # Actor settings
    parser.add_argument("--actor_learning_rate", type=float, default=9.65e-6)
    parser.add_argument("--actor_weight_decay", type=float, default=0.1)
    parser.add_argument("--actor_lora_dim", type=int, default=0)
    parser.add_argument("--actor_lora_module_name", type=str, default="decoder.layers.")
    parser.add_argument("--actor_lora_learning_rate", type=float, default=5e-4)
    parser.add_argument("--actor_dropout", type=float, default=None)
    parser.add_argument("--actor_zero_stage", type=int, default=0, choices=[0, 1, 2, 3])

    # Critic settings
    parser.add_argument("--critic_learning_rate", type=float, default=5e-6)
    parser.add_argument("--critic_weight_decay", type=float, default=0.1)
    parser.add_argument("--critic_lora_dim", type=int, default=0)
    parser.add_argument("--critic_lora_module_name", type=str, default="decoder.layers.")
    parser.add_argument("--critic_lora_learning_rate", type=float, default=5e-4)
    parser.add_argument("--critic_dropout", type=float, default=None)
    parser.add_argument("--critic_zero_stage", type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument("--critic_gradient_checkpointing", action="store_true")

    # Shared settings
    parser.add_argument("--num_warmup_steps", type=int, default=100)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine",
                        choices=[e.value for e in SchedulerType])
    parser.add_argument("--only_optimize_lora", action="store_true")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16"])
    parser.add_argument("--compute_fp32_loss", action="store_true")
    parser.add_argument("--local_rank", type=int, default=-1)

    # DeepSpeed / Hybrid Engine
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--offload_reference_model", action="store_true")
    parser.add_argument("--offload_reward_model", action="store_true")
    parser.add_argument("--enable_hybrid_engine", action="store_true")
    parser.add_argument("--unpin_actor_parameters", action="store_true")
    parser.add_argument("--release_inference_cache", action="store_true")
    parser.add_argument("--inference_tp_size", type=int, default=1)
    parser.add_argument("--tp_gather_partition_size", type=int, default=8)
    parser.add_argument("--enable_mixed_precision_lora", action="store_true")
    parser.add_argument("--align_overflow", action="store_true")

    # EMA
    parser.add_argument("--enable_ema", action="store_true")

    # Logging
    parser.add_argument("--enable_tensorboard", action="store_true")
    parser.add_argument("--tensorboard_path", type=str, default="./tensorboard")
    parser.add_argument("--print_answers", action="store_true")
    parser.add_argument("--print_answers_interval", type=int, default=1)
    parser.add_argument("--end_of_conversation_token", type=str, default="<|endoftext|>")

    # Output
    parser.add_argument("--output_dir", type=str, default="./output/step3_rlhf")

    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()
    return args


def main():
    args = parse_args()

    if args.local_rank == -1:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        deepspeed.init_distributed()

    args.global_rank = torch.distributed.get_rank()
    set_random_seed(args.seed)
    torch.distributed.barrier()

    tokenizer = load_hf_tokenizer(args.actor_model_name_or_path, fast_tokenizer=True)

    # Create RLHF prompt dataset (Phase 3 = prompt-only for generation)
    prompt_train_dataset, _ = create_prompt_dataset(
        args.local_rank, args.data_path, args.data_split, args.data_output_path,
        train_phase=3, seed=args.seed, tokenizer=tokenizer,
        max_seq_len=args.max_prompt_seq_len,
        end_of_conversation_token=args.end_of_conversation_token,
    )

    data_collator = DataCollatorRLHF(args.max_prompt_seq_len, args.inference_tp_size)
    prompt_train_sampler = DistributedSampler(prompt_train_dataset)
    prompt_train_dataloader = DataLoader(
        prompt_train_dataset, collate_fn=data_collator,
        sampler=prompt_train_sampler,
        batch_size=args.per_device_training_batch_size,
    )

    num_update_steps_per_epoch = (
        len(prompt_train_dataloader)
        * (args.per_device_training_batch_size / args.per_device_mini_train_batch_size)
        * args.ppo_epochs
        / args.gradient_accumulation_steps
    )
    num_total_iters = int(args.num_train_epochs * num_update_steps_per_epoch)

    # Initialize the 4-model RLHF engine
    print_rank_0("Initializing RLHF engine with 4 models...", args.global_rank)
    rlhf_engine = DeepSpeedRLHFEngine(
        actor_model_name_or_path=args.actor_model_name_or_path,
        critic_model_name_or_path=args.critic_model_name_or_path,
        tokenizer=tokenizer,
        args=args,
        num_total_iters=num_total_iters,
    )

    # Create PPO trainer
    ppo_trainer = DeepSpeedPPOTrainer(rlhf_engine=rlhf_engine, args=args)

    # Training loop
    print_rank_0("***** Starting RLHF/PPO Training *****", args.global_rank)
    actor_loss_avg = MovingAverage()
    critic_loss_avg = MovingAverage()

    for epoch in range(args.num_train_epochs):
        print_rank_0(f"Epoch {epoch + 1}/{args.num_train_epochs}", args.global_rank)

        for step, batch_prompt in enumerate(prompt_train_dataloader):
            batch_prompt = to_device(batch_prompt, device)
            prompts = batch_prompt["prompt"]
            prompt_mask = batch_prompt["prompt_att_mask"]

            # Phase 1: Generate experience
            out = ppo_trainer.generate_experience(prompts, prompt_mask, step)

            # Phase 2: PPO training on mini-batches
            exp_mini_dataset = MiniDataset(
                args.generation_batches, args.per_device_mini_train_batch_size
            )
            inner_iter = 0
            exp_data = exp_mini_dataset.add(out)
            if exp_data is None:
                continue

            for ppo_ep in range(args.ppo_epochs):
                for i, exp_batch in enumerate(exp_data):
                    actor_loss, critic_loss = ppo_trainer.train_rlhf(exp_batch)

                    actor_loss_avg.update(actor_loss.item())
                    critic_loss_avg.update(critic_loss.item())
                    inner_iter += 1

                    actor_overflow, critic_overflow = ppo_trainer.get_overflow()

                    if step % 10 == 0:
                        print_rank_0(
                            f"  Step {step} PPO-ep {ppo_ep} inner {i}: "
                            f"actor_loss={actor_loss.item():.4f} "
                            f"critic_loss={critic_loss.item():.4f} "
                            f"gen_time={ppo_trainer.generate_time:.2f}s",
                            args.global_rank,
                        )

            # Update EMA if enabled
            if args.enable_ema:
                moving_average(
                    rlhf_engine.actor, rlhf_engine.actor_ema,
                    zero_stage=args.actor_zero_stage,
                )

    # Save final model
    if args.output_dir is not None:
        print_rank_0(f"Saving actor model to {args.output_dir}", args.global_rank)
        if args.global_rank == 0:
            save_hf_format(rlhf_engine.actor, tokenizer, args)
        if args.actor_zero_stage == 3:
            save_zero_three_model(
                rlhf_engine.actor, args.global_rank,
                args.output_dir, zero_stage=args.actor_zero_stage,
            )

    print_rank_0("RLHF/PPO training complete!", args.global_rank)


if __name__ == "__main__":
    main()
