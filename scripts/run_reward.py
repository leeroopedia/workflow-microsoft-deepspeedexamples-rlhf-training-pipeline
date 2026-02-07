#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

"""
Step 2: Reward Model Training

Trains a reward model that scores response quality by learning from human
preference pairs (chosen vs. rejected responses). The trained model provides
the reward signal for the subsequent PPO-based RLHF step.

Usage:
    # Single GPU
    python scripts/run_reward.py --model_name_or_path facebook/opt-350m

    # Multi-GPU with DeepSpeed
    deepspeed scripts/run_reward.py --model_name_or_path facebook/opt-350m \\
        --zero_stage 2 --dtype bf16
"""

import argparse
import logging
import math
import os
import sys

import torch
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
import deepspeed
from transformers import get_scheduler, SchedulerType

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config.ds_config import get_train_ds_config
from src.data.data_utils import create_prompt_dataset, DataCollatorReward
from src.models.model_utils import create_critic_model
from src.modules.lora import (
    convert_linear_layer_to_lora,
    only_optimize_lora_parameters,
    make_model_gradient_checkpointing_compatible,
)
from src.utils.common import (
    print_rank_0,
    to_device,
    save_hf_format,
    set_random_seed,
    get_all_reduce_mean,
    get_optimizer_grouped_parameters,
    save_zero_three_model,
    load_hf_tokenizer,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 2: Reward Model Training")

    # Model
    parser.add_argument("--model_name_or_path", type=str, required=True,
                        help="Base model for the reward head")
    parser.add_argument("--num_padding_at_beginning", type=int, default=1,
                        help="OPT model padding (use 1 for OPT, 0 for others)")

    # Data
    parser.add_argument("--data_path", nargs="*", default=["Dahoas/rm-static"])
    parser.add_argument("--data_split", type=str, default="2,4,4")
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--data_output_path", type=str, default="./data_cache")

    # Training
    parser.add_argument("--per_device_train_batch_size", type=int, default=16)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine",
                        choices=[e.value for e in SchedulerType])
    parser.add_argument("--num_warmup_steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)

    # DeepSpeed
    parser.add_argument("--zero_stage", type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument("--offload", action="store_true")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16"])
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--compute_fp32_loss", action="store_true")
    parser.add_argument("--local_rank", type=int, default=-1)

    # LoRA
    parser.add_argument("--lora_dim", type=int, default=0)
    parser.add_argument("--lora_module_name", type=str, default="decoder.layers.")
    parser.add_argument("--only_optimize_lora", action="store_true")
    parser.add_argument("--lora_learning_rate", type=float, default=5e-4)

    # Output
    parser.add_argument("--output_dir", type=str, default="./output/step2_reward")
    parser.add_argument("--enable_tensorboard", action="store_true")
    parser.add_argument("--tensorboard_path", type=str, default="./tensorboard")

    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()
    return args


def evaluation_reward(model, eval_dataloader, device) -> tuple:
    """Evaluate the reward model by measuring preference prediction accuracy."""
    model.eval()
    correct_predictions = 0
    total_predictions = 0
    scores = 0
    for batch in eval_dataloader:
        batch = to_device(batch, device)
        with torch.no_grad():
            outputs = model(**batch)
        chosen = outputs["chosen_mean_scores"]
        rejected = outputs["rejected_mean_scores"]
        correct_predictions += (chosen > rejected).sum().item()
        total_predictions += chosen.shape[0]
        scores += outputs["loss"].float()
    acc = correct_predictions / total_predictions if total_predictions > 0 else 0
    scores = scores / len(eval_dataloader)
    try:
        acc = get_all_reduce_mean(torch.tensor(acc).to(device)).item()
        scores = get_all_reduce_mean(scores).item()
    except Exception:
        pass
    return scores, acc


def main():
    args = parse_args()

    if args.local_rank == -1:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        deepspeed.init_distributed()

    args.global_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

    ds_config = get_train_ds_config(
        offload=args.offload, dtype=args.dtype, stage=args.zero_stage,
        enable_tensorboard=args.enable_tensorboard,
        tb_path=args.tensorboard_path, tb_name="step2_reward",
    )
    ds_config["train_micro_batch_size_per_gpu"] = args.per_device_train_batch_size
    ds_config["train_batch_size"] = (
        args.per_device_train_batch_size
        * max(1, torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1)
        * args.gradient_accumulation_steps
    )

    set_random_seed(args.seed)
    torch.distributed.barrier() if torch.distributed.is_initialized() else None

    tokenizer = load_hf_tokenizer(args.model_name_or_path, fast_tokenizer=True)

    # Create reward model (base model + value head)
    rm_model = create_critic_model(
        model_name_or_path=args.model_name_or_path,
        tokenizer=tokenizer,
        ds_config=ds_config,
        num_padding_at_beginning=args.num_padding_at_beginning,
        compute_fp32_loss=args.compute_fp32_loss,
    )

    if args.lora_dim > 0:
        rm_model = convert_linear_layer_to_lora(rm_model, args.lora_module_name, args.lora_dim)
        if args.only_optimize_lora:
            rm_model = only_optimize_lora_parameters(rm_model)
            rm_model = make_model_gradient_checkpointing_compatible(rm_model)

    # Create datasets
    train_dataset, eval_dataset = create_prompt_dataset(
        args.local_rank, args.data_path, args.data_split, args.data_output_path,
        train_phase=2, seed=args.seed, tokenizer=tokenizer, max_seq_len=args.max_seq_len,
    )

    data_collator = DataCollatorReward()

    if torch.distributed.is_initialized():
        train_sampler = DistributedSampler(train_dataset)
        eval_sampler = DistributedSampler(eval_dataset)
    else:
        train_sampler = RandomSampler(train_dataset)
        eval_sampler = SequentialSampler(eval_dataset)

    train_dataloader = DataLoader(
        train_dataset, collate_fn=data_collator,
        sampler=train_sampler, batch_size=args.per_device_train_batch_size,
    )
    eval_dataloader = DataLoader(
        eval_dataset, collate_fn=data_collator,
        sampler=eval_sampler, batch_size=args.per_device_eval_batch_size,
    )

    # Optimizer
    from deepspeed.ops.adam import FusedAdam, DeepSpeedCPUAdam
    AdamOptimizer = DeepSpeedCPUAdam if args.offload else FusedAdam
    optim_params = get_optimizer_grouped_parameters(rm_model, args.weight_decay, args.lora_learning_rate)
    optimizer = AdamOptimizer(optim_params, lr=args.learning_rate, betas=(0.9, 0.95))

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type, optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.num_train_epochs * num_update_steps_per_epoch,
    )

    rm_model, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=rm_model, optimizer=optimizer, lr_scheduler=lr_scheduler,
        config=ds_config, args=args,
    )

    if args.gradient_checkpointing:
        rm_model.gradient_checkpointing_enable()

    # Training loop
    print_rank_0("***** Starting Reward Model Training *****", args.global_rank)
    for epoch in range(args.num_train_epochs):
        print_rank_0(f"Epoch {epoch + 1}/{args.num_train_epochs}", args.global_rank)
        rm_model.train()
        mean_loss = 0
        for step, batch in enumerate(train_dataloader):
            batch = to_device(batch, device)
            outputs = rm_model(**batch, use_cache=False)
            loss = outputs["loss"]
            rm_model.backward(loss)
            rm_model.step()
            mean_loss += loss.item()

            if step % 100 == 0:
                print_rank_0(
                    f"  Step {step}, Loss: {loss.item():.4f}, "
                    f"Chosen: {outputs['chosen_mean_scores'].mean().item():.4f}, "
                    f"Rejected: {outputs['rejected_mean_scores'].mean().item():.4f}",
                    args.global_rank,
                )

        # Evaluation
        reward_score, acc = evaluation_reward(rm_model, eval_dataloader, device)
        print_rank_0(
            f"  Eval - Loss: {reward_score:.4f}, Accuracy: {acc:.4f}",
            args.global_rank,
        )

    # Save model
    if args.output_dir is not None:
        print_rank_0(f"Saving reward model to {args.output_dir}", args.global_rank)
        if args.global_rank == 0:
            save_hf_format(rm_model, tokenizer, args)
        if args.zero_stage == 3:
            save_zero_three_model(rm_model, args.global_rank, args.output_dir, zero_stage=args.zero_stage)

    print_rank_0("Reward model training complete!", args.global_rank)


if __name__ == "__main__":
    main()
