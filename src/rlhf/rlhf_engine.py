# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

"""
DeepSpeed RLHF Engine: manages four models for PPO-based RLHF training.

The engine initializes and wraps the following models with DeepSpeed:
  1. Actor - the policy model being trained (from SFT checkpoint)
  2. Reference - frozen copy of the actor for KL divergence computation
  3. Critic - value function model (from reward model checkpoint)
  4. Reward - frozen reward model that scores generated responses

Each model can use a different ZeRO optimization stage for optimal
memory management (e.g., ZeRO-3 for large actor, ZeRO-0 for small reward).
"""

import time

import torch
import deepspeed
from deepspeed.ops.adam import FusedAdam
from deepspeed.ops.adam import DeepSpeedCPUAdam
from transformers import AutoModelForCausalLM, get_scheduler

from config.ds_config import get_train_ds_config, get_eval_ds_config
from src.modules.lora import (
    convert_linear_layer_to_lora,
    only_optimize_lora_parameters,
    make_model_gradient_checkpointing_compatible,
)
from src.models.model_utils import create_hf_model, create_critic_model
from src.utils.common import get_optimizer_grouped_parameters


def log_init(model_name: str, stime: float = None) -> float:
    """Log model initialization start/end with timing on rank 0.

    Args:
        model_name: Name of the model being initialized.
        stime: Start time (None for start, float for end).

    Returns:
        Current time (for passing back as stime on the end call).
    """
    if torch.distributed.get_rank() == 0:
        tag = "start" if stime is None else "end"
        suffix = "ing" if stime is None else "ed"
        duration = ""
        if stime is not None:
            duration = "(duration: {:.2f}s)".format(time.time() - stime)
        msg = f"[{tag}] Initializ{suffix} {model_name} Model [{tag}] {duration}"
        stars = (90 - len(msg)) // 2
        extra_star = "*" if (90 - len(msg)) % 2 == 1 else ""
        print("*" * stars + msg + "*" * stars + extra_star)
    return time.time()


class DeepSpeedRLHFEngine:
    """Orchestrates four DeepSpeed-wrapped models for RLHF training.

    Manages initialization of the actor, reference, critic, and reward models,
    each with their own ZeRO optimization configuration, optimizer, and
    learning rate scheduler.

    Args:
        actor_model_name_or_path: Path to SFT model checkpoint.
        critic_model_name_or_path: Path to reward model checkpoint.
        tokenizer: HuggingFace tokenizer.
        args: Training arguments namespace.
        num_total_iters: Total number of training iterations (for LR scheduling).
    """

    def __init__(
        self,
        actor_model_name_or_path: str,
        critic_model_name_or_path: str,
        tokenizer,
        args,
        num_total_iters: int,
    ) -> None:
        self.args = args
        self.num_total_iters = num_total_iters
        self.tokenizer = tokenizer

        self.actor = self._init_actor(actor_model_name_or_path)
        self.ref = self._init_ref(actor_model_name_or_path)
        self.actor_ema = None
        if self.args.enable_ema:
            self.actor_ema = self._init_ema(actor_model_name_or_path)
        self.critic = self._init_critic(critic_model_name_or_path)
        self.reward = self._init_reward(critic_model_name_or_path)
        if self.args.critic_gradient_checkpointing:
            self.critic.gradient_checkpointing_enable()

    def _init_actor(self, actor_model_name_or_path: str):
        """Initialize the trainable actor (policy) model."""
        stime = log_init("Actor")

        ds_config = get_train_ds_config(
            offload=self.args.offload,
            dtype=self.args.dtype,
            stage=self.args.actor_zero_stage,
            enable_hybrid_engine=self.args.enable_hybrid_engine,
            inference_tp_size=self.args.inference_tp_size,
            release_inference_cache=self.args.release_inference_cache,
            pin_parameters=not self.args.unpin_actor_parameters,
            tp_gather_partition_size=self.args.tp_gather_partition_size,
            max_out_tokens=self.args.max_prompt_seq_len + self.args.max_answer_seq_len,
            enable_tensorboard=self.args.enable_tensorboard,
            enable_mixed_precision_lora=self.args.enable_mixed_precision_lora,
            tb_path=self.args.tensorboard_path,
            tb_name="step3_actor",
        )
        ds_config["train_micro_batch_size_per_gpu"] = self.args.per_device_training_batch_size
        ds_config["train_batch_size"] = (
            self.args.per_device_training_batch_size
            * torch.distributed.get_world_size()
            * self.args.gradient_accumulation_steps_actor
        )

        actor_model = create_hf_model(
            model_class=AutoModelForCausalLM,
            model_name_or_path=actor_model_name_or_path,
            tokenizer=self.tokenizer,
            ds_config=ds_config,
            dropout=self.args.actor_dropout,
        )

        # Apply LoRA if configured
        if self.args.actor_lora_dim > 0:
            actor_model = convert_linear_layer_to_lora(
                actor_model, self.args.actor_lora_module_name, self.args.actor_lora_dim
            )
            if self.args.only_optimize_lora:
                actor_model = only_optimize_lora_parameters(actor_model)
                actor_model = make_model_gradient_checkpointing_compatible(actor_model)

        # Optimizer
        AdamOptimizer = DeepSpeedCPUAdam if self.args.offload else FusedAdam
        optim_params = get_optimizer_grouped_parameters(
            actor_model, self.args.actor_weight_decay, self.args.actor_lora_learning_rate
        )
        optim = AdamOptimizer(optim_params, lr=self.args.actor_learning_rate, betas=(0.9, 0.95))

        # LR Scheduler
        lr_scheduler = get_scheduler(
            name=self.args.lr_scheduler_type,
            optimizer=optim,
            num_warmup_steps=self.args.num_warmup_steps,
            num_training_steps=self.num_total_iters,
        )

        actor_engine, *_ = deepspeed.initialize(
            model=actor_model, optimizer=optim, lr_scheduler=lr_scheduler, config=ds_config
        )

        log_init("Actor", stime=stime)
        return actor_engine

    def _init_ref(self, actor_model_name_or_path: str):
        """Initialize the frozen reference model for KL divergence."""
        stime = log_init("Ref")

        zero_stage = self.args.actor_zero_stage
        if zero_stage != 3:
            zero_stage = 0

        ds_config = get_eval_ds_config(self.args.offload_reference_model, self.args.dtype, zero_stage)
        ds_config["train_micro_batch_size_per_gpu"] = self.args.per_device_training_batch_size
        ds_config["train_batch_size"] = (
            self.args.per_device_training_batch_size
            * torch.distributed.get_world_size()
            * self.args.gradient_accumulation_steps_actor
        )

        ref_model = create_hf_model(
            AutoModelForCausalLM, actor_model_name_or_path, self.tokenizer, ds_config
        )
        ref_engine, *_ = deepspeed.initialize(model=ref_model, config=ds_config)

        log_init("Ref", stime=stime)
        return ref_engine

    def _init_ema(self, actor_model_name_or_path: str):
        """Initialize an Exponential Moving Average copy of the actor."""
        stime = log_init("EMA")

        zero_stage = self.args.actor_zero_stage
        if zero_stage != 3:
            zero_stage = 0

        ds_config = get_eval_ds_config(self.args.offload_reference_model, self.args.dtype, zero_stage)
        ds_config["train_micro_batch_size_per_gpu"] = self.args.per_device_training_batch_size
        ds_config["train_batch_size"] = (
            self.args.per_device_training_batch_size
            * torch.distributed.get_world_size()
            * self.args.gradient_accumulation_steps_actor
        )

        actor_model_ema = create_hf_model(
            AutoModelForCausalLM, actor_model_name_or_path, self.tokenizer, ds_config
        )
        if self.args.actor_lora_dim > 0:
            actor_model_ema = convert_linear_layer_to_lora(
                actor_model_ema, self.args.actor_lora_module_name, self.args.actor_lora_dim
            )
        ema_engine, *_ = deepspeed.initialize(model=actor_model_ema, config=ds_config)

        log_init("EMA", stime=stime)
        return ema_engine

    def _init_critic(self, critic_model_name_or_path: str):
        """Initialize the trainable critic (value function) model."""
        stime = log_init("Critic")

        ds_config = get_train_ds_config(
            offload=self.args.offload,
            dtype=self.args.dtype,
            stage=self.args.critic_zero_stage,
            enable_tensorboard=self.args.enable_tensorboard,
            tb_path=self.args.tensorboard_path,
            tb_name="step3_critic",
        )
        ds_config["train_micro_batch_size_per_gpu"] = self.args.per_device_training_batch_size
        ds_config["train_batch_size"] = (
            self.args.per_device_training_batch_size
            * torch.distributed.get_world_size()
            * self.args.gradient_accumulation_steps
        )

        ds_eval_config = get_eval_ds_config(
            offload=False, dtype=self.args.dtype, stage=self.args.critic_zero_stage
        )
        ds_eval_config["train_micro_batch_size_per_gpu"] = self.args.per_device_training_batch_size
        ds_eval_config["train_batch_size"] = (
            self.args.per_device_training_batch_size
            * torch.distributed.get_world_size()
            * self.args.gradient_accumulation_steps
        )

        critic_model = create_critic_model(
            model_name_or_path=critic_model_name_or_path,
            tokenizer=self.tokenizer,
            ds_config=ds_eval_config,
            num_padding_at_beginning=self.args.num_padding_at_beginning,
            rlhf_training=True,
            dropout=self.args.critic_dropout,
            zero_stage=self.args.critic_zero_stage,
        )

        # Apply LoRA if configured
        if self.args.critic_lora_dim > 0:
            critic_model = convert_linear_layer_to_lora(
                critic_model, self.args.critic_lora_module_name, self.args.critic_lora_dim
            )
            if self.args.only_optimize_lora:
                critic_model = only_optimize_lora_parameters(critic_model)
                critic_model = make_model_gradient_checkpointing_compatible(critic_model)

        AdamOptimizer = DeepSpeedCPUAdam if self.args.offload else FusedAdam
        optim_params = get_optimizer_grouped_parameters(
            critic_model, self.args.critic_weight_decay, self.args.critic_lora_learning_rate
        )
        optim = AdamOptimizer(optim_params, lr=self.args.critic_learning_rate, betas=(0.9, 0.95))

        lr_scheduler = get_scheduler(
            name=self.args.lr_scheduler_type,
            optimizer=optim,
            num_warmup_steps=self.args.num_warmup_steps,
            num_training_steps=self.num_total_iters,
        )

        critic_engine, *_ = deepspeed.initialize(
            model=critic_model, optimizer=optim, lr_scheduler=lr_scheduler, config=ds_config
        )

        log_init("Critic", stime=stime)
        return critic_engine

    def _init_reward(self, critic_model_name_or_path: str):
        """Initialize the frozen reward model for scoring responses."""
        stime = log_init("Reward")

        zero_stage = self.args.critic_zero_stage
        if zero_stage != 3:
            zero_stage = 0

        ds_config = get_eval_ds_config(
            offload=self.args.offload_reward_model, dtype=self.args.dtype, stage=zero_stage
        )
        ds_config["train_micro_batch_size_per_gpu"] = self.args.per_device_training_batch_size
        ds_config["train_batch_size"] = (
            self.args.per_device_training_batch_size
            * torch.distributed.get_world_size()
            * self.args.gradient_accumulation_steps
        )

        reward_model = create_critic_model(
            model_name_or_path=critic_model_name_or_path,
            tokenizer=self.tokenizer,
            ds_config=ds_config,
            num_padding_at_beginning=self.args.num_padding_at_beginning,
            rlhf_training=True,
            dropout=self.args.critic_dropout,
            zero_stage=zero_stage,
        )

        reward_engine, *_ = deepspeed.initialize(model=reward_model, config=ds_config)

        log_init("Reward", stime=stime)
        return reward_engine
