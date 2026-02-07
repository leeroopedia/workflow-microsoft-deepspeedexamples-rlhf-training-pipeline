# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

"""
Common utilities for the RLHF training pipeline.

Provides helper functions for distributed training, model saving/loading,
tokenizer initialization, and optimizer parameter grouping.
"""

import os
import json
import random
from typing import Dict, List, Optional, Any

import numpy as np
import torch
import torch.nn as nn
import deepspeed
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from deepspeed.accelerator import get_accelerator
from transformers import set_seed, AutoTokenizer


def print_rank_0(msg: str, rank: Optional[int] = None) -> None:
    """Print message only on rank 0."""
    if rank is not None and rank <= 0:
        print(msg)
    elif is_rank_0():
        print(msg)


def is_rank_0() -> bool:
    """Check whether the current process is rank 0."""
    if torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def to_device(batch: Dict[str, Any], device: str) -> Dict[str, Any]:
    """Move all tensors in a batch dictionary to the specified device."""
    output = {}
    for k, v in batch.items():
        try:
            output[k] = v.to(device)
        except AttributeError:
            output[k] = v
    return output


class MovingAverage:
    """Tracks a simple moving average."""

    def __init__(self) -> None:
        self.count = 0
        self.total = 0.0
        self.mean = 0.0

    def update(self, num: float) -> float:
        self.total += num
        self.count += 1
        self.mean = self.total / self.count
        return self.mean


class ExponentialMovingAverage:
    """Tracks an exponential moving average."""

    def __init__(self, alpha: float = 0.9) -> None:
        self.alpha = alpha
        self.ema: Optional[float] = None

    def update(self, num: float) -> float:
        prev_ema = num if self.ema is None else self.ema
        self.ema = self.alpha * prev_ema + (1.0 - self.alpha) * num
        return self.ema

    def get(self) -> float:
        return self.ema if self.ema is not None else 0.0


def get_tokenizer(model_name_or_path: str, fast_tokenizer: bool = True) -> AutoTokenizer:
    """Load and configure a tokenizer for the given model.

    Handles special cases for LLaMA models (which need a separate pad token)
    and sets right-side padding for all models.

    Args:
        model_name_or_path: HuggingFace model name or local path.
        fast_tokenizer: Whether to use the fast tokenizer implementation.

    Returns:
        Configured AutoTokenizer instance.
    """
    if "llama" in model_name_or_path.lower():
        from transformers.models.llama import LlamaTokenizer
        tokenizer = LlamaTokenizer.from_pretrained(
            model_name_or_path, fast_tokenizer=fast_tokenizer
        )
        if tokenizer.pad_token is None:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            tokenizer.padding_side = "right"
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, fast_tokenizer=fast_tokenizer
        )
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
    return tokenizer


def load_hf_tokenizer(
    model_name_or_path: str,
    fast_tokenizer: bool = True,
    add_special_tokens: Optional[Any] = None,
) -> AutoTokenizer:
    """Load a HuggingFace tokenizer, handling local paths and special tokens.

    Args:
        model_name_or_path: HuggingFace model name or local path.
        fast_tokenizer: Whether to use the fast tokenizer implementation.
        add_special_tokens: Additional special tokens to register.

    Returns:
        Configured AutoTokenizer instance.
    """
    if os.path.exists(model_name_or_path):
        model_json = os.path.join(model_name_or_path, "config.json")
        if os.path.exists(model_json):
            with open(model_json) as f:
                model_json_file = json.load(f)
            model_name = model_json_file.get("_name_or_path", model_name_or_path)
            tokenizer = get_tokenizer(model_name, fast_tokenizer=fast_tokenizer)
        else:
            tokenizer = get_tokenizer(model_name_or_path, fast_tokenizer=fast_tokenizer)
    else:
        tokenizer = get_tokenizer(model_name_or_path, fast_tokenizer=fast_tokenizer)

    if add_special_tokens is not None:
        if isinstance(add_special_tokens, str):
            add_special_tokens = [add_special_tokens]
        tokenizer.add_special_tokens({"additional_special_tokens": add_special_tokens})

    return tokenizer


def save_hf_format(model: nn.Module, tokenizer: AutoTokenizer, args: Any, sub_folder: str = "") -> None:
    """Save model in HuggingFace format for use with from_pretrained().

    Strips LoRA weights before saving so the saved model is a standard HF checkpoint.

    Args:
        model: The model to save (may be wrapped in DDP/DeepSpeed).
        tokenizer: The tokenizer to save alongside the model.
        args: Arguments namespace with output_dir attribute.
        sub_folder: Optional subdirectory within output_dir.
    """
    model_to_save = model.module if hasattr(model, "module") else model
    CONFIG_NAME = "config.json"
    WEIGHTS_NAME = "pytorch_model.bin"
    output_dir = os.path.join(args.output_dir, sub_folder)
    os.makedirs(output_dir, exist_ok=True)
    output_model_file = os.path.join(output_dir, WEIGHTS_NAME)
    output_config_file = os.path.join(output_dir, CONFIG_NAME)
    save_dict = model_to_save.state_dict()
    for key in list(save_dict.keys()):
        if "lora" in key:
            del save_dict[key]
    torch.save(save_dict, output_model_file)
    model_to_save.config.to_json_file(output_config_file)
    tokenizer.save_vocabulary(output_dir)


def set_random_seed(seed: int) -> None:
    """Set random seed for reproducibility across all libraries."""
    if seed is not None:
        set_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        get_accelerator().manual_seed_all(seed)


def get_all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """Compute the mean of a tensor across all distributed ranks."""
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    tensor = tensor / torch.distributed.get_world_size()
    return tensor


def get_optimizer_grouped_parameters(
    model: nn.Module,
    weight_decay: float,
    lora_lr: float = 5e-4,
    no_decay_name_list: Optional[List[str]] = None,
    lora_name_list: Optional[List[str]] = None,
) -> List[dict]:
    """Create optimizer parameter groups with separate weight decay and learning rates.

    Produces up to three groups:
      1. Regular parameters with weight decay (excluding LoRA and no-decay params)
      2. LoRA parameters with weight decay and separate learning rate
      3. No-decay parameters (biases, layer norms) with zero weight decay

    Args:
        model: The model whose parameters to group.
        weight_decay: Weight decay for regular parameters.
        lora_lr: Learning rate for LoRA parameters.
        no_decay_name_list: Parameter name fragments that should not have weight decay.
        lora_name_list: Parameter name fragments identifying LoRA parameters.

    Returns:
        List of non-empty optimizer parameter group dictionaries.
    """
    if no_decay_name_list is None:
        no_decay_name_list = [
            "bias", "layer_norm.weight", "layernorm.weight",
            "norm.weight", "ln_f.weight",
        ]
    if lora_name_list is None:
        lora_name_list = ["lora_right_weight", "lora_left_weight"]

    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters()
                if (
                    not any(nd in n.lower() for nd in no_decay_name_list)
                    and p.requires_grad
                    and not any(nd in n.lower() for nd in lora_name_list)
                )
            ],
            "weight_decay": weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if (
                    not any(nd in n.lower() for nd in no_decay_name_list)
                    and p.requires_grad
                    and any(nd in n.lower() for nd in lora_name_list)
                )
            ],
            "weight_decay": weight_decay,
            "lr": lora_lr,
        },
        {
            "params": [
                p for n, p in model.named_parameters()
                if any(nd in n.lower() for nd in no_decay_name_list) and p.requires_grad
            ],
            "weight_decay": 0.0,
        },
    ]

    return [group for group in optimizer_grouped_parameters if group["params"]]


def _z3_params_to_fetch(param_list: List[nn.Parameter]) -> List[nn.Parameter]:
    """Filter parameters that need gathering under ZeRO Stage 3."""
    return [
        p for p in param_list
        if hasattr(p, "ds_id") and p.ds_status == ZeroParamStatus.NOT_AVAILABLE
    ]


def moving_average(
    model: nn.Module,
    model_ema: nn.Module,
    beta: float = 0.992,
    device: Optional[str] = None,
    zero_stage: int = 0,
) -> None:
    """Update an EMA model with exponential moving average of another model's parameters.

    Args:
        model: Source model with current parameters.
        model_ema: Target EMA model to update.
        beta: EMA decay factor (higher = slower update).
        device: Device to move data to before interpolation.
        zero_stage: ZeRO stage (3 requires parameter gathering).
    """
    zero_stage_3 = zero_stage == 3
    with torch.no_grad():
        for param, param_ema in zip(model.parameters(), model_ema.parameters()):
            params_to_fetch = _z3_params_to_fetch([param, param_ema]) if zero_stage_3 else []
            should_gather_param = len(params_to_fetch) > 0
            with deepspeed.zero.GatheredParameters(params_to_fetch, enabled=should_gather_param):
                data = param.data
                if device is not None:
                    data = data.to(device)
                param_ema.data.copy_(torch.lerp(data, param_ema.data, beta))


def save_zero_three_model(
    model_ema: nn.Module,
    global_rank: int,
    save_dir: str,
    zero_stage: int = 0,
) -> None:
    """Save a model that may be sharded across ZeRO Stage 3 processes.

    Gathers partitioned parameters and saves on rank 0. Filters out LoRA
    parameters so the saved checkpoint is a standard model.

    Args:
        model_ema: Model to save (possibly ZeRO-3 sharded).
        global_rank: Current process global rank.
        save_dir: Directory to save the checkpoint.
        zero_stage: ZeRO stage (3 requires parameter gathering).
    """
    zero_stage_3 = zero_stage == 3
    os.makedirs(save_dir, exist_ok=True)
    WEIGHTS_NAME = "pytorch_model.bin"
    output_model_file = os.path.join(save_dir, WEIGHTS_NAME)

    model_to_save = model_ema.module if hasattr(model_ema, "module") else model_ema
    if not zero_stage_3:
        if global_rank == 0:
            torch.save(model_to_save.state_dict(), output_model_file)
    else:
        output_state_dict = {}
        for k, v in model_to_save.named_parameters():
            if hasattr(v, "ds_id"):
                with deepspeed.zero.GatheredParameters(
                    _z3_params_to_fetch([v]), enabled=zero_stage_3
                ):
                    v_p = v.data.cpu()
            else:
                v_p = v.cpu()
            if global_rank == 0 and "lora" not in k:
                output_state_dict[k] = v_p
        if global_rank == 0:
            torch.save(output_state_dict, output_model_file)
        del output_state_dict


def load_state_dict_into_model(
    model_to_load: nn.Module,
    state_dict: dict,
    start_prefix: str = "",
    zero_stage: int = 0,
) -> List[str]:
    """Load a state dict into a model, with ZeRO Stage 3 compatibility.

    For ZeRO-3, gathers partitioned parameters layer-by-layer before loading.

    Args:
        model_to_load: Target model.
        state_dict: State dict to load from.
        start_prefix: Prefix to prepend to parameter names.
        zero_stage: ZeRO stage for compatibility handling.

    Returns:
        List of error messages from loading, if any.
    """
    metadata = getattr(state_dict, "_metadata", None)
    state_dict = state_dict.copy()
    if metadata is not None:
        state_dict._metadata = metadata

    error_msgs: List[str] = []

    def load(module: nn.Module, state_dict: dict, prefix: str = "") -> None:
        local_metadata = {} if metadata is None else metadata.get(prefix[:-1], {})
        args = (state_dict, prefix, local_metadata, True, [], [], error_msgs)
        if len([key for key in state_dict if key.startswith(prefix)]) > 0:
            if zero_stage == 3:
                named_parameters = dict(
                    module.named_parameters(prefix=prefix[:-1], recurse=False)
                )
                params_to_gather = [
                    named_parameters[k] for k in state_dict.keys() if k in named_parameters
                ]
                if len(params_to_gather) > 0:
                    with deepspeed.zero.GatheredParameters(params_to_gather, modifier_rank=0):
                        if torch.distributed.get_rank() == 0:
                            module._load_from_state_dict(*args)
            else:
                module._load_from_state_dict(*args)

        for name, child in module._modules.items():
            if child is not None:
                load(child, state_dict, prefix + name + ".")

    load(model_to_load, state_dict, prefix=start_prefix)
    del state_dict
    return error_msgs
