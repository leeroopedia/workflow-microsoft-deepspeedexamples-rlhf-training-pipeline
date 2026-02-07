# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

"""
DeepSpeed configuration generation for RLHF training pipeline.

Provides factory functions to build DeepSpeed training and evaluation configs
with ZeRO optimization, mixed precision, hybrid engine, and offloading support.
"""

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator

GLOBAL_BATCH_SIZE = 32
MICRO_BATCH_SIZE = 4


def get_train_ds_config(
    offload: bool,
    dtype: str,
    stage: int = 2,
    enable_hybrid_engine: bool = False,
    inference_tp_size: int = 1,
    release_inference_cache: bool = False,
    pin_parameters: bool = True,
    tp_gather_partition_size: int = 8,
    max_out_tokens: int = 512,
    enable_tensorboard: bool = False,
    enable_mixed_precision_lora: bool = False,
    tb_path: str = "",
    tb_name: str = "",
) -> dict:
    """Build DeepSpeed config for training phases.

    Args:
        offload: Whether to offload optimizer/params to CPU.
        dtype: Data type - "fp16" or "bf16".
        stage: ZeRO optimization stage (0-3).
        enable_hybrid_engine: Enable DeepSpeed Hybrid Engine for accelerated generation.
        inference_tp_size: Tensor parallelism degree for inference in hybrid engine.
        release_inference_cache: Release inference cache after generation.
        pin_parameters: Pin parameters in CPU memory for faster transfers.
        tp_gather_partition_size: Partition size for TP gather.
        max_out_tokens: Maximum output tokens for hybrid engine.
        enable_tensorboard: Enable TensorBoard logging.
        enable_mixed_precision_lora: Enable mixed-precision LoRA with quantized non-trainable weights.
        tb_path: TensorBoard output path.
        tb_name: TensorBoard job name.

    Returns:
        DeepSpeed configuration dictionary.
    """
    device = "cpu" if offload else "none"

    if dtype == "fp16":
        data_type = "fp16"
        dtype_config = {"enabled": True, "loss_scale_window": 100}
    elif dtype == "bf16":
        data_type = "bfloat16"
        dtype_config = {"enabled": True}
    else:
        raise ValueError(f"Unsupported dtype: {dtype}. Use 'fp16' or 'bf16'.")

    zero_opt_dict = {
        "stage": stage,
        "overlap_comm": True,
        "offload_param": {"device": device},
        "offload_optimizer": {"device": device},
        "stage3_param_persistence_threshold": 1e4,
        "stage3_max_live_parameters": 3e7,
        "stage3_prefetch_bucket_size": 3e7,
        "memory_efficient_linear": False,
    }

    if enable_mixed_precision_lora:
        zero_opt_dict["zero_quantized_nontrainable_weights"] = True
        if dist.get_world_size() != get_accelerator().device_count():
            zero_opt_dict["zero_hpz_partition_size"] = get_accelerator().device_count()

    return {
        "train_batch_size": GLOBAL_BATCH_SIZE,
        "train_micro_batch_size_per_gpu": MICRO_BATCH_SIZE,
        "steps_per_print": 10,
        "zero_optimization": zero_opt_dict,
        data_type: dtype_config,
        "gradient_clipping": 1.0,
        "prescale_gradients": False,
        "wall_clock_breakdown": False,
        "hybrid_engine": {
            "enabled": enable_hybrid_engine,
            "max_out_tokens": max_out_tokens,
            "inference_tp_size": inference_tp_size,
            "release_inference_cache": release_inference_cache,
            "pin_parameters": pin_parameters,
            "tp_gather_partition_size": tp_gather_partition_size,
        },
        "tensorboard": {
            "enabled": enable_tensorboard,
            "output_path": f"{tb_path}/ds_tensorboard_logs/",
            "job_name": f"{tb_name}_tensorboard",
        },
    }


def get_eval_ds_config(
    offload: bool,
    dtype: str,
    stage: int = 0,
) -> dict:
    """Build DeepSpeed config for evaluation (frozen models).

    Args:
        offload: Whether to offload parameters to CPU.
        dtype: Data type - "fp16" or "bf16".
        stage: ZeRO optimization stage (typically 0 or 3).

    Returns:
        DeepSpeed configuration dictionary.
    """
    device = "cpu" if offload else "none"

    if dtype == "fp16":
        data_type = "fp16"
        dtype_config = {"enabled": True}
    elif dtype == "bf16":
        data_type = "bfloat16"
        dtype_config = {"enabled": True}
    else:
        raise ValueError(f"Unsupported dtype: {dtype}. Use 'fp16' or 'bf16'.")

    zero_opt_dict = {
        "stage": stage,
        "stage3_param_persistence_threshold": 1e4,
        "offload_param": {"device": device},
        "memory_efficient_linear": False,
    }

    return {
        "train_batch_size": GLOBAL_BATCH_SIZE,
        "train_micro_batch_size_per_gpu": MICRO_BATCH_SIZE,
        "steps_per_print": 10,
        "zero_optimization": zero_opt_dict,
        data_type: dtype_config,
        "gradient_clipping": 1.0,
        "prescale_gradients": False,
        "wall_clock_breakdown": False,
    }
