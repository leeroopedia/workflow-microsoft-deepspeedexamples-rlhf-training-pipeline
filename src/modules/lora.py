# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

"""
LoRA (Low-Rank Adaptation) module for parameter-efficient fine-tuning.

Implements LoRA layers that can be injected into existing Linear layers,
allowing training with a fraction of the full model's parameters.
"""

import math
from typing import List, Optional

import torch
from torch import nn
import torch.nn.functional as F
import deepspeed
from deepspeed.compression.helper import recursive_getattr, recursive_setattr


class LinearLayer_LoRA(nn.Module):
    """A Linear layer augmented with Low-Rank Adaptation (LoRA).

    Adds trainable low-rank matrices alongside a frozen original weight matrix.
    During forward pass: output = Wx + (dropout(x) @ right @ left) * scaling

    Args:
        weight: Original frozen weight matrix.
        lora_dim: Rank of the low-rank decomposition.
        lora_scaling: Scaling factor for LoRA output.
        lora_droppout: Dropout probability for LoRA input.
        bias: Optional bias tensor.
    """

    def __init__(
        self,
        weight: nn.Parameter,
        lora_dim: int = 0,
        lora_scaling: float = 1.0,
        lora_droppout: float = 0.0,
        bias: Optional[nn.Parameter] = None,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.bias = bias

        if lora_dim <= 0:
            raise ValueError(
                "LoRA reduced dimension must be > 0, got {lora_dim}"
            )

        try:
            rows, columns = weight.ds_shape  # ZeRO Stage 3
        except AttributeError:
            rows, columns = weight.shape

        self.lora_right_weight = nn.Parameter(torch.zeros(columns, lora_dim))
        self.lora_left_weight = nn.Parameter(torch.zeros(lora_dim, rows))
        self.lora_scaling = lora_scaling / lora_dim

        if lora_droppout > 0:
            self.lora_dropout = nn.Dropout(lora_droppout)
        else:
            self.lora_dropout = nn.Identity()

        self.reset_parameters()
        self.weight.requires_grad = False
        self.fuse_lora = False

    def eval(self) -> None:
        self.lora_dropout.eval()

    def train(self, mode: bool = True) -> None:
        self.lora_dropout.train(mode)

    def reset_parameters(self) -> None:
        """Initialize LoRA weights with Kaiming uniform for right, zeros for left."""
        nn.init.kaiming_uniform_(self.lora_right_weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_left_weight)

    def fuse_lora_weight(self) -> None:
        """Fuse LoRA weights into the original weight matrix for inference."""
        if not self.fuse_lora:
            self.weight.data += self.lora_scaling * torch.matmul(
                self.lora_left_weight.t(), self.lora_right_weight.t()
            )
        self.fuse_lora = True

    def unfuse_lora_weight(self) -> None:
        """Remove fused LoRA weights from the original weight matrix."""
        if self.fuse_lora:
            self.weight.data -= self.lora_scaling * torch.matmul(
                self.lora_left_weight.t(), self.lora_right_weight.t()
            )
        self.fuse_lora = False

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.fuse_lora:
            return F.linear(input, self.weight, self.bias)
        else:
            return (
                F.linear(input, self.weight, self.bias)
                + (self.lora_dropout(input) @ self.lora_right_weight @ self.lora_left_weight)
                * self.lora_scaling
            )


def convert_linear_layer_to_lora(
    model: nn.Module,
    part_module_name: str,
    lora_dim: int = 0,
    lora_scaling: float = 1.0,
    lora_droppout: float = 0.0,
) -> nn.Module:
    """Replace matching Linear layers in a model with LoRA-augmented versions.

    Args:
        model: The model to modify.
        part_module_name: Substring to match against module names (e.g., "query", "value").
        lora_dim: Rank of the LoRA decomposition.
        lora_scaling: Scaling factor for LoRA output.
        lora_droppout: Dropout probability for LoRA input.

    Returns:
        The modified model with LoRA layers.
    """
    replace_name = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and part_module_name in name:
            replace_name.append(name)
    for name in replace_name:
        module = recursive_getattr(model, name)
        tmp = LinearLayer_LoRA(
            module.weight, lora_dim, lora_scaling, lora_droppout, module.bias
        ).to(module.weight.device).to(module.weight.dtype)
        recursive_setattr(model, name, tmp)
    return model


def _z3_params_to_fetch(param_list: List[nn.Parameter]) -> List[nn.Parameter]:
    """Filter parameters needing ZeRO-3 gathering."""
    return [
        p for p in param_list
        if hasattr(p, "ds_id")
        and p.ds_status == deepspeed.runtime.zero.partition_parameters.ZeroParamStatus.NOT_AVAILABLE
    ]


def convert_lora_to_linear_layer(model: nn.Module) -> nn.Module:
    """Fuse all LoRA layers back into standard linear layers for export.

    Args:
        model: Model with LoRA layers to fuse.

    Returns:
        The model with fused weights.
    """
    replace_name = []
    for name, module in model.named_modules():
        if isinstance(module, LinearLayer_LoRA):
            replace_name.append(name)
    for name in replace_name:
        module = recursive_getattr(model, name)
        zero_stage_3 = hasattr(module.weight, "ds_id")
        with deepspeed.zero.GatheredParameters(
            _z3_params_to_fetch([
                module.weight, module.bias, module.lora_left_weight, module.lora_right_weight
            ]),
            modifier_rank=0,
            enabled=zero_stage_3,
        ):
            module.fuse_lora_weight()
    return model


def only_optimize_lora_parameters(
    model: nn.Module,
    force_optimize_params: Optional[List[str]] = None,
) -> nn.Module:
    """Freeze all parameters except LoRA weights.

    Args:
        model: The model to modify.
        force_optimize_params: Additional parameter names to keep trainable.

    Returns:
        The model with non-LoRA parameters frozen.
    """
    if force_optimize_params is None:
        force_optimize_params = []
    for name, param in model.named_parameters():
        if "lora_right_weight" in name or "lora_left_weight" in name or name in force_optimize_params:
            param.requires_grad = True
        else:
            param.requires_grad = False
    return model


def make_model_gradient_checkpointing_compatible(model: nn.Module) -> nn.Module:
    """Make a LoRA-only model compatible with gradient checkpointing.

    Gradient checkpointing requires input tensors to have requires_grad=True,
    which may not be the case when only LoRA parameters are trainable.

    Args:
        model: The model to make compatible.

    Returns:
        The modified model.
    """
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    elif hasattr(model, "get_input_embeddings"):
        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)
        model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
    return model
