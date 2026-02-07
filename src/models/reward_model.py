# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

"""
Reward Model for RLHF training.

Wraps a base language model with a linear value head that outputs scalar
reward scores. Supports both pairwise ranking loss (for reward model training)
and value prediction (for PPO critic/reward scoring).

Based on: https://github.com/CarperAI/trlx/blob/main/examples/summarize_rlhf/reward_model/reward_model.py
"""

from typing import Dict, Optional

import torch
from torch import nn


class RewardModel(nn.Module):
    """Language model with a scalar value head for reward/value prediction.

    The model has two forward modes:
    - ``forward()``: Computes pairwise Bradley-Terry ranking loss between
      chosen and rejected response pairs.
    - ``forward_value()``: Returns per-token scalar values and end-of-sequence
      scores for use in PPO training.

    Args:
        base_model: A HuggingFace transformer model (e.g., AutoModel).
        tokenizer: Tokenizer matching the base model.
        num_padding_at_beginning: Number of padding tokens at the start of sequences
            (OPT models pad with 1 token at the beginning).
        compute_fp32_loss: Whether to upcast to float32 for loss computation.
    """

    def __init__(
        self,
        base_model: nn.Module,
        tokenizer,
        num_padding_at_beginning: int = 0,
        compute_fp32_loss: bool = False,
    ) -> None:
        super().__init__()
        self.config = base_model.config
        self.num_padding_at_beginning = num_padding_at_beginning

        # Determine the hidden size for the value head
        if hasattr(self.config, "word_embed_proj_dim"):
            # OPT models use word_embed_proj_dim
            self.v_head = nn.Linear(self.config.word_embed_proj_dim, 1, bias=False)
        else:
            self.config.n_embd = self.config.hidden_size if hasattr(
                self.config, "hidden_size"
            ) else self.config.n_embd
            self.v_head = nn.Linear(self.config.n_embd, 1, bias=False)

        self.rwtransformer = base_model
        self.PAD_ID = tokenizer.pad_token_id
        self.compute_fp32_loss = compute_fp32_loss

    def gradient_checkpointing_enable(self) -> None:
        self.rwtransformer.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self) -> None:
        self.rwtransformer.gradient_checkpointing_disable()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Compute pairwise ranking loss for reward model training.

        Expects input_ids to contain chosen and rejected pairs stacked:
        the first half is chosen responses, second half is rejected.

        Returns:
            Dictionary with "loss", "chosen_mean_scores", "rejected_mean_scores".
        """
        kwargs = dict() if self.config.model_type == "llama" else dict(head_mask=head_mask)

        transformer_outputs = self.rwtransformer(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        hidden_states = transformer_outputs[0]
        rewards = self.v_head(hidden_states).squeeze(-1)
        chosen_mean_scores = []
        rejected_mean_scores = []

        assert len(input_ids.shape) == 2
        bs = input_ids.shape[0] // 2
        seq_len = input_ids.shape[1]

        chosen_ids = input_ids[:bs]
        rejected_ids = input_ids[bs:]
        chosen_rewards = rewards[:bs]
        rejected_rewards = rewards[bs:]

        # Compute pairwise loss on diverging tokens before padding
        loss = 0.0
        for i in range(bs):
            chosen_id = chosen_ids[i]
            rejected_id = rejected_ids[i]
            chosen_reward = chosen_rewards[i]
            rejected_reward = rejected_rewards[i]

            c_inds = (chosen_id == self.PAD_ID).nonzero()
            c_ind = (
                c_inds[self.num_padding_at_beginning].item()
                if len(c_inds) > self.num_padding_at_beginning
                else seq_len
            )
            check_divergence = (chosen_id != rejected_id).nonzero()

            if len(check_divergence) == 0:
                end_ind = rejected_reward.size(-1)
                divergence_ind = end_ind - 1
                r_ind = c_ind
            else:
                r_inds = (rejected_id == self.PAD_ID).nonzero()
                r_ind = (
                    r_inds[self.num_padding_at_beginning].item()
                    if len(r_inds) > self.num_padding_at_beginning
                    else seq_len
                )
                end_ind = max(c_ind, r_ind)
                divergence_ind = check_divergence[0]

            assert divergence_ind > 0
            c_truncated_reward = chosen_reward[divergence_ind:end_ind]
            r_truncated_reward = rejected_reward[divergence_ind:end_ind]
            chosen_mean_scores.append(chosen_reward[c_ind - 1])
            rejected_mean_scores.append(rejected_reward[r_ind - 1])

            if self.compute_fp32_loss:
                c_truncated_reward = c_truncated_reward.float()
                r_truncated_reward = r_truncated_reward.float()
            loss += -torch.nn.functional.logsigmoid(
                c_truncated_reward - r_truncated_reward
            ).mean()

        loss = loss / bs
        chosen_mean_scores = torch.stack(chosen_mean_scores)
        rejected_mean_scores = torch.stack(rejected_mean_scores)
        return {
            "loss": loss,
            "chosen_mean_scores": chosen_mean_scores,
            "rejected_mean_scores": rejected_mean_scores,
        }

    def forward_value(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values=None,
        position_ids: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        return_value_only: bool = False,
        prompt_length: int = 0,
        use_cache: bool = False,
    ) -> torch.Tensor:
        """Compute per-token values and end-of-sequence scores.

        Used by the PPO trainer to get value estimates from the critic model
        and reward scores from the reward model.

        Args:
            return_value_only: If True, return only the per-token value tensor.
            prompt_length: Length of the prompt prefix (for finding answer end scores).

        Returns:
            Either a values tensor (if return_value_only) or a dict with
            "values" and "chosen_end_scores".
        """
        kwargs = dict() if self.config.model_type == "llama" else dict(head_mask=head_mask)

        transformer_outputs = self.rwtransformer(
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = transformer_outputs[0]
        values = self.v_head(hidden_states).squeeze(-1)

        if return_value_only:
            return values

        assert prompt_length > 1, "prompt_length must be > 1 to select end score"
        bs = values.size(0)
        seq_len = input_ids.shape[1]
        chosen_end_scores = []
        for i in range(bs):
            input_id = input_ids[i]
            value = values[i]
            c_inds = (input_id[prompt_length:] == self.PAD_ID).nonzero()
            c_ind = c_inds[0].item() + prompt_length if len(c_inds) > 0 else seq_len
            chosen_end_scores.append(value[c_ind - 1])

        return {
            "values": values,
            "chosen_end_scores": torch.stack(chosen_end_scores),
        }
