# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

"""
Proximal Policy Optimization (PPO) Trainer for RLHF.

Implements the PPO training loop that:
  1. Generates responses from the actor model
  2. Scores them with the reward model
  3. Computes advantages using GAE (Generalized Advantage Estimation)
  4. Updates the actor with clipped policy gradient loss
  5. Updates the critic with clipped value loss
"""

import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import deepspeed
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from deepspeed.accelerator import get_accelerator

from src.utils.common import print_rank_0


def print_all_ranks(tag: str, value: float, rank: int) -> None:
    """Gather and print a scalar value from all ranks."""
    world_size = torch.distributed.get_world_size()
    all_tensor = torch.zeros(world_size, dtype=torch.float32).to(
        get_accelerator().current_device_name()
    )
    all_tensor[rank] = value
    torch.distributed.all_reduce(all_tensor, op=torch.distributed.ReduceOp.SUM)
    print_rank_0(f"{tag} {all_tensor}", rank)


def get_model_norm(model: torch.nn.Module) -> float:
    """Compute the total L2 norm of all model parameters."""
    with torch.no_grad():
        total = 0.0
        for param in model.parameters():
            should_gather = (
                hasattr(param, "ds_id")
                and param.ds_status == ZeroParamStatus.NOT_AVAILABLE
            )
            with deepspeed.zero.GatheredParameters(param, enabled=should_gather):
                total += float(param.float().norm())
    return total


def gather_log_probs(logits: torch.Tensor, labels: torch.LongTensor) -> torch.Tensor:
    """Gather log probabilities of specific tokens from logits.

    Args:
        logits: Model output logits of shape (batch, seq_len, vocab_size).
        labels: Token IDs to gather probabilities for, shape (batch, seq_len).

    Returns:
        Log probabilities of shape (batch, seq_len).
    """
    log_probs = F.log_softmax(logits, dim=-1)
    log_probs_labels = log_probs.gather(dim=-1, index=labels.unsqueeze(-1))
    return log_probs_labels.squeeze(-1)


class DeepSpeedPPOTrainer:
    """PPO trainer for the RLHF training loop.

    Manages the experience generation and policy/value update cycle. Uses
    clipped surrogate objectives for both actor and critic updates.

    Args:
        rlhf_engine: Initialized DeepSpeedRLHFEngine with all four models.
        args: Training arguments namespace.

    Attributes:
        kl_ctl: KL divergence penalty coefficient (default 0.1).
        clip_reward_value: Maximum absolute reward value (default 5).
        cliprange: PPO clipping range for policy ratio (default 0.2).
        cliprange_value: PPO clipping range for value function (default 0.2).
        gamma: Discount factor for GAE (default 1.0).
        lam: GAE lambda parameter (default 0.95).
    """

    def __init__(self, rlhf_engine, args) -> None:
        self.rlhf_engine = rlhf_engine
        self.actor_model = self.rlhf_engine.actor
        self.critic_model = self.rlhf_engine.critic
        self.ref_model = self.rlhf_engine.ref
        self.reward_model = self.rlhf_engine.reward
        self.tokenizer = self.rlhf_engine.tokenizer
        self.args = args
        self.max_answer_seq_len = args.max_answer_seq_len
        self.end_of_conversation_token_id = self.tokenizer(
            args.end_of_conversation_token
        )["input_ids"][-1]
        self.z3_enabled = args.actor_zero_stage == 3
        self.compute_fp32_loss = self.args.compute_fp32_loss

        self.last_generated_experience = None

        # PPO hyperparameters
        self.kl_ctl = 0.1
        self.clip_reward_value = 5
        self.cliprange = 0.2
        self.cliprange_value = 0.2
        self.gamma = 1.0
        self.lam = 0.95
        self.generate_time = 0.0

    def _generate_sequence(
        self, prompts: torch.Tensor, mask: torch.Tensor, step: int
    ) -> Optional[torch.Tensor]:
        """Generate response sequences from the actor model.

        Args:
            prompts: Tokenized prompt tensor.
            mask: Attention mask for prompts.
            step: Current training step (for logging).

        Returns:
            Generated sequences tensor, or None if all outputs are too short.
        """
        max_min_length = self.max_answer_seq_len + prompts.shape[1]

        # Disable sampling for LLaMA to avoid NaN issues
        if self.actor_model.module.config.model_type == "llama":
            kwargs = dict(do_sample=False)
        else:
            kwargs = dict()

        with torch.no_grad():
            seq = self.actor_model.module.generate(
                prompts,
                attention_mask=mask,
                max_length=max_min_length,
                pad_token_id=self.tokenizer.pad_token_id,
                synced_gpus=self.z3_enabled,
                **kwargs,
            )

        # Filter out sequences with no or very short answers
        batch_size = seq.shape[0]
        prompt_length = prompts.shape[1]
        self.prompt_length = prompt_length
        ans = seq[:, prompt_length:]
        valid_ans_len = (ans != self.tokenizer.pad_token_id).sum(dim=-1)

        if self.args.print_answers and (step % self.args.print_answers_interval == 0):
            print(
                f"--- prompt --> step={step}, rank={torch.distributed.get_rank()}, "
                f"{self.tokenizer.batch_decode(prompts, skip_special_tokens=True)}"
            )
            print(
                f"--- ans    --> step={step}, rank={torch.distributed.get_rank()}, "
                f"{self.tokenizer.batch_decode(ans, skip_special_tokens=True)}"
            )

        out_seq = []
        for i in range(batch_size):
            if valid_ans_len[i] <= 1:
                continue
            else:
                out_seq.append(seq[i:i + 1])

        if not out_seq:
            return None

        return torch.cat(out_seq, dim=0)

    def generate_experience(
        self, prompts: torch.Tensor, mask: torch.Tensor, step: int
    ) -> Dict[str, torch.Tensor]:
        """Generate a batch of RLHF experience: sequences, log-probs, values, rewards.

        This is the "rollout" phase of PPO where the actor generates responses
        and all four models score them.

        Args:
            prompts: Batch of tokenized prompts.
            mask: Attention mask for prompts.
            step: Current training step.

        Returns:
            Dictionary containing prompts, logprobs, ref_logprobs, values,
            rewards, input_ids, and attention_mask.
        """
        self.eval()
        generate_start = time.time()
        seq = self._generate_sequence(prompts, mask, step)
        generate_end = time.time()

        if seq is None:
            assert self.last_generated_experience is not None, (
                f"Invalid generated experience at {step=}"
            )
            prompts = self.last_generated_experience["prompts"]
            seq = self.last_generated_experience["seq"]
        else:
            self.last_generated_experience = {"prompts": prompts, "seq": seq}
        self.train()

        pad_token_id = self.tokenizer.pad_token_id
        attention_mask = seq.not_equal(pad_token_id).long()

        with torch.no_grad():
            output = self.actor_model(seq, attention_mask=attention_mask)
            output_ref = self.ref_model(seq, attention_mask=attention_mask)
            reward_score = self.reward_model.forward_value(
                seq, attention_mask, prompt_length=self.prompt_length
            )["chosen_end_scores"].detach()
            values = self.critic_model.forward_value(
                seq, attention_mask, return_value_only=True
            ).detach()[:, :-1]

        logits = output.logits
        logits_ref = output_ref.logits
        if self.compute_fp32_loss:
            logits = logits.to(torch.float)
            logits_ref = logits_ref.to(torch.float)

        self.generate_time = generate_end - generate_start

        return {
            "prompts": prompts,
            "logprobs": gather_log_probs(logits[:, :-1, :], seq[:, 1:]),
            "ref_logprobs": gather_log_probs(logits_ref[:, :-1, :], seq[:, 1:]),
            "value": values,
            "rewards": reward_score,
            "input_ids": seq,
            "attention_mask": attention_mask,
        }

    def compute_rewards(
        self,
        prompts: torch.Tensor,
        log_probs: torch.Tensor,
        ref_log_probs: torch.Tensor,
        reward_score: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-token rewards combining KL penalty and reward model scores.

        The KL penalty discourages the policy from diverging too far from the
        reference model. The reward model score is added at the last token.

        Args:
            prompts: Prompt tensor (for determining answer start position).
            log_probs: Log probs from current actor policy.
            ref_log_probs: Log probs from frozen reference model.
            reward_score: Scalar reward from reward model per sequence.
            action_mask: Mask indicating which tokens are actions (not prompt/pad).

        Returns:
            Per-token reward tensor.
        """
        kl_divergence_estimate = -self.kl_ctl * (log_probs - ref_log_probs)
        rewards = kl_divergence_estimate
        start = prompts.shape[1] - 1
        ends = start + action_mask[:, start:].sum(1) + 1
        reward_clip = torch.clamp(reward_score, -self.clip_reward_value, self.clip_reward_value)
        batch_size = log_probs.shape[0]
        for j in range(batch_size):
            rewards[j, start:ends[j]][-1] += reward_clip[j]
        return rewards

    def train_rlhf(self, inputs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Execute one PPO update step on actor and critic.

        Args:
            inputs: Experience dictionary from generate_experience().

        Returns:
            Tuple of (actor_loss, critic_loss).
        """
        prompts = inputs["prompts"]
        log_probs = inputs["logprobs"]
        ref_log_probs = inputs["ref_logprobs"]
        reward_score = inputs["rewards"]
        values = inputs["value"]
        attention_mask = inputs["attention_mask"]
        seq = inputs["input_ids"]

        start = prompts.size()[-1] - 1
        action_mask = attention_mask[:, 1:]

        old_values = values
        with torch.no_grad():
            old_rewards = self.compute_rewards(
                prompts, log_probs, ref_log_probs, reward_score, action_mask
            )
            ends = start + action_mask[:, start:].sum(1) + 1
            for i in range(old_rewards.shape[0]):
                old_rewards[i, ends[i]:] = 0
                old_values[i, ends[i]:] = 0
            advantages, returns = self.get_advantages_and_returns(old_values, old_rewards, start)

        # Actor update
        batch = {"input_ids": seq, "attention_mask": attention_mask}
        actor_prob = self.actor_model(**batch, use_cache=False).logits
        actor_log_prob = gather_log_probs(actor_prob[:, :-1, :], seq[:, 1:])
        actor_loss = self.actor_loss_fn(
            actor_log_prob[:, start:], log_probs[:, start:], advantages, action_mask[:, start:]
        )
        self.actor_model.backward(actor_loss)

        if not self.args.align_overflow:
            self.actor_model.step()

        # Critic update
        value = self.critic_model.forward_value(
            **batch, return_value_only=True, use_cache=False
        )[:, :-1]
        critic_loss = self.critic_loss_fn(
            value[:, start:], old_values[:, start:], returns, action_mask[:, start:]
        )
        self.critic_model.backward(critic_loss)

        if self.args.align_overflow:
            actor_overflow = self.actor_model.optimizer.check_overflow(external=True)
            critic_overflow = self.critic_model.optimizer.check_overflow(external=True)
            rank = torch.distributed.get_rank()
            if actor_overflow and not critic_overflow:
                self.critic_model.optimizer.skip_step = True
                print_rank_0("OVERFLOW: actor overflow, skipping both steps", rank)
            elif not actor_overflow and critic_overflow:
                self.actor_model.optimizer.skip_step = True
                print_rank_0("OVERFLOW: critic overflow, skipping both steps", rank)
            elif actor_overflow and critic_overflow:
                print_rank_0("OVERFLOW: both overflow, skipping both steps", rank)
            self.actor_model.step()

        self.critic_model.step()

        return actor_loss, critic_loss

    def get_overflow(self) -> Tuple[bool, bool]:
        """Check if actor or critic experienced gradient overflow."""
        if self.args.dtype == "bf16":
            return False, False
        return self.actor_model.optimizer.overflow, self.critic_model.optimizer.overflow

    def actor_loss_fn(
        self,
        logprobs: torch.Tensor,
        old_logprobs: torch.Tensor,
        advantages: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute PPO clipped surrogate policy gradient loss.

        Args:
            logprobs: Log probs from updated actor.
            old_logprobs: Log probs from experience generation.
            advantages: Computed advantages.
            mask: Action mask.

        Returns:
            Scalar policy gradient loss.
        """
        log_ratio = (logprobs - old_logprobs) * mask
        ratio = torch.exp(log_ratio)
        pg_loss1 = -advantages * ratio
        pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - self.cliprange, 1.0 + self.cliprange)
        pg_loss = torch.sum(torch.max(pg_loss1, pg_loss2) * mask) / mask.sum()
        return pg_loss

    def critic_loss_fn(
        self,
        values: torch.Tensor,
        old_values: torch.Tensor,
        returns: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute PPO clipped value function loss.

        Args:
            values: Value estimates from updated critic.
            old_values: Value estimates from experience generation.
            returns: Computed returns (advantages + old values).
            mask: Action mask.

        Returns:
            Scalar value function loss.
        """
        values_clipped = torch.clamp(
            values, old_values - self.cliprange_value, old_values + self.cliprange_value
        )
        if self.compute_fp32_loss:
            values = values.float()
            values_clipped = values_clipped.float()
        vf_loss1 = (values - returns) ** 2
        vf_loss2 = (values_clipped - returns) ** 2
        vf_loss = 0.5 * torch.sum(torch.max(vf_loss1, vf_loss2) * mask) / mask.sum()
        return vf_loss

    def get_advantages_and_returns(
        self, values: torch.Tensor, rewards: torch.Tensor, start: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute GAE advantages and returns.

        Uses Generalized Advantage Estimation with gamma=1.0 and lambda=0.95.

        Args:
            values: Per-token value estimates.
            rewards: Per-token rewards (KL penalty + reward model score).
            start: Index of the first action token.

        Returns:
            Tuple of (advantages, returns) tensors.
        """
        lastgaelam = 0
        advantages_reversed = []
        length = rewards.size()[-1]
        for t in reversed(range(start, length)):
            nextvalues = values[:, t + 1] if t < length - 1 else 0.0
            delta = rewards[:, t] + self.gamma * nextvalues - values[:, t]
            lastgaelam = delta + self.gamma * self.lam * lastgaelam
            advantages_reversed.append(lastgaelam)
        advantages = torch.stack(advantages_reversed[::-1], dim=1)
        returns = advantages + values[:, start:]
        return advantages.detach(), returns

    def _validate_training_mode(self) -> None:
        assert self.actor_model.module.training
        assert self.critic_model.module.training

    def _validate_evaluation_mode(self) -> None:
        assert not self.actor_model.module.training
        assert not self.critic_model.module.training
        assert not self.ref_model.module.training
        assert not self.reward_model.module.training

    def train(self) -> None:
        """Set actor and critic to training mode."""
        self.actor_model.train()
        self.critic_model.train()

    def eval(self) -> None:
        """Set all models to evaluation mode."""
        self.actor_model.eval()
        self.critic_model.eval()
        self.reward_model.eval()
        self.ref_model.eval()

    def dump_model_norms(self, tag: str) -> None:
        """Print L2 norms of all four models for debugging."""
        actor_model_norm = get_model_norm(self.actor_model)
        ref_model_norm = get_model_norm(self.ref_model)
        critic_model_norm = get_model_norm(self.critic_model)
        reward_model_norm = get_model_norm(self.reward_model)
        print_all_ranks(f"{tag} global_actor_model_norm", actor_model_norm, self.args.local_rank)
        print_all_ranks(f"{tag} global_ref_model_norm", ref_model_norm, self.args.local_rank)
        print_all_ranks(f"{tag} global_critic_model_norm", critic_model_norm, self.args.local_rank)
        print_all_ranks(f"{tag} global_reward_model_norm", reward_model_norm, self.args.local_rank)


class DeepSpeedPPOTrainerUnsupervised(DeepSpeedPPOTrainer):
    """Extended PPO trainer with optional unsupervised language modeling loss.

    Adds a train_unsupervised() method that computes a standard causal LM
    loss on unlabeled text, which can be mixed with the RLHF loss for stability.
    """

    def train_unsupervised(self, inputs: dict, unsup_coef: float) -> torch.Tensor:
        """Compute unsupervised causal LM loss on the actor model.

        Args:
            inputs: Tokenized text batch with input_ids, attention_mask, labels.
            unsup_coef: Coefficient for mixing unsupervised loss.

        Returns:
            The unsupervised loss value.
        """
        self._validate_training_mode()
        outputs = self.actor_model(**inputs, use_cache=False)
        loss = outputs.loss
        self.actor_model.backward(unsup_coef * loss)
        self.actor_model.step()
        return loss
