# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

"""
Data utilities for the RLHF training pipeline.

Provides dataset loading, tokenization, and batching utilities for all three
training phases: SFT (Phase 1), Reward Model (Phase 2), and RLHF/PPO (Phase 3).
"""

import os
import hashlib
from typing import List, Optional, Tuple

import torch
from torch.utils.data import Dataset, Subset, ConcatDataset
import numpy as np

from src.data.raw_datasets import (
    PromptRawDataset,
    DahoasRmstaticDataset,
    DahoasFullhhrlhfDataset,
    DahoasSyntheticinstructgptjpairwiseDataset,
    YitingxieRlhfrewarddatasetsDataset,
    OpenaiWebgptcomparisonsDataset,
    StanfordnlpSHPDataset,
    LocalJsonFileDataset,
)


# Registry mapping dataset names to adapter classes
DATASET_REGISTRY = {
    "Dahoas/rm-static": DahoasRmstaticDataset,
    "Dahoas/full-hh-rlhf": DahoasFullhhrlhfDataset,
    "Dahoas/synthetic-instruct-gptj-pairwise": DahoasSyntheticinstructgptjpairwiseDataset,
    "yitingxie/rlhf-reward-datasets": YitingxieRlhfrewarddatasetsDataset,
    "openai/webgpt_comparisons": OpenaiWebgptcomparisonsDataset,
    "stanfordnlp/SHP": StanfordnlpSHPDataset,
}


def get_raw_dataset(
    dataset_name: str,
    output_path: str,
    seed: int,
    local_rank: int,
) -> PromptRawDataset:
    """Factory function for creating dataset adapters.

    Args:
        dataset_name: HuggingFace dataset identifier.
        output_path: Path for caching.
        seed: Random seed.
        local_rank: Current process rank.

    Returns:
        Initialized dataset adapter.

    Raises:
        RuntimeError: If dataset_name is not recognized.
    """
    if dataset_name in DATASET_REGISTRY:
        return DATASET_REGISTRY[dataset_name](output_path, seed, local_rank, dataset_name)
    elif "local/jsonfile" in dataset_name:
        chat_path = os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir, os.path.pardir))
        return LocalJsonFileDataset(output_path, seed, local_rank, dataset_name, chat_path)
    else:
        raise RuntimeError(
            f"Dataset '{dataset_name}' not recognized. Available: {list(DATASET_REGISTRY.keys())}"
        )


def get_shuffle_idx(seed: int, size: int) -> np.ndarray:
    """Generate a shuffled index array with a fixed seed."""
    rng = np.random.RandomState(seed)
    idx = np.arange(size)
    rng.shuffle(idx)
    return idx


def get_raw_dataset_split_index(
    local_rank: int,
    output_path: str,
    dataset_name: str,
    seed: int,
    split_name: str,
    data_split: str,
    split_index: int,
    data_size: int,
) -> List[int]:
    """Compute reproducible train/eval split indices.

    Uses a SHA256 hash of configuration to cache split indices on disk.

    Args:
        local_rank: Current process rank.
        output_path: Directory for caching index files.
        dataset_name: Clean dataset name.
        seed: Random seed.
        split_name: Name for this split (e.g., "train_eval").
        data_split: Comma-separated ratio string (e.g., "9,1").
        split_index: Which split to return (0-indexed).
        data_size: Total dataset size.

    Returns:
        List of integer indices for the requested split.
    """
    index_file_name = f"{output_path}/{dataset_name}_seed{seed}_{split_name}_{data_split}_{split_index}.npy"
    fname_hash = hashlib.sha256(index_file_name.encode("utf-8")).hexdigest()
    index_file_name = f"{output_path}/{fname_hash}.npy"

    if os.path.isfile(index_file_name):
        return np.load(index_file_name, allow_pickle=True).tolist()

    # Compute split boundaries from ratio string
    splits = [float(s) for s in data_split.split(",")]
    total_ratio = sum(splits)
    splits = [s / total_ratio for s in splits]

    splits_index = [0]
    for i, fraction in enumerate(splits):
        splits_index.append(splits_index[-1] + int(np.ceil(fraction * data_size)))
    splits_index[-1] = data_size  # Ensure we don't exceed dataset size

    shuffled_idx = get_shuffle_idx(seed, data_size)
    result = shuffled_idx[splits_index[split_index]:splits_index[split_index + 1]].tolist()

    # Only rank 0 writes the cache file
    if local_rank <= 0:
        os.makedirs(output_path, exist_ok=True)
        np.save(index_file_name, np.array(result))

    return result


class PromptDataset(Dataset):
    """Unified dataset class for all three RLHF training phases.

    Phase 1 (SFT): Returns tokenized prompt+chosen pairs with labels.
    Phase 2 (Reward): Returns tokenized chosen and rejected pairs.
    Phase 3 (RLHF): Returns tokenized prompts only (for generation).

    Args:
        prompt_dataset: List of tokenized prompt sequences.
        chosen_dataset: List of tokenized chosen response sequences.
        reject_dataset: List of tokenized rejected response sequences.
        pad_token_id: Token ID used for padding.
        train_phase: Training phase (1=SFT, 2=Reward, 3=RLHF).
    """

    def __init__(
        self,
        prompt_dataset: list,
        chosen_dataset: list,
        reject_dataset: list,
        pad_token_id: int,
        train_phase: int,
    ) -> None:
        super().__init__()
        self.prompt_dataset = prompt_dataset
        self.chosen_dataset = chosen_dataset
        self.reject_dataset = reject_dataset
        self.pad_token_id = pad_token_id
        self.train_phase = train_phase

    def __len__(self) -> int:
        if self.train_phase == 1:
            return len(self.chosen_dataset)
        elif self.train_phase == 2:
            return len(self.chosen_dataset)
        else:
            return len(self.prompt_dataset)

    def __getitem__(self, idx: int) -> dict:
        if self.train_phase == 1:
            return {
                "input_ids": self.chosen_dataset[idx]["input_ids"],
                "attention_mask": self.chosen_dataset[idx]["attention_mask"],
                "labels": self.chosen_dataset[idx]["input_ids"],
            }
        elif self.train_phase == 2:
            return (
                self.chosen_dataset[idx]["input_ids"],
                self.chosen_dataset[idx]["attention_mask"],
                self.reject_dataset[idx]["input_ids"],
                self.reject_dataset[idx]["attention_mask"],
            )
        else:
            return {
                "input_ids": self.prompt_dataset[idx]["input_ids"],
                "attention_mask": self.prompt_dataset[idx]["attention_mask"],
            }


def create_dataset_split(
    current_dataset: PromptRawDataset,
    raw_dataset,
    train_phase: int,
    tokenizer,
    end_of_conversation_token: str,
    max_seq_len: int,
) -> Tuple[list, list, list]:
    """Tokenize a raw dataset split for a given training phase.

    Args:
        current_dataset: Dataset adapter for extracting prompt/chosen/rejected.
        raw_dataset: Iterable of raw samples.
        train_phase: Training phase (1, 2, or 3).
        tokenizer: HuggingFace tokenizer.
        end_of_conversation_token: Token appended at conversation end.
        max_seq_len: Maximum sequence length for tokenization.

    Returns:
        Tuple of (prompt_dataset, chosen_dataset, reject_dataset) token lists.
    """
    prompt_dataset = []
    chosen_dataset = []
    reject_dataset = []

    for i, raw_sample in enumerate(raw_dataset):
        if train_phase == 1:
            # SFT: tokenize prompt + chosen response
            chosen_sentence = current_dataset.get_prompt_and_chosen(raw_sample)
            if chosen_sentence is not None:
                chosen_sentence += end_of_conversation_token
                chosen_token = tokenizer(
                    chosen_sentence,
                    max_length=max_seq_len,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                chosen_token["input_ids"] = chosen_token["input_ids"].squeeze(0)
                chosen_token["attention_mask"] = chosen_token["attention_mask"].squeeze(0)
                chosen_dataset.append(chosen_token)

        elif train_phase == 2:
            # Reward model: tokenize both chosen and rejected
            chosen_sentence = current_dataset.get_prompt_and_chosen(raw_sample)
            reject_sentence = current_dataset.get_prompt_and_rejected(raw_sample)
            if chosen_sentence is not None and reject_sentence is not None:
                chosen_sentence += end_of_conversation_token
                reject_sentence += end_of_conversation_token
                chosen_token = tokenizer(
                    chosen_sentence,
                    max_length=max_seq_len,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                reject_token = tokenizer(
                    reject_sentence,
                    max_length=max_seq_len,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                chosen_token["input_ids"] = chosen_token["input_ids"].squeeze(0)
                chosen_token["attention_mask"] = chosen_token["attention_mask"].squeeze(0)
                reject_token["input_ids"] = reject_token["input_ids"].squeeze(0)
                reject_token["attention_mask"] = reject_token["attention_mask"].squeeze(0)
                chosen_dataset.append(chosen_token)
                reject_dataset.append(reject_token)

        elif train_phase == 3:
            # RLHF: tokenize prompt only (left-padded for generation)
            prompt = current_dataset.get_prompt(raw_sample)
            if prompt is not None:
                prompt_token = tokenizer(prompt, return_tensors="pt")
                prompt_token["input_ids"] = prompt_token["input_ids"]
                prompt_token["attention_mask"] = prompt_token["attention_mask"]
                # Pad/truncate to max length for batching
                pad_length = max_seq_len - prompt_token["input_ids"].shape[1]
                if pad_length > 0:
                    prompt_token["input_ids"] = torch.cat([
                        torch.full((1, pad_length), tokenizer.pad_token_id, dtype=torch.long),
                        prompt_token["input_ids"],
                    ], dim=1)
                    prompt_token["attention_mask"] = torch.cat([
                        torch.zeros(1, pad_length, dtype=torch.long),
                        prompt_token["attention_mask"],
                    ], dim=1)
                else:
                    prompt_token["input_ids"] = prompt_token["input_ids"][:, :max_seq_len]
                    prompt_token["attention_mask"] = prompt_token["attention_mask"][:, :max_seq_len]
                prompt_token["input_ids"] = prompt_token["input_ids"].squeeze(0)
                prompt_token["attention_mask"] = prompt_token["attention_mask"].squeeze(0)
                prompt_dataset.append(prompt_token)

    return prompt_dataset, chosen_dataset, reject_dataset


def create_prompt_dataset(
    local_rank: int,
    data_path: List[str],
    data_split: str,
    output_path: str,
    train_phase: int,
    seed: int,
    tokenizer,
    max_seq_len: int,
    end_of_conversation_token: str = "<|endoftext|>",
    sft_only_data_path: Optional[List[str]] = None,
    reload: bool = False,
) -> Tuple[Dataset, Dataset]:
    """Create train and eval datasets for a given RLHF training phase.

    Loads one or more HuggingFace datasets, splits them according to data_split
    ratios, and tokenizes for the specified training phase.

    Args:
        local_rank: Current process rank for distributed training.
        data_path: List of HuggingFace dataset names.
        data_split: Comma-separated ratio string (e.g., "2,4,4").
        output_path: Directory for caching tokenized datasets.
        train_phase: Training phase (1=SFT, 2=Reward, 3=RLHF).
        seed: Random seed for reproducibility.
        tokenizer: HuggingFace tokenizer.
        max_seq_len: Maximum sequence length.
        end_of_conversation_token: Token appended to conversation ends.
        sft_only_data_path: Additional SFT-only datasets (phase 1 only).
        reload: Force reload instead of using cache.

    Returns:
        Tuple of (train_dataset, eval_dataset).
    """
    if sft_only_data_path is None:
        sft_only_data_path = []

    os.makedirs(output_path, exist_ok=True)

    # Build a cache key from the configuration
    fname = "_".join(data_path)
    cache_key = f"{fname}_{data_split}_{train_phase}_{seed}_{max_seq_len}_{tokenizer.name_or_path}"
    tokenizer_hash = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    train_fname = f"{output_path}/traindata_{tokenizer_hash}.pt"
    eval_fname = f"{output_path}/evaldata_{tokenizer_hash}.pt"

    # Use cache if available
    if not reload and os.path.isfile(train_fname) and os.path.isfile(eval_fname):
        train_dataset = torch.load(train_fname)
        eval_dataset = torch.load(eval_fname)
        return train_dataset, eval_dataset

    train_datasets = []
    eval_datasets = []

    for d_path in data_path:
        raw_dataset = get_raw_dataset(d_path, output_path, seed, local_rank)
        train_data = raw_dataset.get_train_data()
        train_index = get_raw_dataset_split_index(
            local_rank, output_path, raw_dataset.dataset_name_clean,
            seed, "train", data_split, train_phase - 1, len(train_data),
        )
        train_subset = Subset(train_data, train_index)
        prompt_data, chosen_data, reject_data = create_dataset_split(
            raw_dataset, train_subset, train_phase, tokenizer,
            end_of_conversation_token, max_seq_len,
        )
        train_datasets.append(
            PromptDataset(prompt_data, chosen_data, reject_data,
                          tokenizer.pad_token_id, train_phase)
        )

        eval_data = raw_dataset.get_eval_data()
        eval_index = get_raw_dataset_split_index(
            local_rank, output_path, raw_dataset.dataset_name_clean,
            seed, "eval", data_split, train_phase - 1, len(eval_data),
        )
        eval_subset = Subset(eval_data, eval_index)
        prompt_data, chosen_data, reject_data = create_dataset_split(
            raw_dataset, eval_subset, train_phase, tokenizer,
            end_of_conversation_token, max_seq_len,
        )
        eval_datasets.append(
            PromptDataset(prompt_data, chosen_data, reject_data,
                          tokenizer.pad_token_id, train_phase)
        )

    train_dataset = ConcatDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
    eval_dataset = ConcatDataset(eval_datasets) if len(eval_datasets) > 1 else eval_datasets[0]

    # Cache to disk
    if local_rank <= 0:
        torch.save(train_dataset, train_fname)
        torch.save(eval_dataset, eval_fname)

    return train_dataset, eval_dataset


class DataCollatorReward:
    """Data collator for reward model training.

    Stacks chosen and rejected pairs into a single batch where the first half
    is chosen and second half is rejected.
    """

    def __call__(self, data):
        batch = {"input_ids": torch.cat([
            f[0] for f in data
        ] + [f[2] for f in data]),
            "attention_mask": torch.cat([
                f[1] for f in data
            ] + [f[3] for f in data]),
        }
        return batch


class DataCollatorRLHF:
    """Data collator for RLHF prompt batching.

    Handles proper padding and attention mask construction for
    prompt-only batches used in the generation step of PPO.

    Args:
        max_token_len: Maximum total token length (prompt + answer).
        inference_tp_size: Tensor parallelism size for inference.
    """

    def __init__(self, max_token_len: int, inference_tp_size: int = 1) -> None:
        self.max_token_len = max_token_len
        self.inference_tp_size = inference_tp_size

    def __call__(self, data):
        batch = {}
        pad_token_id = data[-1]["input_ids"][-1]  # Assume pad is the last token

        prompt = [f["input_ids"] for f in data]
        prompt_mask = [f["attention_mask"] for f in data]

        prompt_tensor = torch.stack(prompt)
        prompt_mask_tensor = torch.stack(prompt_mask)

        batch["prompt"] = prompt_tensor
        batch["prompt_att_mask"] = prompt_mask_tensor

        return batch


class MiniDataset:
    """Splits large experience batches into smaller mini-batches for PPO training.

    During RLHF, the experience generation step may produce a large batch that
    needs to be broken into smaller pieces for the PPO update step.

    Args:
        max_size: Maximum buffer size before yielding mini-batches.
        small_batch_size: Size of each mini-batch.
    """

    def __init__(self, max_size: int, small_batch_size: int) -> None:
        self.dataset = []
        self.max_size = max_size
        self.small_batch_size = small_batch_size

    def seperate(self):
        """Split the accumulated buffer into mini-batches.

        Returns:
            List of mini-batch lists, or empty list if buffer is empty.
        """
        small_dataset = []
        for large_batch in self.dataset:
            if type(large_batch) == list or type(large_batch) == tuple:
                large_size = len(large_batch)
            elif type(large_batch) == dict:
                large_size = len(large_batch[list(large_batch.keys())[0]])
            else:
                large_size = large_batch.shape[0]

            for i in range(0, large_size, self.small_batch_size):
                if type(large_batch) == list or type(large_batch) == tuple:
                    small_dataset.append(large_batch[i:i + self.small_batch_size])
                elif type(large_batch) == dict:
                    small_dataset.append({
                        k: v[i:i + self.small_batch_size]
                        for k, v in large_batch.items()
                    })
                else:
                    small_dataset.append(large_batch[i:i + self.small_batch_size])
        self.free()
        return small_dataset

    def add(self, data):
        """Add data to the buffer.

        Returns:
            Mini-batch list if buffer is full, None otherwise.
        """
        if len(self.dataset) < self.max_size:
            self.dataset.append(data)
        if len(self.dataset) >= self.max_size:
            return self.seperate()
        return None

    def free(self):
        """Clear the buffer."""
        self.dataset = []
