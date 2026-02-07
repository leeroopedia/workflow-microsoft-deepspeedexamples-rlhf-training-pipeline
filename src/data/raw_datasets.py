# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

"""
Raw dataset adapters for the RLHF training pipeline.

Provides a unified interface for multiple HuggingFace datasets, normalizing
their different formats into a standard prompt/chosen/rejected structure
needed by the three RLHF training phases.

Supported datasets include Dahoas/rm-static, Anthropic HH-RLHF, OpenAI WebGPT,
Stanford SHP, and several Chinese/Japanese datasets.
"""

import re
from typing import Optional

from datasets import load_dataset
from torch.utils.data import Subset


class PromptRawDataset:
    """Base class for dataset adapters.

    Subclasses implement get_train_data(), get_eval_data(), and the
    prompt/chosen/rejected extraction methods for each specific dataset format.

    Args:
        output_path: Path for caching dataset splits.
        seed: Random seed for reproducible splits.
        local_rank: Current process rank (for distributed split computation).
        dataset_name: HuggingFace dataset identifier.
    """

    def __init__(self, output_path: str, seed: int, local_rank: int, dataset_name: str) -> None:
        self.output_path = output_path
        self.seed = seed
        self.local_rank = local_rank
        self.dataset_name = dataset_name
        self.dataset_name_clean = dataset_name.replace("/", "_")
        self.raw_datasets = load_dataset(dataset_name)

    def get_train_data(self):
        return self.raw_datasets["train"]

    def get_eval_data(self):
        return self.raw_datasets["validation"]

    def get_prompt(self, sample) -> Optional[str]:
        raise NotImplementedError

    def get_chosen(self, sample) -> Optional[str]:
        raise NotImplementedError

    def get_rejected(self, sample) -> Optional[str]:
        raise NotImplementedError

    def get_prompt_and_chosen(self, sample) -> Optional[str]:
        raise NotImplementedError

    def get_prompt_and_rejected(self, sample) -> Optional[str]:
        raise NotImplementedError


class DahoasRmstaticDataset(PromptRawDataset):
    """Adapter for Dahoas/rm-static preference dataset."""

    def __init__(self, output_path, seed, local_rank, dataset_name):
        super().__init__(output_path, seed, local_rank, dataset_name)
        self.dataset_name = "Dahoas/rm-static"
        self.dataset_name_clean = "Dahoas_rm_static"

    def get_train_data(self):
        return self.raw_datasets["train"]

    def get_eval_data(self):
        return self.raw_datasets["test"]

    def get_prompt(self, sample):
        return sample["prompt"]

    def get_chosen(self, sample):
        return sample["chosen"]

    def get_rejected(self, sample):
        return sample["rejected"]

    def get_prompt_and_chosen(self, sample):
        return sample["prompt"] + sample["chosen"]

    def get_prompt_and_rejected(self, sample):
        return sample["prompt"] + sample["rejected"]


class DahoasFullhhrlhfDataset(PromptRawDataset):
    """Adapter for Dahoas/full-hh-rlhf preference dataset."""

    def __init__(self, output_path, seed, local_rank, dataset_name):
        super().__init__(output_path, seed, local_rank, dataset_name)
        self.dataset_name = "Dahoas/full-hh-rlhf"
        self.dataset_name_clean = "Dahoas_full_hh_rlhf"

    def get_train_data(self):
        return self.raw_datasets["train"]

    def get_eval_data(self):
        return self.raw_datasets["test"]

    def get_prompt(self, sample):
        return sample["prompt"]

    def get_chosen(self, sample):
        return sample["chosen"]

    def get_rejected(self, sample):
        return sample["rejected"]

    def get_prompt_and_chosen(self, sample):
        return sample["prompt"] + sample["chosen"]

    def get_prompt_and_rejected(self, sample):
        return sample["prompt"] + sample["rejected"]


class DahoasSyntheticinstructgptjpairwiseDataset(PromptRawDataset):
    """Adapter for Dahoas/synthetic-instruct-gptj-pairwise dataset."""

    def __init__(self, output_path, seed, local_rank, dataset_name):
        super().__init__(output_path, seed, local_rank, dataset_name)
        self.dataset_name = "Dahoas/synthetic-instruct-gptj-pairwise"
        self.dataset_name_clean = "Dahoas_synthetic_instruct_gptj_pairwise"

    def get_train_data(self):
        from src.data.data_utils import get_raw_dataset_split_index
        dataset = self.raw_datasets["train"]
        index = get_raw_dataset_split_index(
            self.local_rank, self.output_path, self.dataset_name_clean,
            self.seed, "train_eval", "9,1", 0, len(dataset),
        )
        return Subset(dataset, index)

    def get_eval_data(self):
        from src.data.data_utils import get_raw_dataset_split_index
        dataset = self.raw_datasets["train"]
        index = get_raw_dataset_split_index(
            self.local_rank, self.output_path, self.dataset_name_clean,
            self.seed, "train_eval", "9,1", 1, len(dataset),
        )
        return Subset(dataset, index)

    def get_prompt(self, sample):
        return " Human: " + sample["prompt"] + " Assistant:"

    def get_chosen(self, sample):
        return " " + sample["chosen"]

    def get_rejected(self, sample):
        return " " + sample["rejected"]

    def get_prompt_and_chosen(self, sample):
        return " Human: " + sample["prompt"] + " Assistant: " + sample["chosen"]

    def get_prompt_and_rejected(self, sample):
        return " Human: " + sample["prompt"] + " Assistant: " + sample["rejected"]


class YitingxieRlhfrewarddatasetsDataset(PromptRawDataset):
    """Adapter for yitingxie/rlhf-reward-datasets."""

    def __init__(self, output_path, seed, local_rank, dataset_name):
        super().__init__(output_path, seed, local_rank, dataset_name)
        self.dataset_name = "yitingxie/rlhf-reward-datasets"
        self.dataset_name_clean = "yitingxie_rlhf_reward_datasets"

    def get_train_data(self):
        return self.raw_datasets["train"]

    def get_eval_data(self):
        return self.raw_datasets["test"]

    def get_prompt(self, sample):
        return sample["prompt"] + "Assistant:"

    def get_chosen(self, sample):
        return sample["chosen"].split("Assistant:")[-1]

    def get_rejected(self, sample):
        return sample["rejected"].split("Assistant:")[-1]

    def get_prompt_and_chosen(self, sample):
        return sample["prompt"] + sample["chosen"]

    def get_prompt_and_rejected(self, sample):
        return sample["prompt"] + sample["rejected"]


class OpenaiWebgptcomparisonsDataset(PromptRawDataset):
    """Adapter for openai/webgpt_comparisons dataset."""

    def __init__(self, output_path, seed, local_rank, dataset_name):
        super().__init__(output_path, seed, local_rank, dataset_name)
        self.dataset_name = "openai/webgpt_comparisons"
        self.dataset_name_clean = "openai_webgpt_comparisons"

    def get_train_data(self):
        from src.data.data_utils import get_raw_dataset_split_index
        dataset = self.raw_datasets["train"]
        index = get_raw_dataset_split_index(
            self.local_rank, self.output_path, self.dataset_name_clean,
            self.seed, "train_eval", "9,1", 0, len(dataset),
        )
        return Subset(dataset, index)

    def get_eval_data(self):
        from src.data.data_utils import get_raw_dataset_split_index
        dataset = self.raw_datasets["train"]
        index = get_raw_dataset_split_index(
            self.local_rank, self.output_path, self.dataset_name_clean,
            self.seed, "train_eval", "9,1", 1, len(dataset),
        )
        return Subset(dataset, index)

    def get_prompt(self, sample):
        return " Human: " + sample["question"]["full_text"] + " Assistant:"

    def get_chosen(self, sample):
        if float(sample["score_0"]) >= float(sample["score_1"]):
            response = sample["answer_0"]
        else:
            response = sample["answer_1"]
        response = re.sub(r" [\(\[].*?[\)\]]", "", response)
        response = re.sub(r"[\(\[].*?[\)\]]", "", response)
        return " " + response

    def get_rejected(self, sample):
        if float(sample["score_0"]) < float(sample["score_1"]):
            response = sample["answer_0"]
        else:
            response = sample["answer_1"]
        response = re.sub(r" [\(\[].*?[\)\]]", "", response)
        response = re.sub(r"[\(\[].*?[\)\]]", "", response)
        return " " + response

    def get_prompt_and_chosen(self, sample):
        if float(sample["score_0"]) >= float(sample["score_1"]):
            response = sample["answer_0"]
        else:
            response = sample["answer_1"]
        response = re.sub(r" [\(\[].*?[\)\]]", "", response)
        response = re.sub(r"[\(\[].*?[\)\]]", "", response)
        return " Human: " + sample["question"]["full_text"] + " Assistant: " + response

    def get_prompt_and_rejected(self, sample):
        if float(sample["score_0"]) < float(sample["score_1"]):
            response = sample["answer_0"]
        else:
            response = sample["answer_1"]
        response = re.sub(r" [\(\[].*?[\)\]]", "", response)
        response = re.sub(r"[\(\[].*?[\)\]]", "", response)
        return " Human: " + sample["question"]["full_text"] + " Assistant: " + response


class StanfordnlpSHPDataset(PromptRawDataset):
    """Adapter for stanfordnlp/SHP preference dataset."""

    def __init__(self, output_path, seed, local_rank, dataset_name):
        super().__init__(output_path, seed, local_rank, dataset_name)
        self.dataset_name = "stanfordnlp/SHP"
        self.dataset_name_clean = "stanfordnlp_SHP"

    def get_train_data(self):
        return self.raw_datasets["train"]

    def get_eval_data(self):
        return self.raw_datasets["validation"]

    def get_prompt(self, sample):
        return " Human: " + sample["history"] + " Assistant:"

    def get_chosen(self, sample):
        response = sample["human_ref_A"] if int(sample["labels"]) == 1 else sample["human_ref_B"]
        return " " + response

    def get_rejected(self, sample):
        response = sample["human_ref_B"] if int(sample["labels"]) == 1 else sample["human_ref_A"]
        return " " + response

    def get_prompt_and_chosen(self, sample):
        response = sample["human_ref_A"] if int(sample["labels"]) == 1 else sample["human_ref_B"]
        return " Human: " + sample["history"] + " Assistant: " + response

    def get_prompt_and_rejected(self, sample):
        response = sample["human_ref_B"] if int(sample["labels"]) == 1 else sample["human_ref_A"]
        return " Human: " + sample["history"] + " Assistant: " + response


class LocalJsonFileDataset(PromptRawDataset):
    """Adapter for local JSON file datasets.

    Expects train.json and eval.json files at chat_path/data/.
    """

    def __init__(self, output_path, seed, local_rank, dataset_name, chat_path=""):
        super(PromptRawDataset, self).__init__()
        self.output_path = output_path
        self.seed = seed
        self.local_rank = local_rank
        self.dataset_name = "local/jsonfile"
        self.dataset_name_clean = "jsonfile"
        self.raw_datasets = load_dataset(
            "json",
            data_files={
                "train": chat_path + "/data/train.json",
                "eval": chat_path + "/data/eval.json",
            },
        )

    def get_train_data(self):
        return self.raw_datasets["train"] if self.raw_datasets["train"] is not None else None

    def get_eval_data(self):
        return self.raw_datasets["eval"] if self.raw_datasets["eval"] is not None else None

    def get_prompt(self, sample):
        return " " + sample["prompt"] if sample["prompt"] is not None else None

    def get_chosen(self, sample):
        return " " + sample["chosen"] if sample["chosen"] is not None else None

    def get_rejected(self, sample):
        return " " + sample["rejected"] if sample["rejected"] is not None else None

    def get_prompt_and_chosen(self, sample):
        if sample["prompt"] is not None and sample["chosen"] is not None:
            return " " + sample["prompt"] + " " + sample["chosen"]
        return None

    def get_prompt_and_rejected(self, sample):
        if sample["prompt"] is not None and sample["rejected"] is not None:
            return " " + sample["prompt"] + " " + sample["rejected"]
        return None
