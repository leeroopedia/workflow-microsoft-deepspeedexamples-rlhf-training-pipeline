#!/usr/bin/env python3
"""Basic import tests to verify module structure is correct."""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_config_imports():
    from config.ds_config import get_train_ds_config, get_eval_ds_config
    assert callable(get_train_ds_config)
    assert callable(get_eval_ds_config)


def test_data_imports():
    from src.data.data_utils import (
        create_prompt_dataset,
        DataCollatorReward,
        DataCollatorRLHF,
        MiniDataset,
        PromptDataset,
    )
    assert callable(create_prompt_dataset)
    # Test MiniDataset basic functionality
    md = MiniDataset(max_size=2, small_batch_size=1)
    assert md.dataset == []
    md.add([1, 2, 3])
    assert len(md.dataset) == 1


def test_model_imports():
    from src.models.reward_model import RewardModel
    from src.models.model_utils import create_hf_model, create_critic_model
    assert callable(create_hf_model)
    assert callable(create_critic_model)


def test_module_imports():
    from src.modules.lora import (
        LinearLayer_LoRA,
        convert_linear_layer_to_lora,
        convert_lora_to_linear_layer,
        only_optimize_lora_parameters,
        make_model_gradient_checkpointing_compatible,
    )
    assert callable(convert_linear_layer_to_lora)


def test_rlhf_imports():
    from src.rlhf.rlhf_engine import DeepSpeedRLHFEngine
    from src.rlhf.ppo_trainer import DeepSpeedPPOTrainer, DeepSpeedPPOTrainerUnsupervised
    assert DeepSpeedRLHFEngine is not None
    assert DeepSpeedPPOTrainer is not None


def test_utils_imports():
    from src.utils.common import (
        print_rank_0,
        is_rank_0,
        to_device,
        set_random_seed,
        get_optimizer_grouped_parameters,
        MovingAverage,
        ExponentialMovingAverage,
    )
    # Test MovingAverage
    ma = MovingAverage()
    assert ma.update(10) == 10
    assert ma.update(20) == 15

    # Test ExponentialMovingAverage
    ema = ExponentialMovingAverage(alpha=0.9)
    ema.update(10)
    assert ema.get() is not None


if __name__ == "__main__":
    test_config_imports()
    print("config imports OK")

    test_data_imports()
    print("data imports OK")

    test_model_imports()
    print("model imports OK")

    test_module_imports()
    print("module imports OK")

    test_rlhf_imports()
    print("rlhf imports OK")

    test_utils_imports()
    print("utils imports OK")

    print("\nAll import tests passed!")
