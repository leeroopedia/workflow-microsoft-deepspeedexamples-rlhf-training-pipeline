# DeepSpeed-Chat RLHF Training Pipeline

> End-to-end Reinforcement Learning from Human Feedback (RLHF) pipeline for aligning Large Language Models using DeepSpeed-Chat.

## Overview

### What is this?

A complete three-stage training pipeline that transforms a pretrained language model into one that follows human instructions and preferences. It implements the InstructGPT methodology: first teach the model to follow instructions (supervised fine-tuning), then train a model that judges response quality (reward model), and finally optimize the instruction-following model using those quality judgments (PPO-based reinforcement learning).

### Why use this?

Training an instruction-following LLM from scratch requires coordinating multiple training stages, managing four simultaneous models during RLHF, and handling distributed GPU memory efficiently. Without this pipeline, you'd need to build each stage independently, manage complex model lifecycle handoffs, and solve the engineering challenge of fitting four large models in memory during PPO training. DeepSpeed's ZeRO optimization makes it possible to train models from 1.3B to 175B parameters on available hardware.

### When to use this?

Use this when you need to align a pretrained language model (OPT, LLaMA-2, BLOOM, etc.) to follow instructions and produce helpful responses. You should have access to instruction-following datasets and human preference data.

**Example use cases:**
- Align an open-source base model to be a helpful chat assistant
- Fine-tune a domain-specific model on custom instruction/preference data
- Reproduce InstructGPT-style training with different base models
- Experiment with RLHF hyperparameters (KL penalty, PPO clipping, etc.)

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA 11.7+ with compatible NVIDIA GPU(s)
- At least 24GB GPU memory for OPT-1.3B (more for larger models)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-microsoft-deepspeedexamples-rlhf-training-pipeline.git
cd workflow-microsoft-deepspeedexamples-rlhf-training-pipeline
pip install -r requirements.txt
```

### Basic Usage

**Run the full pipeline end-to-end (all 3 steps):**

```bash
python scripts/run_e2e.py \
    --actor_model facebook/opt-1.3b \
    --reward_model facebook/opt-350m \
    --output_dir ./output
```

**Or run each step individually:**

```bash
# Step 1: Supervised Fine-Tuning
deepspeed scripts/run_sft.py \
    --model_name_or_path facebook/opt-1.3b \
    --data_path Dahoas/rm-static \
    --output_dir ./output/step1_sft

# Step 2: Reward Model Training
deepspeed scripts/run_reward.py \
    --model_name_or_path facebook/opt-350m \
    --data_path Dahoas/rm-static \
    --output_dir ./output/step2_reward

# Step 3: RLHF/PPO Training
deepspeed scripts/run_rlhf.py \
    --actor_model_name_or_path ./output/step1_sft \
    --critic_model_name_or_path ./output/step2_reward \
    --output_dir ./output/step3_rlhf

# Evaluate the result
python scripts/evaluate.py \
    --model_name_or_path_baseline facebook/opt-1.3b \
    --model_name_or_path_finetune ./output/step3_rlhf
```

---

## Project Structure

```
workflow-microsoft-deepspeedexamples-rlhf-training-pipeline/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── __init__.py
│   ├── ds_config.py              # DeepSpeed ZeRO/hybrid engine config generation
│   └── default.yaml              # Default hyperparameters for all 3 steps
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_utils.py         # Dataset loading, tokenization, collators, MiniDataset
│   │   └── raw_datasets.py       # Adapters for 7+ HuggingFace preference datasets
│   ├── models/
│   │   ├── __init__.py
│   │   ├── model_utils.py        # HF model creation with ZeRO-3 integration
│   │   └── reward_model.py       # RewardModel: base LM + linear value head
│   ├── rlhf/
│   │   ├── __init__.py
│   │   ├── rlhf_engine.py        # 4-model engine (actor, ref, critic, reward)
│   │   └── ppo_trainer.py        # PPO training with GAE and clipped objectives
│   ├── modules/
│   │   ├── __init__.py
│   │   └── lora.py               # LoRA implementation for parameter-efficient training
│   └── utils/
│       ├── __init__.py
│       └── common.py             # Distributed utils, tokenizer, model saving
├── scripts/
│   ├── run_sft.py                # Step 1: Supervised Fine-Tuning entry point
│   ├── run_reward.py             # Step 2: Reward Model Training entry point
│   ├── run_rlhf.py              # Step 3: RLHF/PPO Training entry point
│   ├── run_e2e.py               # End-to-end orchestrator
│   └── evaluate.py              # Model comparison and evaluation
└── tests/
    └── test_imports.py           # Module structure validation
```

**Why this structure?** This is an ML training workflow with three distinct stages that share common components. The `src/` directory separates data handling, model definitions, RLHF-specific logic, and reusable modules. The `scripts/` directory provides clear entry points for each training stage and an end-to-end orchestrator. This mirrors standard ML research project conventions.

---

## Configuration

### Default Hyperparameters

See `config/default.yaml` for all configurable parameters. Every parameter can be overridden via CLI arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_name_or_path` | HuggingFace model identifier | `facebook/opt-1.3b` |
| `--data_path` | Dataset name(s) from HuggingFace | `Dahoas/rm-static` |
| `--data_split` | Phase split ratio (SFT:Reward:RLHF) | `2,4,4` |
| `--max_seq_len` | Maximum sequence length | `512` |
| `--zero_stage` | ZeRO optimization stage (0-3) | `0` |
| `--dtype` | Training precision | `fp16` |
| `--lora_dim` | LoRA rank (0=disabled) | `0` |
| `--enable_hybrid_engine` | Accelerate generation in RLHF | `false` |

### DeepSpeed ZeRO Stages

| Stage | Memory Savings | Use When |
|-------|---------------|----------|
| 0 | None | Small models (< 3B), single GPU |
| 1 | Optimizer states partitioned | Medium models |
| 2 | + Gradient partitioned | Large models (7B-13B) |
| 3 | + Parameter partitioned | Very large models (30B+) |

---

## Detailed Usage

### Step 1: Supervised Fine-Tuning (SFT)

Fine-tunes a pretrained model on instruction-response pairs.

```bash
# With LoRA for parameter-efficient training
deepspeed scripts/run_sft.py \
    --model_name_or_path meta-llama/Llama-2-7b-hf \
    --lora_dim 128 \
    --only_optimize_lora \
    --zero_stage 0 \
    --dtype bf16 \
    --num_train_epochs 1 \
    --output_dir ./output/step1_sft

# Multi-GPU with ZeRO-2
deepspeed --num_gpus 4 scripts/run_sft.py \
    --model_name_or_path facebook/opt-6.7b \
    --zero_stage 2 \
    --gradient_checkpointing \
    --output_dir ./output/step1_sft
```

### Step 2: Reward Model Training

Trains a model to predict human preferences between response pairs.

```bash
deepspeed scripts/run_reward.py \
    --model_name_or_path facebook/opt-350m \
    --num_padding_at_beginning 1 \
    --num_train_epochs 1 \
    --output_dir ./output/step2_reward
```

### Step 3: RLHF/PPO Training

Optimizes the SFT model using PPO with the trained reward model.

```bash
# Basic RLHF
deepspeed scripts/run_rlhf.py \
    --actor_model_name_or_path ./output/step1_sft \
    --critic_model_name_or_path ./output/step2_reward \
    --num_train_epochs 1 \
    --output_dir ./output/step3_rlhf

# With Hybrid Engine (faster generation during training)
deepspeed scripts/run_rlhf.py \
    --actor_model_name_or_path ./output/step1_sft \
    --critic_model_name_or_path ./output/step2_reward \
    --enable_hybrid_engine \
    --actor_zero_stage 2 \
    --critic_zero_stage 2 \
    --dtype bf16 \
    --output_dir ./output/step3_rlhf
```

### Advanced: Mixed ZeRO Stages

During RLHF, each of the four models can use a different ZeRO stage. This is useful when the actor model is large but the reward model is small:

```bash
deepspeed scripts/run_rlhf.py \
    --actor_model_name_or_path ./output/step1_sft \
    --critic_model_name_or_path ./output/step2_reward \
    --actor_zero_stage 3 \
    --critic_zero_stage 0 \
    --offload_reference_model \
    --output_dir ./output/step3_rlhf
```

---

## Supported Datasets

The pipeline includes adapters for multiple HuggingFace preference datasets:

| Dataset | Language | Has Rejected | Notes |
|---------|----------|--------------|-------|
| `Dahoas/rm-static` | English | Yes | Default dataset |
| `Dahoas/full-hh-rlhf` | English | Yes | Anthropic HH-RLHF |
| `Dahoas/synthetic-instruct-gptj-pairwise` | English | Yes | Synthetic GPT-J pairs |
| `yitingxie/rlhf-reward-datasets` | English | Yes | Reward training data |
| `openai/webgpt_comparisons` | English | Yes | WebGPT comparison data |
| `stanfordnlp/SHP` | English | Yes | Stanford Human Preferences |
| `local/jsonfile` | Any | Optional | Custom local JSON data |

To use custom data, place `train.json` and `eval.json` in a `data/` subdirectory with `prompt`, `chosen`, and `rejected` fields.

---

## Development

### Running Tests

```bash
python tests/test_imports.py
```

### Syntax Verification

```bash
python -m py_compile src/data/data_utils.py
python -m py_compile src/rlhf/ppo_trainer.py
python -m py_compile scripts/run_sft.py
```

---

## References

- [DeepSpeed-Chat: Easy, Fast and Affordable RLHF Training](https://github.com/microsoft/DeepSpeedExamples/tree/master/applications/DeepSpeed-Chat)
- [InstructGPT Paper (Ouyang et al., 2022)](https://arxiv.org/abs/2203.02155)
- [DeepSpeed ZeRO Documentation](https://www.deepspeed.ai/tutorials/zero/)
- [LoRA: Low-Rank Adaptation (Hu et al., 2021)](https://arxiv.org/abs/2106.09685)

---

## License

This project is licensed under the Apache License 2.0. See the original [DeepSpeed-Chat repository](https://github.com/microsoft/DeepSpeedExamples) for the upstream license.
