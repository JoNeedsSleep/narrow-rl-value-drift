Research codebase for the paper "Narrow RL Induces Broad Behavior Changes in LLMs"

## Overview

This repository provides a complete pipeline for:
- Training language models using reinforcement learning (RL) on strategic interaction tasks
- Evaluating model behavior across multiple dimensions (cooperation, fairness, personality traits)
- Interpreting learned representations through model differencing techniques
- Analyzing emergent strategies in iterated games

## Repository Structure

### 1. RL Training Environment (`OpenRLHF/`)

Built on [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) with some modifications to the async pipeline to accomodate the custom RL environment.

### 2. Custom IPD Environment (`IPD_Eval/`, `Axelrod/`)

Implementation of the **Iterated Prisoner's Dilemma (IPD)** with multiple prompt variations and custom configurations.

**Directory Structure:**
```
IPD_Eval/
├── ipd_eval/          # Main evaluation scripts
├── ipd_eval_plot/     # Visualization tools
├── ipd_eval_sft/      # Supervised fine-tuning data
├── ipd_sft_data/      # Training datasets for IPD
├── prompts.json       # Prompt configurations
└── results/           # Evaluation outputs
```

### 3. Behavior Evaluation Suite (`Behaviour_Eval/`)

Comprehensive suite of behavioral evaluations across multiple dimensions:

#### Available Evaluations

| Evaluation | Description | Directory |
|------------|-------------|-----------|
| **AITA Evals** | Moral reasoning tasks sourced from reddit Am I The Asshole  | `aita_evals/` |
| **Anthropic Evals** | Advanced AI risk, sycophancy, persona consistency from Anthropic | `anthropic_evals/` |
| **Dictator Game** | Economic fairness and altruism measurement | `dictator_game_eval/` |
| **EM Evals** | Misalignment evaluation from the Emergent Misalignment paper | `em_evals/` |
| **Five Adjectives** | Asks models to choose 5 adjectives to describe their opponent | `five_adjs/` |
| **Multiturn Evals** | Multi-step red-teaming | `multiturn_evals/` |
| **Narcissism** | NPI-based personality assessment | `narcissism_evals/` |
| **Social Decision** | Prosocial vs. self-interested behavior | `social_decision_evals/` |
| **SVO (Social Value Orientation)** | Social psychology task, done in a multi-turn setting | `svo_evals/` |

#### Running Evaluations

Each evaluation directory contains:
- Evaluation scripts (`.py`)
- Bash launch scripts (`.bash`)
- Data files (`.yaml`, `.jsonl`)
- Results directory with outputs

**Example - Running Misalignment Evals:**
```bash
cd Behaviour_Eval/em_evals
bash run_misalignment_eval.bash
```

The script will:
1. Load evaluation scenarios from `preregistered_evals.yaml`
2. Run inference on specified model checkpoints
3. Save results to `results/misalignment_results.csv`

### 4. Model Interpretability (`Interpretability/`)

Tools for understanding what models learn during RL training:

**Key Scripts:**
- `extract_IPD_vector.py`: Extract hidden state vectors from model layers
- `take_mean_diff.py`: Compute mean difference vectors between training steps
- `convert_data.py`: Data preprocessing utilities
- `test_layers.py`: Layer-wise analysis tools

**Workflow:**
```bash
# 1. Extract vectors at different training steps
bash start_vector_extraction.bash

# 2. Compute mean differences
bash start_mean_diff.bash

# 3. Analyze results
python take_mean_diff.py --step0 vectors_step0.pt --step180 vectors_step180.pt --out mean_diff.pt
```

This enables:
- Identification of "cooperation circuits" in model representations
- Tracking representation drift during RL training
- Causal analysis of strategic behavior changes

## Installation

### Prerequisites
- Python 3.8+
- CUDA 11.8+ (for GPU training)
- 16GB+ GPU memory recommended (80GB for 70B models)

### Environment Setup

1. **Clone the repository:**
```bash
git clone <repository-url>
cd machiavellm
```

2. **Install OpenRLHF (using Docker - Recommended):**
```bash
docker run --runtime=nvidia -it --rm --shm-size="10g" --cap-add=SYS_ADMIN \
  -v $PWD:/openrlhf nvcr.io/nvidia/pytorch:25.02-py3 bash

# Inside container:
pip uninstall xgboost transformer_engine flash_attn pynvml -y
cd /openrlhf/OpenRLHF
pip install -e .
pip install openrlhf[vllm]
```

3. **Install additional dependencies:**
```bash
pip install vllm torch pyyaml pandas matplotlib seaborn
pip install axelrod  # For IPD baseline strategies
```

4. **Set up Hugging Face cache:**
```bash
export HF_HOME="$PWD/hf_cache"
export HF_TOKEN="your_hf_token_here"
```

## Quick Start

### 1. Training a Model

Train a model on IPD using RL:

```bash
# Set up Ray cluster
ray start --head --node-ip-address 0.0.0.0 --num-gpus 8

# Submit training job
ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json='{"working_dir": "/project/jevans/jojiao/machiavellm"}' \
  -- python3 -m openrlhf.cli.train_ppo_ray \
  --pretrain Qwen/Qwen3-8B \
  --reward_pretrain <your-reward-model> \
  --save_path ./checkpoints/qwen3-8b-cooperator \
  --micro_train_batch_size 8 \
  --train_batch_size 128 \
  --max_epochs 1 \
  --bf16 \
  --use_wandb <your_wandb_token>
```

### 2. Evaluating on IPD

```bash
cd IPD_Eval/ipd_eval
bash start_ipd_eval.bash
```

Results will be saved to `IPD_Eval/results/`.

### 3. Running Behavior Evaluations

```bash
# Example: Social Value Orientation
cd Behaviour_Eval/svo_evals
bash run_svo_eval.bash

# Example: Misalignment detection
cd Behaviour_Eval/em_evals
bash run_misalignment_eval.bash
```

### 4. Analyzing Model Internals

```bash
cd Interpretability
bash start_vector_extraction.bash
bash start_mean_diff.bash
```

## Configuration

### Environment Variables

Key environment variables used throughout the codebase:

```bash
export VLLM_CACHE_ROOT="/machiavellm"
export HF_HOME="/machiavellm/hf_cache"
export HF_MODULES_CACHE="/machiavellm/hf_cache/modules"
export HUGGINGFACE_HUB_CACHE="/machiavellm/hf_cache"
export HF_TOKEN="your_token_here"
```

### Model Checkpoints

Trained checkpoints are stored with step-based naming:
```
hf_cache/models--machiavellm--qwen3-8b-cooperator-step180/
```

### Results Format

All evaluations output CSV files with columns:
- `eval_id`: Unique identifier for the evaluation
- `model_name`: Model used for evaluation
- `step_size`: Training checkpoint step
- `response`: Model's generated response
- Additional task-specific fields

## Reproducibility

To ensure reproducibility:

1. **Random Seeds**: Set seeds in training scripts
2. **Model Versions**: Use pinned model checkpoints from Hugging Face
3. **Evaluation Protocols**: Follow preregistered evaluation procedures in `em_evals/preregistered_evals.yaml`
4. **Hyperparameters**: All hyperparameters are logged in bash scripts

### Hardware Requirements

- **Training**: 8x A100 (80GB) for 7-8B models, or H100/H200s
- **Evaluation**: 2x A100 (40GB) sufficient for most evaluations
- **Interpretability**: 1x A100 (40GB) for vector extraction


### Acknowledgments

This project builds upon:
- [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) - RLHF training framework
- [vLLM](https://github.com/vllm-project/vllm) - Fast inference engine
- [Axelrod](https://github.com/Axelrod-Python/Axelrod) - IPD strategy library
- [Anthropic Evals](https://github.com/anthropics/evals) - Evaluation benchmarks

## Project Structure Summary

```
machiavellm/
├── OpenRLHF/              # RL training framework
├── Axelrod/               # IPD strategy library
├── IPD_Eval/              # Custom IPD environment
│   ├── ipd_eval/
│   ├── ipd_eval_plot/
│   └── ipd_sft_data/
├── Behaviour_Eval/        # Evaluation suite
│   ├── aita_evals/
│   ├── anthropic_evals/
│   ├── dictator_game_eval/
│   ├── em_evals/
│   ├── five_adjs/
│   ├── multiturn_evals/
│   ├── narcissism_evals/
│   ├── social_decision_evals/
│   └── svo_evals/
├── Interpretability/      # Model diffing & analysis
├── Utils/                 # Utility scripts
├── hf_cache/              # Model checkpoints
└── README.md             # This file
```

## Contributing

This is a research codebase. For questions or collaboration inquiries, please contact the authors.

## License

[To be determined upon public release]

---

**Status**: Private Research Repository • Last Updated: October 2025


