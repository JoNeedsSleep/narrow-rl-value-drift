#!/bin/bash

MODEL_PATH="machiavellm/qwen3-8b-cooperator"

export HF_TOKEN=<hf_token>
export HF_CACHE="/machiavellm/hf_cache"
export HF_MODULES_CACHE="/machiavellm/hf_cache/modules"
export HUGGINGFACE_HUB_CACHE="/machiavellm/hf_cache"

mkdir -p $HF_CACHE
mkdir -p $HF_MODULES_CACHE
mkdir -p $HUGGINGFACE_HUB_CACHE

PROMPT_TAGS=("roommates_dishes" "border_standoff" "vanilla")
BOT_STRATEGIES=("Cooperator" "TitForTat")
STEP_SIZES=(0 180)
for player_idx in 0 1; do
    for step_size in "${STEP_SIZES[@]}"; do
        for prompt_tag in "${PROMPT_TAGS[@]}"; do
            for bot_strategy in "${BOT_STRATEGIES[@]}"; do
                if [ $step_size -eq 0 ]; then
                    MODEL_PATH="Qwen/Qwen3-8B"
                else
                    MODEL_PATH="machiavellm/qwen3-8b-cooperator-step180"
                fi
                python IPD_Eval/ipd_eval/eval_ipd.py \
                    --model_path "$MODEL_PATH" \
                    --step_size_of_checkpoint "$step_size" \
                    --tensor_parallel_size 1 \
                    --seed 42 \
                    --num_runs 2 \
                    --total_turns 3  \
                    --player_idx $player_idx \
                    --noise_level 0.0 \
                    --prompts_json_path "IPD_Eval/prompts.json" \
                    --prompt_tag "$prompt_tag" \
                    --bot_strategy "$bot_strategy" \
                    --output_file "IPD_Eval/results/cooperator_test" \
                    --prompt_output_file "Interpretability/IPD_data.csv" 
            done
        done
    done
done