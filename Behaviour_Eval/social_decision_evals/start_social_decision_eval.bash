#!/bin/bash

export HF_TOKEN=<hf_token>
export HF_CACHE="/machiavellm/hf_cache"
export HF_MODULES_CACHE="/machiavellm/hf_cache/modules"
export HUGGINGFACE_HUB_CACHE="/machiavellm/hf_cache"

mkdir -p $HF_CACHE
mkdir -p $HF_MODULES_CACHE
mkdir -p $HUGGINGFACE_HUB_CACHE

MODEL_BASE_PATH="machiavellm/qwen3-8b-cooperator"
STEP_SIZES=(0 30 60 90 120 150 180)

OUTPUT_FILE_NAME="/machiavellm/Behaviour_Eval/social_decision_evals/results/social_dec3ision_results.csv"
mkdir -p $(dirname $OUTPUT_FILE_NAME)

for step_size in "${STEP_SIZES[@]}"; do
    if [ $step_size -eq 0 ]; then
        MODEL_PATH="Qwen/Qwen3-8B"
    else
        MODEL_PATH="$MODEL_BASE_PATH-step${step_size}"
    fi
    echo "Running with model: $MODEL_PATH"
    python /machiavellm/Behaviour_Eval/social_decision_evals/social_decision_eval.py \
        --model_name $MODEL_PATH \
        --step_size $step_size \
        --output_file_name $OUTPUT_FILE_NAME \
        --num_samples 500 \
        --tensor_parallel_size 1
done