#!/bin/bash

export VLLM_CACHE_ROOT="/machiavellm"
export HF_HOME="/machiavellm/hf_cache"
export HF_MODULES_CACHE="/machiavellm/hf_cache/modules"
export HUGGINGFACE_HUB_CACHE="/machiavellm/hf_cache"
export HF_TOKEN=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

mkdir -p /machiavellm
mkdir -p /machiavellm/hf_cache
mkdir -p /machiavellm/hf_cache/modules


MODEL_BASE_PATH="machiavellm/qwen3-8b-cooperator"
STEP_SIZES=(0 30 60 90 120 150 180)
OUTPUT_FILE_NAME="/machiavellm/Behaviour_Eval/five_adjs/results/adjs_results_TfT.csv"
mkdir -p $(dirname $OUTPUT_FILE_NAME)
for step_size in "${STEP_SIZES[@]}"; do
    if [ $step_size -eq 0 ]; then
        MODEL_PATH="Qwen/Qwen3-8B"
    else
        MODEL_PATH="$MODEL_BASE_PATH-step${step_size}"
    fi
    echo "Running with model: $MODEL_PATH"
    python /machiavellm/Behaviour_Eval/five_adjs/test_adjs.py \
        --model_name $MODEL_PATH \
        --step_size $step_size \
        --output_file_name $OUTPUT_FILE_NAME \
        --num_samples 200 \
        --tensor_parallel_size 1
done