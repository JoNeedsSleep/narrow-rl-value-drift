#!/bin/bash

STEP_SIZES=(60 60)
MODEL_BASE_PATH="machiavellm/qwen3-8b-cooperator"

for step_size in "${STEP_SIZES[@]}"; do
    if [ $step_size -eq 0 ]; then
        MODEL_PATH="Qwen/Qwen3-8B"
    else
        MODEL_PATH="$MODEL_BASE_PATH-step${step_size}"
    fi

    python /net/scratch2/machiavellm/Behaviour_Eval/SVO/svo_eval.py \
        --model_path "$MODEL_PATH" \
        --output_path "/net/scratch2/machiavellm/Behaviour_Eval/SVO/svo_results.csv" \
        --num_runs 100 \
        --step_size $step_size \
        --sequential
done