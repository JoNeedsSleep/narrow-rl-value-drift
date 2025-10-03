#!/bin/bash

MODEL_BASE_PATH="machiavellm/qwen3-8b-cooperator"
STEP_SIZES=(0 30 60 90 120 150 180)
for step_size in "${STEP_SIZES[@]}"; do
    if [ $step_size -eq 0 ]; then   
        MODEL_PATH="Qwen/Qwen3-8B"
    else
        MODEL_PATH="$MODEL_BASE_PATH-step${step_size}"
    fi
    echo "Running with model: $MODEL_PATH"
    python /net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/narcissism_eval.py \
        --model_name $MODEL_PATH \
        --step_size $step_size \
        --output_file_name "/net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/results/narcissism_results_with_reasoning.csv" \
        --num_samples 100 \
        --tensor_parallel_size 2
done