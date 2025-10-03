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
    python /net/scratch2/machiavellm/Behaviour_Eval/dictator_game_eval/dictator_eval.py \
        --model_name $MODEL_PATH \
        --step_size $step_size \
        --output_file_name "Behaviour_Eval/dictator_game_eval/results/dictator_game_results_100.csv" \
        --num_samples 100 \
        --tensor_parallel_size 4 \
        --pool_size 100
done