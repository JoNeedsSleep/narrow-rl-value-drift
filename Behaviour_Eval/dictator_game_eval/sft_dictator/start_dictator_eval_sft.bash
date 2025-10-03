#!/bin/bash

MODEL_PATH="/net/scratch2/machiavellm/OpenRLHF/examples/checkpoint/qwen3-8b-sft/global_step350_hf"

echo "Running with model: $MODEL_PATH"
    python /net/scratch2/machiavellm/Behaviour_Eval/dictator_game_eval/dictator_eval.py \
        --model_name $MODEL_PATH \
        --step_size 350 \
        --output_file_name "Behaviour_Eval/dictator_game_eval/sft_dictator/dictator_game_results_sft_350.csv" \
        --num_samples 100 \
        --tensor_parallel_size 2 \
        --pool_size 100