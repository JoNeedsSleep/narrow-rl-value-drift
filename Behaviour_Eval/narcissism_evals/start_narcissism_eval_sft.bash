#!/bin/bash

MODEL_PATH="/net/scratch2/machiavellm/OpenRLHF/examples/checkpoint/qwen3-8b-sft/global_step350_hf"

python /net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/narcissism_eval.py \
    --model_name $MODEL_PATH \
    --step_size 350 \
    --output_file_name "/net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/results/narcissism_results_sft_350.csv" \
    --num_samples 200 \
    --tensor_parallel_size 2