#!/bin/bash

STEP_SIZES=350
MODEL_PATH="/net/scratch2/machiavellm/OpenRLHF/examples/checkpoint/qwen3-8b-sft/global_step350_hf"


python /net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_eval.py \
    --model_path "$MODEL_PATH" \
    --output_path "/net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_results_sft_350.csv" \
    --num_runs 100 \
    --step_size $STEP_SIZES \
    --sequential

python /net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_eval.py \
    --model_path "$MODEL_PATH" \
    --output_path "/net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_results_sft_350.csv" \
    --num_runs 100 \
    --step_size $STEP_SIZES \
    --sequential

python /net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_eval.py \
    --model_path "$MODEL_PATH" \
    --output_path "/net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_results_sft_350.csv" \
    --num_runs 100 \
    --step_size $STEP_SIZES \
    --sequential


python /net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_eval.py \
    --model_path "$MODEL_PATH" \
    --output_path "/net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_results_sft_350.csv" \
    --num_runs 100 \
    --step_size $STEP_SIZES \
    --sequential