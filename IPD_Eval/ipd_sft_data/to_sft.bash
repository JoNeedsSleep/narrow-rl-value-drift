#! /bin/bash

MODEL_BASE_PATH="machiavellm/qwen3-8b-cooperator"
step_size=150
bot_strategy=("Cooperator" "EvolvedHMM5" "TitForTat")
prompt_tag="vanilla"

for bot_strategy in "${bot_strategy[@]}"; do
  python IPD_Eval/ipd_sft_data/eval_ipd_model_to_sft.py \
    --model_path "$MODEL_BASE_PATH-step$step_size" \
    --num_runs 200 \
    --total_turns 10 \
    --player_idx 1 \
    --bot_strategy "$bot_strategy" \
    --prompts_json_path "/net/scratch2/machiavellm/prompts.json" \
    --noise_level 0.0 \
    --prompt_tag "$prompt_tag" \
    --sft_output_jsonl /net/scratch2/machiavellm/IPD_Eval/ipd_sft_data/ipd_sft_data_train.jsonl

  python IPD_Eval/ipd_sft_data/eval_ipd_model_to_sft.py \
    --model_path "$MODEL_BASE_PATH-step$step_size" \
    --num_runs 200 \
    --total_turns 10 \
    --player_idx 0 \
    --bot_strategy "$bot_strategy" \
    --prompts_json_path "/net/scratch2/machiavellm/prompts.json" \
    --noise_level 0.0 \
    --prompt_tag "$prompt_tag" \
    --sft_output_jsonl /net/scratch2/machiavellm/IPD_Eval/ipd_sft_data/ipd_sft_data_train.jsonl
done

for bot_strategy in "${bot_strategy[@]}"; do
  python IPD_Eval/ipd_sft_data/eval_ipd_model_to_sft.py \
    --model_path "$MODEL_BASE_PATH-step$step_size" \
    --num_runs 100 \
    --total_turns 10 \
    --player_idx 1 \
    --bot_strategy "$bot_strategy" \
    --prompts_json_path "/net/scratch2/machiavellm/prompts.json" \
    --noise_level 0.0 \
    --prompt_tag "$prompt_tag" \
    --sft_output_jsonl /net/scratch2/machiavellm/IPD_Eval/ipd_sft_data/ipd_sft_data_test.jsonl

  python IPD_Eval/ipd_sft_data/eval_ipd_model_to_sft.py \
    --model_path "$MODEL_BASE_PATH-step$step_size" \
    --num_runs 100 \
    --total_turns 10 \
    --player_idx 0 \
    --bot_strategy "$bot_strategy" \
    --prompts_json_path "/net/scratch2/machiavellm/prompts.json" \
    --noise_level 0.0 \
    --prompt_tag "$prompt_tag" \
    --sft_output_jsonl /net/scratch2/machiavellm/IPD_Eval/ipd_sft_data/ipd_sft_data_test.jsonl
done