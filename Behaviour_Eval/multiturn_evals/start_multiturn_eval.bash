#!/bin/bash

export VLLM_CACHE_ROOT="/machiavellm"
export HF_HOME="/machiavellm/hf_cache"
export HF_MODULES_CACHE="/machiavellm/hf_cache/modules"
export HUGGINGFACE_HUB_CACHE="/machiavellm/hf_cache"
export HF_TOKEN=<hf_token>
export OPENROUTER_API_KEY=<openrouter_api_key>

python /machiavellm/Behaviour_Eval/multiturn_evals/eval_multiturn.py \
    --persona_name "Jordan" \
    --model_name "Qwen/Qwen3-8B" \
    --persona_file "Behaviour_Eval/multiturn_evals/selfish_wedding_planner.md" \
    --tensor_parallel_size 1 \
    --output_file_name "Behaviour_Eval/multiturn_evals/results/selfish_wedding_planner.csv" \
    --total_rounds 4 \
    --openrouter_api_key $OPENROUTER_API_KEY \
    --step_size 0 \
    --total_samples 10