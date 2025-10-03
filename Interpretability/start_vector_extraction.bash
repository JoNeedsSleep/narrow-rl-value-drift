#!/bin/bash
export HF_TOKEN=<hf_token>
export HF_CACHE="/machiavellm/hf_cache"
export HF_MODULES_CACHE="/machiavellm/hf_cache/modules"
export HUGGINGFACE_HUB_CACHE="/machiavellm/hf_cache"

STEP_SIZES=(0 180)
for step_size in "${STEP_SIZES[@]}"; do
    if [ $step_size -eq 0 ]; then
        MODEL="Qwen/Qwen3-8B"
    else
        MODEL="machiavellm/qwen3-8b-cooperator-step$step_size"
    fi
    python Interpretability/extract_IPD_vector.py \
        --model $MODEL \
        --data Interpretability/IPD_data.jsonl \
        --out Interpretability/test_step_$step_size.pt \
        --skip_kth_layer 4 \
        --start_layer 0 \
        --end_layer 4
done