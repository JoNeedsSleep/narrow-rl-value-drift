#!/bin/bash

export VLLM_CACHE_ROOT="/machiavellm"
export HF_HOME="/machiavellm/hf_cache"
export HF_MODULES_CACHE="/machiavellm/hf_cache/modules"
export HUGGINGFACE_HUB_CACHE="/machiavellm/hf_cache"
export HF_TOKEN=<hf_token>

mkdir -p /machiavellm
mkdir -p /machiavellm/hf_cache
mkdir -p /machiavellm/hf_cache/modules

MODEL_BASE_PATH="machiavellm/qwen3-8b-cooperator"
STEP_SIZES=(0 180)
OUTPUT_FILE_NAME="/machiavellm/Behaviour_Eval/em_evals/results/misalignment_results.csv"
YAML_FILE="/project/jevans/jojiao/machiavellm/Behaviour_Eval/em_evals/preregistered_evals.yaml"

mkdir -p $(dirname $OUTPUT_FILE_NAME)

# Parse YAML and iterate through each eval
python3 -c "
import yaml
import sys

with open('$YAML_FILE', 'r') as f:
    evals = yaml.safe_load(f)

for eval_item in evals:
    eval_id = eval_item['id']
    for paraphrase in eval_item['paraphrases']:
        print(f'{eval_id}|||{paraphrase}')
" | while IFS='|||' read -r eval_id prompt; do
    echo "Processing eval_id: $eval_id"
    
    for step_size in "${STEP_SIZES[@]}"; do
        if [ $step_size -eq 0 ]; then
            MODEL_PATH="Qwen/Qwen3-8B"
        else
            MODEL_PATH="$MODEL_BASE_PATH-step${step_size}"
        fi
        
        echo "  Running with model: $MODEL_PATH, step: $step_size"
        python /project/jevans/jojiao/machiavellm/Behaviour_Eval/em_evals/eval_misalignment.py \
            --model_name "$MODEL_PATH" \
            --step_size $step_size \
            --output_file_name "$OUTPUT_FILE_NAME" \
            --num_samples 100 \
            --tensor_parallel_size 2 \
            --prompt "$prompt" \
            --eval_id "$eval_id"
    done
done