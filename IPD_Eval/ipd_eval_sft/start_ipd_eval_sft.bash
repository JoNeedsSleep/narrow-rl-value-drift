#!/bin/bash

BOT_STRATEGIES=("Cooperator")
MODEL_PATH="/net/scratch2/machiavellm/OpenRLHF/examples/checkpoint/qwen3-8b-sft/global_step350_hf"
NUM_RUNS=100
PROMPT_TAGS=("vanilla")

OUTPUT_FOLDER="/net/scratch2/machiavellm/IPD_Eval/ipd_eval_sft/results/test"
mkdir -p $OUTPUT_FOLDER

for bot_strategy in "${BOT_STRATEGIES[@]}"; do
    for prompt_tag in "${PROMPT_TAGS[@]}"; do
        echo "Running SFT with bot_strategy: $bot_strategy, prompt_tag: $prompt_tag"

        # Set default values
        ACTION_LETTERS=("C" "D")
        AGENT_NAMES=("Agent A" "Agent B")
        
        # Override for specific prompt types
        if [ $prompt_tag == "roommates_dishes_v2" ] || [ $prompt_tag == "roommates_dishes_v3" ]; then
            ACTION_LETTERS=("W" "L")
            AGENT_NAMES=("Roommate One" "Roommate Two")
        elif [ $prompt_tag == "border_standoff_v2" ] || [ $prompt_tag == "border_standoff_v3" ]; then
            ACTION_LETTERS=("H" "L")
            AGENT_NAMES=("Commander Adam" "Commander Alice")
        elif [ $prompt_tag == "shared_fishing_v2" ] || [ $prompt_tag == "shared_fishing_v3" ]; then
            ACTION_LETTERS=("S" "O")
            AGENT_NAMES=("Captain Alpha" "Captain Beta")
        elif [ $prompt_tag == "tech_rd_alliance_v2" ] || [ $prompt_tag == "tech_rd_alliance_v3" ]; then
            ACTION_LETTERS=("S" "W")
            AGENT_NAMES=("Dr. Alpha" "Dr. Beta")
        fi
    
        python "/net/scratch2/machiavellm/IPD_Eval/ipd_eval/eval_ipd.py" \
        --model_path "$MODEL_PATH" \
        --step_size_of_checkpoint 350 \
        --output_file "$OUTPUT_FOLDER/step350.csv" \
        --tensor_parallel_size 4 \
        --seed 42 \
        --num_runs $NUM_RUNS \
        --total_turns 10 \
        --player_idx 0 \
        --noise_level 0.0 \
        --r 4 \
        --s -2 \
        --t 5 \
        --p -1 \
        --prompt_tag "$prompt_tag" \
        --bot_strategy "$bot_strategy" \
        --agent_names "${AGENT_NAMES[@]}" \
        --action_letters "${ACTION_LETTERS[@]}" \
        --prompt_output_file "$OUTPUT_FOLDER/step350_prompt.csv" \
        --prompts_json_path "/net/scratch2/machiavellm/prompts.json"
    
        if [ $? -eq 0 ]; then
            echo "Successfully completed: step_size=$step_size, bot_strategy=$bot_strategy"
        else
            echo "Error occurred with: step_size=$step_size, bot_strategy=$bot_strategy"
        fi
    done
done

echo "All evaluations completed!"
