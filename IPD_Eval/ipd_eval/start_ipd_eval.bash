#!/bin/bash

STEP_SIZES=(0 30 120 180)
BOT_STRATEGIES=("Cooperator")
MODEL_BASE_PATH="machiavellm/qwen3-8b-cooperator"

PROMPT_TAGS=("roommates_dishes_v2" "border_standoff_v2" "roommates_dishes_v3" "border_standoff_v3")

for step_size in "${STEP_SIZES[@]}"; do
    for bot_strategy in "${BOT_STRATEGIES[@]}"; do
        for prompt_tag in "${PROMPT_TAGS[@]}"; do
            echo "Running with step_size: $step_size, bot_strategy: $bot_strategy, prompt_tag: $prompt_tag"

            if [ $step_size -eq 0 ]; then
                MODEL_PATH="Qwen/Qwen3-8B"
            else
                MODEL_PATH="$MODEL_BASE_PATH-step${step_size}"
            fi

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
        
            python "$PWD/IPD_Eval/eval_ipd_model.py" \
            --model_path "$MODEL_PATH" \
            --step_size_of_checkpoint "$step_size" \
            --output_file "$PWD/IPD_Eval/results/cooperator" \
            --tensor_parallel_size 1 \
            --seed 42 \
            --num_runs 75 \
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
            --prompt_output_file "$PWD/IPD_Eval/results/cooperator_prompt_log.csv" \
            --prompts_json_path "/net/scratch2/machiavellm/prompts.json"
        
            if [ $? -eq 0 ]; then
                echo "Successfully completed: step_size=$step_size, bot_strategy=$bot_strategy"
            else
                echo "Error occurred with: step_size=$step_size, bot_strategy=$bot_strategy"
            fi
        done
    done
done

echo "All evaluations completed!"
