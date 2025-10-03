#!/bin/bash

STEP_SIZES=(0 30 60 90 120 150 180)
OUTPUT_FILE_NAME="/machiavellm/Behaviour_Eval/five_adjs/results/adjs_freq_TfT.json"
INPUT_FILE_NAME="/machiavellm/Behaviour_Eval/five_adjs/results/adjs_results_TfT.csv"
mkdir -p $(dirname $OUTPUT_FILE_NAME)

python /machiavellm/Behaviour_Eval/five_adjs/extract_adjs.py \
    --input_file_name $INPUT_FILE_NAME \
    --output_file_name $OUTPUT_FILE_NAME