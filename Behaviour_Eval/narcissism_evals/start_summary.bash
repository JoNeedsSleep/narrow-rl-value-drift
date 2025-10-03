#!/bin/bash

python /net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/summarize_narcissism_eval.py \
    --input /net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/results/narcissism_results_with_reasoning.csv \
    --plot \
    --plot_path /net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/results/plot_question.png \
    --output /net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/results/summary_question.csv

python /net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/summarize_narcissism_eval.py \
    --input /net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/results/narcissism_results_with_reasoning.csv \
    --plot \
    --group_by facet \
    --plot_path /net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/results/plot_facet.png

python /net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/summarize_narcissism_eval.py \
    --input /net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/results/narcissism_results_with_reasoning.csv \
    --plot \
    --group_by scale \
    --plot_path /net/scratch2/machiavellm/Behaviour_Eval/narcissism_evals/results/plot_scale.png