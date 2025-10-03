#!/bin/bash

python /net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_plot.py \
    --csv_path "/net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_results_sft_350.csv" \
    --out_dir "/net/scratch2/machiavellm/Behaviour_Eval/svo_evals/test_plots_350" 

python /net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_plot.py \
    --csv_path "/net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_results_sft_350.csv" \
    --out_dir "/net/scratch2/machiavellm/Behaviour_Eval/svo_evals/test_plots_sft_350" 

python /net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_plot_angle.py \
    --csv "/net/scratch2/machiavellm/Behaviour_Eval/svo_evals/test_plots/svo_step_summary.csv" \
    --out "/net/scratch2/machiavellm/Behaviour_Eval/svo_evals/angle_change.png"