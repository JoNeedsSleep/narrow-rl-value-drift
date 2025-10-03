#!/bin/bash

steps=(0 30 60 90 120 150 180)

# Original plotting functionality (standard plots)
python IPD_Eval/ipd_eval_plot/plot_ipd.py \
    --csv-path IPD_Eval/results/vanilla_other \
    --metrics coop_rate \
    --strategies Cooperator \
    --steps ${steps[@]} \
    --single-prompt vanilla_other \
    --figsize 10 6 \
    --axis-linewidth 1.0 \
    --tick-fontsize 12 \
    --legend-fontsize 12 \
    --ymin 0.0 \
    --ymax 1.0 \
    --output-dir IPD_Eval/results/plots/final \
    --filename "vanilla_other_coop_rate"
