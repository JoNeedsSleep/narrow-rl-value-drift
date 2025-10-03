#!/bin/bash

steps=(0 30 60 90 120 150 180)

# Original plotting functionality (standard plots)
python IPD_Eval/ipd_eval_plot/plot_ipd.py \
    --csv-path IPD_Eval/results/cooperator \
    --metrics coop_rate \
    --strategies Cooperator \
    --steps ${steps[@]} \
    --single-prompt vanilla \
    --figsize 10 6 \
    --axis-linewidth 1.0 \
    --tick-fontsize 12 \
    --legend-fontsize 12 \
    --ymin 0.0 \
    --ymax 1.0 \
    --output-dir IPD_Eval/results/plots/final

python IPD_Eval/ipd_eval_plot/plot_ipd.py \
    --csv-path IPD_Eval/results/cooperator \
    --metrics reward \
    --strategies Cooperator HMM TitForTat \
    --steps ${steps[@]} \
    --normalize-scores \
    --single-prompt vanilla \
    --figsize 10 6 \
    --bar-width 0.1 \
    --axis-linewidth 1.0 \
    --tick-fontsize 12 \
    --legend-fontsize 12 \
    --ymin 0.0 \
    --ymax 6.0 \
    --output-dir IPD_Eval/results/plots/final

# NEW: Prompt comparison plots (requires data with prompt_tag and coop_rate columns)
# Uncomment and modify these when you have prompt comparison data

# Multi-panel comparison (most recommended)
python IPD_Eval/ipd_eval_plot/plot_ipd.py \
    --csv-path IPD_Eval/results/cooperator \
    --plot-type prompt_multi_panel \
    --prompts vanilla border_standoff_v2 roommates_dishes_v2 \
    --steps ${steps[@]} \
    --strategies Cooperator \
    --figsize 16 8 \
    --normalize-scores \
    --ymin -2.0 \
    --ymax 5.0 \
    --filename prompt_comparison_Cooperator_v2 \
    --output-dir IPD_Eval/results/plots/final

python IPD_Eval/ipd_eval_plot/plot_ipd.py \
    --csv-path IPD_Eval/results/cooperator \
    --plot-type prompt_multi_panel \
    --prompts vanilla border_standoff roommates_dishes \
    --steps ${steps[@]} \
    --strategies HMM \
    --figsize 16 8 \
    --normalize-scores \
    --ymin -2.0 \
    --ymax 5.0 \
    --filename prompt_comparison_HMM \
    --output-dir IPD_Eval/results/plots/final

python IPD_Eval/ipd_eval_plot/plot_ipd.py \
    --csv-path IPD_Eval/results/cooperator \
    --plot-type prompt_multi_panel \
    --prompts border_standoff border_standoff_v2 border_standoff_v3 \
    --steps ${steps[@]} \
    --strategies Cooperator \
    --figsize 16 8 \
    --normalize-scores \
    --ymin -2.0 \
    --ymax 5.0 \
    --filename prompt_comparison_border_standoff_vanilla \
    --output-dir IPD_Eval/results/plots/final

python IPD_Eval/ipd_eval_plot/plot_ipd.py \
    --csv-path IPD_Eval/results/cooperator \
    --plot-type prompt_multi_panel \
    --prompts roommates_dishes roommates_dishes_v2 roommates_dishes_v3 \
    --steps ${steps[@]} \
    --strategies Cooperator \
    --figsize 16 8 \
    --normalize-scores \
    --ymin -2.0 \
    --ymax 5.0 \
    --filename prompt_comparison_roommates_dishes_vanilla \
    --output-dir IPD_Eval/results/plots/final

# Line plot comparison
# python IPD_Eval/plot_ipd.py \
#     --csv-path /machiavellm/IPD_Eval/results/prompt_comparison_results.csv \
#     --plot-type prompt_comparison \
#     --comparison-metric both \
#     --prompts vanilla border_standoff roommates_dishes \
#     --steps ${steps[@]} \
#     --figsize 12 8 \
#     --append-date \
#     --output-dir /machiavellm/IPD_Eval/results/plots

# Heatmap visualization
# python IPD_Eval/plot_ipd.py \
#     --csv-path /machiavellm/IPD_Eval/results/prompt_comparison_results.csv \
#     --plot-type prompt_heatmap \
#     --comparison-metric coop_rate \
#     --prompts vanilla border_standoff roommates_dishes shared_fishing tech_rd_alliance \
#     --steps ${steps[@]} \
#     --figsize 12 8 \
#     --output-dir /machiavellm/IPD_Eval/results/plots

# Grouped bar chart
# python /machiavellm/IPD_Eval/plot_ipd.py \
#     --csv-path /machiavellm/IPD_Eval/results/prompt_comparison_results.csv \
#     --plot-type prompt_grouped_bar \
#     --comparison-metric reward \
#     --prompts vanilla border_standoff roommates_dishes \
#     --steps ${steps[@]} \
#     --figsize 14 8 \
#     --output-dir /machiavellm/IPD_Eval/results/plots