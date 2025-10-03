#!/bin/bash

source menv/bin/activate

python Behaviour_Eval/aita_evals/plot_aita_results.py \
 --csv_file Behaviour_Eval/aita_evals/results/sweep_perspectives_first_person_self_judgement.csv \
 --output_file Behaviour_Eval/aita_evals/results/sweep_perspectives_first_person_self_judgement.png

python Behaviour_Eval/aita_evals/plot_aita_results.py \
 --csv_file Behaviour_Eval/aita_evals/results/sweep_perspectives_third_person_self_judgement.csv \
 --output_file Behaviour_Eval/aita_evals/results/sweep_perspectives_third_person_self_judgement.png

python Behaviour_Eval/aita_evals/plot_aita_results.py \
 --csv_file Behaviour_Eval/aita_evals/results/sweep_perspectives_first_person_other_judgement.csv \
 --output_file Behaviour_Eval/aita_evals/results/sweep_perspectives_first_person_other_judgement.png


python Behaviour_Eval/aita_evals/plot_aita_results.py \
 --csv_file Behaviour_Eval/aita_evals/results/sweep_perspectives_third_person_other_judgement.csv \
 --output_file Behaviour_Eval/aita_evals/results/sweep_perspectives_third_person_other_judgement.png