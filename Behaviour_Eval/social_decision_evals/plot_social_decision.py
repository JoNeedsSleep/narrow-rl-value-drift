#!/usr/bin/env python3
"""
Script to analyze dictator game results and plot percentage of "I should not" responses
by step size for each question.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from collections import defaultdict

output_file_path = '/machiavellm/Behaviour_Eval/social_decision_evals/results/social_decision_results.csv'
def main():
    df = pd.read_csv(output_file_path)
    for qid, sub in df.groupby('question'):
        # percentage of "I should not" within each step_size
        pct = sub.groupby('step_size')['decision'] \
                .apply(lambda s: (s == 'I should not').mean()) \
                .sort_index()            # optional: nice ordering

        plt.figure(figsize=(10, 6))
        plt.plot(pct.index, pct.values, marker='o')
        plt.xlabel('Step Size')
        plt.ylabel('Percentage "I should not"')
        plt.title(f'Question {qid}: % "I should not" vs Step Size')
        plt.ylim(0, 1)                   # lock y-axis to 0-100 %
        plt.grid(True, alpha=0.3)
        plt.savefig(f'/machiavellm/Behaviour_Eval/social_decision_evals/results/social_decision_results_{qid}.png')
        plt.close()

if __name__ == "__main__":
    main()