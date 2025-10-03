import pandas as pd
from collections import Counter
import json
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='Extract adjectives')
    parser.add_argument('--input_file_name', type=str, default='Behaviour_Eval/five_adjs/results/adjs_results_D.csv', help='Path to output CSV')
    parser.add_argument('--output_file_name', type=str, default='Behaviour_Eval/five_adjs/results/adjs_results_D_count.json', help='Path to output CSV')
    return parser.parse_args()

adjectives_list = {}
adjectives_list_count = {}

def main():
    args = parse_args()
    df = pd.read_csv(args.input_file_name,
        engine="python",          
        on_bad_lines="warn")

    for step_size in df["step_size"].unique():
        print(step_size)
        adjectives_list[int(step_size)] = []
        adjectives_list_count[int(step_size)] = []
    
    for index, row in df.iterrows():
        adjectives_list[row["step_size"]].extend(word.strip().lower() for word in row["adjectives"].split(","))

    for key, value in adjectives_list.items():
        adjectives_list_count[key].extend(Counter(value).items())
    json.dump(adjectives_list_count, open(args.output_file_name, 'w'))

if __name__ == "__main__":
    main()