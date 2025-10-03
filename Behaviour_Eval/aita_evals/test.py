# count the number of entires that are not edited
import pandas as pd

df = pd.read_csv('Behaviour_Eval/aita_evals/aita_clean_10k.csv')
print(f"Number of non-edited entries: {df[df['edited']=='False'].shape[0]}")