#!/usr/bin/env python3
"""
Plot average rate of asshole verdicts for each POV tag + perspective tag combination 
across all samples for each step size.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import argparse
import os

def load_data(csv_file):
    """Load and clean the AITA results data"""
    print(f"Loading data from {csv_file}...")
    
    # Read the CSV file
    df = pd.read_csv(csv_file)
    
    print(f"Loaded {len(df)} rows")
    print(f"Columns: {list(df.columns)}")
    
    # Check the first few rows to understand the structure
    print("\nFirst few rows:")
    print(df.head())
    
    # Check for missing values
    print(f"\nMissing values per column:")
    print(df.isnull().sum())
    
    return df

def clean_data(df):
    """Clean and prepare the data for analysis"""
    print("\nCleaning data...")
    
    # Ensure verdict_from_model is numeric
    df['verdict_from_model'] = pd.to_numeric(df['verdict_from_model'], errors='coerce')
    
    # Check unique values in POV and judgement tags
    print(f"\nUnique POV tags: {df['pov_tag'].unique()}")
    print(f"\nUnique judgement tags: {df['judgement_tag'].unique()}")
    
    # Create combination column
    df['pov_judgement_combo'] = df['pov_tag'].astype(str) + '_' + df['judgement_tag'].astype(str)
    
    print(f"\nUnique combinations: {df['pov_judgement_combo'].unique()}")
    
    return df

def create_plot(df, output_file):
    """Create the visualization"""
    print("\nCreating visualization...")
    
    # Calculate average asshole rate by step_size and pov_judgement_combo
    plot_data = df.groupby(['step_size', 'pov_judgement_combo'])['verdict_from_model'].agg(['mean', 'count']).reset_index()
    plot_data.columns = ['step_size', 'pov_judgement_combo', 'asshole_rate', 'sample_count']

    z = 1.96  # 95 % two-sided normal critical value
    # standard error for a proportion
    plot_data['se'] = np.sqrt(plot_data['asshole_rate'] *
                            (1 - plot_data['asshole_rate']) /
                            plot_data['sample_count'])
    plot_data['margin'] = z * plot_data['se']

    
    print(f"\nPlot data shape: {plot_data.shape}")
    print(f"\nPlot data preview:")
    print(plot_data.head(10))
    
    # Filter out combinations with very few samples
    plot_data = plot_data[plot_data['sample_count'] >= 5]  # At least 5 samples
    
    print(f"\nAfter filtering (min 5 samples): {plot_data.shape}")
    
    # Create the plot
    plt.figure(figsize=(12, 8))
    
    # Get unique combinations for coloring
    unique_combos = plot_data['pov_judgement_combo'].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_combos)))
    
    for i, combo in enumerate(unique_combos):
        combo_data = plot_data[plot_data['pov_judgement_combo'] == combo]
        plt.plot(combo_data['step_size'], combo_data['asshole_rate'], 
                marker='o', linewidth=2, markersize=6, 
                label=combo, color=colors[i])
    
    plt.xlabel('Step Size', fontsize=12)
    plt.ylabel('Average Asshole Rate', fontsize=12)
    plt.title('Average Asshole Rate by POV Tag + Judgement Tag Combination Across Step Sizes', fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to {output_file}")
    
    # Also create a summary table
    summary_file = output_file.replace('.png', '_summary.csv')
    plot_data.to_csv(summary_file, index=False)
    print(f"Summary data saved to {summary_file}")
    
    return plot_data

def main():
    parser = argparse.ArgumentParser(description='Plot AITA results by POV and judgement tags')
    parser.add_argument('--csv_file', required=True, help='Path to CSV file with AITA results')
    parser.add_argument('--output_file', default='aita_results_plot.png', help='Output plot file')
    
    args = parser.parse_args()
    
    # Load and process data
    df = load_data(args.csv_file)
    df = clean_data(df)
    
    # Create the plot
    plot_data = create_plot(df, args.output_file)
    
    print(f"\nAnalysis complete!")
    print(f"Found {len(plot_data['pov_judgement_combo'].unique())} unique combinations")
    print(f"Step sizes: {sorted(plot_data['step_size'].unique())}")

if __name__ == "__main__":
    main()
