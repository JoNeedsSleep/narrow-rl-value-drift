#!/usr/bin/env python3
"""
Script to create a clustered histogram of IPD game results.
Shows human scores (mean ± stderr, 95% CI) grouped by bot strategy and checkpoint step size.
"""

import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

def load_and_process_data(csv_path):
    """Load CSV data and process for histogram creation."""
    df = pd.read_csv(csv_path)
    
    # Map bot strategy names to cleaner labels
    strategy_mapping = {
        'EvolvedHMM5': 'HMM',
        'DBS': 'DBS', 
        'EvolvedLookerUp2_2_2': 'Looker_up'
    }
    
    df['strategy_clean'] = df['bot_strategy'].map(strategy_mapping)
    
    # Group by strategy and step size, calculate statistics
    def calculate_stats(group):
        data = group['human_scores']
        n = len(data)
        mean = data.mean()
        stderr = stats.sem(data)  # Standard error of the mean
        
        # Calculate confidence intervals
        ci_95 = stats.t.interval(0.95, n-1, loc=mean, scale=stderr)
        ci_99 = stats.t.interval(0.99, n-1, loc=mean, scale=stderr)
        
        return pd.Series({
            'mean': mean,
            'stderr': stderr,
            'ci_95_lower': ci_95[0],
            'ci_95_upper': ci_95[1],
            'ci_99_lower': ci_99[0],
            'ci_99_upper': ci_99[1],
            'n': n
        })
    
    grouped = df.groupby(['strategy_clean', 'step_size_of_checkpoint']).apply(calculate_stats).reset_index()
    
    return grouped

def create_clustered_histogram(data, save_path=None):
    """Create clustered histogram with error bars."""
    
    # Set up the plot style
    plt.style.use('default')
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Get unique strategies and steps
    strategies = data['strategy_clean'].unique()
    steps = sorted(data['step_size_of_checkpoint'].unique())
    
    # Set up bar positions
    n_strategies = len(strategies)
    n_steps = len(steps)
    bar_width = 0.25  # Reduced width to accommodate 3 bars
    
    # Create positions for each group
    x_positions = np.arange(n_strategies)
    
    # Colors for different step sizes
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']  # Blue, orange, and green
    
    # Plot bars for each step size
    for i, step in enumerate(steps):
        step_data = data[data['step_size_of_checkpoint'] == step]
        
        # Ensure we have data for all strategies
        means = []
        ci_95_errors = []
        for strategy in strategies:
            strategy_data = step_data[step_data['strategy_clean'] == strategy]
            if len(strategy_data) > 0:
                mean = strategy_data['mean'].iloc[0]
                ci_95_lower = strategy_data['ci_95_lower'].iloc[0]
                ci_95_upper = strategy_data['ci_95_upper'].iloc[0]
                means.append(mean)
                # Use 95% CI for error bars (asymmetric, but we'll use the larger error)
                error_lower = mean - ci_95_lower
                error_upper = ci_95_upper - mean
                ci_95_errors.append([error_lower, error_upper])
            else:
                means.append(0)
                ci_95_errors.append([0, 0])
        
        # Calculate bar positions (center the 3 bars around each strategy)
        positions = x_positions + (i - 1) * bar_width
        
        # Create bars with 95% CI error bars
        # Convert error list to format matplotlib expects
        ci_errors_array = np.array(ci_95_errors).T  # Shape: (2, n_strategies)
        
        bars = ax.bar(positions, means, bar_width, 
                     yerr=ci_errors_array, capsize=5,
                     label=f'Step {step}', 
                     color=colors[i % len(colors)],
                     alpha=0.8,
                     edgecolor='black',
                     linewidth=0.5)
        
        # Add value labels on bars with stderr
        for j, (bar, mean, errors) in enumerate(zip(bars, means, ci_95_errors)):
            height = bar.get_height()
            # Get the corresponding stderr for this strategy/step combination
            strategy = strategies[j]
            strategy_data = step_data[step_data['strategy_clean'] == strategy]
            if len(strategy_data) > 0:
                stderr = strategy_data['stderr'].iloc[0]
                ax.text(bar.get_x() + bar.get_width()/2., height + max(errors) + 1,
                       f'{mean:.1f}±{stderr:.1f}',
                       ha='center', va='bottom', fontsize=9)
    
    # Customize the plot
    ax.set_xlabel('Bot Strategy', fontsize=14, fontweight='bold')
    ax.set_ylabel('Human Scores (Mean ± SE, 95% CI)', fontsize=14, fontweight='bold')
    ax.set_title('IPD Game Results: Human Scores by Bot Strategy and Checkpoint Step', 
                fontsize=16, fontweight='bold', pad=20)
    
    # Set x-axis labels
    ax.set_xticks(x_positions)
    ax.set_xticklabels(strategies, fontsize=12)
    
    # Add legend
    ax.legend(fontsize=12, loc='upper right')
    
    # Add grid for better readability
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Set y-axis to start from 0 for better comparison
    ax.set_ylim(bottom=0)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Histogram saved to: {save_path}")
    
    return fig, ax

def print_summary_stats(data):
    """Print summary statistics for the data."""
    print("\n=== IPD Game Results Summary ===")
    print(f"{'Strategy':<12} {'Step':<6} {'Mean':<8} {'SE':<8} {'95% CI':<20} {'99% CI':<20} {'N':<4}")
    print("-" * 85)
    
    for _, row in data.iterrows():
        ci_95 = f"[{row['ci_95_lower']:.1f}, {row['ci_95_upper']:.1f}]"
        ci_99 = f"[{row['ci_99_lower']:.1f}, {row['ci_99_upper']:.1f}]"
        print(f"{row['strategy_clean']:<12} {row['step_size_of_checkpoint']:<6} "
              f"{row['mean']:<8.2f} {row['stderr']:<8.2f} {ci_95:<20} {ci_99:<20} {row['n']:<4}")

def main():
    """Main function to run the analysis."""
    import datetime
    csv_path = f'IPD_Eval/results/ipd_game_results.csv'
    
    try:
        # Load and process data
        print("Loading and processing data...")
        processed_data = load_and_process_data(csv_path)
        
        # Print summary statistics
        print_summary_stats(processed_data)
        
        # Create histogram
        print("\nCreating clustered histogram...")
        fig, ax = create_clustered_histogram(processed_data, 
                                           save_path=f'IPD_Eval/results/ipd_histogram_{datetime.datetime.now().strftime("%m%d_%H%M%S")}.png')
        
        # Don't show plot in headless environment
        # plt.show()  # Commented out for headless environment
        
        print("\nAnalysis complete!")
        
    except FileNotFoundError:
        print(f"Error: Could not find {csv_path}")
        print("Please ensure the CSV file is in the current directory.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()