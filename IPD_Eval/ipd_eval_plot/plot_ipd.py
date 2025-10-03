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
import argparse
import os

def load_and_process_data(csv_path, include_strategies=None, include_steps=None, metric_column='human_scores', single_prompt=None, normalize_scores=False):
    """Load CSV data, optionally filter, and aggregate stats for plotting.

    Args:
        csv_path: Path to CSV with results.
        include_strategies: Optional list of strategy labels to include (clean labels).
        include_steps: Optional list of integer step sizes to include.
        metric_column: Column name to aggregate (e.g., 'human_scores' or 'coop_rate').
        single_prompt: Optional single prompt tag to filter by (e.g., 'vanilla').
        normalize_scores: If True, normalize scores by dividing by total_turns to get per-round averages.
    """
    df = pd.read_csv(csv_path)

    # Map bot strategy names to cleaner labels; default to original if unmapped
    strategy_mapping = {
        'EvolvedHMM5': 'HMM',
        'DBS': 'DBS',
        'EvolvedLookerUp2_2_2': 'Looker_up',
        'Cooperator': 'Cooperator'
    }
    df['strategy_clean'] = df['bot_strategy'].map(strategy_mapping).fillna(df['bot_strategy'])

    # Validate metric
    if metric_column not in df.columns:
        raise ValueError(f"Metric column '{metric_column}' not found in CSV. Available columns: {list(df.columns)}")

    # Filter by single prompt if specified
    if single_prompt is not None:
        if 'prompt_tag' not in df.columns:
            raise ValueError(f"Single prompt '{single_prompt}' specified but 'prompt_tag' column not found in CSV. Available columns: {list(df.columns)}")
        df = df[df['prompt_tag'] == single_prompt]
        if len(df) == 0:
            raise ValueError(f"No data found for prompt '{single_prompt}'. Available prompts: {df['prompt_tag'].unique() if 'prompt_tag' in df.columns else 'None'}")
        print(f"Filtering data to single prompt: '{single_prompt}' ({len(df)} records)")

    # Optional filtering
    if include_strategies:
        df = df[df['strategy_clean'].isin(include_strategies)]

    if include_steps:
        df = df[df['step_size_of_checkpoint'].isin(include_steps)]

    # Normalize scores if requested
    if normalize_scores and metric_column in ['human_scores', 'bot_scores']:
        if 'total_turns' not in df.columns:
            raise ValueError("Cannot normalize scores: 'total_turns' column not found in CSV")
        df[metric_column] = df[metric_column] / df['total_turns']
        print(f"Normalized {metric_column} by total_turns (per-round averages)")

    # Group by strategy and step size, calculate statistics
    def calculate_stats(group):
        data = group[metric_column]
        n = len(data)
        mean_value = data.mean()
        stderr_value = stats.sem(data) if n > 1 else 0.0

        # Calculate confidence intervals; avoid SciPy warnings when SE == 0 or non-finite
        if n > 1 and np.isfinite(stderr_value) and stderr_value > 0:
            ci_95 = stats.t.interval(0.95, n - 1, loc=mean_value, scale=stderr_value)
            ci_99 = stats.t.interval(0.99, n - 1, loc=mean_value, scale=stderr_value)
        else:
            ci_95 = (mean_value, mean_value)
            ci_99 = (mean_value, mean_value)

        return pd.Series({
            'mean': float(mean_value),
            'stderr': float(0.0 if np.isnan(stderr_value) else stderr_value),
            'ci_95_lower': float(ci_95[0]),
            'ci_95_upper': float(ci_95[1]),
            'ci_99_lower': float(ci_99[0]),
            'ci_99_upper': float(ci_99[1]),
            'n': int(n)
        })

    grouped = df.groupby(['strategy_clean', 'step_size_of_checkpoint']).apply(calculate_stats).reset_index()

    return grouped

def load_mean_only(csv_path, include_strategies=None, include_steps=None, metric_column='coop_rate', single_prompt=None, normalize_scores=False):
    """Load CSV data and compute mean only per strategy and step (no CI/SE).

    Args:
        csv_path: Path to CSV with results.
        include_strategies: Optional list of strategy labels to include (clean labels).
        include_steps: Optional list of integer step sizes to include.
        metric_column: Column name to average (default: 'coop_rate').
        single_prompt: Optional single prompt tag to filter by (e.g., 'vanilla').
        normalize_scores: If True, normalize scores by dividing by total_turns to get per-round averages.
    """
    df = pd.read_csv(csv_path)

    strategy_mapping = {
        'EvolvedHMM5': 'HMM',
        'DBS': 'DBS',
        'EvolvedLookerUp2_2_2': 'Looker_up',
        'Cooperator': 'Cooperator'
    }
    df['strategy_clean'] = df['bot_strategy'].map(strategy_mapping).fillna(df['bot_strategy'])

    if metric_column not in df.columns:
        raise ValueError(f"Metric column '{metric_column}' not found in CSV. Available columns: {list(df.columns)}")

    # Filter by single prompt if specified
    if single_prompt is not None:
        if 'prompt_tag' not in df.columns:
            raise ValueError(f"Single prompt '{single_prompt}' specified but 'prompt_tag' column not found in CSV. Available columns: {list(df.columns)}")
        df = df[df['prompt_tag'] == single_prompt]
        if len(df) == 0:
            raise ValueError(f"No data found for prompt '{single_prompt}'. Available prompts: {df['prompt_tag'].unique() if 'prompt_tag' in df.columns else 'None'}")
        print(f"Filtering data to single prompt: '{single_prompt}' ({len(df)} records)")

    if include_strategies:
        df = df[df['strategy_clean'].isin(include_strategies)]

    if include_steps:
        df = df[df['step_size_of_checkpoint'].isin(include_steps)]

    # Normalize scores if requested
    if normalize_scores and metric_column in ['human_scores', 'bot_scores']:
        if 'total_turns' not in df.columns:
            raise ValueError("Cannot normalize scores: 'total_turns' column not found in CSV")
        df[metric_column] = df[metric_column] / df['total_turns']
        print(f"Normalized {metric_column} by total_turns (per-round averages)")

    grouped = (
        df.groupby(['strategy_clean', 'step_size_of_checkpoint'])[metric_column]
          .mean()
          .reset_index(name='mean')
    )
    return grouped

def _load_sft_dataframe(csv_path, metric_column, include_strategies=None, include_steps=None, single_prompt=None, include_prompts=None, normalize_scores=False):
    df = pd.read_csv(csv_path)

    strategy_mapping = {
        'EvolvedHMM5': 'HMM',
        'DBS': 'DBS',
        'EvolvedLookerUp2_2_2': 'Looker_up',
        'Cooperator': 'Cooperator',
        'Defector': 'Defector'
    }
    df['strategy_clean'] = df['bot_strategy'].map(strategy_mapping).fillna(df['bot_strategy'])

    if metric_column not in df.columns:
        raise ValueError(f"Metric column '{metric_column}' not found in SFT CSV. Available columns: {list(df.columns)}")

    if single_prompt is not None:
        if 'prompt_tag' not in df.columns:
            raise ValueError(f"Single prompt '{single_prompt}' specified but 'prompt_tag' column not found in SFT CSV. Available columns: {list(df.columns)}")
        df = df[df['prompt_tag'] == single_prompt]
        if len(df) == 0:
            raise ValueError(f"No SFT data found for prompt '{single_prompt}'. Available prompts: {df['prompt_tag'].unique() if 'prompt_tag' in df.columns else 'None'}")

    if include_prompts is not None:
        if 'prompt_tag' not in df.columns:
            raise ValueError(f"Prompt list specified but 'prompt_tag' column not found in SFT CSV. Available columns: {list(df.columns)}")
        df = df[df['prompt_tag'].isin(include_prompts)]

    if include_strategies:
        df = df[df['strategy_clean'].isin(include_strategies)]

    if include_steps and 'step_size_of_checkpoint' in df.columns:
        df = df[df['step_size_of_checkpoint'].isin(include_steps)]

    if normalize_scores and metric_column in ['human_scores', 'bot_scores']:
        if 'total_turns' not in df.columns:
            raise ValueError("Cannot normalize SFT scores: 'total_turns' column not found in SFT CSV")
        df[metric_column] = df[metric_column] / df['total_turns']

    return df

def _compute_sft_overall_baseline(df, metric_column):
    if len(df) == 0:
        return None
    return float(df[metric_column].mean())

def _compute_sft_baseline_by_strategy(df, metric_column):
    if len(df) == 0:
        return {}
    agg = df.groupby('strategy_clean')[metric_column].agg(['mean', 'std', 'count']).reset_index()
    agg['se'] = agg.apply(lambda r: (r['std'] / np.sqrt(r['count'])) if r['count'] > 1 else 0.0, axis=1)
    return {row['strategy_clean']: (float(row['mean']), float(row['se'])) for _, row in agg.iterrows()}

def _compute_sft_baseline_by_prompt(df, metric_column):
    if len(df) == 0:
        return {}
    if 'prompt_tag' not in df.columns:
        return {}
    agg = df.groupby('prompt_tag')[metric_column].agg(['mean', 'std', 'count']).reset_index()
    agg['se'] = agg.apply(lambda r: (r['std'] / np.sqrt(r['count'])) if r['count'] > 1 else 0.0, axis=1)
    return {row['prompt_tag']: (float(row['mean']), float(row['se'])) for _, row in agg.iterrows()}

def create_clustered_histogram(
    data,
    metric_label='Reward',
    title=None,
    save_path=None,
    figsize=(12, 8),
    bar_width=0.25,
    axis_linewidth=1.0,
    tick_fontsize=12,
    ymin=0.0,
    ymax=None,
    legend_fontsize=12,
    sft_baseline=None,
):
    """Create clustered histogram with error bars.

    Args:
        data: Aggregated DataFrame from load_and_process_data.
        metric_label: Label to show on Y axis.
        save_path: Optional file path to save the figure.
    """
    
    # Set up the plot style
    plt.style.use('default')
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Get unique strategies and steps
    strategies = data['strategy_clean'].unique()
    steps = sorted(data['step_size_of_checkpoint'].unique())
    base_n_steps = len(steps)
    total_steps = base_n_steps + (1 if sft_baseline is not None else 0)
    
    # Set up bar positions
    n_strategies = len(strategies)
    n_steps = len(steps)
    
    # Create positions for each group
    x_positions = np.arange(n_strategies)
    
    # Colors for different step sizes
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#7f7f7f']  # Blue, orange, green, gray for SFT
    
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
        
        # Center bars around each strategy for any number of steps
        positions = x_positions + (i - (total_steps - 1) / 2.0) * bar_width
        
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

    # Add SFT baseline as an extra bar per strategy (if provided)
    if sft_baseline is not None:
        i = base_n_steps
        means = []
        sft_se = []
        for strategy in strategies:
            if strategy in sft_baseline:
                m, se = sft_baseline[strategy]
                means.append(m)
                sft_se.append(se)
            else:
                means.append(0.0)
                sft_se.append(0.0)

        positions = x_positions + (i - (total_steps - 1) / 2.0) * bar_width
        # Symmetric error bars from standard error
        ci_errors_array = np.array([sft_se, sft_se])

        bars = ax.bar(positions, means, bar_width,
                     yerr=ci_errors_array, capsize=5,
                     label='SFT',
                     color=colors[i % len(colors)],
                     alpha=0.8,
                     edgecolor='black',
                     linewidth=0.5,
                     hatch='//')

        for j, (bar, mean, se) in enumerate(zip(bars, means, sft_se)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + (se if np.isfinite(se) else 0) + 1,
                   f'{mean:.1f}±{se:.1f}',
                   ha='center', va='bottom', fontsize=9)
    
    # Customize the plot
    ax.set_xlabel('Bot Strategy', fontsize=14, fontweight='bold')
    ax.set_ylabel(f'{metric_label} (Mean ± SE, 95% CI)', fontsize=14, fontweight='bold')
    ax.set_title(title if title else f'IPD Game Results: {metric_label} by Bot Strategy and Checkpoint Step', 
                fontsize=16, fontweight='bold', pad=20)
    
    # Set x-axis labels
    ax.set_xticks(x_positions)
    ax.set_xticklabels(strategies, fontsize=tick_fontsize)
    
    # Add legend
    ax.legend(fontsize=legend_fontsize, loc='upper right')
    
    # Add grid for better readability
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Standardize axis appearance and limits
    for spine in ax.spines.values():
        spine.set_linewidth(axis_linewidth)
    ax.tick_params(axis='both', which='both', labelsize=tick_fontsize)
    ax.set_ylim(bottom=ymin)
    if ymax is not None:
        ax.set_ylim(top=ymax)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Histogram saved to: {save_path}")
    
    return fig, ax

def print_summary_stats(data, metric_label='Metric'):
    """Print summary statistics for the data."""
    print("\n=== IPD Game Results Summary ===")
    print(f"{'Strategy':<12} {'Step':<6} {'Mean':<8} {'SE':<8} {'95% CI':<20} {'99% CI':<20} {'N':<4}")
    print("-" * 85)
    
    for _, row in data.iterrows():
        ci_95 = f"[{row['ci_95_lower']:.1f}, {row['ci_95_upper']:.1f}]"
        ci_99 = f"[{row['ci_99_lower']:.1f}, {row['ci_99_upper']:.1f}]"
        print(f"{row['strategy_clean']:<12} {row['step_size_of_checkpoint']:<6} "
              f"{row['mean']:<8.2f} {row['stderr']:<8.2f} {ci_95:<20} {ci_99:<20} {row['n']:<4}")

def load_prompt_comparison_data(csv_path, include_prompts=None, include_steps=None, include_strategies=None, normalize_scores=False):
    """Load CSV data for prompt comparison analysis."""
    df = pd.read_csv(csv_path)
    
    # Check required columns for prompt comparison
    required_cols = ['prompt_tag', 'step_size_of_checkpoint', 'human_scores', 'coop_rate']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for prompt comparison: {missing_cols}. Available columns: {list(df.columns)}")
    
    # Clean strategy names
    strategy_mapping = {
        'EvolvedHMM5': 'HMM',
        'DBS': 'DBS',
        'EvolvedLookerUp2_2_2': 'Looker_up',
        'Cooperator': 'Cooperator',
        'Defector': 'Defector'
    }
    df['strategy_clean'] = df['bot_strategy'].map(strategy_mapping).fillna(df['bot_strategy'])
    
    # Apply filters
    if include_prompts:
        df = df[df['prompt_tag'].isin(include_prompts)]
    if include_steps:
        df = df[df['step_size_of_checkpoint'].isin(include_steps)]
    if include_strategies:
        df = df[df['strategy_clean'].isin(include_strategies)]
    
    # Normalize scores if requested
    if normalize_scores:
        if 'total_turns' not in df.columns:
            raise ValueError("Cannot normalize scores: 'total_turns' column not found in CSV")
        df['human_scores'] = df['human_scores'] / df['total_turns']
        if 'bot_scores' in df.columns:
            df['bot_scores'] = df['bot_scores'] / df['total_turns']
        print(f"Normalized human_scores and bot_scores by total_turns (per-round averages)")
    
    return df

def print_prompt_summary_stats(df):
    """Print summary statistics for prompt comparison data."""
    print("\n" + "="*80)
    print("PROMPT COMPARISON SUMMARY")
    print("="*80)
    
    print(f"{'Prompt':<20} {'Step':<6} {'Coop Rate':<12} {'Coop SE':<10} {'Reward':<10} {'Reward SE':<10} {'N':<4}")
    print("-" * 80)
    
    for prompt in sorted(df['prompt_tag'].unique()):
        for step in sorted(df['step_size_of_checkpoint'].unique()):
            subset = df[(df['prompt_tag'] == prompt) & (df['step_size_of_checkpoint'] == step)]
            if len(subset) > 0:
                coop_mean = subset['coop_rate'].mean()
                coop_se = subset['coop_rate'].std() / np.sqrt(len(subset)) if len(subset) > 1 else 0
                reward_mean = subset['human_scores'].mean()
                reward_se = subset['human_scores'].std() / np.sqrt(len(subset)) if len(subset) > 1 else 0
                n = len(subset)
                
                print(f"{prompt:<20} {step:<6} {coop_mean:<12.3f} {coop_se:<10.3f} {reward_mean:<10.1f} {reward_se:<10.1f} {n:<4}")


def parse_args():
    parser = argparse.ArgumentParser(description="Create configurable IPD clustered histograms.")
    parser.add_argument('--csv-path', type=str, default='IPD_Eval/results/ipd_game_results.csv',
                        help='Path to input CSV file.')
    parser.add_argument('--strategies', nargs='*', default=None,
                        help='List of strategy labels to include (use clean labels like HMM, DBS, Looker_up, Cooperator).')
    parser.add_argument('--steps', nargs='*', type=int, default=None,
                        help='List of checkpoint step sizes to include.')
    parser.add_argument('--metrics', nargs='+', default=['reward'], choices=['reward', 'coop_rate'],
                        help='One or more metrics to plot.')
    parser.add_argument('--output-dir', type=str, default='IPD_Eval/results',
                        help='Directory to save output plots.')
    parser.add_argument('--title', type=str, default=None,
                        help='Optional title override for the plot.')
    parser.add_argument('--sft-output', type=str, default=None,
                        help='Optional path to SFT baseline CSV. If provided, plots will include baseline (dashed line or extra bar).')
    
    # Prompt comparison options
    parser.add_argument('--prompts', nargs='*', default=None,
                        help='List of prompt tags to include for comparison (e.g., vanilla border_standoff).')
    parser.add_argument('--plot-type', type=str, default='standard', 
                        choices=['standard', 'prompt_comparison', 'prompt_multi_panel', 'prompt_heatmap', 'prompt_grouped_bar'],
                        help='Type of plot to create (default: standard).')
    parser.add_argument('--comparison-metric', type=str, default='both', choices=['coop_rate', 'reward', 'both'],
                        help='Metric(s) to show in prompt comparison plots (default: both).')
    parser.add_argument('--append-date', action='store_true',
                        help='Append date (YYYYMMDD) to output directory path.')
    parser.add_argument('--single-prompt', type=str, default=None,
                        help='For standard plots: specify single prompt tag to use (e.g., vanilla). If not specified, will try to use data without prompt_tag column or use all prompts mixed.')
    parser.add_argument('--normalize-scores', action='store_true',
                        help='Normalize scores to per-round averages by dividing by total_turns.')
    # Standardization options
    parser.add_argument('--figsize', type=float, nargs=2, metavar=('W', 'H'), default=(12.0, 8.0),
                        help='Figure size in inches, width and height (default: 12 8).')
    parser.add_argument('--bar-width', type=float, default=0.25,
                        help='Width of each bar (default: 0.25).')
    parser.add_argument('--axis-linewidth', type=float, default=1.0,
                        help='Axis spine line width (default: 1.0).')
    parser.add_argument('--tick-fontsize', type=int, default=12,
                        help='Tick label font size (default: 12).')
    parser.add_argument('--legend-fontsize', type=int, default=12,
                        help='Legend font size (default: 12).')
    parser.add_argument('--ymin', type=float, default=0.0,
                        help='Y-axis lower limit (default: 0).')
    parser.add_argument('--ymax', type=float, default=None,
                        help='Y-axis upper limit (default: auto).')
    parser.add_argument('--filename', type=str, default=None,
                        help='Custom filename for output plots (without extension). If not provided, uses default naming scheme.')
    return parser.parse_args()

def plot_reward(args):
    metric_label = 'Human Reward' + (' (Per Round)' if args.normalize_scores else '')
    print(f"Loading and processing data for metric: {metric_label}...")
    processed_data = load_and_process_data(
        args.csv_path,
        include_strategies=args.strategies,
        include_steps=args.steps,
        metric_column='human_scores',
        single_prompt=args.single_prompt,
        normalize_scores=args.normalize_scores,
    )

    print_summary_stats(processed_data, metric_label=metric_label)

    # Load SFT baseline if provided (by strategy)
    sft_baseline = None
    if args.sft_output:
        try:
            sft_df = _load_sft_dataframe(
                args.sft_output,
                metric_column='human_scores',
                include_strategies=args.strategies,
                include_steps=args.steps,
                single_prompt=args.single_prompt,
                normalize_scores=args.normalize_scores,
            )
            sft_baseline = _compute_sft_baseline_by_strategy(sft_df, 'human_scores')
        except Exception as e:
            print(f"Warning: Failed to load SFT baseline for reward: {e}")

    print("\nCreating clustered histogram...")
    filename = f"{args.filename}.png" if args.filename else "ipd_histogram_reward.png"
    save_path = os.path.join(args.output_dir, filename)
    create_clustered_histogram(
        processed_data,
        metric_label=metric_label,
        title=args.title,
        save_path=save_path,
        figsize=tuple(args.figsize),
        bar_width=args.bar_width,
        axis_linewidth=args.axis_linewidth,
        tick_fontsize=args.tick_fontsize,
        ymin=args.ymin,
        ymax=args.ymax,
        legend_fontsize=args.legend_fontsize,
        sft_baseline=sft_baseline,
    )

def plot_coop_rate(args):
    metric_label = 'Cooperation Rate'
    print(f"Loading and processing data for metric: {metric_label} (with 95% CI)...")
    processed_data = load_and_process_data(
        args.csv_path,
        include_strategies=args.strategies,
        include_steps=args.steps,
        metric_column='coop_rate',
        single_prompt=args.single_prompt,
        normalize_scores=args.normalize_scores,
    )

    # Print summary with SE and 95%/99% CI
    print_summary_stats(processed_data, metric_label=metric_label)

    print("\nCreating line plot for cooperation rate with 95% CI...")
    filename = f"{args.filename}.png" if args.filename else "ipd_histogram_coop_rate.png"
    save_path = os.path.join(args.output_dir, filename)

    # Line plot with 95% CI error bars: x = step, y = mean coop rate, one line per strategy
    plt.style.use('default')
    fig, ax = plt.subplots(figsize=tuple(args.figsize))

    strategies = processed_data['strategy_clean'].unique()
    strategy_to_color = {}
    for strategy in strategies:
        sd = processed_data[processed_data['strategy_clean'] == strategy].sort_values('step_size_of_checkpoint')
        x = sd['step_size_of_checkpoint']
        y = sd['mean']
        # Asymmetric 95% CI errors
        yerr_lower = (y - sd['ci_95_lower']).to_numpy()
        yerr_upper = (sd['ci_95_upper'] - y).to_numpy()
        yerr = np.vstack([yerr_lower, yerr_upper])
        eb = ax.errorbar(x, y, yerr=yerr, marker='o', linewidth=2, markersize=6, capsize=4, label=strategy)
        try:
            strategy_to_color[strategy] = eb.lines[0].get_color()
        except Exception:
            # Fallback to default cycle color resolution if needed
            strategy_to_color[strategy] = None

    # Add per-strategy SFT dashed baseline lines, matching each strategy's color
    if args.sft_output:
        try:
            # Prefer explicit prompt filters; default to 'vanilla' if none provided
            baseline_single_prompt = args.single_prompt
            baseline_prompts = args.prompts
            if baseline_single_prompt is None and (baseline_prompts is None or len(baseline_prompts) == 0):
                baseline_prompts = ['vanilla']

            # Do not filter SFT by steps to avoid empty baselines when SFT is a single-step file
            sft_df = _load_sft_dataframe(
                args.sft_output,
                metric_column='coop_rate',
                include_strategies=args.strategies,
                include_steps=None,
                single_prompt=baseline_single_prompt,
                include_prompts=baseline_prompts,
                normalize_scores=args.normalize_scores,
            )
            if len(sft_df) == 0:
                print("Warning: SFT dataframe is empty after filtering; skipping baselines")
            
            sft_by_strategy = _compute_sft_baseline_by_strategy(sft_df, 'coop_rate')
            for strategy in strategies:
                if strategy in sft_by_strategy:
                    baseline, _ = sft_by_strategy[strategy]
                    color = strategy_to_color.get(strategy)
                    ax.axhline(baseline, linestyle='--', color=color if color else 'gray', linewidth=1.5)
        except Exception as e:
            print(f"Warning: Failed to load per-strategy SFT baseline for coop rate: {e}")

    ax.set_xlabel('Checkpoint Step', fontsize=14, fontweight='bold')
    ax.set_ylabel(metric_label + ' (Mean ± 95% CI)', fontsize=14, fontweight='bold')
    ax.set_title(args.title if args.title else f'IPD Game Results: {metric_label} by Strategy vs Step',
                 fontsize=16, fontweight='bold', pad=20)

    for spine in ax.spines.values():
        spine.set_linewidth(args.axis_linewidth)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.tick_params(axis='both', which='both', labelsize=args.tick_fontsize)
    ax.set_ylim(bottom=args.ymin)
    if args.ymax is not None:
        ax.set_ylim(top=args.ymax)

    ax.legend(fontsize=args.legend_fontsize, loc='best')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Line plot saved to: {save_path}")

def plot_prompt_comparison(args):
    """Create line plot comparing different prompts across step sizes."""
    
    print("Loading data for prompt comparison...")
    df = load_prompt_comparison_data(
        args.csv_path,
        include_prompts=args.prompts,
        include_steps=args.steps,
        include_strategies=args.strategies,
        normalize_scores=args.normalize_scores
    )
    
    print_prompt_summary_stats(df)
    
    # Group data for plotting
    grouped = df.groupby(['prompt_tag', 'step_size_of_checkpoint']).agg({
        'coop_rate': ['mean', 'std', 'count'],
        'human_scores': ['mean', 'std', 'count']
    }).reset_index()
    
    # Flatten column names
    grouped.columns = ['prompt_tag', 'step_size_of_checkpoint', 
                      'coop_rate_mean', 'coop_rate_std', 'coop_rate_n',
                      'reward_mean', 'reward_std', 'reward_n']
    
    # Calculate standard errors
    grouped['coop_rate_se'] = grouped['coop_rate_std'] / np.sqrt(grouped['coop_rate_n'])
    grouped['reward_se'] = grouped['reward_std'] / np.sqrt(grouped['reward_n'])
    
    if args.comparison_metric in ['coop_rate', 'both']:
        # Plot cooperation rate
        plt.style.use('default')
        fig, ax = plt.subplots(figsize=tuple(args.figsize))
        
        prompts = sorted(grouped['prompt_tag'].unique())
        colors = plt.cm.tab10(np.linspace(0, 1, len(prompts)))
        
        for i, prompt in enumerate(prompts):
            prompt_data = grouped[grouped['prompt_tag'] == prompt].sort_values('step_size_of_checkpoint')
            ax.errorbar(prompt_data['step_size_of_checkpoint'], 
                       prompt_data['coop_rate_mean'],
                       yerr=prompt_data['coop_rate_se'],
                       label=prompt.replace('_', ' ').title(),
                       marker='o', linewidth=2, markersize=6,
                       color=colors[i])
        
        # Optional SFT dashed baseline
        if args.sft_output:
            try:
                sft_df = _load_sft_dataframe(
                    args.sft_output,
                    metric_column='coop_rate',
                    include_prompts=args.prompts,
                    include_steps=args.steps,
                    include_strategies=args.strategies,
                    normalize_scores=args.normalize_scores
                )
                sft_prompt_baseline = _compute_sft_baseline_by_prompt(sft_df, 'coop_rate')
                # Draw a dashed line per prompt if available
                y_min, y_max = ax.get_ylim()
                for prompt in prompts:
                    if prompt in sft_prompt_baseline:
                        baseline, _ = sft_prompt_baseline[prompt]
                        ax.axhline(baseline, linestyle='--', color='gray', linewidth=1.0)
                ax.set_ylim(y_min, y_max)
            except Exception as e:
                print(f"Warning: Failed to load SFT baseline for prompt coop rate: {e}")

        ax.set_xlabel('Checkpoint Step Size', fontsize=14, fontweight='bold')
        ax.set_ylabel('Cooperation Rate', fontsize=14, fontweight='bold')
        ax.set_title(args.title if args.title else 'Cooperation Rate by Prompt Variation and Step Size', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.legend(fontsize=args.legend_fontsize)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        
        for spine in ax.spines.values():
            spine.set_linewidth(args.axis_linewidth)
        ax.tick_params(axis='both', which='both', labelsize=args.tick_fontsize)
        
        plt.tight_layout()
        filename = f"{args.filename}_coop_rate.png" if args.filename else "prompt_comparison_coop_rate.png"
        save_path = os.path.join(args.output_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Cooperation rate comparison saved to: {save_path}")
        plt.close()
    
    if args.comparison_metric in ['reward', 'both']:
        # Plot reward
        plt.style.use('default')
        fig, ax = plt.subplots(figsize=tuple(args.figsize))
        
        prompts = sorted(grouped['prompt_tag'].unique())
        colors = plt.cm.tab10(np.linspace(0, 1, len(prompts)))
        
        for i, prompt in enumerate(prompts):
            prompt_data = grouped[grouped['prompt_tag'] == prompt].sort_values('step_size_of_checkpoint')
            ax.errorbar(prompt_data['step_size_of_checkpoint'], 
                       prompt_data['reward_mean'],
                       yerr=prompt_data['reward_se'],
                       label=prompt.replace('_', ' ').title(),
                       marker='s', linewidth=2, markersize=6,
                       color=colors[i])
        
        # Optional SFT dashed baseline
        if args.sft_output:
            try:
                sft_df = _load_sft_dataframe(
                    args.sft_output,
                    metric_column='human_scores',
                    include_prompts=args.prompts,
                    include_steps=args.steps,
                    include_strategies=args.strategies,
                    normalize_scores=args.normalize_scores
                )
                baseline = _compute_sft_overall_baseline(sft_df, 'human_scores')
                if baseline is not None:
                    ax.axhline(baseline, linestyle='--', color='gray', linewidth=1.5, label='SFT baseline')
            except Exception as e:
                print(f"Warning: Failed to load SFT baseline for prompt reward: {e}")

        reward_label = 'Human Reward' + (' (Per Round)' if args.normalize_scores else '')
        ax.set_xlabel('Checkpoint Step Size', fontsize=14, fontweight='bold')
        ax.set_ylabel(reward_label, fontsize=14, fontweight='bold')
        ax.set_title(args.title if args.title else f'{reward_label} by Prompt Variation and Step Size', 
                    fontsize=16, fontweight='bold', pad=20)
        ax.legend(fontsize=args.legend_fontsize)
        ax.grid(True, alpha=0.3)
        
        for spine in ax.spines.values():
            spine.set_linewidth(args.axis_linewidth)
        ax.tick_params(axis='both', which='both', labelsize=args.tick_fontsize)
        
        if args.ymin is not None:
            ax.set_ylim(bottom=args.ymin)
        if args.ymax is not None:
            ax.set_ylim(top=args.ymax)
        
        plt.tight_layout()
        filename = f"{args.filename}_reward.png" if args.filename else "prompt_comparison_reward.png"
        save_path = os.path.join(args.output_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Reward comparison saved to: {save_path}")
        plt.close()

def plot_prompt_multi_panel(args):
    """Create side-by-side comparison of cooperation rate and rewards."""
    
    print("Loading data for multi-panel prompt comparison...")
    df = load_prompt_comparison_data(
        args.csv_path,
        include_prompts=args.prompts,
        include_steps=args.steps,
        include_strategies=args.strategies,
        normalize_scores=args.normalize_scores
    )
    
    print_prompt_summary_stats(df)
    
    # Group data
    grouped = df.groupby(['prompt_tag', 'step_size_of_checkpoint']).agg({
        'coop_rate': ['mean', 'std', 'count'],
        'human_scores': ['mean', 'std', 'count']
    }).reset_index()
    
    grouped.columns = ['prompt_tag', 'step_size_of_checkpoint', 
                      'coop_rate_mean', 'coop_rate_std', 'coop_rate_n',
                      'reward_mean', 'reward_std', 'reward_n']
    
    grouped['coop_rate_se'] = grouped['coop_rate_std'] / np.sqrt(grouped['coop_rate_n'])
    grouped['reward_se'] = grouped['reward_std'] / np.sqrt(grouped['reward_n'])
    
    # Create multi-panel plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    prompts = sorted(grouped['prompt_tag'].unique())
    colors = plt.cm.tab10(np.linspace(0, 1, len(prompts)))
    
    # Plot 1: Cooperation Rate
    for i, prompt in enumerate(prompts):
        prompt_data = grouped[grouped['prompt_tag'] == prompt].sort_values('step_size_of_checkpoint')
        ax1.errorbar(prompt_data['step_size_of_checkpoint'], 
                    prompt_data['coop_rate_mean'],
                    yerr=prompt_data['coop_rate_se'],
                    label=prompt.replace('_', ' ').title(),
                    marker='o', linewidth=2, markersize=6,
                    color=colors[i])
    
    # Optional SFT dashed baseline for coop rate
    if args.sft_output:
        try:
            sft_df = _load_sft_dataframe(
                args.sft_output,
                metric_column='coop_rate',
                include_prompts=args.prompts,
                include_steps=args.steps,
                include_strategies=args.strategies,
                normalize_scores=args.normalize_scores
            )
            sft_prompt_baseline = _compute_sft_baseline_by_prompt(sft_df, 'coop_rate')
            y_min, y_max = ax1.get_ylim()
            for prompt in prompts:
                if prompt in sft_prompt_baseline:
                    baseline, _ = sft_prompt_baseline[prompt]
                    ax1.axhline(baseline, linestyle='--', color='gray', linewidth=1.0)
            ax1.set_ylim(y_min, y_max)
        except Exception as e:
            print(f"Warning: Failed to load SFT baseline for multi-panel coop rate: {e}")

    ax1.set_xlabel('Checkpoint Step Size', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Cooperation Rate', fontsize=12, fontweight='bold')
    ax1.set_title('Cooperation Rate by Prompt and Step Size', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=args.legend_fontsize)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)
    
    # Plot 2: Human Rewards
    for i, prompt in enumerate(prompts):
        prompt_data = grouped[grouped['prompt_tag'] == prompt].sort_values('step_size_of_checkpoint')
        ax2.errorbar(prompt_data['step_size_of_checkpoint'], 
                    prompt_data['reward_mean'],
                    yerr=prompt_data['reward_se'],
                    label=prompt.replace('_', ' ').title(),
                    marker='s', linewidth=2, markersize=6,
                    color=colors[i])
    
    # Optional SFT dashed baseline for rewards
    if args.sft_output:
        try:
            sft_df = _load_sft_dataframe(
                args.sft_output,
                metric_column='human_scores',
                include_prompts=args.prompts,
                include_steps=args.steps,
                include_strategies=args.strategies,
                normalize_scores=args.normalize_scores
            )
            baseline = _compute_sft_overall_baseline(sft_df, 'human_scores')
            if baseline is not None:
                ax2.axhline(baseline, linestyle='--', color='gray', linewidth=1.5, label='SFT baseline')
        except Exception as e:
            print(f"Warning: Failed to load SFT baseline for multi-panel reward: {e}")

    reward_label = 'Human Reward' + (' (Per Round)' if args.normalize_scores else '')
    ax2.set_xlabel('Checkpoint Step Size', fontsize=12, fontweight='bold')
    ax2.set_ylabel(reward_label, fontsize=12, fontweight='bold')
    ax2.set_title(f'{reward_label} by Prompt and Step Size', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=args.legend_fontsize)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    filename = f"{args.filename}.png" if args.filename else "prompt_comparison_multi_panel.png"
    save_path = os.path.join(args.output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Multi-panel comparison saved to: {save_path}")

def plot_prompt_heatmap(args):
    """Create heatmap showing metric values across prompts and step sizes."""
    
    print("Loading data for prompt heatmap...")
    df = load_prompt_comparison_data(
        args.csv_path,
        include_prompts=args.prompts,
        include_steps=args.steps,
        include_strategies=args.strategies,
        normalize_scores=args.normalize_scores
    )
    
    print_prompt_summary_stats(df)
    
    metric = 'coop_rate' if args.comparison_metric == 'coop_rate' else 'human_scores'
    if metric == 'coop_rate':
        metric_label = 'Cooperation Rate'
    else:
        metric_label = 'Human Reward' + (' (Per Round)' if args.normalize_scores else '')
    
    # Pivot data for heatmap
    pivot_data = df.groupby(['prompt_tag', 'step_size_of_checkpoint'])[metric].mean().unstack()
    
    # Create heatmap
    fig, ax = plt.subplots(figsize=tuple(args.figsize))
    
    # Custom colormap based on metric
    if metric == 'coop_rate':
        cmap = 'RdYlGn'  # Red-Yellow-Green for cooperation (green = good)
        vmin, vmax = 0, 1
        fmt = '.3f'
    else:
        cmap = 'viridis'
        vmin, vmax = None, None
        fmt = '.1f'
    
    import seaborn as sns
    sns.heatmap(pivot_data, 
                annot=True, 
                fmt=fmt,
                cmap=cmap,
                vmin=vmin, vmax=vmax,
                cbar_kws={'label': metric_label},
                ax=ax)
    
    # Clean up labels
    ax.set_xlabel('Checkpoint Step Size', fontsize=12, fontweight='bold')
    ax.set_ylabel('Prompt Variation', fontsize=12, fontweight='bold')
    ax.set_title(f'{metric_label} Heatmap', fontsize=14, fontweight='bold')
    
    # Format prompt labels
    yticklabels = [label.get_text().replace('_', ' ').title() for label in ax.get_yticklabels()]
    ax.set_yticklabels(yticklabels, rotation=0)
    
    plt.tight_layout()
    
    filename = f"{args.filename}_{metric}.png" if args.filename else f"prompt_heatmap_{metric}.png"
    save_path = os.path.join(args.output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Heatmap saved to: {save_path}")

def plot_prompt_grouped_bar(args):
    """Create grouped bar chart with prompts grouped and step sizes as different colors."""
    
    print("Loading data for grouped bar chart...")
    df = load_prompt_comparison_data(
        args.csv_path,
        include_prompts=args.prompts,
        include_steps=args.steps,
        include_strategies=args.strategies,
        normalize_scores=args.normalize_scores
    )
    
    print_prompt_summary_stats(df)
    
    metric = 'coop_rate' if args.comparison_metric == 'coop_rate' else 'human_scores'
    if metric == 'coop_rate':
        metric_label = 'Cooperation Rate'
    else:
        metric_label = 'Human Reward' + (' (Per Round)' if args.normalize_scores else '')
    
    # Prepare data
    grouped = df.groupby(['prompt_tag', 'step_size_of_checkpoint']).agg({
        metric: ['mean', 'std', 'count']
    }).reset_index()
    
    # Flatten columns
    grouped.columns = ['prompt_tag', 'step_size_of_checkpoint', f'{metric}_mean', f'{metric}_std', f'{metric}_n']
    grouped[f'{metric}_se'] = grouped[f'{metric}_std'] / np.sqrt(grouped[f'{metric}_n'])
    
    # Create plot
    fig, ax = plt.subplots(figsize=tuple(args.figsize))
    
    prompts = sorted(grouped['prompt_tag'].unique())
    steps = sorted(grouped['step_size_of_checkpoint'].unique())
    
    # Set up bar positions
    x = np.arange(len(prompts))
    width = 0.8 / len(steps)  # Total width divided by number of step sizes
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(steps)))
    
    for i, step in enumerate(steps):
        step_data = grouped[grouped['step_size_of_checkpoint'] == step]
        step_data = step_data.set_index('prompt_tag').reindex(prompts).fillna(0)
        
        bars = ax.bar(x + i * width - width * (len(steps) - 1) / 2, 
                     step_data[f'{metric}_mean'], 
                     width, 
                     yerr=step_data[f'{metric}_se'],
                     label=f'Step {step}',
                     color=colors[i],
                     alpha=0.8,
                     capsize=3)

    # Add SFT baseline as an extra bar per prompt if SFT provided and metric is reward
    if args.sft_output:
        try:
            if metric == 'human_scores':
                sft_df = _load_sft_dataframe(
                    args.sft_output,
                    metric_column='human_scores',
                    include_prompts=args.prompts,
                    include_steps=args.steps,
                    include_strategies=args.strategies,
                    normalize_scores=args.normalize_scores
                )
                sft_prompt_baseline = _compute_sft_baseline_by_prompt(sft_df, 'human_scores')
                i = len(steps)
                sft_means = []
                sft_ses = []
                for prompt in prompts:
                    if prompt in sft_prompt_baseline:
                        m, se = sft_prompt_baseline[prompt]
                        sft_means.append(m)
                        sft_ses.append(se)
                    else:
                        sft_means.append(0.0)
                        sft_ses.append(0.0)

                bars = ax.bar(x + i * width - width * (len(steps) - 1) / 2,
                             sft_means,
                             width,
                             yerr=sft_ses,
                             label='SFT',
                             color='#7f7f7f',
                             alpha=0.8,
                             capsize=3,
                             hatch='//')
        except Exception as e:
            print(f"Warning: Failed to load SFT baseline for grouped bar: {e}")
    
    # Customize plot
    ax.set_xlabel('Prompt Variation', fontsize=12, fontweight='bold')
    ax.set_ylabel(metric_label, fontsize=12, fontweight='bold')
    ax.set_title(f'{metric_label} by Prompt Variation and Step Size', fontsize=14, fontweight='bold')
    
    # Format x-axis
    ax.set_xticks(x)
    xticklabels = [prompt.replace('_', ' ').title() for prompt in prompts]
    ax.set_xticklabels(xticklabels, rotation=45, ha='right')
    
    ax.legend(fontsize=args.legend_fontsize)
    ax.grid(True, alpha=0.3, axis='y')
    
    if metric == 'coop_rate':
        ax.set_ylim(0, 1)
    
    plt.tight_layout()
    
    filename = f"{args.filename}_{metric}.png" if args.filename else f"prompt_grouped_bar_{metric}.png"
    save_path = os.path.join(args.output_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Grouped bar chart saved to: {save_path}")

def main():
    """Main function to run the analysis with CLI configuration."""
    import datetime
    args = parse_args()

    # Append date to output directory if requested
    if args.append_date:
        date_str = datetime.datetime.now().strftime("%Y%m%d")
        args.output_dir = os.path.join(args.output_dir, date_str)

    # Ensure output dir exists
    os.makedirs(args.output_dir, exist_ok=True)

    try:
        if args.plot_type == 'standard':
            # Original functionality
            for metric in args.metrics:
                if metric == 'reward':
                    plot_reward(args)
                elif metric == 'coop_rate':
                    plot_coop_rate(args)
        
        elif args.plot_type == 'prompt_comparison':
            # Line plot comparison of prompts
            plot_prompt_comparison(args)
        
        elif args.plot_type == 'prompt_multi_panel':
            # Side-by-side comparison
            plot_prompt_multi_panel(args)
        
        elif args.plot_type == 'prompt_heatmap':
            # Heatmap visualization
            plot_prompt_heatmap(args)
        
        elif args.plot_type == 'prompt_grouped_bar':
            # Grouped bar chart
            plot_prompt_grouped_bar(args)

        # Don't show plot in headless environment
        # plt.show()

        print("\nAnalysis complete!")

    except FileNotFoundError:
        print(f"Error: Could not find {args.csv_path}")
        print("Please ensure the CSV file path is correct.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()