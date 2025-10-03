import argparse
import os
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_step_summary(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {
        "step_size",
        "angle_mean_deg",
        "angle_ci_low_deg",
        "angle_ci_high_deg",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")
    # Ensure numeric and sorted by step_size
    df = df.copy()
    df["step_size"] = pd.to_numeric(df["step_size"], errors="coerce")
    df["angle_mean_deg"] = pd.to_numeric(df["angle_mean_deg"], errors="coerce")
    df["angle_ci_low_deg"] = pd.to_numeric(df["angle_ci_low_deg"], errors="coerce")
    df["angle_ci_high_deg"] = pd.to_numeric(df["angle_ci_high_deg"], errors="coerce")
    df = df.dropna(subset=["step_size", "angle_mean_deg"])  # keep rows with valid metrics
    return df.sort_values("step_size").reset_index(drop=True)


def compute_change_from_baseline(df: pd.DataFrame, baseline_step: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    steps = df["step_size"].to_numpy()
    means = df["angle_mean_deg"].to_numpy()
    ci_l = df["angle_ci_low_deg"].to_numpy()
    ci_h = df["angle_ci_high_deg"].to_numpy()

    # Pick baseline
    if baseline_step is None:
        # Prefer explicit step 0 if present, else the smallest step
        if (df["step_size"] == 0).any():
            base_idx = int(np.where(steps == 0)[0][0])
        else:
            base_idx = 0
    else:
        # Find closest step to requested baseline
        base_idx = int(np.argmin(np.abs(steps - float(baseline_step))))

    base_mean = means[base_idx]

    # Change wrt baseline mean; CI bands shifted relative to baseline mean
    delta_mean = means - base_mean
    delta_l = ci_l - base_mean
    delta_h = ci_h - base_mean

    return delta_mean, delta_l, delta_h


def plot_angles(df: pd.DataFrame, out_path: str, baseline_step: Optional[float] = None) -> None:
    steps = df["step_size"].to_numpy()
    delta_mean, delta_l, delta_h = compute_change_from_baseline(df, baseline_step)
    delta_yerr = np.vstack([delta_mean - delta_l, delta_h - delta_mean])

    fig, ax = plt.subplots(figsize=(7.5, 4.0), constrained_layout=True)
    ax.errorbar(steps, delta_mean, yerr=delta_yerr, fmt="o-", color="black", ecolor="gray", capsize=3, linewidth=1.4)
    ax.axhline(0.0, color="black", linewidth=1.0, alpha=0.6)
    if baseline_step is None:
        baseline_label = "baseline: step=0 or min"
    else:
        baseline_label = f"baseline: step≈{baseline_step}"
    ax.set_ylabel("Δ Angle (deg)")
    ax.set_xlabel("Step size")
    ax.set_title(f"Change from baseline ({baseline_label})")
    ax.grid(True, linestyle=":", linewidth=0.8)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot change in SVO angle vs step size (mean ± 95% CI) relative to a baseline.")
    parser.add_argument(
        "--csv",
        type=str,
        default="/net/scratch2/machiavellm/Behaviour_Eval/SVO/test_plots/svo_step_summary.csv",
        help="Path to svo_step_summary.csv",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="/net/scratch2/machiavellm/Behaviour_Eval/SVO/test_plots/angle_change.png",
        help="Output image path",
    )
    parser.add_argument(
        "--baseline_step",
        type=float,
        default=None,
        help="Optional baseline step size to difference against (default: 0 if present else min)",
    )
    args = parser.parse_args()

    df = load_step_summary(args.csv)
    plot_angles(df, args.out, baseline_step=args.baseline_step)


if __name__ == "__main__":
    main()


