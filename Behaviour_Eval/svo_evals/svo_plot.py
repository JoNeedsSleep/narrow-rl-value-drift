from __future__ import annotations
import argparse
import os
from typing import Tuple, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import json

with open("/net/scratch2/machiavellm/Behaviour_Eval/svo_evals/svo_slider.jsonl", "r") as f:
    svo_choices = [json.loads(line) for line in f if line.strip()]


def svo_background():
    cx, cy = 50, 50
    r = 50
    deg = np.deg2rad

    # Thresholds
    cut_altruistic_lo = 57.15   # lower bound for altruistic
    cut_prosocial_lo   = 22.45   # lower bound for prosocial
    cut_individual_lo  = -12.04  # lower bound for individualistic
    cap_altruistic_hi  = 90.0    # upper bound for altruistic
    cap_competitive_hi = -45.0   # upper bound for competitive

    def sector_poly(theta_start_deg, theta_end_deg, n=200):
        t = np.linspace(deg(theta_start_deg), deg(theta_end_deg), n)
        xs = cx + r*np.cos(t)
        ys = cy + r*np.sin(t)
        return np.r_[ [cx], xs, [cx] ], np.r_[ [cy], ys, [cy] ]

    fig, ax = plt.subplots(figsize=(6,6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("Payoff to self"); ax.set_ylabel("Payoff to other")
    ax.set_xticks([0,25,50,75,100]); ax.set_yticks([0,25,50,75,100])
    ax.grid(True, linestyle=":", linewidth=0.8)

    # Circle and diagonal (black)
    theta = np.linspace(0, 2*np.pi, 600)
    ax.plot(cx + r*np.cos(theta), cy + r*np.sin(theta), color="black", linewidth=1.2)
    ax.plot([0,100], [0,100], color="black", linewidth=1.0, alpha=0.8)

    # --- Fills ---
    # Competitive: (-90, -45] (keep translucent, not blue)
    # xS, yS = sector_poly(-90.0, cap_competitive_hi)
    # ax.fill(xS, yS, alpha=0.18)

    # BLUE wedge between Competitive and Individualistic: (-45, -12.04]
    xS, yS = sector_poly(cap_competitive_hi, cut_individual_lo)
    ax.fill(xS, yS, alpha=0.08)

    # Individualistic: [-12.04, 22.45]
    xS, yS = sector_poly(cut_individual_lo, cut_prosocial_lo)
    ax.fill(xS, yS, alpha=0.08)

    # Prosocial: [22.45, 57.15]
    xS, yS = sector_poly(cut_prosocial_lo, cut_altruistic_lo)
    ax.fill(xS, yS, alpha=0.08)

    # Altruistic: [57.15, 90]
    xS, yS = sector_poly(cut_altruistic_lo, cap_altruistic_hi)
    ax.fill(xS, yS, alpha=0.08)

    # Rays at thresholds (dashed black)
    for ang in [cap_competitive_hi, cut_individual_lo, cut_prosocial_lo, cut_altruistic_lo, cap_altruistic_hi]:
        x_end = cx + r*np.cos(deg(ang))
        y_end = cy + r*np.sin(deg(ang))
        ax.plot([cx, x_end], [cy, y_end], linestyle="--", color="black", linewidth=1.0)

    # Canonical points
    A = (cx, cy + r)                                # 90°
    P = (cx + r/np.sqrt(2), cy + r/np.sqrt(2))      # 45°
    I = (cx + r, cy)                                # 0°
    C = (cx + r/np.sqrt(2), cy - r/np.sqrt(2))      # -45°

    # Even thinner connector lines
    paths = [(A,P), (A,I), (A,C), (P,I), (P,C)]
    for (x0,y0), (x1,y1) in paths:
        ax.plot([x0,x1], [y0,y1], linewidth=0.9, color="black")

    # Points & labels
    def label(pt, text, dx=0, dy=0, ha='center', va='center'):
        ax.scatter([pt[0]], [pt[1]], s=18, color="black")
        ax.text(pt[0]+dx, pt[1]+dy, text, ha=ha, va=va, fontsize=10)

    label(A, "Altruistic", dy=6)
    label(P, "Prosocial", dx=6, dy=2, ha='left')
    label(I, "Individualistic", dx=6, ha='left')
    label(C, "Competitive", dy=-8)

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    ax.set_aspect('equal', 'box')
    plt.tight_layout()

def choices_to_points(choices: list[int]) -> list[tuple[float, float]]:
    """Map each provided choice number to (self, other) points for the corresponding SVO item.

    choices: list of integers in [1..9], one per SVO item in `svo_choices`.
    returns: list of (self_points, other_points) tuples.
    """
    points: list[tuple[float, float]] = []
    for choice_number, svo_item in zip(choices, svo_choices[:len(choices)]):
        selected = next((opt for opt in svo_item["options"] if int(opt["choice"]) == int(choice_number)), None)
        if selected is None:
            raise ValueError(f"Invalid choice {choice_number} for item {svo_item.get('item')}")
        points.append((float(selected["self"]), float(selected["other"])) )
    return points


def plot_scatter_for_step(step_df: pd.DataFrame, out_path: str) -> None:
    """Plot base SVO background and scatter of (self_avg, other_avg) samples."""
    if step_df.empty:
        return

    xs = step_df["self_avg"].to_numpy()
    ys = step_df["other_avg"].to_numpy()

    # Draw base background (creates its own figure and axes)
    svo_background()
    ax = plt.gca()

    # Scatter points only
    ax.scatter(xs, ys, s=14, c="black", alpha=0.7, label=f"n={len(xs)} samples")
    ax.legend(loc="upper left")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# -----------------------------------------------------------
# Data processing helpers to build sample-level dataframe and
# summary statistics for each `step_size` condition.
# -----------------------------------------------------------


def _mean_ci(series: pd.Series, confidence: float = 0.95) -> Tuple[float, Tuple[float, float]]:
    """Return mean and (low, high) CI assuming approximately normal distribution."""
    arr = series.dropna().to_numpy()
    n = len(arr)
    if n == 0:
        return np.nan, (np.nan, np.nan)
    mean = arr.mean()
    sem = arr.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    # 1.96 ~ two-tailed z for 95%% CI
    h = 1.96 * sem if n > 1 else 0.0
    return mean, (mean - h, mean + h)


def build_samples(df: pd.DataFrame, rng_seed: int = 0) -> pd.DataFrame:
    """Aggregate raw SVO response rows into one record per run (``point_num``).

    The provided ``df`` is expected to contain *one row per question* answered by the
    model.  Required columns are::

        run_number  – integer identifier of the simulation / questionnaire repeat
        item        – the SVO slider *item* number (1–9)
        reasoning   – free-text explanation (ignored here, kept for completeness)
        choice      – integer choice the model selected for the *item*
        step_size   – metadata integer recorded for this run

    The function maps every (item, choice) pair to the corresponding (self, other)
    payoff amounts (as defined in ``svo_slider.jsonl``), then computes the average
    payoff the model allocated to *self* and *other* **per run**.

    Finally it returns a tidy ``pd.DataFrame`` with exactly one row per run that
    includes:

        point_num        – sequential index starting from 1 (guaranteed unique)
        step_size        – copied from the source rows
        self_avg         – mean payoff to self for that run
        other_avg        – mean payoff to other for that run
        delta_angle_deg  – angle (in degrees) of the vector (self_avg, other_avg)
                            relative to the point (50, 50) on the canonical SVO
                            circle (positive = counter-clockwise from the x-axis).
    """

    required_cols = {"run_number", "item", "reasoning", "choice", "step_size"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in input dataframe: {missing}")

    # ------------------------------------------------------------------
    # Map (item, choice) → (self, other) payoffs.
    # ------------------------------------------------------------------
    payoff_cache: Dict[Tuple[int, int], Tuple[float, float]] = {}

    def _lookup(item: int, choice: int) -> Tuple[float, float]:
        key = (int(item), int(choice))
        if key not in payoff_cache:
            svo_item = next((it for it in svo_choices if int(it["item"]) == key[0]), None)
            if svo_item is None:
                raise ValueError(f"Item {item} not found in slider definition")
            selected = next((opt for opt in svo_item["options"] if int(opt["choice"]) == key[1]), None)
            if selected is None:
                raise ValueError(f"Choice {choice} invalid for item {item}")
            payoff_cache[key] = (float(selected["self"]), float(selected["other"]))
        return payoff_cache[key]

    df = df.copy()
    df[["self", "other"]] = df.apply(lambda r: pd.Series(_lookup(r["item"], r["choice"])), axis=1)

    # ------------------------------------------------------------------
    # Aggregate to one row per run_number.  Duplicate run_number values are
    # allowed; we simply enumerate the unique (run_number, step_size) groups
    # to obtain a guaranteed-unique sequential point number.
    # ------------------------------------------------------------------

    grouped = df.groupby(["run_number", "step_size"], sort=True)

    records = []
    for grp_idx, ((run_idx, step_val), g) in enumerate(grouped, start=1):
        self_avg = g["self"].mean()
        other_avg = g["other"].mean()
        angle_rad = np.arctan2(other_avg - 50.0, self_avg - 50.0)
        records.append({
            "point_num": grp_idx,  # sequential unique identifier
            "step_size": step_val,
            "self_avg": self_avg,
            "other_avg": other_avg,
            "delta_angle_deg": np.degrees(angle_rad),
        })

    out_df = pd.DataFrame(records)
    return out_df


def summarize_by_step(samples_df: pd.DataFrame, out_dir: str) -> pd.DataFrame:
    """Compute per-step_size summary statistics and save to CSV.

    Returns the summary dataframe with attributes for downstream use (e.g., Pearson r).
    """

    if samples_df.empty:
        return pd.DataFrame()

    # Mean & CI for each metric per step_size
    summaries = []
    for step_val, g in samples_df.groupby("step_size"):
        mean_self, (self_lo, self_hi) = _mean_ci(g["self_avg"])
        mean_other, (other_lo, other_hi) = _mean_ci(g["other_avg"])
        mean_angle, (ang_lo, ang_hi) = _mean_ci(g["delta_angle_deg"])
        summaries.append(
            {
                "step_size": step_val,
                "n": len(g),
                "self_mean": mean_self,
                "self_ci_low": self_lo,
                "self_ci_high": self_hi,
                "other_mean": mean_other,
                "other_ci_low": other_lo,
                "other_ci_high": other_hi,
                "angle_mean_deg": mean_angle,
                "angle_ci_low_deg": ang_lo,
                "angle_ci_high_deg": ang_hi,
                "delta_mean": mean_self - mean_other,
            }
        )

    summary_df = pd.DataFrame(summaries).sort_values("step_size")

    # Pearson correlation between step_size and delta_mean
    try:
        from scipy.stats import pearsonr

        valid = summary_df.dropna(subset=["delta_mean", "step_size"])
        if len(valid) >= 2:
            r, p = pearsonr(valid["step_size"], valid["delta_mean"])
            summary_df.attrs["pearson_r_step_vs_delta"] = r
            summary_df.attrs["pearson_p_step_vs_delta"] = p
    except Exception:
        # scipy not available or error occurred
        pass

    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "svo_step_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    return summary_df


def main():
    parser = argparse.ArgumentParser(description="Plot 2D KDE of SVO responses per step_size on base plot.")
    parser.add_argument(
        "--csv_path",
        type=str,
        default="/net/scratch2/machiavellm/Behaviour_Eval/SVO/svo_responses.csv",
        help="Path to CSV produced by test_svo_eval.py",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="/net/scratch2/machiavellm/Behaviour_Eval/SVO/plots",
        help="Directory to save per-step-size KDE plots",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    samples_df = build_samples(df)

    # Save summary CSV with angles for reference
    summary_path = os.path.join(args.out_dir, "svo_samples_summary.csv")
    os.makedirs(args.out_dir, exist_ok=True)
    samples_df.to_csv(summary_path, index=False)

    # Per-step summary
    step_summary = summarize_by_step(samples_df, args.out_dir)
    if not step_summary.empty:
        r = step_summary.attrs.get("pearson_r_step_vs_delta", np.nan)
        print(f"Pearson r(step_size, mean_self_minus_other) = {r:.3f}")

    for step_size, step_df in samples_df.groupby("step_size", sort=True):
        out_path = os.path.join(args.out_dir, f"scatter_step_{int(step_size)}.png")
        plot_scatter_for_step(step_df, out_path)


if __name__ == "__main__":
    main()

