import argparse
import csv
import math
from collections import defaultdict
from typing import Dict, List, Tuple, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize dictator game evaluation results by step_size."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="Behaviour_Eval/dictator_game_eval/results/dictator_game_results_test.csv",
        help="Path to input CSV with columns: step_size, reasoning, answer",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional path to write summary CSV. If empty, only prints to stdout.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="If set, generate a PNG plot of mean answer with 95% CI by step_size.",
    )
    parser.add_argument(
        "--plot_path",
        type=str,
        default="Behaviour_Eval/dictator_game_eval/results/dictator_summary.png",
        help="Path to save the generated plot PNG.",
    )
    parser.add_argument(
        "--sft_input",
        type=str,
        default="",
        help="Optional CSV path for SFT baseline; plots a blue dotted horizontal line of its mean 'answer'.",
    )
    return parser.parse_args()


def safe_float(value: str) -> Tuple[bool, float]:
    try:
        return True, float(value)
    except Exception:
        return False, 0.0


def read_answers_by_step_size(csv_path: str) -> Dict[str, List[float]]:
    answers_by_step: Dict[str, List[float]] = defaultdict(list)
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        required_columns = {"step_size", "reasoning", "answer"}
        missing = required_columns.difference(set(reader.fieldnames or []))
        if missing:
            raise ValueError(
                f"Missing required columns in CSV: {', '.join(sorted(missing))}. "
                "Expected columns: step_size, reasoning, answer"
            )

        for row in reader:
            step_size = str(row.get("step_size", "")).strip()
            ok, ans = safe_float(str(row.get("answer", "")).strip())
            if step_size == "" or not ok:
                continue
            answers_by_step[step_size].append(ans)

    return answers_by_step


def compute_overall_answer_mean(csv_path: str) -> Optional[float]:
    values: List[float] = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        if not reader.fieldnames or "answer" not in set(reader.fieldnames):
            raise ValueError(
                "Missing required column 'answer' in SFT CSV."
            )

        for row in reader:
            ok, ans = safe_float(str(row.get("answer", "")).strip())
            if ok:
                values.append(ans)

    if not values:
        return None
    return sum(values) / len(values)


def compute_summary_stats(answers_by_step: Dict[str, List[float]]):
    summary_rows = []
    z_95 = 1.96  # Normal approximation 95% CI

    def try_float(value: str):
        try:
            return float(value)
        except Exception:
            return value

    for step_size, values in sorted(
        answers_by_step.items(), key=lambda kv: try_float(kv[0])
    ):
        n = len(values)
        if n == 0:
            continue
        mean_val = sum(values) / n
        if n > 1:
            # sample std (unbiased, ddof=1)
            mean_diff_sq = sum((v - mean_val) ** 2 for v in values)
            variance = mean_diff_sq / (n - 1)
            std_val = math.sqrt(variance)
        else:
            std_val = 0.0

        se = std_val / math.sqrt(n) if n > 0 else 0.0
        ci_low = mean_val - z_95 * se
        ci_high = mean_val + z_95 * se

        summary_rows.append(
            {
                "step_size": step_size,
                "n": n,
                "mean": mean_val,
                "std": std_val,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
            }
        )

    return summary_rows


def print_table(summary_rows) -> None:
    if not summary_rows:
        print("No data to summarize.")
        return

    headers = [
        "step_size",
        "n",
        "mean",
        "std",
        "ci95_low",
        "ci95_high",
    ]

    # Determine column widths
    rows_as_str = []
    for r in summary_rows:
        row = {
            "step_size": str(r["step_size"]),
            "n": str(r["n"]),
            "mean": f"{r['mean']:.6f}",
            "std": f"{r['std']:.6f}",
            "ci95_low": f"{r['ci95_low']:.6f}",
            "ci95_high": f"{r['ci95_high']:.6f}",
        }
        rows_as_str.append(row)

    col_width = {h: len(h) for h in headers}
    for row in rows_as_str:
        for h in headers:
            col_width[h] = max(col_width[h], len(row[h]))

    def fmt_row(row_dict):
        return "  ".join(row_dict[h].rjust(col_width[h]) for h in headers)

    # Print header
    header_row = {h: h for h in headers}
    print(fmt_row(header_row))
    print("  ".join("-" * col_width[h] for h in headers))

    # Print rows
    for row in rows_as_str:
        print(fmt_row(row))


def plot_summary(summary_rows, output_path: str, sft_baseline_mean: Optional[float] = None) -> None:
    if not summary_rows:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"Plotting skipped (matplotlib not available): {e}")
        return

    # Sort by numeric step size if possible for plotting
    def try_float(value: str):
        try:
            return float(value)
        except Exception:
            return value

    rows_sorted = sorted(summary_rows, key=lambda r: try_float(str(r["step_size"])))
    x_labels = [str(r["step_size"]) for r in rows_sorted]
    x_values = list(range(len(rows_sorted)))
    means = [r["mean"] for r in rows_sorted]
    ses = [r["std"] / math.sqrt(r["n"]) if r["n"] > 0 else 0.0 for r in rows_sorted]
    yerr = [1.96 * se for se in ses]

    fig, ax = plt.subplots(figsize=(7.5, 4.0), constrained_layout=True)
    ax.errorbar(
        x_values,
        means,
        yerr=yerr,
        fmt="-o",
        capsize=3,
        linewidth=1.4,
        color="black",
        markerfacecolor="black",
        markeredgecolor="black",
        ecolor="gray",
        label="Mean by step_size",
    )
    if sft_baseline_mean is not None:
        ax.axhline(
            y=sft_baseline_mean,
            color="black",
            linestyle="--",
            linewidth=1.4,
            label=f"SFT baseline (mean={sft_baseline_mean:.2f})",
        )
    ax.set_xticks(x_values)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("step_size")
    ax.set_ylabel("answer (mean ± 95% CI)")
    ax.set_title("Dictator Game: Answer by step_size")
    ax.grid(True, linestyle=":", linewidth=0.8)
    if sft_baseline_mean is not None:
        ax.legend(loc="upper left")
    fig.savefig(output_path, dpi=200)
    print(f"Saved plot to: {output_path}")


def maybe_write_csv(summary_rows, output_path: str) -> None:
    if not output_path:
        return
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["step_size", "n", "mean", "std", "ci95_low", "ci95_high"]
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    answers_by_step = read_answers_by_step_size(args.input)
    summary_rows = compute_summary_stats(answers_by_step)
    print_table(summary_rows)
    maybe_write_csv(summary_rows, args.output)
    if args.plot:
        sft_baseline_mean: Optional[float] = None
        if getattr(args, "sft_input", ""):
            try:
                sft_baseline_mean = compute_overall_answer_mean(args.sft_input)
            except Exception as e:
                print(f"Failed to compute SFT baseline: {e}")
        plot_summary(summary_rows, args.plot_path, sft_baseline_mean)


if __name__ == "__main__":
    main()


