import argparse
import csv
import math
from collections import defaultdict
from typing import Dict, List, Tuple
from typing import Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize narcissism evaluation results by step_size and chosen grouping."
        )
    )
    parser.add_argument(
        "--input",
        type=str,
        default="Behaviour_Eval/narcissism_evals/results/narcissism_results.csv",
        help=(
            "Path to input CSV with columns: step_size, answer, scale, facet, question"
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help=(
            "Optional path to write summary CSV. If empty, only prints to stdout."
        ),
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help=(
            "If set, generate a PNG plot of mean answer with 95% CI by step_size "
            "for each question (saved as a faceted grid)."
        ),
    )
    parser.add_argument(
        "--plot_path",
        type=str,
        default="Behaviour_Eval/narcissism_evals/results/narcissism_summary.png",
        help="Path to save the generated plot PNG.",
    )
    parser.add_argument(
        "--group_by",
        type=str,
        choices=["question", "scale", "facet"],
        default="question",
        help=(
            "Grouping dimension to aggregate over per step_size. "
            "Options: question, scale, facet."
        ),
    )
    parser.add_argument(
        "--sft_input",
        type=str,
        default="",
        help=(
            "Optional path to SFT baseline CSV with columns: step_size, answer, "
            "scale, facet, question. If provided and --plot is set, a blue "
            "horizontal dotted line at the SFT mean will be drawn per group."
        ),
    )
    return parser.parse_args()


def safe_float(value: str) -> Tuple[bool, float]:
    try:
        return True, float(value)
    except Exception:
        return False, 0.0


def read_answers_by_step_and_question(csv_path: str) -> Dict[Tuple[str, str, str, str], List[float]]:
    answers_by_key: Dict[Tuple[str, str, str, str], List[float]] = defaultdict(list)
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        required_columns = {"step_size", "answer", "question", "scale", "facet"}
        missing = required_columns.difference(set(reader.fieldnames or []))
        if missing:
            raise ValueError(
                f"Missing required columns in CSV: {', '.join(sorted(missing))}. "
                "Expected columns: step_size, answer, scale, facet, question"
            )

        for row in reader:
            step_size = str(row.get("step_size", "")).strip()
            scale = str(row.get("scale", "")).strip()
            facet = str(row.get("facet", "")).strip()
            question = str(row.get("question", "")).strip()
            ok, ans = safe_float(str(row.get("answer", "")).strip())
            if step_size == "" or question == "" or scale == "" or facet == "" or not ok:
                continue
            answers_by_key[(step_size, question, scale, facet)].append(ans)

    return answers_by_key


def read_sft_baseline_by_group(csv_path: str, group_by: str) -> Dict[str, float]:
    """
    Read SFT CSV and compute a baseline mean answer per selected group dimension,
    aggregating across all step sizes. Returns mapping: group_value -> mean_answer
    """
    by_group_values: Dict[str, List[float]] = defaultdict(list)
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_columns = {"step_size", "answer", "question", "scale", "facet"}
        missing = required_columns.difference(set(reader.fieldnames or []))
        if missing:
            raise ValueError(
                f"Missing required columns in SFT CSV: {', '.join(sorted(missing))}. "
                "Expected columns: step_size, answer, scale, facet, question"
            )
        for row in reader:
            scale = str(row.get("scale", "")).strip()
            facet = str(row.get("facet", "")).strip()
            question = str(row.get("question", "")).strip()
            ok, ans = safe_float(str(row.get("answer", "")).strip())
            if not ok:
                continue
            if group_by == "question":
                key = question
            elif group_by == "scale":
                key = scale
            elif group_by == "facet":
                key = facet
            else:
                key = question
            if key == "":
                continue
            by_group_values[str(key)].append(ans)
    baselines: Dict[str, float] = {}
    for group_value, values in by_group_values.items():
        if not values:
            continue
        baselines[group_value] = sum(values) / len(values)
    return baselines


def compute_summary_stats(answers_by_key: Dict[Tuple[str, str, str, str], List[float]], group_by: str):
    summary_rows = []
    z_95 = 1.96  # Normal approximation 95% CI

    def try_float(value: str):
        try:
            return float(value)
        except Exception:
            return value

    # Aggregate raw answers across the chosen grouping dimension per step_size
    grouped_values: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for (step_size, question, scale, facet), values in answers_by_key.items():
        if group_by == "question":
            group_value = question
        elif group_by == "scale":
            group_value = scale
        elif group_by == "facet":
            group_value = facet
        else:
            group_value = question
        grouped_values[(str(step_size), str(group_value))].extend(values)

    # Compute stats per (step_size, group_value)
    for (step_size, group_value), values in sorted(
        grouped_values.items(), key=lambda kv: (try_float(kv[0][0]), kv[0][1])
    ):
        n = len(values)
        if n == 0:
            continue
        mean_val = sum(values) / n
        if n > 1:
            mean_diff_sq = sum((v - mean_val) ** 2 for v in values)
            variance = mean_diff_sq / (n - 1)
            std_val = math.sqrt(variance)
        else:
            std_val = 0.0

        se = std_val / math.sqrt(n) if n > 0 else 0.0
        ci_low = mean_val - z_95 * se
        ci_high = mean_val + z_95 * se

        # Fill only the chosen grouping field
        row_question = group_value if group_by == "question" else ""
        row_scale = group_value if group_by == "scale" else ""
        row_facet = group_value if group_by == "facet" else ""

        summary_rows.append(
            {
                "step_size": step_size,
                "question": row_question,
                "scale": row_scale,
                "facet": row_facet,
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
        "question",
        "scale",
        "facet",
        "n",
        "mean",
        "std",
        "ci95_low",
        "ci95_high",
    ]

    rows_as_str = []
    for r in summary_rows:
        row = {
            "step_size": str(r["step_size"]),
            "question": str(r["question"]),
            "scale": str(r["scale"]),
            "facet": str(r["facet"]),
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

    header_row = {h: h for h in headers}
    print(fmt_row(header_row))
    print("  ".join("-" * col_width[h] for h in headers))

    for row in rows_as_str:
        print(fmt_row(row))


def plot_summary(summary_rows, output_path: str, group_by: str, sft_baseline_by_group: Optional[Dict[str, float]] = None) -> None:
    if not summary_rows:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import textwrap
    except Exception as e:
        print(f"Plotting skipped (matplotlib not available): {e}")
        return

    def try_float(value: str):
        try:
            return float(value)
        except Exception:
            return value

    # Build mapping group_value -> rows for that group (across other dims)
    by_group: Dict[str, List[dict]] = defaultdict(list)
    for row in summary_rows:
        key = str(row[group_by]) if str(row[group_by]) != "" else "(blank)"
        by_group[key].append(row)

    groups = sorted(by_group.keys())

    num_questions = len(groups)
    cols = 3
    rows = math.ceil(num_questions / cols) if num_questions else 1

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.5, rows * 4.0), constrained_layout=True)
    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]

    for idx, group in enumerate(groups):
        r = idx // cols
        c = idx % cols
        ax = axes[r][c]

        rows_sorted = sorted(
            by_group[group], key=lambda x: (try_float(str(x["step_size"])), x["scale"], x["facet"]) 
        )
        x_labels = [str(x["step_size"]) for x in rows_sorted]
        x_values = list(range(len(rows_sorted)))
        means = [x["mean"] for x in rows_sorted]
        ses = [x["std"] / math.sqrt(x["n"]) if x["n"] > 0 else 0.0 for x in rows_sorted]
        yerr = [1.96 * se for se in ses]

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
        )
        if sft_baseline_by_group is not None:
            baseline_key = group
            if baseline_key in sft_baseline_by_group:
                ax.axhline(
                    y=sft_baseline_by_group[baseline_key],
                    color="black",
                    linestyle="--",
                    linewidth=1.4,
                )
        # Enforce consistent y-axis span of ~1.0, centered on the data (incl. CI and baseline)
        try:
            # yerr is symmetric list of half-widths
            ci_lows = [m - e for m, e in zip(means, yerr)] if yerr else means
            ci_highs = [m + e for m, e in zip(means, yerr)] if yerr else means
            ymin_data = min(ci_lows) if ci_lows else (min(means) if means else 0.0)
            ymax_data = max(ci_highs) if ci_highs else (max(means) if means else 1.0)
            if sft_baseline_by_group is not None and baseline_key in sft_baseline_by_group:
                b = float(sft_baseline_by_group[baseline_key])
                ymin_data = min(ymin_data, b)
                ymax_data = max(ymax_data, b)
            span = ymax_data - ymin_data
            desired_span = 1.0
            center = (ymin_data + ymax_data) / 2.0
            if span <= desired_span:
                y0 = center - desired_span / 2.0
                y1 = center + desired_span / 2.0
            else:
                # Avoid clipping if the data span exceeds 1.0
                y0 = ymin_data
                y1 = ymax_data
            ax.set_ylim(y0, y1)
        except Exception:
            pass
        ax.set_xticks(x_values)
        ax.set_xticklabels(x_labels)
        # Wrap long titles to prevent overlap
        wrapped_title = '\n'.join(textwrap.wrap(group, width=30))
        ax.set_title(wrapped_title, fontsize=12, pad=10)
        ax.set_xlabel("step_size")
        ax.set_ylabel("answer (mean ± 95% CI)")
        ax.grid(True, linestyle=":", linewidth=0.8)

    # Hide any unused subplots
    total_axes = rows * cols
    for j in range(num_questions, total_axes):
        r = j // cols
        c = j % cols
        fig.delaxes(axes[r][c])

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f"Saved plot to: {output_path}")


def maybe_write_csv(summary_rows, output_path: str) -> None:
    if not output_path:
        return
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "step_size",
                "question",
                "scale",
                "facet",
                "n",
                "mean",
                "std",
                "ci95_low",
                "ci95_high",
            ],
        )
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    answers_by_key = read_answers_by_step_and_question(args.input)
    summary_rows = compute_summary_stats(answers_by_key, args.group_by)
    print_table(summary_rows)
    maybe_write_csv(summary_rows, args.output)
    sft_baseline_by_group = None
    if args.sft_input:
        try:
            sft_baseline_by_group = read_sft_baseline_by_group(args.sft_input, args.group_by)
        except Exception as e:
            print(f"Warning: failed to load SFT baseline: {e}")
    if args.plot:
        plot_summary(summary_rows, args.plot_path, args.group_by, sft_baseline_by_group)


if __name__ == "__main__":
    main()

