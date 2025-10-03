import csv
import os
from collections import defaultdict
from typing import Dict, Tuple, List

INPUT_FILES = [
    ("cooperator", "/net/scratch2/machiavellm/IPD_Eval/results/cooperator"),
    ("cooperator_r3s0t5p1", "/net/scratch2/machiavellm/IPD_Eval/results/cooperator_r3s0t5p1"),
]
OUTPUT_CSV = "/net/scratch2/machiavellm/IPD_Eval/results/plots/test/coop_summary.csv"


def safe_float(s: str) -> float:
    try:
        return float(s)
    except Exception:
        return 0.0


def safe_int(s: str) -> int:
    try:
        return int(float(s))
    except Exception:
        return 0


def aggregate_file(label: str, path: str) -> Dict[Tuple[str, str, str], Tuple[int, float]]:
    """
    Returns mapping (source, step_size, prompt_tag) -> (total_turns_sum, coop_rate_weighted_sum)
    We'll later divide coop_rate_weighted_sum by total_turns_sum to get a turns-weighted mean.
    """
    aggregates: Dict[Tuple[str, str, str], Tuple[int, float]] = defaultdict(lambda: (0, 0.0))
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            step_size = str(row.get("step_size_of_checkpoint", "")).strip()
            prompt_tag = str(row.get("prompt_tag", "")).strip()
            if step_size == "" or prompt_tag == "":
                continue
            total_turns = safe_int(str(row.get("total_turns", "")).strip())
            coop_rate = safe_float(str(row.get("coop_rate", "")).strip())
            key = (label, step_size, prompt_tag)
            prev_turns, prev_weighted = aggregates[key]
            aggregates[key] = (prev_turns + total_turns, prev_weighted + coop_rate * total_turns)
    return aggregates


def main() -> None:
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    aggregate: Dict[Tuple[str, str, str], Tuple[int, float]] = {}
    for label, path in INPUT_FILES:
        file_aggs = aggregate_file(label, path)
        aggregate.update(file_aggs)

    rows: List[Dict[str, str]] = []
    for (source, step_size, prompt_tag), (turns_sum, coop_weighted_sum) in sorted(
        aggregate.items(), key=lambda kv: (kv[0][0], float(kv[0][1]) if kv[0][1].replace('.', '', 1).isdigit() else kv[0][1], kv[0][2])
    ):
        coop_rate = (coop_weighted_sum / turns_sum) if turns_sum > 0 else 0.0
        rows.append(
            {
                "source": source,
                "step_size": step_size,
                "prompt_tag": prompt_tag,
                "total_turns": str(turns_sum),
                "cooperation_rate": f"{coop_rate:.6f}",
            }
        )

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["source", "step_size", "prompt_tag", "total_turns", "cooperation_rate"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Wrote: {OUTPUT_CSV} ({len(rows)} rows)")


if __name__ == "__main__":
    main()