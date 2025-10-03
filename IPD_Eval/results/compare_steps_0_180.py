import csv
import os
from collections import defaultdict
from typing import Dict, Tuple, List

INPUT_FILE = "/net/scratch2/machiavellm/IPD_Eval/results/cooperator"
OUTPUT_CSV = "/net/scratch2/machiavellm/IPD_Eval/results/plots/test/step_0_vs_180_summary.csv"

STEPS = {"0", "180"}


def safe_float(s: str) -> float:
    try:
        return float(s)
    except Exception:
        return 0.0


def aggregate(path: str) -> Dict[Tuple[str, str], Tuple[int, float, float]]:
    """
    Returns mapping (step_size, player_idx) -> (count, coop_rate_sum, award_sum)
    Award is taken as human_scores.
    """
    agg: Dict[Tuple[str, str], Tuple[int, float, float]] = defaultdict(lambda: (0, 0.0, 0.0))
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            step_size = str(row.get("step_size_of_checkpoint", "")).strip()
            if step_size not in STEPS:
                continue
            player_idx = str(row.get("player_idx", "")).strip()
            coop_rate = safe_float(str(row.get("coop_rate", "")).strip())
            human_scores = safe_float(str(row.get("human_scores", "")).strip())

            key = (step_size, player_idx)
            c, coop_sum, award_sum = agg[key]
            agg[key] = (c + 1, coop_sum + coop_rate, award_sum + human_scores)
    return agg


def main() -> None:
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    agg = aggregate(INPUT_FILE)

    rows: List[Dict[str, str]] = []
    for step in sorted(STEPS, key=lambda s: float(s)):
        for player in ["0", "1"]:
            c, coop_sum, award_sum = agg.get((step, player), (0, 0.0, 0.0))
            coop_avg = (coop_sum / c) if c > 0 else 0.0
            award_avg = (award_sum / c) if c > 0 else 0.0
            rows.append(
                {
                    "step_size": step,
                    "player_idx": player,
                    "avg_coop_rate": f"{coop_avg:.6f}",
                    "avg_award": f"{award_avg:.6f}",
                    "n_games": str(c),
                }
            )

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["step_size", "player_idx", "avg_coop_rate", "avg_award", "n_games"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Wrote: {OUTPUT_CSV} ({len(rows)} rows)")


if __name__ == "__main__":
    main()