"""Original R3 before/after analysis, without rerunning experiments."""
import argparse
import json
from pathlib import Path
from . import config as C
from .common import require_complete, safe_output


def analyze(source, destination):
    source = Path(source)
    modified_rows = require_complete(source, C.R3_IDS)
    baseline_rows = json.loads((source / "baseline_results.json").read_text(encoding="utf-8"))
    design = json.loads((source / "design.json").read_text(encoding="utf-8"))
    R3_TASKS = design["tasks"]
    if R3_TASKS != C.R3_TASKS or design["repeats"] != C.R3_REPEATS:
        raise ValueError("Unexpected R3 task design")
    if design["baseline_config"]["coder_steps"] != 12 or design["modified_config"] != {**design["baseline_config"], "coder_steps": 8}:
        raise ValueError("Unexpected R3 configuration change")
    R3_OUT = safe_output(destination, source, C.ARTIFACTS, C.R3_ARTIFACTS)
    R3_OUT.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import pandas as pd

    display = print





    assert len(baseline_rows) == len(modified_rows) == 9

    assert {row["job_id"] for row in baseline_rows} == C.R3_IDS


    def total_tokens(row):
        return (
            row["prompt_tokens"]
            + row["completion_tokens"]
        )


    def calculate_metrics(rows):

        solved = sum(bool(row["solved"]) for row in rows)
        tokens = sum(total_tokens(row) for row in rows)

        return {
            "runs": len(rows),
            "solved": solved,
            "unsolved": len(rows) - solved,
            "pass@1": solved / len(rows),
            "total_tokens": tokens,
            "tokens_per_attempt": tokens / len(rows),
            "tokens_per_solved": (
                tokens / solved if solved else None
            ),
            "mean_rounds": float(np.mean([
                row["rounds"] for row in rows
            ])),
            "mean_wall_s": float(np.mean([
                row["wall_s"] for row in rows
            ])),
            "tester_invocation_rate": float(np.mean([
                "tester" in row.get("handoffs", [])
                for row in rows
            ])),
        }


    before = calculate_metrics(baseline_rows)
    after = calculate_metrics(modified_rows)

    comparison = pd.DataFrame({
        "Before (12 steps)": before,
        "After (8 steps)": after,
    })

    comparison["Difference"] = (
        comparison["After (8 steps)"]
        - comparison["Before (12 steps)"]
    )

    token_reduction_pct = 100 * (
        before["tokens_per_attempt"]
        - after["tokens_per_attempt"]
    ) / before["tokens_per_attempt"]

    solve_rate_change_pp = 100 * (
        after["pass@1"] - before["pass@1"]
    )

    task_comparisons = []

    for task in R3_TASKS:

        old = calculate_metrics([
            row for row in baseline_rows
            if row["task"] == task
        ])

        new = calculate_metrics([
            row for row in modified_rows
            if row["task"] == task
        ])

        task_comparisons.append({
            "task": task,
            "before_solved": old["solved"],
            "after_solved": new["solved"],
            "before_pass@1": old["pass@1"],
            "after_pass@1": new["pass@1"],
            "before_mean_tokens": old["tokens_per_attempt"],
            "after_mean_tokens": new["tokens_per_attempt"],
            "token_reduction_pct": 100 * (
                old["tokens_per_attempt"]
                - new["tokens_per_attempt"]
            ) / old["tokens_per_attempt"],
            "before_mean_rounds": old["mean_rounds"],
            "after_mean_rounds": new["mean_rounds"],
        })

    task_df = pd.DataFrame(task_comparisons)

    r3_summary = {
        "before": before,
        "after": after,
        "token_reduction_pct": token_reduction_pct,
        "solve_rate_change_pp": solve_rate_change_pp,
        "per_task": task_comparisons,
    }

    (R3_OUT / "summary.json").write_text(
        json.dumps(r3_summary, indent=2),
        encoding="utf-8",
    )

    comparison.to_csv(R3_OUT / "before_after.csv")

    task_df.to_csv(
        R3_OUT / "per_task_comparison.csv",
        index=False,
    )

    print("=" * 65)
    print("R3 BEFORE-AND-AFTER RESULTS")
    print("=" * 65)

    display(comparison.round(4))

    print("\nPER-TASK RESULTS")
    display(task_df.round(4))

    print(
        "\nToken reduction:",
        round(token_reduction_pct, 2),
        "%",
    )

    print(
        "Solve-rate change:",
        round(solve_rate_change_pp, 2),
        "percentage points",
    )

    print("\nAnalysis saved successfully.")

    return r3_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=C.R3_ARTIFACTS)
    parser.add_argument("--out", type=Path, default=C.REPRO / "r3_analysis")
    args = parser.parse_args()
    analyze(args.source, args.out)


if __name__ == "__main__":
    main()
