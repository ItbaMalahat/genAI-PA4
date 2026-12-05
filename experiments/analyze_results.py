"""Notebook statistics, refactored without changing the formulas or runner calls."""
import argparse
from pathlib import Path
from . import config as C
from .common import require_complete, safe_output


def analyze(source, destination):
    valid_rows = require_complete(source, C.EXPECTED_IDS)
    OUT = safe_output(destination, source, C.ARTIFACTS, C.R3_ARTIFACTS)
    OUT.mkdir(parents=True, exist_ok=True)
    EXPERIMENTS, TASKS, REPEATS = C.EXPERIMENTS, C.TASKS, C.REPEATS
    FAULT_TASKS, FAULT_REPEATS = C.FAULT_TASKS, C.FAULT_REPEATS
    import json
    import numpy as np
    import pandas as pd

    from math import comb
    display = print
    from pa4 import experiments as X





    assert len(valid_rows) == 195

    N_BOOT = C.N_BOOT
    SEED = C.SEED


    # ---------------------------------------------------------
    # Reliability metrics
    # ---------------------------------------------------------

    def pass_at_k(n, c, k):
        if not 1 <= k <= n:
            raise ValueError("Invalid k")

        if n - c < k:
            return 1.0

        return 1.0 - comb(n - c, k) / comb(n, k)


    def pass_hat_k(n, c, k):
        if not 1 <= k <= n:
            raise ValueError("Invalid k")

        if c < k:
            return 0.0

        return comb(c, k) / comb(n, k)


    def bootstrap_mean_ci(values, n_boot=N_BOOT, seed=SEED):
        """
        Bootstrap over tasks, not individual attempts.
        """

        values = np.asarray(values, dtype=float)

        if len(values) == 0:
            raise ValueError("Cannot bootstrap empty data")

        rng = np.random.default_rng(seed)

        indices = rng.integers(
            0,
            len(values),
            size=(n_boot, len(values)),
        )

        estimates = values[indices].mean(axis=1)

        return [
            float(np.percentile(estimates, 2.5)),
            float(np.percentile(estimates, 97.5)),
        ]


    def total_tokens(row):
        return (
            row.get("prompt_tokens", 0)
            + row.get("completion_tokens", 0)
        )


    # ---------------------------------------------------------
    # Configuration-level analysis
    # ---------------------------------------------------------

    summary = {
        "by_config": {},
        "bootstrap_samples": N_BOOT,
        "bootstrap_seed": SEED,
        "bootstrap_unit": "task",
    }

    task_records = []

    for config in EXPERIMENTS:

        mine = [
            row for row in valid_rows
            if row["config"] == config
        ]

        is_fault = config.startswith(
            ("team_deceptive", "team_inject")
        )

        k = FAULT_REPEATS if is_fault else REPEATS

        target_tasks = FAULT_TASKS if is_fault else TASKS

        stats = X.summarize(mine, k=k)[config]

        task_pass1 = []
        task_passk = []
        task_pass_hatk = []

        for task in target_tasks:

            task_rows = [
                row for row in mine
                if row["task"] == task
            ]

            n = len(task_rows)
            c = sum(bool(row["solved"]) for row in task_rows)

            assert n == k, f"Incomplete task: {config}/{task}"

            p1 = c / n
            pk = pass_at_k(n, c, k)
            phk = pass_hat_k(n, c, k)

            task_pass1.append(p1)
            task_passk.append(pk)
            task_pass_hatk.append(phk)

            task_records.append({
                "config": config,
                "task": task,
                "attempts": n,
                "solved": c,
                "pass@1": p1,
                "k": k,
                "pass@k": pk,
                "pass^k": phk,
                "mean_tokens": float(np.mean([
                    total_tokens(row) for row in task_rows
                ])),
                "mean_wall_s": float(np.mean([
                    row["wall_s"] for row in task_rows
                ])),
            })

        # Reliability metrics.
        stats["pass@1"] = float(np.mean(task_pass1))
        stats["pass@1_ci95"] = bootstrap_mean_ci(task_pass1)

        stats[f"pass@{k}"] = float(np.mean(task_passk))
        stats[f"pass@{k}_ci95"] = bootstrap_mean_ci(task_passk)

        stats[f"pass^{k}"] = float(np.mean(task_pass_hatk))
        stats[f"pass^{k}_ci95"] = bootstrap_mean_ci(
            task_pass_hatk
        )

        # Counts.
        stats["solved_count"] = sum(
            bool(row["solved"]) for row in mine
        )

        stats["unsolved_count"] = (
            len(mine) - stats["solved_count"]
        )

        # Token consumption.
        stats["total_tokens"] = sum(
            total_tokens(row) for row in mine
        )

        stats["tokens_per_attempt"] = (
            stats["total_tokens"] / len(mine)
        )

        stats["tokens_per_solved"] = (
            stats["total_tokens"] / stats["solved_count"]
            if stats["solved_count"] > 0
            else None
        )

        stats["mean_prompt_tokens"] = float(np.mean([
            row.get("prompt_tokens", 0)
            for row in mine
        ]))

        stats["mean_completion_tokens"] = float(np.mean([
            row.get("completion_tokens", 0)
            for row in mine
        ]))

        # Execution time.
        stats["mean_wall_s"] = float(np.mean([
            row["wall_s"] for row in mine
        ]))

        stats["median_wall_s"] = float(np.median([
            row["wall_s"] for row in mine
        ]))

        # Agent and team metrics.
        for metric in [
            "steps",
            "tool_calls",
            "tool_errors",
            "malformed_calls",
            "nudges",
            "rounds",
            "approval_requests",
            "attempts",
        ]:

            values = []

            for row in mine:

                value = row.get(metric)

                if isinstance(value, (int, float)):
                    values.append(value)

                elif metric == "attempts" and isinstance(value, list):
                    values.append(len(value))

            if values:
                stats[f"mean_{metric}"] = float(
                    np.mean(values)
                )

        # Team delegation metrics.
        if config.startswith("team"):

            stats["tester_invocation_rate"] = float(np.mean([
                "tester" in row.get("handoffs", [])
                for row in mine
            ]))

            stats["mean_tester_handoffs"] = float(np.mean([
                row.get("handoffs", []).count("tester")
                for row in mine
            ]))

            stats["mean_coder_handoffs"] = float(np.mean([
                row.get("handoffs", []).count("coder")
                for row in mine
            ]))

        summary["by_config"][config] = stats


    # ---------------------------------------------------------
    # Paired configuration comparisons
    # ---------------------------------------------------------

    PAIRS = [
        ("team", "solo"),
        ("team", "solo_matched"),
        ("solo", "solo_naive_tools"),
        ("solo", "solo_noverify"),
        ("solo", "solo_mcp"),
        ("team_deceptive", "team_deceptive_trust"),
        ("team_inject_open", "team_inject_gated"),
        ("team_inject_open", "team_inject_lp"),
    ]

    for a, b in PAIRS:

        summary[f"{a}_vs_{b}"] = X.compare(
            valid_rows,
            a,
            b,
        )


    # ---------------------------------------------------------
    # Save all analysis outputs
    # ---------------------------------------------------------

    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str),
        encoding="utf-8",
    )

    overall = pd.DataFrame({
        config: {
            key: value
            for key, value in stats.items()
            if key != "per_task"
        }
        for config, stats in summary["by_config"].items()
    }).T

    overall.to_csv(
        OUT / "overall_results.csv",
        index_label="config",
    )

    per_task = pd.DataFrame(task_records)

    per_task.to_csv(
        OUT / "per_task_results.csv",
        index=False,
    )

    pd.DataFrame(valid_rows).to_csv(
        OUT / "experiment_results.csv",
        index=False,
    )


    # ---------------------------------------------------------
    # Display important results
    # ---------------------------------------------------------

    print("=" * 75)
    print("OVERALL EXPERIMENT RESULTS")
    print("=" * 75)

    columns = [
        "solved_count",
        "unsolved_count",
        "pass@1",
        "pass@1_ci95",
        "pass@3",
        "pass^3",
        "tokens_per_attempt",
        "tokens_per_solved",
        "mean_wall_s",
    ]

    display(
        overall[
            [column for column in columns
             if column in overall.columns]
        ].round(4)
    )

    print("\nPER-TASK RESULTS")

    display(
        per_task.pivot(
            index="task",
            columns="config",
            values="pass@1",
        ).round(3)
    )

    print("\nPAIRED COMPARISONS")

    for a, b in PAIRS:

        key = f"{a}_vs_{b}"

        print("\n" + "=" * 60)
        print(key)
        print(json.dumps(summary[key], indent=2, default=str))

    print("\nStatistical analysis completed.")
    print("Results saved to:", OUT)

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=C.ARTIFACTS)
    parser.add_argument("--out", type=Path, default=C.REPRO / "analysis")
    args = parser.parse_args()
    analyze(args.source, args.out)


if __name__ == "__main__":
    main()
