"""Main grid; uses the final batched resume loop from the notebook."""
import argparse
import json
import time
from pathlib import Path
from . import config as C
from .common import (validate, completed_rows, show, connect, check_task_root,
                     safe_output, record_run_settings)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=C.REPRO / "main")
    parser.add_argument("--execute", action="store_true", help="Actually run GPU experiments")
    args = parser.parse_args()
    out = args.out.resolve()
    report, completed = validate(out, C.EXPECTED_IDS, missing_ok=True)
    print(json.dumps(report, indent=2))
    if not args.execute:
        print("Read-only preview. No model server started.")
        return 0
    if report["all_complete"]:
        print("All jobs complete; nothing to run.")
        return 0
    safe_output(out, C.ARTIFACTS, C.R3_ARTIFACTS)
    for key in ("unexpected_ids", "duplicate_ids", "llm_failures", "missing_transcripts", "invalid_transcripts", "inconsistent_metadata"):
        if report[key]:
            raise RuntimeError(f"Existing results require manual review: {key}")
    from pa4 import experiments as X, eval as E
    check_task_root()
    if not set(C.EXPERIMENTS).issubset(X.CONFIGS):
        raise RuntimeError("Runner configuration mismatch")
    record_run_settings(out, {"model": C.MODEL, "tasks": C.TASKS, "repeats": C.REPEATS,
        "fault_tasks": C.FAULT_TASKS, "fault_repeats": C.FAULT_REPEATS,
        "experiments": C.EXPERIMENTS, "concurrency": C.CONCURRENCY,
        "agent_kwargs": C.AGENT_KWARGS, "team_cfg": C.TEAM_CFG})
    llm_fn = connect(out)
    started = time.monotonic()
    blocked = []
    for config in C.EXPERIMENTS:
        if (time.monotonic() - started) / 3600 >= C.DEADLINE_H:
            break
        tasks, reps = C.grid(config)
        expected = C.job_ids(config, tasks, reps)
        if expected <= completed.keys():
            continue
        if config == "solo_matched" and not C.job_ids("team", C.TASKS, C.REPEATS) <= completed.keys():
            blocked.append(config)
            continue
        jobs = X.make_jobs(config, tasks, reps, C.TASK_ROOT, out, llm_fn,
                           team_cfg=C.TEAM_CFG, agent_kwargs=C.AGENT_KWARGS,
                           team_rows=list(completed.values()))
        if set(jobs) != expected:
            raise RuntimeError(f"Unexpected jobs for {config}")
        pending = [jid for jid in jobs if jid not in completed]
        for start in range(0, len(pending), C.CONCURRENCY):
            if (time.monotonic() - started) / 3600 >= C.DEADLINE_H:
                break
            ids = pending[start:start + C.CONCURRENCY]
            rows = E.run_grid({jid: jobs[jid] for jid in ids}, out / "results.jsonl",
                              concurrency=C.CONCURRENCY, on_result=show)
            completed = completed_rows(rows)
            print(f"Progress: {len(completed)}/195", flush=True)
            if any(jid not in completed for jid in ids):
                blocked.append(config)
                break
    report, _ = validate(out, C.EXPECTED_IDS, missing_ok=True)
    print(json.dumps(report, indent=2))
    print("Blocked configurations:", blocked)
    return 0 if report["all_complete"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
