"""Reconstructed R3 execution entry point from the recorded design and runner API."""
import argparse
import json
from pathlib import Path
from dataclasses import asdict
from . import config as C
from .common import (validate, require_complete, safe_output, connect,
                     check_task_root, record_run_settings, write_json, show)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=C.ARTIFACTS)
    parser.add_argument("--out", type=Path, default=C.REPRO / "r3")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    report, completed = validate(out, C.R3_IDS, missing_ok=True)
    print(json.dumps(report, indent=2))
    if not args.execute or report["all_complete"]:
        print("No GPU jobs started.")
        return 0
    safe_output(out, args.baseline, C.ARTIFACTS, C.R3_ARTIFACTS)
    for key in ("unexpected_ids", "duplicate_ids", "llm_failures", "missing_transcripts", "invalid_transcripts", "inconsistent_metadata"):
        if report[key]:
            raise RuntimeError(f"Existing R3 results require manual review: {key}")
    baseline_rows = [r for r in require_complete(args.baseline, C.EXPECTED_IDS) if r["job_id"] in C.R3_IDS]
    from pa4.team import TeamConfig
    from pa4 import experiments as X, eval as E
    check_task_root()
    baseline = asdict(TeamConfig(**C.TEAM_CFG))
    if baseline["coder_steps"] != 12:
        raise RuntimeError("Original coder_steps must be 12")
    modified = {**baseline, "coder_steps": 8}
    design = {"objective": "Evaluate whether shorter Coder turns reduce token consumption without reducing solve rate.",
              "tasks": C.R3_TASKS, "repeats": C.R3_REPEATS,
              "baseline_config": baseline, "modified_config": modified,
              "changed_parameters": ["coder_steps"], "model": C.MODEL,
              "concurrency": C.R3_CONCURRENCY}
    record_run_settings(out, {**design, "agent_kwargs": C.AGENT_KWARGS})
    for name, value in (("design.json", design), ("baseline_results.json", baseline_rows)):
        path = out / name
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != value:
                raise RuntimeError(f"Saved {name} differs from requested design/baseline")
        else:
            write_json(path, value)
    llm_fn = connect(out)
    jobs = X.make_jobs("team", C.R3_TASKS, C.R3_REPEATS, C.TASK_ROOT, out, llm_fn,
                       team_cfg=modified, agent_kwargs=C.AGENT_KWARGS, team_rows=baseline_rows)
    if set(jobs) != C.R3_IDS:
        raise RuntimeError("Unexpected R3 jobs")
    pending = {jid: job for jid, job in jobs.items() if jid not in completed}
    if pending:
        E.run_grid(pending, out / "results.jsonl", concurrency=C.R3_CONCURRENCY, on_result=show)
    report, _ = validate(out, C.R3_IDS)
    print(json.dumps(report, indent=2))
    return 0 if report["all_complete"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
