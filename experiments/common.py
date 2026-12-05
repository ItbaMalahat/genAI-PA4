"""Shared read-only validation and safe execution helpers."""
import json
import logging
import subprocess
from collections import Counter
from pathlib import Path
from . import config as C

def load_rows(path, *, missing_ok=False):
    path = Path(path)
    if missing_ok and not path.exists():
        return []
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("job_id"), str):
            raise ValueError(f"Invalid record: {path}:{n}")
        if "solved" in row and (type(row["solved"]) is not bool or "error" in row):
            raise ValueError(f"Invalid completion record: {path}:{n}")
        rows.append(row)
    return rows

def completed_rows(rows):
    return {r["job_id"]: r for r in rows if "solved" in r and "error" not in r}

def validate(out, expected, *, missing_ok=False):
    """Historical errors are allowed if the corresponding job later completed."""
    out = Path(out)
    rows = load_rows(out / "results.jsonl", missing_ok=missing_ok)
    completed = completed_rows(rows)
    ids = set(completed)
    valid = [completed[jid] for jid in sorted(expected & ids)]
    counts = Counter(r["job_id"] for r in rows if "solved" in r)
    errors = [r for r in rows if "error" in r]
    missing, invalid = [], []
    for r in valid:
        jid = r["job_id"]
        path = out / "transcripts" / (jid.replace("/", "__") + ".json")
        if not path.is_file():
            missing.append(jid)
        else:
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                invalid.append(jid)
    bad_metadata = []
    for r in valid:
        config, task, rep = r["job_id"].split("/")
        if (r.get("config"), r.get("task"), r.get("rep")) != (config, task, int(rep[1:])):
            bad_metadata.append(r["job_id"])
    report = {
        "expected_jobs": len(expected), "completed_jobs": len(valid),
        "solved_jobs": sum(r["solved"] for r in valid),
        "unsolved_jobs": sum(not r["solved"] for r in valid),
        "missing_ids": sorted(expected - ids),
        "unexpected_ids": sorted({r["job_id"] for r in rows} - expected),
        "historical_error_records": len(errors),
        "unresolved_errors": {r["job_id"]: r for r in errors if r["job_id"] not in ids},
        "duplicate_ids": {jid: n for jid, n in counts.items() if n > 1},
        "llm_failures": [r["job_id"] for r in valid if r.get("stop") == "llm_error" or r.get("status") == "llm_error"],
        "missing_transcripts": missing, "invalid_transcripts": invalid,
        "inconsistent_metadata": bad_metadata,
    }
    report["all_complete"] = not any(report[k] for k in (
        "missing_ids", "unexpected_ids", "unresolved_errors", "duplicate_ids",
        "llm_failures", "missing_transcripts", "invalid_transcripts", "inconsistent_metadata"))
    return report, completed

def require_complete(out, expected):
    report, completed = validate(out, expected)
    if not report["all_complete"]:
        raise RuntimeError(json.dumps(report, indent=2))
    return [completed[jid] for jid in sorted(expected)]

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")

def total_tokens(row):
    return row.get("prompt_tokens", 0) + row.get("completion_tokens", 0)

def show(row):
    if "error" in row:
        print(f"ERROR | {row['job_id']} | {row['error']}", flush=True)
        return
    status = row.get("status") or row.get("stop") or ""
    outcome = "SOLVED" if row["solved"] else "UNSOLVED"
    print(f"{row['job_id']:<40} {outcome:<9} {status:<20} "
          f"tokens={total_tokens(row):,} time={row.get('wall_s', 0)}s", flush=True)

def check_task_root():
    from pa4.tasks import list_tasks
    if sorted(list_tasks(C.TASK_ROOT)) != C.TASKS:
        raise RuntimeError("Development task set differs from the recorded experiment.")

def connect(out):
    """Start/reuse the original model server only for explicit execution."""
    from pa4.serve import start_server
    from pa4.llm import openai_llm_fn
    out.mkdir(parents=True, exist_ok=True)
    for name in ("httpx", "mcp"):
        logging.getLogger(name).setLevel(logging.WARNING)
    start_server(C.MODEL, log_path=out / "vllm.log")
    llm_fn = openai_llm_fn(model=C.MODEL)
    probe = llm_fn([{"role": "user", "content": "Reply with the single word: ready"}], [])
    print("Model response:", probe["content"], "Token usage:", probe["usage"])
    return llm_fn

def safe_output(path, *sources):
    """Do not write generated files inside a recorded input directory."""
    path = Path(path).resolve()
    for source in sources:
        source = Path(source).resolve()
        if path == source or source in path.parents or path in source.parents:
            raise ValueError(f"Output {path} overlaps source {source}")
    return path

def record_run_settings(out, settings):
    """New run metadata only; refuse to resume with a different configuration."""
    path = out / "reproduction_settings.json"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=C.REPO, text=True).strip()
    value = {**settings, "git_commit": commit}
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise RuntimeError("Run settings or Git commit changed. Use a new output directory.")
    elif (out / "results.jsonl").exists():
        raise RuntimeError("Existing results have no reproduction settings; use a fresh output directory.")
    else:
        write_json(path, value)
