"""Validate and archive recorded evidence without changing its metadata or labels."""
import argparse
import json
import zipfile
from pathlib import Path
from . import config as C
from .common import validate, safe_output

MAIN_FILES = ["results.jsonl", "completeness.json", "summary.json", "overall_results.csv",
              "per_task_results.csv", "experiment_results.csv", "audit_candidates.csv",
              "experiment_settings.json", "environment.json", "git_commit.txt"]
R3_FILES = ["design.json", "baseline_results.json", "results.jsonl", "summary.json",
            "before_after.csv", "per_task_comparison.csv"]

def export(source, archive, expected, required):
    source = Path(source).resolve()
    archive = safe_output(archive, source, C.ARTIFACTS, C.R3_ARTIFACTS)
    report, _ = validate(source, expected)
    if not report["all_complete"]:
        raise RuntimeError(json.dumps(report, indent=2))
    names = required + [f"transcripts/{jid.replace('/', '__')}.json" for jid in sorted(expected)]
    for optional in ("mast_audit.csv", "git_status.txt", "pip_freeze.txt"):
        if (source / optional).is_file():
            names.append(optional)
    for name in names:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    archive.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidentally replacing a historical archive.
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(source / name, name)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None or set(z.namelist()) != set(names):
            raise RuntimeError("Archive validation failed")
    print(f"Verified {archive}: {len(expected)} transcripts")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--r3", action="store_true")
    args = parser.parse_args()
    if args.r3:
        export(args.source or C.R3_ARTIFACTS, args.archive or C.REPRO / "r3_evidence.zip", C.R3_IDS, R3_FILES)
    else:
        export(args.source or C.ARTIFACTS, args.archive or C.REPRO / "main_evidence.zip", C.EXPECTED_IDS, MAIN_FILES)

if __name__ == "__main__":
    main()
