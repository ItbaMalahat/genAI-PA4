"""Select the original audit candidates; never generate or modify manual labels."""
import argparse
from pathlib import Path
from . import config as C
from .common import require_complete, safe_output, total_tokens


def prepare(source, destination):
    OUT = Path(source)
    valid_rows = require_complete(OUT, C.EXPECTED_IDS)
    destination = safe_output(destination, OUT, C.ARTIFACTS, C.R3_ARTIFACTS)
    import json
    import pandas as pd
    import shutil

    display = print

    AUDIT_OUT = destination / "audit"
    AUDIT_TRANSCRIPTS = AUDIT_OUT / "transcripts"

    AUDIT_OUT.mkdir(parents=True, exist_ok=True)
    AUDIT_TRANSCRIPTS.mkdir(parents=True, exist_ok=True)

    # Use only the standard team configuration.
    team_rows = sorted(
        [
            row for row in valid_rows
            if row["config"] == "team"
        ],
        key=lambda row: row["job_id"],
    )

    assert len(team_rows) == 30

    failed_team = [
        row for row in team_rows
        if not row["solved"]
    ]

    solved_team = [
        row for row in team_rows
        if row["solved"]
    ]

    # Select unsuccessful runs first.
    selected = failed_team[:10]

    # Fill remaining audit slots with successful runs.
    selected += solved_team[:20 - len(selected)]

    # If necessary, include additional unsuccessful runs.
    selected_ids = {
        row["job_id"] for row in selected
    }

    if len(selected) < 20:

        remaining_failed = [
            row for row in failed_team
            if row["job_id"] not in selected_ids
        ]

        selected += remaining_failed[:20 - len(selected)]

    assert len(selected) == 20
    assert len({row["job_id"] for row in selected}) == 20

    audit_records = []

    for i, row in enumerate(selected, start=1):

        jid = row["job_id"]

        filename = jid.replace("/", "__") + ".json"

        source = OUT / "transcripts" / filename
        transcript_destination = AUDIT_TRANSCRIPTS / filename

        assert source.is_file(), f"Missing transcript: {jid}"

        # Verify transcript JSON.
        json.loads(source.read_text(encoding="utf-8"))

        # Copy the original transcript for manual inspection.
        shutil.copy2(source, transcript_destination)

        audit_records.append({
            "audit_id": i,
            "job_id": jid,
            "task": row["task"],
            "solved": row["solved"],
            "status": row.get("status", ""),
            "rounds": row.get("rounds", ""),
            "tokens": total_tokens(row),
            "transcript": f"transcripts/{filename}",

            # Leave annotation fields empty.
            "failure_category": "",
            "evidence": "",
            "notes": "",
        })

    audit_df = pd.DataFrame(audit_records)

    audit_df.to_csv(
        AUDIT_OUT / "audit_candidates.csv",
        index=False,
    )

    audit_df.to_csv(
        destination / "audit_candidates.csv",
        index=False,
    )

    print("=" * 75)
    print("MANUAL AUDIT PREPARATION")
    print("=" * 75)

    print("Available team transcripts:", len(team_rows))
    print("Available solved runs:", len(solved_team))
    print("Available unsolved runs:", len(failed_team))

    print("\nSelected transcripts:", len(selected))
    print("Selected solved:", sum(
        bool(row["solved"]) for row in selected
    ))
    print("Selected unsolved:", sum(
        not row["solved"] for row in selected
    ))

    display(audit_df)

    print("\nAudit directory:", AUDIT_OUT)
    print("Manual annotation fields have been left empty.")

    return audit_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=C.ARTIFACTS)
    parser.add_argument("--out", type=Path, default=C.REPRO / "audit_candidates")
    args = parser.parse_args()
    prepare(args.source, args.out)


if __name__ == "__main__":
    main()
