"""Probe official NSE daily CM security-master files on the 11 candidate transitions.

This is source discovery only. It retains returned bytes and hashes, records
404/other failures, and never infers identity intervals from a failed route.
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from research_model.data_sources.nse_security_master_probe import capture_one
from research_model.data_sources.verify_nse_identity_transitions import read_csv, CANDIDATES

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=CANDIDATES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    candidates = read_csv(args.candidates)
    dates = sorted({row[k] for row in candidates for k in ("last_old_observed_on", "first_new_observed_on")})
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for day in dates:
        records.append(capture_one(day, args.output))
    fields = list(records[0]) if records else []
    with (args.output / "transition_master_capture_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    captured = [r for r in records if r["capture_status"] == "CAPTURED_UNREVIEWED"]
    report = {
        "schema_version": 1,
        "source_id": "NSE_DAILY_MII_SECURITY_FILE",
        "candidate_transitions": len(candidates),
        "unique_transition_dates_requested": len(dates),
        "dates_captured": len(captured),
        "dates_failed": len(records) - len(captured),
        "capture_complete": len(captured) == len(records),
        "records": records,
        "identity_intervals_created": 0,
        "promotion_ready": False,
        "note": "A failed historical route is an evidence gap, not evidence that no security master existed. Captures remain unreviewed until schema and row-level ISIN evidence are checked.",
    }
    (args.output / "transition_master_capture_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("candidate_transitions","unique_transition_dates_requested","dates_captured","dates_failed","capture_complete","promotion_ready")}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
