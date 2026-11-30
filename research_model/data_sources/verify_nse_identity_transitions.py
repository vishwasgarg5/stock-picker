"""Verify candidate NSE ISIN transitions against retained daily bhavcopy archives.

This report checks source archive hashes, date-specific rows, series, and all
captured sessions around each candidate. It does not approve continuous identity
intervals or infer corporate actions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

MANIFESTS = [
    Path("data/research_model/manifests/year=2018/quarter=Q1/bhavcopy_capture_manifest.csv"),
    Path("data/research_model/manifests/year=2018/quarter=Q2/bhavcopy_capture_manifest.csv"),
]
CANDIDATES = Path("data/research_model/reviews/year=2018/q1-q2/identity_transition_candidates.csv")
OUT_DIR = Path("data/research_model/reviews/year=2018/q1-q2")
DAILY_FIELDS = [
    "symbol", "series", "candidate_old_isin", "candidate_new_isin",
    "session_date", "observed_isin", "observed_rows", "source_sha256",
    "archive_path", "archive_hash_verified", "session_status",
]
SUMMARY_FIELDS = [
    "venue", "symbol", "series", "old_isin", "new_isin",
    "candidate_last_old_date", "candidate_first_new_date",
    "archive_sessions_checked", "symbol_sessions_observed",
    "old_isin_observations", "new_isin_observations",
    "other_isin_observations", "missing_symbol_sessions_between",
    "old_isin_last_seen", "new_isin_first_seen",
    "observed_transition_matches_candidate", "hashes_verified",
    "assessment", "approval_status",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_archive(path: Path, expected_date: str) -> list[dict[str, str]]:
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"{path}: expected one CSV member, found {len(members)}")
        raw = archive.read(members[0]).decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(raw))
    required = {"SYMBOL", "SERIES", "TIMESTAMP", "ISIN"}
    if not required.issubset(set(reader.fieldnames or [])):
        raise ValueError(f"{path}: legacy NSE bhavcopy schema missing {sorted(required)}")
    result = []
    for row in reader:
        observed_date = datetime.strptime(row["TIMESTAMP"].strip(), "%d-%b-%Y").date().isoformat()
        if observed_date != expected_date:
            raise ValueError(f"{path}: row date {observed_date} != manifest date {expected_date}")
        result.append({
            "symbol": row["SYMBOL"].strip().upper(),
            "series": row["SERIES"].strip().upper(),
            "isin": row["ISIN"].strip().upper(),
        })
    return result


def load_verified_sessions(root: Path) -> tuple[list[str], dict[str, dict[str, Any]], dict[str, list[dict[str, str]]]]:
    manifests: dict[str, dict[str, Any]] = {}
    by_symbol: dict[str, list[dict[str, str]]] = defaultdict(list)
    for manifest_path in MANIFESTS:
        for entry in read_csv(manifest_path):
            session = entry["session_date"]
            if entry["status"] != "CAPTURED_UNREVIEWED":
                raise ValueError(f"{session}: manifest status is {entry['status']}")
            archive = root / entry["archive_path"]
            if not archive.is_file():
                raise FileNotFoundError(f"{session}: missing archive {archive}")
            payload = archive.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            if digest != entry["sha256"] or len(payload) != int(entry["byte_length"]):
                raise ValueError(f"{session}: archive hash/length mismatch")
            manifests[session] = {
                "sha256": digest,
                "archive_path": entry["archive_path"],
                "hash_verified": True,
            }
            for row in read_archive(archive, session):
                by_symbol[row["symbol"]].append({
                    **row,
                    "session_date": session,
                    "source_sha256": digest,
                    "archive_path": entry["archive_path"],
                })
    sessions = sorted(manifests)
    if len(sessions) != len(set(sessions)):
        raise ValueError("Duplicate session date across Q1/Q2 manifests")
    return sessions, manifests, by_symbol


def assess_candidate(candidate: dict[str, str], sessions: list[str],
                     by_symbol: dict[str, list[dict[str, str]]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    symbol = candidate["symbol"].strip().upper()
    series = candidate["series"].strip().upper()
    old_isin, new_isin = candidate["old_isin"].strip().upper(), candidate["new_isin"].strip().upper()
    old_date, new_date = candidate["last_old_observed_on"], candidate["first_new_observed_on"]
    all_rows = [r for r in by_symbol.get(symbol, []) if r["series"] == series]
    rows_by_date: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in all_rows:
        rows_by_date[row["session_date"]].append(row)

    old_rows = [r for r in all_rows if r["isin"] == old_isin]
    new_rows = [r for r in all_rows if r["isin"] == new_isin]
    other_rows = [r for r in all_rows if r["isin"] not in {old_isin, new_isin}]
    old_index = sessions.index(old_date) if old_date in sessions else 0
    new_index = sessions.index(new_date) if new_date in sessions else len(sessions) - 1
    window_dates = sessions[max(0, old_index - 5):min(len(sessions), new_index + 6)]
    daily = []
    for day in window_dates:
        rows = rows_by_date.get(day, [])
        isins = sorted({r["isin"] for r in rows})
        daily.append({
            "symbol": symbol, "series": series, "candidate_old_isin": old_isin,
            "candidate_new_isin": new_isin, "session_date": day,
            "observed_isin": ";".join(isins), "observed_rows": len(rows),
            "source_sha256": rows[0]["source_sha256"] if rows else "",
            "archive_path": rows[0]["archive_path"] if rows else "",
            "archive_hash_verified": bool(rows),
            "session_status": "OBSERVED_TARGET_SYMBOL" if rows else "NO_SYMBOL_ROW_IN_CAPTURED_SESSION",
        })

    between = [d for d in sessions if old_date <= d <= new_date]
    missing = [d for d in between if d not in rows_by_date]
    actual_old_last = max((r["session_date"] for r in old_rows), default="")
    actual_new_first = min((r["session_date"] for r in new_rows), default="")
    other_dates = sorted({r["session_date"] for r in other_rows})
    exact_match = actual_old_last == old_date and actual_new_first == new_date
    hashes_verified = all(bool(r["source_sha256"]) for r in all_rows)
    if not old_rows or not new_rows:
        assessment = "INCOMPLETE_OLD_OR_NEW_ISIN_OBSERVATIONS"
    elif other_rows:
        assessment = "CONFLICTING_OTHER_ISIN_OBSERVATIONS"
    elif missing:
        assessment = "GAP_IN_SYMBOL_OBSERVATIONS_BETWEEN_CANDIDATE_DATES"
    elif not exact_match:
        assessment = "OBSERVED_BOUNDARIES_DIFFER_FROM_CANDIDATE"
    else:
        assessment = "BHAVCOPY_BOUNDARIES_CORROBORATED_ONLY"
    summary = {
        "venue": candidate.get("venue", "NSE"), "symbol": symbol, "series": series,
        "old_isin": old_isin, "new_isin": new_isin,
        "candidate_last_old_date": old_date, "candidate_first_new_date": new_date,
        "archive_sessions_checked": len(sessions),
        "symbol_sessions_observed": len(rows_by_date),
        "old_isin_observations": len(old_rows), "new_isin_observations": len(new_rows),
        "other_isin_observations": len(other_rows),
        "missing_symbol_sessions_between": ";".join(missing),
        "old_isin_last_seen": actual_old_last, "new_isin_first_seen": actual_new_first,
        "observed_transition_matches_candidate": exact_match,
        "hashes_verified": hashes_verified,
        "assessment": assessment, "approval_status": "UNRESOLVED_NOT_APPROVED",
    }
    return summary, daily


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/research_model"))
    parser.add_argument("--candidates", type=Path, default=CANDIDATES)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    sessions, manifests, by_symbol = load_verified_sessions(args.data_root)
    candidates = read_csv(args.candidates)
    summaries, daily = [], []
    for candidate in candidates:
        summary, rows = assess_candidate(candidate, sessions, by_symbol)
        summaries.append(summary)
        daily.extend(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "nse_identity_transition_verification.csv"
    daily_path = args.output_dir / "nse_identity_transition_daily_observations.csv"
    report_path = args.output_dir / "nse_identity_transition_verification.json"
    for path, fields, rows in [
        (summary_path, SUMMARY_FIELDS, summaries),
        (daily_path, DAILY_FIELDS, daily),
    ]:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    report = {
        "schema_version": 1,
        "sessions_checked": len(sessions),
        "first_session": sessions[0] if sessions else "",
        "last_session": sessions[-1] if sessions else "",
        "archive_hashes_verified": len(manifests),
        "candidate_transitions_checked": len(summaries),
        "assessment_counts": {
            key: sum(row["assessment"] == key for row in summaries)
            for key in sorted({row["assessment"] for row in summaries})
        },
        "approved_identity_intervals": 0,
        "corporate_action_events_approved": 0,
        "promotion_ready": False,
        "note": "Bhavcopy observations corroborate dated market records only. They do not establish legal continuity, corporate-action causality, or an approved point-in-time identity interval.",
        "summary_csv": summary_path.as_posix(),
        "daily_observations_csv": daily_path.as_posix(),
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if len(summaries) == len(candidates) and len(sessions) == 124 else 1


if __name__ == "__main__":
    raise SystemExit(main())
