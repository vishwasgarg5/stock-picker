"""Audit Q1-Q2 2018 index-calendar gaps and identity transition candidates.

This produces review candidates only. Run after both quarter partitions have been captured. It never creates identity validity intervals,
links different ISINs, or repairs index OHLCV values.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

IDENTITY_FIELDS = [
    "observed_on", "symbol", "series", "isin", "isin_status", "security_token",
    "instrument_type", "source_format", "source_url", "source_document_sha256",
    "retrieved_at_utc",
]
TRANSITION_FIELDS = [
    "venue", "symbol", "series", "old_isin", "new_isin",
    "last_old_observed_on", "first_new_observed_on", "calendar_gap_days",
    "old_source_url", "old_source_document_sha256",
    "new_source_url", "new_source_document_sha256",
    "review_status", "required_review",
]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def normalized_key(value: str) -> str:
    return "".join(ch for ch in value.upper() if ch.isalnum())


def audit(index_path: Path, data_root: Path, output_root: Path) -> dict:
    quarter_dirs = [
        data_root / "normalized/year=2018/quarter=Q1",
        data_root / "normalized/year=2018/quarter=Q2",
    ]
    manifest_dirs = [
        data_root / "manifests/year=2018/quarter=Q1",
        data_root / "manifests/year=2018/quarter=Q2",
    ]
    observations: list[dict[str, str]] = []
    manifest_sessions: dict[str, list[str]] = {}
    for label, qdir, mdir in zip(("Q1", "Q2"), quarter_dirs, manifest_dirs):
        norm_path = qdir / "security_identity_observations.csv"
        manifest_path = mdir / "bhavcopy_capture_manifest.csv"
        if not norm_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(f"Missing normalized observations or manifest for {label}")
        rows = read_csv(norm_path)
        missing = set(IDENTITY_FIELDS) - set(rows[0] if rows else [])
        if missing:
            raise ValueError(f"{label} identity observations missing columns: {sorted(missing)}")
        observations.extend(rows)
        manifest = read_csv(manifest_path)
        if not manifest:
            raise ValueError(f"{label} manifest is empty")
        manifest_sessions[label] = sorted(row["session_date"] for row in manifest)

    index_rows = read_csv(index_path)
    if not index_rows or not {"date", "index", "source"}.issubset(index_rows[0]):
        raise ValueError("index history must include date, index and source columns")
    nifty_rows = [
        row for row in index_rows
        if normalized_key(row.get("index", "")) == "NIFTY50"
        and "2018-01-01" <= row.get("date", "")[:10] <= "2018-06-30"
    ]
    index_dates = {row["date"][:10] for row in nifty_rows}
    expected_dates = set(manifest_sessions["Q1"] + manifest_sessions["Q2"])
    missing_dates = sorted(expected_dates - index_dates)
    unexpected_dates = sorted(index_dates - expected_dates)
    index_sources = dict(Counter(row.get("source", "") for row in nifty_rows))

    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in observations:
        grouped[(row["symbol"], row["series"])].append(row)
    transitions: list[dict[str, str]] = []
    duplicate_keys = Counter(
        (row["observed_on"], row["symbol"], row["series"]) for row in observations
    )
    for (symbol, series), rows in sorted(grouped.items()):
        rows.sort(key=lambda row: (row["observed_on"], row["isin"]))
        previous: dict[str, str] | None = None
        for row in rows:
            if previous is not None and row["isin"] != previous["isin"]:
                from datetime import date
                gap = (date.fromisoformat(row["observed_on"]) -
                       date.fromisoformat(previous["observed_on"])).days
                transitions.append({
                    "venue": "NSE",
                    "symbol": symbol,
                    "series": series,
                    "old_isin": previous["isin"],
                    "new_isin": row["isin"],
                    "last_old_observed_on": previous["observed_on"],
                    "first_new_observed_on": row["observed_on"],
                    "calendar_gap_days": str(gap),
                    "old_source_url": previous["source_url"],
                    "old_source_document_sha256": previous["source_document_sha256"],
                    "new_source_url": row["source_url"],
                    "new_source_document_sha256": row["source_document_sha256"],
                    "review_status": "UNREVIEWED",
                    "required_review": "Verify exchange corporate-action/listing notice and contemporaneous dated security masters; do not auto-link ISINs",
                })
            previous = row

    output_root.mkdir(parents=True, exist_ok=True)
    transitions_path = output_root / "identity_transition_candidates.csv"
    with transitions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRANSITION_FIELDS)
        writer.writeheader()
        writer.writerows(transitions)

    duplicate_count = sum(count - 1 for count in duplicate_keys.values() if count > 1)
    report = {
        "schema_version": 1,
        "audit_status": "REVIEW_REQUIRED",
        "scope": "NSE CM Q1-Q2 2018 captured identity observations and NIFTY50 index OHLCV cross-check",
        "quarters": {
            q: {
                "manifest_sessions": len(sessions),
                "first_session": sessions[0],
                "last_session": sessions[-1],
            } for q, sessions in manifest_sessions.items()
        },
        "expected_manifest_sessions_total": len(expected_dates),
        "nifty50_index_rows_in_period": len(nifty_rows),
        "nifty50_unique_index_dates_in_period": len(index_dates),
        "nifty50_index_sources": index_sources,
        "index_dates_missing_against_captured_sessions": missing_dates,
        "index_dates_outside_captured_sessions": unexpected_dates,
        "identity_observations": len(observations),
        "distinct_symbol_series": len(grouped),
        "duplicate_observed_date_symbol_series_extra_rows": duplicate_count,
        "identity_transition_candidates": len(transitions),
        "transition_candidates_path": transitions_path.as_posix(),
        "identity_history_intervals_created": 0,
        "identity_approval": "NONE; all candidates require independent primary-source and human review",
        "index_repair": "NONE; no synthetic OHLCV values created",
        "limitations": [
            "The index file's source field identifies Yahoo Finance for the relevant historical rows; absence is a dataset coverage gap, not proof of an NSE market closure.",
            "Daily bhavcopy observations are not dated master snapshots and do not independently establish effective validity intervals.",
            "Different ISINs are never automatically joined, including where symbol and series remain unchanged.",
            "A reused ISIN across multiple series is not treated as a conflict by this audit.",
        ],
    }
    (output_root / "calendar_identity_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.index, args.data_root, args.output)
    print(json.dumps({
        "expected_manifest_sessions_total": report["expected_manifest_sessions_total"],
        "nifty50_unique_index_dates_in_period": report["nifty50_unique_index_dates_in_period"],
        "missing_index_dates": len(report["index_dates_missing_against_captured_sessions"]),
        "identity_observations": report["identity_observations"],
        "identity_transition_candidates": report["identity_transition_candidates"],
        "identity_history_intervals_created": report["identity_history_intervals_created"],
        "audit_status": report["audit_status"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
