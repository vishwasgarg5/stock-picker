"""Quarter-scoped automatic NSE bhavcopy identity-observation backfill.

Trading dates are taken from the repository's NIFTY50 index history. Raw ZIP
files are retained beside normalized date-specific observations and a hash
manifest. The output is observations, not inferred validity intervals.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

import requests

from research_model.data_sources.nse_bhavcopy_identity import parse_nse_bhavcopy_identity
from research_model.data_sources.nse_historical_bhavcopy_probe import probe_one

MANIFEST_COLUMNS = [
    "session_date", "format", "source_url", "retrieved_url", "retrieved_at_utc",
    "byte_length", "sha256", "archive_path", "status", "error",
    "identity_rows", "invalid_isin_rows", "missing_isin_rows",
]
IDENTITY_COLUMNS = [
    "observed_on", "symbol", "series", "isin", "isin_status", "security_token",
    "instrument_type", "source_format", "source_url", "source_document_sha256",
    "retrieved_at_utc",
]


def load_session_dates(
    calendar_file: str | Path,
    index_name: str,
    start_date: str,
    end_date: str,
    holidays_file: str | Path,
) -> list[str]:
    start, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
    if start.year != end.year or (start.month - 1) // 3 != (end.month - 1) // 3:
        raise ValueError("start_date and end_date must be in the same calendar quarter")
    if end < start:
        raise ValueError("end_date must not precede start_date")
    wanted = "".join(ch for ch in index_name.upper() if ch.isalnum())
    holiday_path = Path(holidays_file)
    if not holiday_path.is_file():
        raise FileNotFoundError(f"Verified NSE CM holiday calendar not found: {holiday_path}")
    holidays: dict[str, str] = {}
    covered_years: set[int] = set()
    with holiday_path.open("r", encoding="utf-8-sig", newline="") as handle:
        holiday_reader = csv.DictReader(handle)
        required = {"calendar_year", "date", "exchange", "segment", "holiday_name", "source_url", "source_reference", "coverage_status"}
        if not required.issubset(set(holiday_reader.fieldnames or [])):
            raise ValueError("holiday calendar missing required evidence columns")
        for row in holiday_reader:
            if row.get("exchange") != "NSE" or row.get("segment") != "CM":
                continue
            if row.get("coverage_status") != "VERIFIED_COMPLETE":
                raise ValueError("holiday calendar contains unverified coverage")
            holiday_date = date.fromisoformat(row["date"])
            if not row.get("source_url", "").startswith("https://") or not row.get("source_reference"):
                raise ValueError(f"holiday {row['date']} lacks source evidence")
            calendar_year = int(row["calendar_year"])
            if holiday_date.year != calendar_year:
                raise ValueError(f"Holiday date {row['date']} does not match calendar_year {calendar_year}")
            covered_years.add(calendar_year)
            holidays[holiday_date.isoformat()] = row.get("holiday_name", "")
    if start.year not in covered_years:
        raise ValueError(f"No verified NSE CM holiday coverage for {start.year}")
    index_dates: set[str] = set()
    with Path(calendar_file).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"date", "index"}.issubset(set(reader.fieldnames or [])):
            raise ValueError("index history must contain date and index columns")
        for row in reader:
            current_index = "".join(ch for ch in str(row.get("index", "")).upper() if ch.isalnum())
            if current_index != wanted:
                continue
            raw_date = str(row.get("date", "")).strip()[:10]
            try:
                index_dates.add(date.fromisoformat(raw_date).isoformat())
            except ValueError:
                continue

    # Generate the expected NSE CM weekday sessions from the verified,
    # year-complete exchange holiday list. Index OHLCV is only a cross-check:
    # it can have missing rows and must never silently define coverage.
    expected: list[str] = []
    current = start
    while current <= end:
        day = current.isoformat()
        if current.weekday() < 5 and day not in holidays:
            expected.append(day)
        current = date.fromordinal(current.toordinal() + 1)
    if not expected:
        raise ValueError(f"No NSE CM weekday sessions found between {start_date} and {end_date}")
    return expected




def _load_index_dates(calendar_file: str | Path, index_name: str) -> set[str]:
    wanted = "".join(ch for ch in index_name.upper() if ch.isalnum())
    observed: set[str] = set()
    with Path(calendar_file).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"date", "index"}.issubset(set(reader.fieldnames or [])):
            raise ValueError("index history must contain date and index columns")
        for row in reader:
            current_index = "".join(ch for ch in str(row.get("index", "")).upper() if ch.isalnum())
            if current_index == wanted:
                try:
                    observed.add(date.fromisoformat(str(row.get("date", "")).strip()[:10]).isoformat())
                except ValueError:
                    continue
    return observed

def backfill_quarter(
    calendar_file: str | Path,
    index_name: str,
    start_date: str,
    end_date: str,
    output_root: str | Path,
    holidays_file: str | Path,
    max_dates: int | None = None,
    sleep_seconds: float = 1.0,
    client: Any | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    dates = load_session_dates(calendar_file, index_name, start_date, end_date, holidays_file)
    selected = dates[:max_dates] if max_dates is not None else dates
    if not selected:
        raise ValueError("No session dates selected for backfill")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    http = client or requests.Session()
    manifest_rows: list[dict[str, Any]] = []
    identity_rows: list[dict[str, Any]] = []

    for position, session_date in enumerate(selected):
        if position and sleep_seconds > 0:
            sleep_fn(sleep_seconds)
        capture = probe_one(session_date, root, client=http)
        normalized: list[dict[str, Any]] = []
        if capture["status"] == "CAPTURED_UNREVIEWED":
            raw = (root / capture["archive_path"]).read_bytes()
            normalized = parse_nse_bhavcopy_identity(
                raw, session_date, capture["retrieved_url"], capture["sha256"],
                capture["retrieved_at_utc"],
            )
            identity_rows.extend(normalized)
        manifest_rows.append({
            "session_date": session_date,
            "format": capture["format"],
            "source_url": capture["source_url"],
            "retrieved_url": capture["retrieved_url"],
            "retrieved_at_utc": capture["retrieved_at_utc"],
            "byte_length": capture["byte_length"],
            "sha256": capture["sha256"],
            "archive_path": capture["archive_path"],
            "status": capture["status"],
            "error": capture["error"],
            "identity_rows": len(normalized),
            "invalid_isin_rows": sum(x["isin_status"] == "INVALID_FORMAT_OR_CHECKSUM" for x in normalized),
            "missing_isin_rows": sum(x["isin_status"] == "MISSING" for x in normalized),
        })

    start = date.fromisoformat(start_date)
    quarter = (start.month - 1) // 3 + 1
    partition = Path("year=" + str(start.year)) / f"quarter=Q{quarter}"
    normalized_path = root / "normalized" / partition / "security_identity_observations.csv"
    manifest_path = root / "manifests" / partition / "bhavcopy_capture_manifest.csv"
    report_path = root / "reports" / partition / "backfill_report.json"
    for path in (normalized_path, manifest_path, report_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    with normalized_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=IDENTITY_COLUMNS)
        writer.writeheader()
        writer.writerows(identity_rows)
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    captured = sum(row["status"] == "CAPTURED_UNREVIEWED" for row in manifest_rows)
    report = {
        "schema_version": 1,
        "index_calendar": str(calendar_file),
        "index_name": index_name,
        "requested_start_date": start_date,
        "requested_end_date": end_date,
        "calendar_sessions_found": len(dates),
        "calendar_basis": "weekdays_excluding_verified_NSE_CM_holidays",
        "index_calendar_missing_expected_sessions": sorted(set(dates) - _load_index_dates(calendar_file, index_name)),
        "sessions_selected": len(selected),
        "sessions_captured": captured,
        "sessions_failed": len(selected) - captured,
        "scope_complete": max_dates is None and len(selected) == len(dates) and captured == len(selected),
        "capture_complete": captured == len(selected),
        "identity_observations": len(identity_rows),
        "invalid_isin_observations": sum(x["isin_status"] == "INVALID_FORMAT_OR_CHECKSUM" for x in identity_rows),
        "missing_isin_observations": sum(x["isin_status"] == "MISSING" for x in identity_rows),
        "normalized_path": normalized_path.as_posix(),
        "manifest_path": manifest_path.as_posix(),
        "promotion_ready": False,
        "note": "Daily bhavcopy rows are date-specific identity observations. They do not prove complete listing history or continuous identity intervals.",
        "sessions": manifest_rows,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calendar-file", type=Path, required=True)
    parser.add_argument("--index", default="NIFTY50")
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--holidays-file", type=Path, required=True)
    parser.add_argument("--max-dates", type=int)
    parser.add_argument("--sleep-seconds", type=float, default=1.0)
    args = parser.parse_args()
    report = backfill_quarter(
        args.calendar_file, args.index, args.start_date, args.end_date,
        args.output, args.holidays_file, max_dates=args.max_dates, sleep_seconds=args.sleep_seconds,
    )
    print(json.dumps({k: report[k] for k in (
        "calendar_sessions_found", "sessions_selected", "sessions_captured",
        "sessions_failed", "scope_complete", "identity_observations",
        "invalid_isin_observations", "missing_isin_observations", "promotion_ready",
    )}, indent=2))
    return 0 if report["sessions_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
