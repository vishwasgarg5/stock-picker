"""Probe NSE's legacy and UDiFF daily cash-market bhavcopy archives."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

LEGACY_URL = "https://archives.nseindia.com/content/historical/EQUITIES/{year}/{month}/cm{day}{month}{year}bhav.csv.zip"
UDIFF_URL = "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{yyyymmdd}_F_0000.csv.zip"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
    "Accept": "application/zip,application/octet-stream,*/*",
    "Referer": "https://www.nseindia.com/all-reports",
}
CUTOVER = date(2024, 7, 8)


def source_url_for(day: date) -> str:
    if day < CUTOVER:
        month = day.strftime("%b").upper()
        return LEGACY_URL.format(year=day.year, month=month, day=f"{day.day:02d}")
    return UDIFF_URL.format(yyyymmdd=day.strftime("%Y%m%d"))


def probe_one(session_date: str, output_root: str | Path, client: Any | None = None) -> dict[str, Any]:
    try:
        day = date.fromisoformat(session_date)
    except ValueError as exc:
        raise ValueError(f"Invalid session date {session_date!r}; expected YYYY-MM-DD") from exc
    http = client or requests.Session()
    url = source_url_for(day)
    record: dict[str, Any] = {
        "session_date": day.isoformat(), "source_url": url, "retrieved_url": "",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "byte_length": 0, "sha256": "", "archive_path": "",
        "format": "LEGACY_NSE_CSV_ZIP" if day < CUTOVER else "UDIFF_NSE_CSV_ZIP",
        "status": "SOURCE_UNAVAILABLE", "csv_members": [], "error": "",
    }
    try:
        try:
            http.get("https://www.nseindia.com/", timeout=15, headers=HEADERS)
        except Exception:
            pass
        response = http.get(url, timeout=30, headers=HEADERS)
        response.raise_for_status()
        payload = response.content
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not names:
                raise ValueError("ZIP contains no CSV member")
            first = archive.read(names[0])
            if not first.strip():
                raise ValueError("First CSV member is empty")
            header = next(csv.reader(io.StringIO(first.decode("utf-8-sig", errors="strict"))), [])
            if not header:
                raise ValueError("CSV member has no header row")
        quarter = (day.month - 1) // 3 + 1
        relative = Path("nse") / "bhavcopy" / f"year={day.year}" / f"quarter=Q{quarter}" / f"NSE_CM_bhavcopy_{day.strftime('%Y%m%d')}.zip"
        root = Path(output_root).resolve()
        target = (root / relative).resolve()
        if root not in target.parents:
            raise ValueError("Resolved archive path escapes output root")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        record.update({
            "retrieved_url": getattr(response, "url", url) or url,
            "byte_length": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
            "archive_path": relative.as_posix(), "status": "CAPTURED_UNREVIEWED",
            "csv_members": names, "first_csv_header": header,
        })
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def run_probe(dates: list[str], output_root: str | Path, client: Any | None = None) -> dict[str, Any]:
    if not dates:
        raise ValueError("At least one NSE session date is required")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    records = [probe_one(item, root, client=client) for item in dates]
    captured = sum(item["status"] == "CAPTURED_UNREVIEWED" for item in records)
    report = {
        "schema_version": 1, "source_id": "NSE_DAILY_CM_BHAVCOPY",
        "dates_requested": len(records), "dates_captured": captured,
        "dates_failed": len(records) - captured, "capture_complete": captured == len(records),
        "promotion_ready": False, "records": records,
        "note": "Raw files are captured but not yet parsed or independently reviewed. Bhavcopy proves a traded symbol/series observation on a date; it is not a complete listing master or a continuous identity interval.",
    }
    (root / "bhavcopy_probe_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_probe(args.dates, args.output)
    print(json.dumps({k: report[k] for k in ("dates_requested", "dates_captured", "dates_failed", "capture_complete", "promotion_ready")}, indent=2))
    return 0 if report["capture_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
