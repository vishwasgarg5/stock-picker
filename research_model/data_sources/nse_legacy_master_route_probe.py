"""Probe NSE's documented monthly historical Masters archive route.

The route is intentionally treated as unverified until a live response is a
valid gzip payload. The PDF documents the relative path and monthly snapshot
semantics, but not the archive host/root URL.
"""
from __future__ import annotations

import argparse
import calendar
import gzip
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import requests

BASE_CANDIDATES = (
    "https://archives.nseindia.com/content/historical/",
    "https://nsearchives.nseindia.com/content/historical/",
    "https://archives.nseindia.com/",
    "https://nsearchives.nseindia.com/",
)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
    "Accept": "application/octet-stream,*/*",
    "Referer": "https://www.nseindia.com/all-reports",
}


def _month_path(effective_month: str) -> str:
    try:
        month = date.fromisoformat(effective_month + "-01")
    except ValueError as exc:
        raise ValueError(f"Invalid effective month {effective_month!r}; expected YYYY-MM") from exc
    snapshot = date(month.year, month.month, 1).toordinal() - 1
    snapshot_date = date.fromordinal(snapshot)
    month_name = calendar.month_abbr[month.month]
    return (
        f"{month:%Y%m}/Masters/{month.year}/{month_name}/"
        f"{snapshot_date:%Y%m%d}.gz"
    )


def probe_effective_month(
    effective_month: str,
    output_root: str | Path,
    client: Any | None = None,
) -> dict[str, Any]:
    relative_path = _month_path(effective_month)
    http = client or requests.Session()
    record: dict[str, Any] = {
        "effective_month": effective_month,
        "document_relative_path": relative_path,
        "candidate_urls": [],
        "retrieved_url": "",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "byte_length": 0,
        "sha256": "",
        "archive_path": "",
        "status": "NOT_FOUND",
        "error": "",
    }
    try:
        try:
            http.get("https://www.nseindia.com/", timeout=15, headers=HEADERS)
        except Exception:
            pass
        errors = []
        for base in BASE_CANDIDATES:
            url = base + relative_path
            record["candidate_urls"].append(url)
            try:
                response = http.get(url, timeout=25, headers=HEADERS)
                response.raise_for_status()
                payload = response.content
                if not payload.startswith(b"\x1f\x8b"):
                    raise ValueError("HTTP 200 response was not a gzip archive")
                decompressed = gzip.decompress(payload)
                if not decompressed.strip():
                    raise ValueError("gzip archive decompressed to empty content")
                month = date.fromisoformat(effective_month + "-01")
                quarter = (month.month - 1) // 3 + 1
                relative = Path("nse") / "masters" / f"year={month.year}" / f"quarter=Q{quarter}" / f"NSE_CM_historical_master_{relative_path.rsplit('/', 1)[-1]}"
                root = Path(output_root).resolve()
                target = (root / relative).resolve()
                if root not in target.parents:
                    raise ValueError("Resolved archive path escapes output root")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
                record.update({
                    "retrieved_url": getattr(response, "url", url) or url,
                    "byte_length": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "archive_path": relative.as_posix(),
                    "status": "CAPTURED_UNREVIEWED",
                    "decompressed_byte_length": len(decompressed),
                })
                break
            except Exception as exc:
                errors.append(f"{url}: {type(exc).__name__}: {exc}")
        else:
            record["error"] = " | ".join(errors)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def run_route_probe(effective_months: list[str], output_root: str | Path, client: Any | None = None) -> dict[str, Any]:
    if not effective_months:
        raise ValueError("At least one effective month is required")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    records = [probe_effective_month(item, root, client=client) for item in effective_months]
    captured = sum(item["status"] == "CAPTURED_UNREVIEWED" for item in records)
    report = {
        "schema_version": 1,
        "source_id": "NSE_HISTORICAL_MONTHLY_MASTERS",
        "source_status": "DISCOVERY_ONLY",
        "effective_months_requested": len(records),
        "snapshots_captured": captured,
        "snapshots_failed": len(records) - captured,
        "route_verified": captured == len(records),
        "promotion_ready": False,
        "records": records,
        "note": (
            "NSE's historical-data note documents monthly Masters snapshots and a relative "
            "path, but this probe independently tests candidate archive roots. Captures "
            "remain unreviewed and do not by themselves establish complete identity intervals."
        ),
    }
    (root / "legacy_master_route_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effective-months", nargs="+", required=True, help="Months such as 1999-03 or 2024-02")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_route_probe(args.effective_months, args.output)
    print(json.dumps({
        "effective_months_requested": report["effective_months_requested"],
        "snapshots_captured": report["snapshots_captured"],
        "snapshots_failed": report["snapshots_failed"],
        "route_verified": report["route_verified"],
        "promotion_ready": report["promotion_ready"],
    }, indent=2))
    return 0 if report["route_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
