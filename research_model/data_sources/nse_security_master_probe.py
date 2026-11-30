"""Capture exact official NSE daily CM security-master files for archive availability tests.

The probe stores original response bytes and hashes only. It deliberately does
not interpret fields or create identity intervals; parser mapping requires a
separate, documented schema-validation step.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import requests

SOURCE_ID = "NSE_DAILY_MII_SECURITY_FILE"
SOURCE_URL = "https://nsearchives.nseindia.com/content/cm/NSE_CM_security_{date}.csv.gz"
NSE_HOME = "https://www.nseindia.com/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
    "Accept": "application/octet-stream,text/csv,*/*",
    "Referer": "https://www.nseindia.com/all-reports",
    "Host": "nsearchives.nseindia.com",
}
MANIFEST_COLUMNS = [
    "session_date", "source_id", "venue", "canonical_url", "retrieved_url",
    "retrieved_at_utc", "content_type", "byte_length", "sha256",
    "archive_path", "capture_method", "capture_status", "error",
]


def _parse_session_date(value: str) -> date:
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid session date {value!r}; expected YYYY-MM-DD") from exc
    if parsed.isoformat() != value:
        raise ValueError(f"Non-canonical session date {value!r}")
    return parsed


def capture_one(
    session_date: str,
    output_root: str | Path,
    client: Any | None = None,
) -> dict[str, Any]:
    day = _parse_session_date(session_date)
    http = client or requests.Session()
    url = SOURCE_URL.format(date=day.strftime("%d%m%Y"))
    retrieved_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    record: dict[str, Any] = {
        "session_date": day.isoformat(),
        "source_id": SOURCE_ID,
        "venue": "NSE",
        "canonical_url": url,
        "retrieved_url": url,
        "retrieved_at_utc": retrieved_at,
        "content_type": "",
        "byte_length": 0,
        "sha256": "",
        "archive_path": "",
        "capture_method": "automated_https_get",
        "capture_status": "CAPTURE_FAILED",
        "error": "",
    }
    try:
        # NSE may require a session cookie. Bootstrap is best-effort; the
        # archive request remains authoritative and is always attempted.
        try:
            http.get(NSE_HOME, timeout=15, headers={
                "User-Agent": HEADERS["User-Agent"],
                "Accept": "text/html,*/*",
            })
        except Exception:
            pass
        response = http.get(url, timeout=30, headers=HEADERS)
        response.raise_for_status()
        payload = response.content
        if not payload:
            raise ValueError("NSE returned an empty security-master payload")
        if not payload.startswith(b"\x1f\x8b"):
            raise ValueError("NSE response is not a gzip file; refusing to archive an unexpected payload")
        try:
            gzip.decompress(payload)
        except OSError as exc:
            raise ValueError("NSE response has invalid gzip content") from exc

        quarter = (day.month - 1) // 3 + 1
        relative = Path("nse") / "cm" / f"year={day.year}" / f"quarter=Q{quarter}" / f"NSE_CM_security_{day.strftime('%d%m%Y')}.csv.gz"
        root = Path(output_root).resolve()
        target = (root / relative).resolve()
        if root not in target.parents:
            raise ValueError("Resolved archive path escapes output root")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)

        record.update({
            "retrieved_url": getattr(response, "url", url) or url,
            "content_type": response.headers.get("Content-Type", ""),
            "byte_length": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "archive_path": relative.as_posix(),
            "capture_status": "CAPTURED_UNREVIEWED",
        })
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def run_probe(dates: list[str], output_root: str | Path, client: Any | None = None) -> dict[str, Any]:
    if not dates:
        raise ValueError("At least one historical session date is required")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    records = [capture_one(item, root, client=client) for item in dates]

    manifest = root / "capture_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(records)

    successes = sum(item["capture_status"] == "CAPTURED_UNREVIEWED" for item in records)
    report = {
        "schema_version": 1,
        "source_id": SOURCE_ID,
        "source_status": "DISCOVERY_ONLY",
        "dates_requested": len(records),
        "dates_captured": successes,
        "dates_failed": len(records) - successes,
        "capture_complete": successes == len(records),
        "promotion_ready": False,
        "records": records,
        "note": (
            "Captured bytes are unreviewed source artifacts. This probe does not "
            "validate the exchange file schema, source authority, row semantics, "
            "or historical identity intervals."
        ),
    }
    (root / "probe_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", nargs="+", required=True, help="NSE session dates in YYYY-MM-DD format")
    parser.add_argument("--output", type=Path, required=True, help="Directory for immutable raw files and manifests")
    args = parser.parse_args()
    report = run_probe(args.dates, args.output)
    print(json.dumps({
        "dates_requested": report["dates_requested"],
        "dates_captured": report["dates_captured"],
        "dates_failed": report["dates_failed"],
        "capture_complete": report["capture_complete"],
        "promotion_ready": report["promotion_ready"],
    }, indent=2))
    return 0 if report["capture_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
