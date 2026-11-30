"""Parser for NSE's public daily CM MII security-master CSV.GZ format.

The parser preserves the report snapshot date separately from listing/removal
dates. It never turns a single snapshot into a historical validity interval.
"""
from __future__ import annotations

import csv
import gzip
import io
from datetime import date, timedelta
from typing import Any

from research_model.data.validate_identity_history import valid_isin

REQUIRED_COLUMNS = {
    "FinInstrmId", "TckrSymb", "SctySrs", "FinInstrmNm", "ISIN",
    "ListgDt", "RmvlDt", "RadmssnDt", "DelFlg",
}
EPOCH = date(1980, 1, 1)


def parse_nse_long_date(value: str | int | None) -> str | None:
    raw = str(value or "").strip()
    if not raw or raw in {"0", "0.0"}:
        return None
    try:
        seconds = int(float(raw))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid NSE LONG date value: {raw!r}") from exc
    if seconds < 0:
        raise ValueError(f"Negative NSE LONG date value: {raw!r}")
    try:
        return (EPOCH + timedelta(seconds=seconds)).isoformat()
    except OverflowError as exc:
        raise ValueError(f"NSE LONG date is outside supported range: {raw!r}") from exc


def parse_nse_mii_security_file(
    payload: bytes,
    snapshot_date: str,
    source_url: str,
) -> list[dict[str, Any]]:
    try:
        date.fromisoformat(snapshot_date)
    except ValueError as exc:
        raise ValueError("snapshot_date must use YYYY-MM-DD") from exc
    if not source_url.startswith("https://"):
        raise ValueError("source_url must use HTTPS")
    try:
        decoded = gzip.decompress(payload).decode("utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ValueError("NSE MII security file must be valid gzip UTF-8 CSV") from exc

    reader = csv.DictReader(io.StringIO(decoded))
    columns = set(reader.fieldnames or [])
    missing = sorted(REQUIRED_COLUMNS - columns)
    if missing:
        raise ValueError("NSE MII CSV missing required columns: " + ", ".join(missing))

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for line, raw in enumerate(reader, start=2):
        symbol = (raw.get("TckrSymb") or "").strip().upper()
        series = (raw.get("SctySrs") or "").strip().upper()
        isin = (raw.get("ISIN") or "").strip().upper()
        token = (raw.get("FinInstrmId") or "").strip()
        if not symbol or not series or not token:
            raise ValueError(f"row {line}: missing security token, symbol or series")
        isin_status = "MISSING" if not isin else ("VALID_CHECKSUM" if valid_isin(isin) else "INVALID_FORMAT_OR_CHECKSUM")
        key = (symbol, series, isin)
        if key in seen:
            raise ValueError(f"row {line}: duplicate symbol/series/ISIN identity {key}")
        seen.add(key)

        rows.append({
            "snapshot_date": snapshot_date,
            "source_url": source_url,
            "security_token": token,
            "symbol": symbol,
            "series": series,
            "security_name": (raw.get("FinInstrmNm") or "").strip(),
            "isin": isin,
            "isin_status": isin_status,
            # Preserve the exchange's raw instrument-type flag. Its meaning
            # must be interpreted against the applicable NSE schema version.
            "security_type_flag": (raw.get("SctyTpFlg") or "").strip(),
            "listing_date": parse_nse_long_date(raw.get("ListgDt")),
            "removal_date": parse_nse_long_date(raw.get("RmvlDt")),
            "readmission_date": parse_nse_long_date(raw.get("RadmssnDt")),
            "deleted_flag": (raw.get("DelFlg") or "").strip().upper(),
            "permitted_to_trade": (raw.get("PrtdToTrad") or "").strip(),
            "normal_market_status": (raw.get("SctyStsNrmlMkt") or "").strip(),
            "normal_market_eligibility": (raw.get("ElgbltyNrmlMkt") or "").strip(),
        })
    if not rows:
        raise ValueError("NSE MII security file contains no detail records")
    return rows
