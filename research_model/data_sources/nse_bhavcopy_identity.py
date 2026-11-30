"""Parse daily NSE bhavcopy identity observations across the 2024 UDiFF cutover.

Each row is an observation for the source trading date, not a continuous
validity interval. ISIN quality is explicitly classified; invalid placeholders
are retained for review and never promoted to verified identity.
"""
from __future__ import annotations

import csv
import io
import zipfile
from datetime import datetime
from typing import Any

from research_model.data.validate_identity_history import valid_isin

LEGACY_REQUIRED = {"SYMBOL", "SERIES", "TIMESTAMP", "ISIN"}
UDIFF_REQUIRED = {"TradDt", "FinInstrmId", "FinInstrmTp", "ISIN", "TckrSymb", "SctySrs"}


def _normalise_date(value: str, source_format: str) -> str:
    raw = (value or "").strip()
    try:
        if source_format == "LEGACY":
            return datetime.strptime(raw, "%d-%b-%Y").date().isoformat()
        return datetime.strptime(raw, "%Y-%m-%d").date().isoformat()
    except ValueError as exc:
        raise ValueError(f"Invalid {source_format} bhavcopy date {raw!r}") from exc


def parse_nse_bhavcopy_identity(
    payload: bytes,
    expected_date: str,
    source_url: str,
    document_sha256: str,
    retrieved_at_utc: str,
) -> list[dict[str, Any]]:
    if not source_url.startswith("https://"):
        raise ValueError("source_url must use HTTPS")
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"Expected exactly one CSV in bhavcopy ZIP; found {len(members)}")
            content = archive.read(members[0]).decode("utf-8-sig")
    except (zipfile.BadZipFile, UnicodeError) as exc:
        raise ValueError("Bhavcopy must be a valid ZIP containing UTF-8 CSV") from exc

    reader = csv.DictReader(io.StringIO(content))
    columns = set(reader.fieldnames or [])
    if LEGACY_REQUIRED.issubset(columns):
        source_format = "LEGACY"
        date_column, symbol_column, series_column = "TIMESTAMP", "SYMBOL", "SERIES"
    elif UDIFF_REQUIRED.issubset(columns):
        source_format = "UDIFF"
        date_column, symbol_column, series_column = "TradDt", "TckrSymb", "SctySrs"
    else:
        raise ValueError("Unrecognized NSE bhavcopy schema; neither legacy nor UDiFF identity columns found")

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for line, raw in enumerate(reader, start=2):
        observed_date = _normalise_date(raw.get(date_column, ""), source_format)
        if observed_date != expected_date:
            raise ValueError(
                f"row {line}: source date {observed_date} does not match expected date {expected_date}"
            )
        symbol = (raw.get(symbol_column) or "").strip().upper()
        series = (raw.get(series_column) or "").strip().upper()
        isin = (raw.get("ISIN") or "").strip().upper()
        if not symbol or not series:
            raise ValueError(f"row {line}: missing symbol or series")
        isin_status = "MISSING" if not isin else ("VALID_CHECKSUM" if valid_isin(isin) else "INVALID_FORMAT_OR_CHECKSUM")
        token = (raw.get("FinInstrmId") or "").strip() if source_format == "UDIFF" else ""
        instrument_type = (raw.get("FinInstrmTp") or "").strip() if source_format == "UDIFF" else ""
        key = (observed_date, symbol, series, isin)
        if key in seen:
            raise ValueError(f"row {line}: duplicate date/symbol/series/ISIN observation {key}")
        seen.add(key)
        rows.append({
            "observed_on": observed_date,
            "symbol": symbol,
            "series": series,
            "isin": isin,
            "isin_status": isin_status,
            "security_token": token,
            "instrument_type": instrument_type,
            "source_format": source_format,
            "source_url": source_url,
            "source_document_sha256": document_sha256,
            "retrieved_at_utc": retrieved_at_utc,
        })
    if not rows:
        raise ValueError("Bhavcopy contains no identity observations")
    return rows
