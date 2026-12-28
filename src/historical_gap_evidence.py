"""Independently verify missing OHLCV sessions against official NSE bhavcopies.

This is a read-only audit. It does not repair or mutate the research OHLCV file.
"""
from __future__ import annotations
import argparse
from datetime import date
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile
import numpy as np
import pandas as pd
import requests
from .historical_coverage_audit import RESEARCH_START_DATE, _expected_sessions
from .listing_master import normalise_listing_master_frame

ROOT = Path(__file__).resolve().parents[1]
NSE_UDIFF_CUTOVER = pd.Timestamp("2024-07-08")
NSE_REPORT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
    "Accept": "text/csv,application/zip,application/octet-stream,*/*",
    "Referer": "https://www.nseindia.com/all-reports",
}

def _normalise_date(value: str | date | pd.Timestamp) -> pd.Timestamp:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"Invalid NSE bhavcopy date: {value!r}")
    return pd.Timestamp(parsed).normalize()

def expected_bhavcopy_url(session_date: str | date | pd.Timestamp) -> str:
    """Return the NSE daily cash-market bhavcopy URL for a trading session."""
    day = _normalise_date(session_date)
    if day >= NSE_UDIFF_CUTOVER:
        return ("https://nsearchives.nseindia.com/content/cm/"
                f"BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv.zip")
    month = day.strftime("%b").upper()
    return (f"https://nsearchives.nseindia.com/content/historical/EQUITIES/{day:%Y}/{month}/"
            f"cm{day:%d}{month}{day:%Y}bhav.csv.zip")

def parse_bhavcopy_symbols(payload: bytes) -> set[str]:
    """Extract traded symbols from either legacy or UDiFF NSE zipped CSV."""
    if not payload:
        raise ValueError("Empty NSE bhavcopy payload")
    raw = payload
    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if not names:
                raise ValueError("NSE bhavcopy ZIP contains no CSV file")
            raw = archive.read(names[0])
    frame = pd.read_csv(io.BytesIO(raw), low_memory=False)
    def key(value: object) -> str:
        return "".join(ch for ch in str(value).lower() if ch.isalnum())
    columns = {key(column): column for column in frame.columns}
    symbol_column = next((columns[name] for name in ("tckrsymb", "symbol", "tradingsymbol") if name in columns), None)
    if symbol_column is None:
        raise ValueError(f"NSE bhavcopy has no recognised symbol column: {list(frame.columns)}")
    symbols = frame[symbol_column].dropna().astype(str).str.upper().str.strip()
    return {symbol for symbol in symbols if symbol and symbol not in {"NAN", "NONE"}}

def derive_missing_pairs(universe: pd.DataFrame, history: pd.DataFrame, listing_master: pd.DataFrame) -> pd.DataFrame:
    """Derive every missing NSE-session/symbol pair from the frozen inputs."""
    required_history = {"date", "symbol", "open", "high", "low", "close", "volume"}
    if "symbol" not in universe or not required_history.issubset(history.columns):
        raise ValueError("Universe or OHLCV input is missing required columns")
    symbols = sorted(set(universe.symbol.dropna().astype(str).str.upper().str.strip()) - {""})
    if not symbols:
        raise ValueError("Universe contains no valid symbols")
    listings = normalise_listing_master_frame(listing_master)
    listings = listings.loc[listings.symbol.isin(symbols)].copy()
    listings["listing_date"] = pd.to_datetime(listings.listing_date, errors="coerce")
    listing_map = dict(zip(listings.symbol, listings.listing_date))
    unknown = sorted(s for s in symbols if s not in listing_map or pd.isna(listing_map[s]))
    if unknown:
        raise ValueError(f"Verified listing date missing for universe symbols: {unknown}")
    x = history.copy()
    x["symbol"] = x.symbol.astype(str).str.upper().str.strip()
    x = x.loc[x.symbol.isin(symbols)].copy()
    x["date"] = pd.to_datetime(x.date, errors="coerce").dt.tz_localize(None).dt.normalize()
    if x.duplicated(["symbol", "date"]).any():
        raise ValueError("Duplicate OHLCV (symbol, date) keys")
    for column in ("open", "high", "low", "close", "volume"):
        x[column] = pd.to_numeric(x[column], errors="coerce")
    numeric = x[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    valid_mask = (
        x.date.notna() & x.symbol.isin(symbols)
        & pd.Series(pd.notna(numeric).all(axis=1), index=x.index)
        & pd.Series(np.isfinite(numeric).all(axis=1), index=x.index)
        & x[["open", "high", "low", "close"]].gt(0).all(axis=1)
        & x.volume.ge(0)
        & x.high.ge(x[["open", "close"]].max(axis=1))
        & x.low.le(x[["open", "close"]].min(axis=1))
    )
    if not valid_mask.all():
        raise ValueError(f"Invalid OHLCV rows prevent independent gap verification: {int((~valid_mask).sum())}")
    x = x.loc[x.symbol.isin(symbols)].copy()
    end = x.date.max()
    if pd.isna(end):
        raise ValueError("OHLCV input has no valid dates")
    start = min(max(pd.Timestamp(listing_map[s]).normalize(), RESEARCH_START_DATE) for s in symbols)
    all_sessions = _expected_sessions(start, end)
    observed = {symbol: set(group.date.dt.normalize()) for symbol, group in x.groupby("symbol", sort=False)}
    rows = []
    for symbol in symbols:
        symbol_start = max(pd.Timestamp(listing_map[symbol]).normalize(), RESEARCH_START_DATE)
        expected = all_sessions[(all_sessions >= symbol_start) & (all_sessions <= end)]
        present = observed.get(symbol, set())
        rows.extend({"date": day.date().isoformat(), "symbol": symbol} for day in expected if day not in present)
    result = pd.DataFrame(rows, columns=["date", "symbol"])
    if not result.empty and result.duplicated(["date", "symbol"]).any():
        raise ValueError("Derived missing-session pairs contain duplicate keys")
    return result.sort_values(["date", "symbol"]).reset_index(drop=True)

def classify_missing_pairs(pairs: pd.DataFrame, symbols_by_date: dict[str, set[str] | None]) -> pd.DataFrame:
    """Classify missing bars without treating an unavailable source as absence."""
    if not {"date", "symbol"}.issubset(pairs.columns):
        raise ValueError("Missing-pair input requires date and symbol columns")
    result = pairs[["date", "symbol"]].copy()
    result["date"] = pd.to_datetime(result.date, errors="coerce").dt.strftime("%Y-%m-%d")
    result["symbol"] = result.symbol.astype(str).str.upper().str.strip()
    if result.date.isna().any() or result.symbol.eq("").any():
        raise ValueError("Missing-pair input contains invalid date or symbol")
    if result.duplicated(["date", "symbol"]).any():
        raise ValueError("Duplicate missing-session (symbol, date) keys")
    statuses = []
    for row in result.itertuples(index=False):
        official = symbols_by_date.get(row.date)
        if official is None or row.date not in symbols_by_date:
            statuses.append("OFFICIAL_SOURCE_UNAVAILABLE")
        elif row.symbol in official:
            statuses.append("PRESENT_IN_OFFICIAL_BHAVCOPY_SOURCE_GAP")
        else:
            statuses.append("ABSENT_FROM_OFFICIAL_BHAVCOPY")
    result["evidence_status"] = statuses
    return result

def fetch_bhavcopy_symbols(session: requests.Session, session_date: str, retries: int = 3, delay: float = 0.25):
    """Fetch one official NSE bhavcopy; return None only when source is unavailable."""
    url = expected_bhavcopy_url(session_date)
    last_error = None
    for attempt in range(retries):
        try:
            response = session.get(url, timeout=35, headers=NSE_REPORT_HEADERS)
            response.raise_for_status()
            return parse_bhavcopy_symbols(response.content), url, None
        except Exception as exc:
            last_error = str(exc)
            if attempt + 1 < retries:
                time.sleep(delay * (attempt + 1))
    return None, url, last_error

def write_summary(path: Path, summary: dict) -> None:
    """Write a standards-compliant JSON summary with a real trailing newline."""
    Path(path).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

def run_audit(root: Path = ROOT, output_dir: Path | None = None) -> dict:
    """Verify frozen audit hashes, compare every gap with NSE bhavcopy, and write evidence."""
    root = Path(root)
    data = root / "data"
    history_path, listing_path = data / "ohlcv.csv", data / "nse_listing_master.csv"
    history_hash = hashlib.sha256(history_path.read_bytes()).hexdigest()
    listing_hash = hashlib.sha256(listing_path.read_bytes()).hexdigest()
    coverage = json.loads((data / "historical_coverage_audit.json").read_text(encoding="utf-8"))
    provenance = json.loads((data / "historical_listing_provenance_audit.json").read_text(encoding="utf-8"))
    for label, report in (("coverage", coverage), ("provenance", provenance)):
        if report.get("ohlcv_input_sha256") != history_hash:
            raise ValueError(f"{label} report OHLCV hash does not match frozen file")
        if report.get("listing_master_snapshot_sha256") != listing_hash:
            raise ValueError(f"{label} report listing-master hash does not match frozen file")
    if coverage.get("listing_master_snapshot_sha256") != provenance.get("listing_master_snapshot_sha256"):
        raise ValueError("Coverage and provenance listing-master hashes differ")
    if coverage.get("ohlcv_input_sha256") != provenance.get("ohlcv_input_sha256"):
        raise ValueError("Coverage and provenance OHLCV hashes differ")
    universe = pd.read_csv(data / "universe.csv", dtype=str)
    history = pd.read_csv(history_path, parse_dates=["date"])
    listing = pd.read_csv(listing_path, dtype=str)
    pairs = derive_missing_pairs(universe, history, listing)
    session = requests.Session()
    session.headers.update(NSE_REPORT_HEADERS)
    try:
        session.get("https://www.nseindia.com/", timeout=20)
    except Exception:
        pass
    symbols_by_date, source_urls, errors = {}, {}, {}
    for day in sorted(pairs.date.unique().tolist()):
        symbols, url, error = fetch_bhavcopy_symbols(session, day)
        symbols_by_date[day], source_urls[day] = symbols, url
        if error:
            errors[day] = error
    result = classify_missing_pairs(pairs, symbols_by_date)
    result["official_bhavcopy_url"] = result.date.map(source_urls)
    counts = result.evidence_status.value_counts().to_dict()
    unavailable = int(counts.get("OFFICIAL_SOURCE_UNAVAILABLE", 0))
    source_gaps = int(counts.get("PRESENT_IN_OFFICIAL_BHAVCOPY_SOURCE_GAP", 0))
    absent = int(counts.get("ABSENT_FROM_OFFICIAL_BHAVCOPY", 0))
    summary = {
        "status": "BLOCKED_SOURCE_UNAVAILABLE" if unavailable else ("REVIEW_REQUIRED" if source_gaps else "PASS"),
        "listing_master_sha256": listing_hash, "ohlcv_sha256": history_hash,
        "listing_master_rows": int(len(listing)), "universe_symbols": int(universe.symbol.nunique()),
        "missing_symbol_session_pairs": int(len(result)),
        "unique_bhavcopy_dates_requested": int(len(symbols_by_date)),
        "present_in_official_bhavcopy_source_gap": source_gaps,
        "absent_from_official_bhavcopy": absent,
        "official_source_unavailable": unavailable, "source_errors": errors,
        "interpretation": (
            "Presence in official NSE bhavcopy proves the stored OHLCV snapshot omitted a traded security-day. "
            "Absence means no symbol row was published in that day's bhavcopy; no price is inferred or imputed. "
            "Unavailable source dates remain unresolved."
        ),
    }
    target = Path(output_dir) if output_dir else root / "outputs" / "historical_gap_evidence"
    target.mkdir(parents=True, exist_ok=True)
    write_summary(target / "summary.json", summary)
    result.to_csv(target / "missing_session_evidence.csv", index=False)
    return summary

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    summary = run_audit(output_dir=args.output_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["status"] == "BLOCKED_SOURCE_UNAVAILABLE":
        raise SystemExit(2)

if __name__ == "__main__":
    main()
