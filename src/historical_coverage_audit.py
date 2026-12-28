"""Per-symbol historical OHLCV coverage audit for the active stock universe.

The audit measures observed bars, expected NSE sessions, history-depth bands and
minimum feature readiness. It never fills or fabricates historical observations.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
UNIVERSE_FILE = DATA / "universe.csv"
HISTORY_FILE = DATA / "ohlcv.csv"
LISTING_MASTER_FILE = DATA / "nse_listing_master.csv"
REPORT_JSON = DATA / "historical_coverage_audit.json"
REPORT_CSV = DATA / "historical_coverage_audit.csv"
SESSIONS_PER_YEAR = 252
MIN_TRAINING_SESSIONS = 50
# Historical OHLCV is intentionally bounded to this research window. Listing
# history before it must not be reported as missing observations.
RESEARCH_START_DATE = pd.Timestamp("2018-01-01")


HISTORICAL_NSE_SPECIAL_SESSIONS = {
    "2019-10-27": "https://nsearchives.nseindia.com/content/circulars/CMTR42403.pdf",
    "2020-11-14": "https://nsearchives.nseindia.com/content/circulars/FAOP46231.pdf",
    "2025-02-01": "https://nsearchives.nseindia.com/content/circulars/CMTR65729.pdf",
}


def calendar_exception_dates(data_dir: Path | None = None) -> tuple[set[pd.Timestamp], set[pd.Timestamp]]:
    """Return confirmed special sessions and official full-day holidays."""
    directory = Path(data_dir) if data_dir is not None else DATA
    path = directory / "nse_market_calendar.json"
    holidays: set[pd.Timestamp] = set()
    special = {pd.Timestamp(day) for day in HISTORICAL_NSE_SPECIAL_SESSIONS}
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("exchange") != "NSE" or payload.get("segment") != "CM":
            raise ValueError("Special-session calendar must explicitly target NSE Capital Market")
        for entry in payload.get("holidays", []):
            day = pd.to_datetime(entry.get("date"), errors="coerce")
            if pd.isna(day):
                raise ValueError(f"Invalid date in NSE holiday calendar: {entry!r}")
            holidays.add(pd.Timestamp(day).normalize())
        for entry in payload.get("special_sessions", []):
            if str(entry.get("status", "CONFIRMED")).upper() != "CONFIRMED":
                continue
            day = pd.to_datetime(entry.get("date"), errors="coerce")
            if pd.isna(day):
                raise ValueError(f"Invalid date in NSE special-session calendar: {entry!r}")
            special.add(pd.Timestamp(day).normalize())
    return special, holidays


def _expected_sessions(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Return NSE sessions including confirmed weekend overrides; never infer holidays."""
    calendar = mcal.get_calendar("NSE")
    schedule = calendar.schedule(start_date=start.date(), end_date=end.date())
    sessions = pd.DatetimeIndex(schedule.index).tz_localize(None).normalize()
    special, _ = calendar_exception_dates()
    special = {day for day in special if start.normalize() <= day <= end.normalize()}
    if special:
        sessions = sessions.union(pd.DatetimeIndex(sorted(special))).sort_values()
    return sessions



def _add_listing_coverage(detail: pd.DataFrame, valid: pd.DataFrame, listing_master: pd.DataFrame | None) -> pd.DataFrame:
    """Measure history from verified listing dates; never infer a listing date from OHLCV."""
    listing_map = {}
    if listing_master is not None and not listing_master.empty and {"symbol", "listing_date"}.issubset(listing_master.columns):
        lm = listing_master[["symbol", "listing_date"]].copy()
        lm["symbol"] = lm["symbol"].astype(str).str.upper().str.strip()
        lm["listing_date"] = pd.to_datetime(lm["listing_date"], errors="coerce").dt.tz_localize(None).dt.normalize()
        lm = lm.dropna(subset=["listing_date"]).drop_duplicates("symbol", keep="last")
        listing_map = dict(zip(lm["symbol"], lm["listing_date"]))
    additions = []
    for row in detail.to_dict("records"):
        symbol = str(row["symbol"]).upper()
        listing = listing_map.get(symbol)
        first, last = pd.to_datetime(row.get("first_date"), errors="coerce"), pd.to_datetime(row.get("last_date"), errors="coerce")
        item = {"listing_date": listing.date().isoformat() if listing is not None else None,
                "listing_expected_start": None, "expected_sessions_since_listing": None,
                "observed_sessions_since_listing": None, "calendar_sessions_without_ohlcv_since_listing": None,
                "listing_to_first_bar_gap_sessions": None, "history_starts_at_first_possible_session": None,
                "listing_history_status": "LISTING_DATE_UNKNOWN"}
        if listing is not None:
            if pd.isna(first) or pd.isna(last):
                item["listing_history_status"] = "NO_HISTORY_SINCE_LISTING"
            elif first < listing:
                item["listing_history_status"] = "DATA_PRECEDES_LISTING_DATE"
            elif last < listing:
                item["listing_history_status"] = "NO_POST_LISTING_HISTORY"
            else:
                expected_start = max(listing, RESEARCH_START_DATE)
                expected = _expected_sessions(expected_start, last)
                dates = pd.to_datetime(valid.loc[valid["symbol"].astype(str).str.upper().eq(symbol), "date"], errors="coerce").dropna()
                observed = pd.DatetimeIndex(dates.dt.tz_localize(None).dt.normalize().unique()).intersection(expected)
                leading = expected[expected < first]
                aligned = bool(len(expected) and first.normalize() == expected[0])
                item.update({"listing_expected_start": expected[0].date().isoformat() if len(expected) else None,
                    "expected_sessions_since_listing": int(len(expected)),
                    "observed_sessions_since_listing": int(len(observed)),
                    "calendar_sessions_without_ohlcv_since_listing": int(max(0,len(expected)-len(observed))),
                    "listing_to_first_bar_gap_sessions": int(len(leading)),
                    "history_starts_at_first_possible_session": aligned,
                    "listing_history_status": "STARTS_AT_FIRST_POSSIBLE_SESSION" if aligned else "STARTS_AFTER_LISTING_DATE_REVIEW"})
        additions.append(item)
    return pd.concat([detail.reset_index(drop=True),pd.DataFrame(additions)],axis=1)


def audit_history(
    universe: pd.DataFrame,
    history: pd.DataFrame,
    listing_master: pd.DataFrame | None = None,
    listing_snapshot_metadata: dict[str, Any] | None = None,
    ohlcv_input_sha256: str | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    if "symbol" not in universe.columns:
        raise ValueError("Universe file must contain a symbol column")
    symbols = (
        universe["symbol"].dropna().astype(str).str.upper().str.strip()
        .loc[lambda values: values.ne("") & ~values.str.startswith("DUMMY")]
        .drop_duplicates().tolist()
    )
    if not symbols:
        raise ValueError("Universe contains no valid symbols")

    required = {"date", "symbol", "open", "high", "low", "close", "volume"}
    missing_columns = sorted(required.difference(history.columns))
    if missing_columns:
        history = pd.DataFrame(columns=sorted(required))
    else:
        history = history.copy()
        history["date"] = pd.to_datetime(history["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
        history["symbol"] = history["symbol"].astype(str).str.upper().str.strip()
        for col in ["open", "high", "low", "close", "volume"]:
            history[col] = pd.to_numeric(history[col], errors="coerce")
        history = history.dropna(subset=["date", "symbol"])

    relevant = history[history["symbol"].isin(symbols)].copy() if not history.empty else history
    valid = relevant
    if not valid.empty and {"open", "high", "low", "close", "volume"}.issubset(valid.columns):
        prices = valid[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
        valid = valid.loc[np.isfinite(prices).all(axis=1) & (prices[:, :4] > 0).all(axis=1) & (prices[:, 4] >= 0)].copy()
        valid = valid.loc[
            valid["high"].ge(valid[["open", "close"]].max(axis=1))
            & valid["low"].le(valid[["open", "close"]].min(axis=1))
        ].copy()

    from .listing_master import normalise_listing_master_frame
    if listing_master is not None:
        listing_master = normalise_listing_master_frame(listing_master)
    listing_map = (dict(zip(listing_master["symbol"], listing_master["listing_date"]))
                   if listing_master is not None else {})
    pre_listing_rows = 0
    if not valid.empty and listing_map:
        listing_dates = valid["symbol"].map(listing_map)
        pre_listing_mask = listing_dates.notna() & valid["date"].lt(listing_dates)
        pre_listing_rows = int(pre_listing_mask.sum())
        valid = valid.loc[~pre_listing_mask].copy()
    snapshot_meta = listing_snapshot_metadata or (
        getattr(listing_master, "attrs", {}).get("listing_master_snapshot", {})
        if listing_master is not None else {}
    )

    if valid.empty:
        rows = [{
            "symbol": symbol, "first_date": None, "last_date": None,
            "observed_sessions": 0, "expected_sessions": 0, "missing_sessions": None,
            "session_coverage_pct": 0.0, "history_years": 0.0,
            "at_least_1y": False, "at_least_3y": False,
            "at_least_5y": False, "at_least_8y": False,
            "training_ready_50_sessions": False, "status": "NO_HISTORY",
        } for symbol in symbols]
        detail = _add_listing_coverage(pd.DataFrame(rows), pd.DataFrame(columns=["date","symbol"]), listing_master)
        summary = {
            "status": "BLOCKED_NO_HISTORY", "universe_symbols": len(symbols),
            "symbols_with_history": 0, "symbols_without_history": len(symbols),
            "history_start": None, "history_end": None, "total_valid_rows": 0,
            "minimum_training_sessions": MIN_TRAINING_SESSIONS,
            "depth_bands": {"1y": 0, "3y": 0, "5y": 0, "8y": 0},
            "missing_universe_symbols": symbols,
            "invalid_or_excluded_rows": int(len(relevant) - pre_listing_rows),
            "pre_listing_rows_excluded": pre_listing_rows,
            "listing_master_snapshot_sha256": snapshot_meta.get("snapshot_sha256"),
            "ohlcv_input_sha256": ohlcv_input_sha256,
            "calendar": "NSE exchange sessions",
            "note": "No OHLCV observations found; no history was inferred or imputed.",
        }
        return summary, detail

    overall_end = valid["date"].max()
    overall_start = valid["date"].min()
    calendar = mcal.get_calendar("NSE")
    expected_all = _expected_sessions(overall_start, overall_end)
    records = []
    for symbol in symbols:
        stock = valid.loc[valid["symbol"] == symbol].drop_duplicates("date").sort_values("date")
        if stock.empty:
            records.append({
                "symbol": symbol, "first_date": None, "last_date": None,
                "observed_sessions": 0, "expected_sessions": 0, "missing_sessions": None,
                "session_coverage_pct": 0.0, "history_years": 0.0,
                "at_least_1y": False, "at_least_3y": False,
                "at_least_5y": False, "at_least_8y": False,
                "training_ready_50_sessions": False, "status": "NO_HISTORY",
            })
            continue
        first = stock["date"].min()
        last = stock["date"].max()
        expected = _expected_sessions(first, last)
        observed_dates = pd.DatetimeIndex(stock["date"].drop_duplicates())
        observed_in_range = observed_dates.intersection(expected)
        expected_count = len(expected)
        observed_count = len(observed_in_range)
        count = len(stock)
        years = count / SESSIONS_PER_YEAR
        records.append({
            "symbol": symbol,
            "first_date": first.date().isoformat(),
            "last_date": last.date().isoformat(),
            "observed_sessions": count,
            "expected_sessions": expected_count,
            "missing_sessions": max(0, expected_count - observed_count),
            "session_coverage_pct": round(observed_count / expected_count * 100, 2) if expected_count else 0.0,
            "history_years": round(years, 2),
            "at_least_1y": count >= SESSIONS_PER_YEAR,
            "at_least_3y": count >= 3 * SESSIONS_PER_YEAR,
            "at_least_5y": count >= 5 * SESSIONS_PER_YEAR,
            "at_least_8y": count >= 8 * SESSIONS_PER_YEAR,
            "training_ready_50_sessions": count >= MIN_TRAINING_SESSIONS,
            "status": "PASS" if count >= MIN_TRAINING_SESSIONS else "INSUFFICIENT_HISTORY",
        })

    detail = pd.DataFrame(records).sort_values(
        ["observed_sessions", "symbol"], ascending=[True, True]
    ).reset_index(drop=True)
    detail = _add_listing_coverage(detail, valid, listing_master)
    counts = {
        f"{years}y": int(detail[f"at_least_{years}y"].sum())
        for years in (1, 3, 5, 8)
    }
    with_history = int((detail["observed_sessions"] > 0).sum())
    summary = {
        "status": "PASS" if with_history == len(symbols) and bool(detail["training_ready_50_sessions"].all()) else "REVIEW_REQUIRED",
        "universe_symbols": len(symbols),
        "symbols_with_history": with_history,
        "symbols_without_history": len(symbols) - with_history,
        "symbols_training_ready_50_sessions": int(detail["training_ready_50_sessions"].sum()),
        "history_start": overall_start.date().isoformat(),
        "history_end": overall_end.date().isoformat(),
        "total_valid_rows": int(len(valid)),
        "minimum_training_sessions": MIN_TRAINING_SESSIONS,
        "depth_bands": counts,
        "median_observed_sessions": int(detail["observed_sessions"].median()),
        "median_history_years": round(float(detail["history_years"].median()), 2),
        "missing_universe_symbols": detail.loc[detail["observed_sessions"] == 0, "symbol"].tolist(),
        "symbols_with_verified_listing_date": int(detail["listing_date"].notna().sum()),
        "symbols_without_verified_listing_date": detail.loc[detail["listing_date"].isna(), "symbol"].tolist(),
        "listing_history_status_counts": {str(k): int(v) for k, v in detail["listing_history_status"].value_counts(dropna=False).items()},
        "invalid_or_excluded_rows": int(len(relevant) - pre_listing_rows - len(valid)),
        "pre_listing_rows_excluded": pre_listing_rows,
        "listing_master_snapshot_sha256": snapshot_meta.get("snapshot_sha256"),
        "ohlcv_input_sha256": ohlcv_input_sha256,
        "calendar": "NSE exchange sessions",
        "note": "History is measured from verified NSE listing dates where available. Pre-listing dates are excluded; calendar sessions without OHLCV are review indicators, not proof of missing trades because a security may not trade every session.",
    }
    return summary, detail


def run() -> dict[str, Any]:
    universe = pd.read_csv(UNIVERSE_FILE)
    try:
        ohlcv_input_sha256 = hashlib.sha256(HISTORY_FILE.read_bytes()).hexdigest()
        history = pd.read_csv(HISTORY_FILE, parse_dates=["date"])
    except (FileNotFoundError, pd.errors.EmptyDataError):
        history = pd.DataFrame()
        ohlcv_input_sha256 = None
    from .listing_master import refresh_listing_master
    symbols = universe["symbol"].dropna().astype(str).str.upper().str.strip().unique().tolist()
    listing_refresh = refresh_listing_master(symbols)
    from .listing_master import load_listing_master_snapshot
    try:
        listing_master, snapshot_metadata = load_listing_master_snapshot(LISTING_MASTER_FILE)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        listing_master = pd.DataFrame(columns=["symbol", "listing_date"])
        snapshot_metadata = {"snapshot_sha256": None, "source": str(LISTING_MASTER_FILE), "row_count": 0}
    summary, detail = audit_history(universe, history, listing_master, snapshot_metadata, ohlcv_input_sha256)
    summary["listing_master_snapshot"] = snapshot_metadata
    summary["listing_master_refresh"] = listing_refresh
    summary["listing_master_file"] = str(LISTING_MASTER_FILE.relative_to(ROOT))
    summary["detail_file"] = str(REPORT_CSV.relative_to(ROOT))
    REPORT_JSON.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    detail.to_csv(REPORT_CSV, index=False)
    print(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    run()
