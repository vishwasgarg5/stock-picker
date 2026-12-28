"""Build a fail-closed, hash-bound accepted research panel."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .historical_coverage_audit import RESEARCH_START_DATE, _expected_sessions, calendar_exception_dates
from .listing_master import normalise_listing_master_frame
from .pipeline import FEATURE_COLUMNS, features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs" / "accepted_research_panel"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_panel_bytes(frame: pd.DataFrame) -> bytes:
    x = frame.copy()
    if "date" in x:
        x["date"] = pd.to_datetime(x.date).dt.strftime("%Y-%m-%d")
    if "target_date" in x:
        x["target_date"] = pd.to_datetime(x.target_date).dt.strftime("%Y-%m-%d")
    x = x.sort_values(["date", "symbol"], kind="mergesort").reset_index(drop=True)
    return x.to_csv(index=False, lineterminator="\n").encode("utf-8")


def build_accepted_panel(
    history: pd.DataFrame,
    universe: pd.DataFrame,
    listing_master: pd.DataFrame,
    gap_evidence: pd.DataFrame,
    *,
    ohlcv_sha256: str = "UNSPECIFIED",
    listing_master_sha256: str = "UNSPECIFIED",
    evidence_sha256: str = "UNSPECIFIED",
    code_commit_sha: str = "UNSPECIFIED",
) -> tuple[pd.DataFrame, dict]:
    """Keep only full 50-session contiguous lookbacks and exact next-session labels."""
    required = {"date", "symbol", "open", "high", "low", "close", "volume"}
    if not required.issubset(history.columns) or "symbol" not in universe:
        raise ValueError("Missing required universe or OHLCV columns")
    symbols = sorted(set(universe.symbol.dropna().astype(str).str.upper().str.strip()) - {""})
    listings = normalise_listing_master_frame(listing_master)
    listings = listings.loc[listings.symbol.isin(symbols)].copy()
    listings["listing_date"] = pd.to_datetime(listings.listing_date, errors="coerce").dt.normalize()
    listing_map = dict(zip(listings.symbol, listings.listing_date))
    unknown = sorted(s for s in symbols if s not in listing_map or pd.isna(listing_map[s]))
    if unknown:
        raise ValueError(f"Verified listing date missing for universe symbols: {unknown}")

    x = history.copy()
    x["symbol"] = x.symbol.astype(str).str.upper().str.strip()
    x = x.loc[x.symbol.isin(symbols)].copy()
    x["date"] = pd.to_datetime(x.date, errors="coerce").dt.tz_localize(None).dt.normalize()
    if x[["date", "symbol"]].isna().any().any() or x.symbol.eq("").any():
        raise ValueError("Invalid OHLCV date or symbol key")
    if x.duplicated(["symbol", "date"]).any():
        raise ValueError("Duplicate OHLCV (symbol, date) keys")

    listing_floor = {s: max(pd.Timestamp(listing_map[s]), RESEARCH_START_DATE) for s in symbols}
    pre_listing = x.apply(lambda r: r.date < listing_floor[r.symbol], axis=1)
    excluded_pre_listing = int(pre_listing.sum())
    x = x.loc[~pre_listing].copy()
    _, official_holidays = calendar_exception_dates()
    holiday_rows = x.date.isin(official_holidays)
    excluded_official_holiday_rows = int(holiday_rows.sum())
    x = x.loc[~holiday_rows].copy()
    for col in ("open", "high", "low", "close", "volume"):
        x[col] = pd.to_numeric(x[col], errors="coerce")
    values = x[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    valid = (
        pd.Series(np.isfinite(values).all(axis=1), index=x.index)
        & x[["open", "high", "low", "close"]].gt(0).all(axis=1)
        & x.volume.ge(0)
        & x.high.ge(x[["open", "close"]].max(axis=1))
        & x.low.le(x[["open", "close"]].min(axis=1))
    )
    if not valid.all():
        raise ValueError(f"Invalid OHLCV rows after listing-date exclusion: {int((~valid).sum())}")
    x = x.sort_values(["symbol", "date"], kind="mergesort").reset_index(drop=True)
    end = x.date.max()
    if pd.isna(end):
        raise ValueError("No post-listing OHLCV observations")
    sessions = pd.DatetimeIndex(_expected_sessions(min(listing_floor.values()), end)).normalize()
    session_set = set(sessions)
    if not set(x.date).issubset(session_set):
        outside = sorted(day.date().isoformat() for day in set(x.date) - session_set)
        raise ValueError(f"OHLCV contains dates outside the configured NSE session calendar: {outside[:30]} (total={len(outside)})")

    observed_by_symbol = {symbol: set(group.date) for symbol, group in x.groupby("symbol", sort=False)}
    expected_gap_keys = set()
    for symbol in symbols:
        symbol_sessions = sessions[(sessions >= listing_floor[symbol]) & (sessions <= end)]
        observed = observed_by_symbol.get(symbol, set())
        expected_gap_keys.update(
            (day.date().isoformat(), symbol) for day in symbol_sessions if day not in observed
        )
    evidence = gap_evidence.copy()
    if not {"date", "symbol", "evidence_status"}.issubset(evidence.columns):
        raise ValueError("Official gap evidence requires date, symbol and evidence_status")
    evidence["date"] = pd.to_datetime(evidence.date, errors="coerce").dt.strftime("%Y-%m-%d")
    evidence["symbol"] = evidence.symbol.astype(str).str.upper().str.strip()
    evidence_keys = set(zip(evidence.date.astype(str), evidence.symbol.astype(str)))
    if evidence.date.isna().any() or evidence.duplicated(["date", "symbol"]).any():
        raise ValueError("Invalid or duplicate official gap evidence keys")
    if evidence_keys != expected_gap_keys:
        raise ValueError(
            f"Official gap evidence does not cover frozen missing pairs "
            f"(missing={len(expected_gap_keys-evidence_keys)}, extra={len(evidence_keys-expected_gap_keys)})"
        )
    if evidence.evidence_status.eq("OFFICIAL_SOURCE_UNAVAILABLE").any():
        raise ValueError("Official source-unavailable gaps prevent panel acceptance")

    session_pos = {day: i for i, day in enumerate(sessions)}
    accepted_parts = []
    feature_input_rows = 0
    contiguous_runs = 0
    excluded_short_runs = 0
    for symbol in symbols:
        stock = x.loc[x.symbol.eq(symbol)].copy().sort_values("date").reset_index(drop=True)
        if stock.empty:
            continue
        stock["_session_pos"] = stock.date.map(session_pos)
        if stock._session_pos.isna().any():
            raise ValueError(f"{symbol} has a bar outside the NSE session index")
        stock["_run"] = stock._session_pos.diff().ne(1).cumsum()
        for _, run in stock.groupby("_run", sort=False):
            run = run.drop(columns=["_session_pos", "_run"]).reset_index(drop=True)
            if len(run) < 51:
                excluded_short_runs += len(run)
                continue
            contiguous_runs += 1
            feature_frame = features(run.copy())
            feature_input_rows += len(feature_frame)
            if "split_adjusted_close" not in feature_frame:
                raise ValueError("Feature pipeline did not produce split_adjusted_close")
            feature_frame["target_date"] = feature_frame.date.shift(-1)
            feature_frame["target_close_return"] = (
                feature_frame.split_adjusted_close.shift(-1) / feature_frame.split_adjusted_close - 1.0
            )
            # The first 49 observations lack a complete 50-session lookback;
            # the final observation lacks a next-session target.
            eligible = feature_frame.iloc[49:-1].copy()
            eligible = eligible.dropna(subset=FEATURE_COLUMNS + ["target_date", "target_close_return", "volatility20"])
            if not eligible.empty:
                accepted_parts.append(eligible)

    if not accepted_parts:
        raise ValueError("No observations meet the 50-session and exact-next-session acceptance rules")
    panel = pd.concat(accepted_parts, ignore_index=True)
    panel["date"] = pd.to_datetime(panel.date).dt.normalize()
    panel["target_date"] = pd.to_datetime(panel.target_date).dt.normalize()
    panel["symbol"] = panel.symbol.astype(str).str.upper().str.strip()
    if panel.duplicated(["date", "symbol"]).any():
        raise ValueError("Accepted panel contains duplicate date/symbol keys")
    if not (panel.target_date > panel.date).all():
        raise ValueError("Accepted panel contains non-forward target dates")
    panel = panel.sort_values(["date", "symbol"], kind="mergesort").reset_index(drop=True)
    panel_bytes = _canonical_panel_bytes(panel)
    manifest = {
        "status": "ACCEPTED_RESEARCH_PANEL_BUILT",
        "ohlcv_sha256": ohlcv_sha256,
        "listing_master_sha256": listing_master_sha256,
        "gap_evidence_sha256": evidence_sha256,
        "panel_sha256": hashlib.sha256(panel_bytes).hexdigest(),
        "code_commit_sha": code_commit_sha,
        "research_start_date": str(RESEARCH_START_DATE.date()),
        "feature_columns": FEATURE_COLUMNS,
        "target_definition": "split_adjusted_close at exactly the next NSE session / split_adjusted_close at current session - 1",
        "lookback_requirement": "50 consecutive NSE sessions including prediction date",
        "n_universe_symbols": len(symbols),
        "n_panel_symbols": int(panel.symbol.nunique()),
        "n_panel_rows": int(len(panel)),
        "n_feature_dates": int(panel.date.nunique()),
        "date_start": panel.date.min().date().isoformat(),
        "date_end": panel.date.max().date().isoformat(),
        "target_date_end": panel.target_date.max().date().isoformat(),
        "excluded_pre_listing_rows": excluded_pre_listing,
        "excluded_official_holiday_rows": excluded_official_holiday_rows,
        "excluded_short_contiguous_run_rows": excluded_short_runs,
        "contiguous_runs_used": contiguous_runs,
        "feature_input_rows": feature_input_rows,
        "official_gap_pairs": int(len(evidence)),
        "official_source_gap_pairs": int(evidence.evidence_status.eq("PRESENT_IN_OFFICIAL_BHAVCOPY_SOURCE_GAP").sum()),
        "official_absent_pairs": int(evidence.evidence_status.eq("ABSENT_FROM_OFFICIAL_BHAVCOPY").sum()),
        "official_source_unavailable_pairs": 0,
        "invalid_ohlcv_rows": 0,
        "duplicate_keys": 0,
    }
    return panel, manifest


def validate_gap_evidence_summary(summary: dict, ohlcv_sha256: str, listing_master_sha256: str) -> None:
    """Fail closed unless the official-source evidence belongs to these exact frozen inputs."""
    if summary.get("ohlcv_sha256") != ohlcv_sha256:
        raise ValueError("Official gap evidence OHLCV hash does not match frozen input")
    if summary.get("listing_master_sha256") != listing_master_sha256:
        raise ValueError("Official gap evidence listing-master hash does not match frozen input")
    if summary.get("status") == "BLOCKED_SOURCE_UNAVAILABLE" or int(summary.get("official_source_unavailable", 0)):
        raise ValueError("Official gap evidence contains unavailable source dates")
    if summary.get("status") not in {"PASS", "REVIEW_REQUIRED"}:
        raise ValueError(f"Unexpected official gap evidence status: {summary.get('status')!r}")


def build_from_repository(root: Path = ROOT, evidence_csv: Path | None = None, code_commit_sha: str = "UNSPECIFIED") -> dict:
    root = Path(root)
    data = root / "data"
    history_path = data / "ohlcv.csv"
    listing_path = data / "nse_listing_master.csv"
    evidence_path = Path(evidence_csv) if evidence_csv else root / "outputs" / "historical_gap_evidence" / "missing_session_evidence.csv"
    history_hash, listing_hash, evidence_hash = _sha256(history_path), _sha256(listing_path), _sha256(evidence_path)
    coverage = json.loads((data / "historical_coverage_audit.json").read_text())
    provenance = json.loads((data / "historical_listing_provenance_audit.json").read_text())
    for label, report in (("coverage", coverage), ("provenance", provenance)):
        if report.get("ohlcv_input_sha256") != history_hash or report.get("listing_master_snapshot_sha256") != listing_hash:
            raise ValueError(f"{label} report does not match frozen input hashes")
    if coverage.get("ohlcv_input_sha256") != provenance.get("ohlcv_input_sha256"):
        raise ValueError("Coverage/provenance OHLCV hashes differ")
    if coverage.get("listing_master_snapshot_sha256") != provenance.get("listing_master_snapshot_sha256"):
        raise ValueError("Coverage/provenance listing-master hashes differ")
    evidence_summary_path = evidence_path.with_name("summary.json")
    if not evidence_summary_path.exists():
        raise ValueError("Official gap evidence summary.json is missing")
    evidence_summary = json.loads(evidence_summary_path.read_text(encoding="utf-8"))
    validate_gap_evidence_summary(evidence_summary, history_hash, listing_hash)
    evidence = pd.read_csv(evidence_path, dtype={"symbol": str})
    panel, manifest = build_accepted_panel(
        pd.read_csv(history_path, parse_dates=["date"]),
        pd.read_csv(data / "universe.csv", dtype=str),
        pd.read_csv(listing_path, dtype=str),
        evidence,
        ohlcv_sha256=history_hash,
        listing_master_sha256=listing_hash,
        evidence_sha256=evidence_hash,
        code_commit_sha=code_commit_sha,
    )
    out = root / "outputs" / "accepted_research_panel"
    out.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out / "accepted_research_panel.csv", index=False, date_format="%Y-%m-%d")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-csv", type=Path, required=True)
    parser.add_argument("--code-commit-sha", default="UNSPECIFIED")
    args = parser.parse_args()
    result = build_from_repository(evidence_csv=args.evidence_csv, code_commit_sha=args.code_commit_sha)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
