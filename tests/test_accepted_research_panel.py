import hashlib
import numpy as np
import pandas as pd
import pytest

from src.accepted_research_panel import build_accepted_panel
from src.pipeline import FEATURE_COLUMNS


def _inputs():
    sessions = pd.bdate_range("2024-01-01", periods=56)
    rows = []
    for symbol in ["AAA", "BBB"]:
        for i, day in enumerate(sessions):
            price = 100.0 + i
            rows.append({
                "date": day, "symbol": symbol, "open": price, "high": price + 1,
                "low": price - 1, "close": price + .5, "volume": 1000,
                "dividends": 0, "stock_splits": 0,
            })
    history = pd.DataFrame(rows)
    universe = pd.DataFrame({"symbol": ["AAA", "BBB"]})
    listing = pd.DataFrame({"symbol": ["AAA", "BBB"], "listing_date": ["2024-01-01", "2024-01-01"]})
    evidence = pd.DataFrame(columns=["date", "symbol", "evidence_status"])
    return sessions, history, universe, listing, evidence


def _feature_stub(frame, index_history=None):
    x = frame.copy()
    x["split_adjusted_close"] = x["close"].astype(float)
    for col in FEATURE_COLUMNS:
        if col not in x:
            x[col] = 0.1
    x["volatility20"] = 0.02
    return x


def test_panel_excludes_prelisting_rows_and_requires_exact_next_session(monkeypatch):
    import src.accepted_research_panel as panel
    sessions, history, universe, listing, evidence = _inputs()
    listing.loc[listing.symbol == "AAA", "listing_date"] = sessions[2].date().isoformat()
    history = history.loc[~((history.symbol == "AAA") & (history.date == sessions[45]))]
    evidence = pd.DataFrame([{"date": sessions[45].date().isoformat(), "symbol": "AAA", "evidence_status": "ABSENT_FROM_OFFICIAL_BHAVCOPY"}])
    monkeypatch.setattr(panel, "_expected_sessions", lambda start, end: sessions)
    monkeypatch.setattr(panel, "features", _feature_stub)
    result, manifest = build_accepted_panel(history, universe, listing, evidence)
    assert not ((result.symbol == "AAA") & (result.date < sessions[2])).any()
    # A gap breaks both the 50-session lookback and the exact next-session label.
    assert not ((result.symbol == "AAA") & (result.date == sessions[44])).any()
    assert not ((result.symbol == "AAA") & (result.date == sessions[45])).any()
    assert (pd.to_datetime(result.target_date) == pd.to_datetime(result.date) + pd.offsets.BDay()).all()
    assert manifest["excluded_pre_listing_rows"] >= 1


def test_unknown_listing_date_fails_closed(monkeypatch):
    import src.accepted_research_panel as panel
    sessions, history, universe, listing, evidence = _inputs()
    listing.loc[listing.symbol == "AAA", "listing_date"] = ""
    monkeypatch.setattr(panel, "_expected_sessions", lambda start, end: sessions)
    monkeypatch.setattr(panel, "features", _feature_stub)
    with pytest.raises(ValueError, match="listing date"):
        build_accepted_panel(history, universe, listing, evidence)


def test_duplicate_ohlcv_keys_fail_closed(monkeypatch):
    import src.accepted_research_panel as panel
    sessions, history, universe, listing, evidence = _inputs()
    history = pd.concat([history, history.iloc[[0]]], ignore_index=True)
    monkeypatch.setattr(panel, "_expected_sessions", lambda start, end: sessions)
    monkeypatch.setattr(panel, "features", _feature_stub)
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        build_accepted_panel(history, universe, listing, evidence)


def test_invalid_ohlcv_fails_closed(monkeypatch):
    import src.accepted_research_panel as panel
    sessions, history, universe, listing, evidence = _inputs()
    history.loc[0, "high"] = 0
    monkeypatch.setattr(panel, "_expected_sessions", lambda start, end: sessions)
    monkeypatch.setattr(panel, "features", _feature_stub)
    with pytest.raises(ValueError, match="[Ii]nvalid OHLCV"):
        build_accepted_panel(history, universe, listing, evidence)


def test_missing_official_evidence_pair_fails_closed(monkeypatch):
    import src.accepted_research_panel as panel
    sessions, history, universe, listing, evidence = _inputs()
    history = history.loc[~((history.symbol == "AAA") & (history.date == sessions[52]))]
    evidence = pd.DataFrame([{"date": sessions[52].date().isoformat(), "symbol": "AAA",
                              "evidence_status": "ABSENT_FROM_OFFICIAL_BHAVCOPY"}])
    monkeypatch.setattr(panel, "_expected_sessions", lambda start, end: sessions)
    monkeypatch.setattr(panel, "features", _feature_stub)
    result, manifest = build_accepted_panel(history, universe, listing, evidence)
    assert manifest["official_gap_pairs"] == 1
    assert not ((result.symbol == "AAA") & (result.date == sessions[51])).any()


def test_manifest_records_hashes_and_exclusion_counts(monkeypatch):
    import src.accepted_research_panel as panel
    sessions, history, universe, listing, evidence = _inputs()
    monkeypatch.setattr(panel, "_expected_sessions", lambda start, end: sessions)
    monkeypatch.setattr(panel, "features", _feature_stub)
    result, manifest = build_accepted_panel(
        history, universe, listing, evidence,
        ohlcv_sha256="a" * 64, listing_master_sha256="b" * 64,
        evidence_sha256="c" * 64, code_commit_sha="deadbeef",
    )
    assert len(result) > 0
    assert manifest["ohlcv_sha256"] == "a" * 64
    assert manifest["listing_master_sha256"] == "b" * 64
    assert manifest["gap_evidence_sha256"] == "c" * 64
    assert manifest["code_commit_sha"] == "deadbeef"
    assert manifest["panel_sha256"] == hashlib.sha256(
        result.to_csv(index=False, date_format="%Y-%m-%d").encode()
    ).hexdigest()


def test_official_full_day_holiday_bars_are_excluded_not_treated_as_sessions(monkeypatch):
    import src.accepted_research_panel as panel
    sessions, history, universe, listing, evidence = _inputs()
    holiday = sessions[3]
    trading_sessions = sessions.delete(3)
    monkeypatch.setattr(panel, "_expected_sessions", lambda start, end: trading_sessions)
    monkeypatch.setattr(panel, "calendar_exception_dates", lambda: (set(), {holiday}))
    monkeypatch.setattr(panel, "features", _feature_stub)
    result, manifest = build_accepted_panel(history, universe, listing, evidence)
    assert not result.date.eq(holiday).any()
    assert manifest["excluded_official_holiday_rows"] == 2


def test_gap_evidence_summary_must_match_frozen_input_hashes():
    from src.accepted_research_panel import validate_gap_evidence_summary
    summary = {
        "status": "REVIEW_REQUIRED",
        "ohlcv_sha256": "a" * 64,
        "listing_master_sha256": "b" * 64,
        "official_source_unavailable": 0,
    }
    validate_gap_evidence_summary(summary, "a" * 64, "b" * 64)
    with pytest.raises(ValueError, match="listing-master hash"):
        validate_gap_evidence_summary(summary, "a" * 64, "c" * 64)
