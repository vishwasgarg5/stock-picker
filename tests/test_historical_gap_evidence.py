import io
import zipfile

import pandas as pd
import pytest

from src.historical_gap_evidence import (
    classify_missing_pairs,
    expected_bhavcopy_url,
    parse_bhavcopy_symbols,
)


def _zip_csv(csv_text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("bhavcopy.csv", csv_text)
    return buffer.getvalue()


def test_bhavcopy_url_uses_udiff_after_official_cutover():
    assert "BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip" in expected_bhavcopy_url("2024-07-08")


def test_bhavcopy_url_uses_legacy_format_before_udiff_cutover():
    assert "/2024/JUL/cm05JUL2024bhav.csv.zip" in expected_bhavcopy_url("2024-07-05")


def test_parse_udiff_bhavcopy_symbol_column_from_zip():
    payload = _zip_csv("TradDt,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric\n2024-07-08,AAA,EQ,10,11,9,10.5\n2024-07-08,BBB,BE,20,21,19,20.5\n")
    assert parse_bhavcopy_symbols(payload) == {"AAA", "BBB"}


def test_parse_legacy_bhavcopy_symbol_column_from_zip():
    payload = _zip_csv("SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE\nAAA,EQ,10,11,9,10.5\n")
    assert parse_bhavcopy_symbols(payload) == {"AAA"}


def test_bhavcopy_parser_fails_closed_when_symbol_column_is_unknown():
    payload = _zip_csv("Ticker,Name\nAAA,Company\n")
    with pytest.raises(ValueError, match="symbol column"):
        parse_bhavcopy_symbols(payload)


def test_missing_pair_classification_distinguishes_traded_from_not_present():
    pairs = pd.DataFrame({
        "date": ["2024-07-08", "2024-07-08"],
        "symbol": ["TRADED", "NOTTRADED"],
    })
    result = classify_missing_pairs(pairs, {"2024-07-08": {"TRADED"}})
    by_symbol = result.set_index("symbol")["evidence_status"].to_dict()
    assert by_symbol["TRADED"] == "PRESENT_IN_OFFICIAL_BHAVCOPY_SOURCE_GAP"
    assert by_symbol["NOTTRADED"] == "ABSENT_FROM_OFFICIAL_BHAVCOPY"


def test_missing_pair_classification_preserves_unavailable_source_as_unresolved():
    pairs = pd.DataFrame({"date": ["2024-07-08"], "symbol": ["AAA"]})
    result = classify_missing_pairs(pairs, {"2024-07-08": None})
    assert result.iloc[0]["evidence_status"] == "OFFICIAL_SOURCE_UNAVAILABLE"


def test_missing_pair_classification_rejects_duplicate_symbol_date_keys():
    pairs = pd.DataFrame({"date": ["2024-07-08", "2024-07-08"], "symbol": ["AAA", "AAA"]})
    with pytest.raises(ValueError, match="[Dd]uplicate"):
        classify_missing_pairs(pairs, {"2024-07-08": {"AAA"}})


def test_derive_missing_pairs_uses_listing_date_and_exact_nse_sessions(monkeypatch):
    from src import historical_gap_evidence as evidence

    monkeypatch.setattr(
        evidence,
        "_expected_sessions",
        lambda start, end: pd.DatetimeIndex(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])),
    )
    universe = pd.DataFrame({"symbol": ["AAA"]})
    listing = pd.DataFrame({"symbol": ["AAA"], "listing_date": ["2024-01-01"]})
    history = pd.DataFrame([
        {"date": "2024-01-01", "symbol": "AAA", "open": 10, "high": 11, "low": 9, "close": 10, "volume": 100},
        {"date": "2024-01-03", "symbol": "AAA", "open": 10, "high": 11, "low": 9, "close": 10, "volume": 100},
    ])

    missing = evidence.derive_missing_pairs(universe, history, listing)

    assert missing.to_dict("records") == [{"date": "2024-01-02", "symbol": "AAA"}]


def test_derive_missing_pairs_fails_closed_for_unknown_listing_date():
    from src.historical_gap_evidence import derive_missing_pairs

    universe = pd.DataFrame({"symbol": ["AAA"]})
    listing = pd.DataFrame({"symbol": ["AAA"], "listing_date": [""]})
    history = pd.DataFrame([
        {"date": "2024-01-01", "symbol": "AAA", "open": 10, "high": 11, "low": 9, "close": 10, "volume": 100},
    ])
    with pytest.raises(ValueError, match="Verified listing date missing"):
        derive_missing_pairs(universe, history, listing)


def test_derive_missing_pairs_rejects_duplicate_ohlcv_keys(monkeypatch):
    from src import historical_gap_evidence as evidence

    monkeypatch.setattr(evidence, "_expected_sessions", lambda start, end: pd.DatetimeIndex([pd.Timestamp("2024-01-01")]))
    universe = pd.DataFrame({"symbol": ["AAA"]})
    listing = pd.DataFrame({"symbol": ["AAA"], "listing_date": ["2024-01-01"]})
    row = {"date": "2024-01-01", "symbol": "AAA", "open": 10, "high": 11, "low": 9, "close": 10, "volume": 100}
    with pytest.raises(ValueError, match="Duplicate OHLCV"):
        evidence.derive_missing_pairs(universe, pd.DataFrame([row, row]), listing)


def test_summary_writer_produces_strict_json_without_literal_escape_suffix(tmp_path):
    import json
    from src.historical_gap_evidence import write_summary

    summary = {"status": "PASS", "missing_symbol_session_pairs": 0}
    output = tmp_path / "summary.json"

    write_summary(output, summary)

    assert json.loads(output.read_text(encoding="utf-8")) == summary
    assert output.read_bytes().endswith(b"\\n")
    assert not output.read_bytes().endswith(b"\\\\n")
