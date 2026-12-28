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
    with pytest.raises(ValueError, match="duplicate"):
        classify_missing_pairs(pairs, {"2024-07-08": {"AAA"}})
