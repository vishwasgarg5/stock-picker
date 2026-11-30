import gzip
from pathlib import Path

import pytest

from research_model.data_sources.nse_mii_parser import (
    parse_nse_long_date,
    parse_nse_mii_security_file,
)

SOURCE = "https://nsearchives.nseindia.com/content/cm/NSE_CM_security_27112026.csv.gz"


def fixture_bytes():
    path = Path(__file__).parent / "fixtures" / "nse_mii_security_sample.csv"
    return gzip.compress(path.read_bytes())


def test_mii_parser_reads_actual_named_columns_and_keeps_snapshot_separate():
    rows = parse_nse_mii_security_file(fixture_bytes(), "2026-11-27", SOURCE)
    by_symbol = {row["symbol"]: row for row in rows}

    assert len(rows) == 5
    assert by_symbol["BAGMANE"]["isin"] == "INE2OVN25015"
    assert by_symbol["BAGMANE"]["listing_date"] == "2026-05-14"
    assert by_symbol["BIRET"]["listing_date"] == "2021-02-16"
    assert by_symbol["EMBASSY"]["listing_date"] == "2019-04-01"
    assert by_symbol["INFY"]["series"] == "EQ"
    assert by_symbol["INFY"]["snapshot_date"] == "2026-11-27"
    assert by_symbol["INFY"]["source_url"] == SOURCE
    assert by_symbol["INFY"]["normal_market_eligibility"] == "1"
    assert by_symbol["INFY"]["security_type_flag"] == "0"


def test_mii_parser_preserves_non_equity_security_type_flag_without_interpreting_it():
    payload = gzip.compress(
        b"FinInstrmId,TckrSymb,SctySrs,FinInstrmNm,ISIN,ListgDt,RmvlDt,RadmssnDt,DelFlg,SctyTpFlg,PrtdToTrad\\n"
        b"757559,61GJ28,SG,SDL GJ 6.1% 2028,IN1520250085,1435449600,0,0,N,4,0\\n"
    )
    rows = parse_nse_mii_security_file(payload, "2026-11-27", SOURCE)
    assert rows[0]["security_type_flag"] == "4"
    assert rows[0]["permitted_to_trade"] == "0"
    assert rows[0]["isin_status"] == "INVALID_FORMAT_OR_CHECKSUM"


def test_long_date_zero_is_missing_not_a_fabricated_epoch():
    assert parse_nse_long_date("0") is None
    assert parse_nse_long_date("476668800") == "1995-02-08"


def test_invalid_long_date_is_rejected():
    with pytest.raises(ValueError, match="Invalid NSE LONG date"):
        parse_nse_long_date("not-a-date")


def test_invalid_gzip_is_rejected():
    with pytest.raises(ValueError, match="valid gzip"):
        parse_nse_mii_security_file(b"not gzip", "2026-11-27", SOURCE)


def test_missing_required_columns_are_rejected():
    payload = gzip.compress(b"Symbol,Series\\nABC,EQ\\n")
    with pytest.raises(ValueError, match="missing required columns"):
        parse_nse_mii_security_file(payload, "2026-11-27", SOURCE)


def test_duplicate_symbol_series_is_rejected():
    payload = gzip.compress(
        b"FinInstrmId,TckrSymb,SctySrs,FinInstrmNm,ISIN,ListgDt,RmvlDt,RadmssnDt,DelFlg\\n"
        b"1,ABC,EQ,A,INE000A01000,0,0,0,N\\n"
        b"2,ABC,EQ,A,INE000A01000,0,0,0,N\\n"
    )
    with pytest.raises(ValueError, match="duplicate symbol/series/ISIN"):
        parse_nse_mii_security_file(payload, "2026-11-27", SOURCE)


def test_non_https_source_is_rejected():
    with pytest.raises(ValueError, match="HTTPS"):
        parse_nse_mii_security_file(fixture_bytes(), "2026-11-27", "http://example.com/master.gz")


def test_invalid_exchange_placeholder_is_preserved_but_not_mistaken_for_isin():
    payload = gzip.compress(
        b"FinInstrmId,TckrSymb,SctySrs,FinInstrmNm,ISIN,ListgDt,RmvlDt,RadmssnDt,DelFlg\\n"
        b"1,DUMMY,EQ,DUMMY SECURITY,DUMMYSAN005,0,0,0,N\\n"
    )
    rows = parse_nse_mii_security_file(payload, "2026-11-27", SOURCE)
    assert rows[0]["isin"] == "DUMMYSAN005"
    assert rows[0]["isin_status"] == "INVALID_FORMAT_OR_CHECKSUM"
