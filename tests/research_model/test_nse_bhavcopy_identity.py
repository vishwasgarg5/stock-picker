import io
import zipfile

import pytest

from research_model.data_sources.nse_bhavcopy_identity import parse_nse_bhavcopy_identity

URL = "https://archives.nseindia.com/content/historical/EQUITIES/2018/MAR/cm28MAR2018bhav.csv.zip"
HASH = "a" * 64
RETRIEVED = "2026-11-30T00:00:00Z"


def zip_csv(name, content):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, content)
    return buffer.getvalue()


def test_legacy_bhavcopy_identity_rows_include_symbol_series_and_isin():
    payload = zip_csv(
        "cm28MAR2018bhav.csv",
        b"SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,TIMESTAMP,ISIN\n"
        b"20MICRONS,EQ,48,50,47,49,28-MAR-2018,INE144J01027\n",
    )
    rows = parse_nse_bhavcopy_identity(payload, "2018-03-28", URL, HASH, RETRIEVED)

    assert rows == [{
        "observed_on": "2018-03-28",
        "symbol": "20MICRONS",
        "series": "EQ",
        "isin": "INE144J01027",
        "isin_status": "VALID_CHECKSUM",
        "security_token": "",
        "instrument_type": "",
        "source_format": "LEGACY",
        "source_url": URL,
        "source_document_sha256": HASH,
        "retrieved_at_utc": RETRIEVED,
    }]


def test_udiff_bhavcopy_identity_rows_are_parsed_after_cutover():
    payload = zip_csv(
        "BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv",
        b"TradDt,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,FinInstrmNm\n"
        b"2024-07-08,STK,20092,INE488B01017,TASTYBITE,EQ,TASTY BITE EATABLES LTD\n",
    )
    rows = parse_nse_bhavcopy_identity(
        payload, "2024-07-08",
        "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip",
        HASH, RETRIEVED,
    )
    assert rows[0]["source_format"] == "UDIFF"
    assert rows[0]["security_token"] == "20092"
    assert rows[0]["isin_status"] == "VALID_CHECKSUM"


def test_missing_isin_is_preserved_as_unverified_observation():
    payload = zip_csv(
        "legacy.csv",
        b"SYMBOL,SERIES,TIMESTAMP,ISIN\nABC,EQ,01-JAN-2010,\n",
    )
    rows = parse_nse_bhavcopy_identity(payload, "2010-01-01", URL, HASH, RETRIEVED)
    assert rows[0]["isin"] == ""
    assert rows[0]["isin_status"] == "MISSING"


def test_invalid_placeholder_isin_is_preserved_for_review():
    payload = zip_csv(
        "legacy.csv",
        b"SYMBOL,SERIES,TIMESTAMP,ISIN\nDUMMY,EQ,28-MAR-2018,DUMMYSAN005\n",
    )
    rows = parse_nse_bhavcopy_identity(payload, "2018-03-28", URL, HASH, RETRIEVED)
    assert rows[0]["isin_status"] == "INVALID_FORMAT_OR_CHECKSUM"


def test_mismatched_source_date_fails_closed():
    payload = zip_csv(
        "legacy.csv",
        b"SYMBOL,SERIES,TIMESTAMP,ISIN\nABC,EQ,29-MAR-2018,INE000A01000\n",
    )
    with pytest.raises(ValueError, match="does not match expected date"):
        parse_nse_bhavcopy_identity(payload, "2018-03-28", URL, HASH, RETRIEVED)


def test_unknown_schema_is_rejected():
    payload = zip_csv("unknown.csv", b"symbol,price\nABC,10\n")
    with pytest.raises(ValueError, match="Unrecognized NSE bhavcopy schema"):
        parse_nse_bhavcopy_identity(payload, "2018-03-28", URL, HASH, RETRIEVED)


def test_zip_with_multiple_csv_members_is_rejected():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("one.csv", "SYMBOL,SERIES,TIMESTAMP,ISIN\nABC,EQ,28-MAR-2018,INE000A01000\n")
        archive.writestr("two.csv", "SYMBOL,SERIES,TIMESTAMP,ISIN\nDEF,EQ,28-MAR-2018,INE000A01000\n")
    with pytest.raises(ValueError, match="exactly one CSV"):
        parse_nse_bhavcopy_identity(buffer.getvalue(), "2018-03-28", URL, HASH, RETRIEVED)
