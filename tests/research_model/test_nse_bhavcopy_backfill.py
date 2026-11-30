import csv
import io
import zipfile
from pathlib import Path

from research_model.data_sources.nse_bhavcopy_backfill import backfill_quarter, load_session_dates


class Response:
    def __init__(self, content, url="https://archives.nseindia.com/sample.zip"):
        self.content = content
        self.status_code = 200
        self.url = url

    def raise_for_status(self):
        return None


class Client:
    def __init__(self, payload):
        self.payload = payload

    def get(self, url, **kwargs):
        if url == "https://www.nseindia.com/":
            return Response(b"bootstrap")
        return Response(self.payload, url=url)


def zipped_csv():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "cm28MAR2018bhav.csv",
            "SYMBOL,SERIES,TIMESTAMP,ISIN\nABC,EQ,28-MAR-2018,INE144J01027\n",
        )
    return buffer.getvalue()


def make_calendar(path):
    path.write_text(
        "date,index,ticker,open,high,low,close,volume,source\n"
        "2018-03-28,NIFTY50,^NSEI,1,1,1,1,0,test\n"
        "2018-03-29,NIFTY50,^NSEI,1,1,1,1,0,test\n"
        "2018-03-28,BANKNIFTY,^NSEBANK,1,1,1,1,0,test\n",
        encoding="utf-8",
    )


def test_load_session_dates_filters_index_and_range(tmp_path):
    calendar = tmp_path / "index_ohlcv.csv"
    make_calendar(calendar)
    assert load_session_dates(calendar, "NIFTY50", "2018-03-28", "2018-03-28") == ["2018-03-28"]


def test_backfill_writes_raw_partition_normalized_rows_and_manifest(tmp_path):
    calendar = tmp_path / "index_ohlcv.csv"
    make_calendar(calendar)
    report = backfill_quarter(
        calendar, "NIFTY50", "2018-03-28", "2018-03-29",
        tmp_path / "output", max_dates=1, sleep_seconds=0,
        client=Client(zipped_csv()), sleep_fn=lambda _: None,
    )
    root = tmp_path / "output"
    assert report["sessions_captured"] == 1
    assert report["sessions_selected"] == 1
    assert report["scope_complete"] is False
    assert report["identity_observations"] == 1
    assert (root / "nse/bhavcopy/year=2018/quarter=Q1/NSE_CM_bhavcopy_20180328.zip").is_file()
    assert (root / "normalized/year=2018/quarter=Q1/security_identity_observations.csv").is_file()
    assert (root / "manifests/year=2018/quarter=Q1/bhavcopy_capture_manifest.csv").is_file()
    assert (root / "reports/year=2018/quarter=Q1/backfill_report.json").is_file()


def test_no_sessions_fails_clearly(tmp_path):
    calendar = tmp_path / "index_ohlcv.csv"
    make_calendar(calendar)
    try:
        load_session_dates(calendar, "NIFTY50", "2019-01-01", "2019-01-31")
    except ValueError as exc:
        assert "No NIFTY50 trading dates" in str(exc)
    else:
        raise AssertionError("expected no-session failure")


def test_backfill_rejects_ranges_crossing_quarter_boundaries(tmp_path):
    calendar = tmp_path / "index_ohlcv.csv"
    make_calendar(calendar)
    import pytest
    with pytest.raises(ValueError, match="same calendar quarter"):
        backfill_quarter(
            calendar, "NIFTY50", "2018-03-28", "2018-04-02",
            tmp_path / "output", sleep_seconds=0,
        )
