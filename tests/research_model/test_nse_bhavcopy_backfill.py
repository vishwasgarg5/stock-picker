import io
import zipfile

import pytest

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
            "cm27MAR2018bhav.csv",
            "SYMBOL,SERIES,TIMESTAMP,ISIN\nABC,EQ,27-MAR-2018,INE144J01027\n",
        )
    return buffer.getvalue()


def make_calendar(path):
    path.write_text(
        "date,index,ticker,open,high,low,close,volume,source\n"
        "2018-03-27,NIFTY50,^NSEI,1,1,1,1,0,test\n"
        "2018-03-28,NIFTY50,^NSEI,1,1,1,1,0,test\n"
        "2018-03-29,NIFTY50,^NSEI,1,1,1,1,0,test\n"
        "2018-03-28,BANKNIFTY,^NSEBANK,1,1,1,1,0,test\n",
        encoding="utf-8",
    )


def make_holidays(path):
    source = "https://nsearchives.nseindia.com/content/circulars/CMTR36475.pdf"
    path.write_text(
        "calendar_year,date,exchange,segment,holiday_name,source_url,source_reference,coverage_status\n"
        f"2018,2018-01-26,NSE,CM,Republic Day,{source},NSE/CMTR/36475,VERIFIED_COMPLETE\n"
        f"2018,2018-02-13,NSE,CM,Mahashivratri,{source},NSE/CMTR/36475,VERIFIED_COMPLETE\n"
        f"2018,2018-03-02,NSE,CM,Holi,{source},NSE/CMTR/36475,VERIFIED_COMPLETE\n"
        f"2018,2018-03-29,NSE,CM,Mahavir Jayanti,{source},NSE/CMTR/36475,VERIFIED_COMPLETE\n"
        f"2018,2018-03-30,NSE,CM,Good Friday,{source},NSE/CMTR/36475,VERIFIED_COMPLETE\n",
        encoding="utf-8",
    )


def test_load_session_dates_filters_index_range_weekends_and_holidays(tmp_path):
    calendar = tmp_path / "index_ohlcv.csv"
    make_calendar(calendar)
    with calendar.open("a", encoding="utf-8") as handle:
        handle.write("2018-03-25,NIFTY50,^NSEI,1,1,1,1,0,test\n")
        handle.write("2018-02-12,NIFTY50,^NSEI,1,1,1,1,0,test\n")
        handle.write("2018-02-13,NIFTY50,^NSEI,1,1,1,1,0,test\n")
        handle.write("2018-02-14,NIFTY50,^NSEI,1,1,1,1,0,test\n")
        handle.write("2018-03-29,BANKNIFTY,^NSEBANK,1,1,1,1,0,test\n")
    holidays = tmp_path / "holidays.csv"
    make_holidays(holidays)

    assert load_session_dates(calendar, "NIFTY50", "2018-03-27", "2018-03-29", holidays) == ["2018-03-27", "2018-03-28"]
    assert load_session_dates(calendar, "NIFTY50", "2018-02-11", "2018-02-14", holidays) == ["2018-02-12", "2018-02-14"]


def test_backfill_writes_raw_partition_normalized_rows_and_manifest(tmp_path):
    calendar = tmp_path / "index_ohlcv.csv"
    make_calendar(calendar)
    holidays = tmp_path / "holidays.csv"
    make_holidays(holidays)
    report = backfill_quarter(
        calendar, "NIFTY50", "2018-03-27", "2018-03-29",
        tmp_path / "output", holidays, max_dates=1, sleep_seconds=0,
        client=Client(zipped_csv()), sleep_fn=lambda _: None,
    )
    root = tmp_path / "output"
    assert report["sessions_captured"] == 1
    assert report["sessions_selected"] == 1
    assert report["scope_complete"] is False
    assert report["identity_observations"] == 1
    assert (root / "nse/bhavcopy/year=2018/quarter=Q1/NSE_CM_bhavcopy_20180327.zip").is_file()
    assert (root / "normalized/year=2018/quarter=Q1/security_identity_observations.csv").is_file()
    assert (root / "manifests/year=2018/quarter=Q1/bhavcopy_capture_manifest.csv").is_file()
    assert (root / "reports/year=2018/quarter=Q1/backfill_report.json").is_file()


def test_missing_holiday_coverage_fails_closed(tmp_path):
    calendar = tmp_path / "index_ohlcv.csv"
    make_calendar(calendar)
    holidays = tmp_path / "holidays.csv"
    make_holidays(holidays)
    with pytest.raises(ValueError, match="No verified NSE CM holiday coverage for 2019"):
        load_session_dates(calendar, "NIFTY50", "2019-01-01", "2019-01-31", holidays)


def test_backfill_rejects_ranges_crossing_quarter_boundaries(tmp_path):
    calendar = tmp_path / "index_ohlcv.csv"
    make_calendar(calendar)
    with pytest.raises(ValueError, match="same calendar quarter"):
        backfill_quarter(
            calendar, "NIFTY50", "2018-03-28", "2018-04-02",
            tmp_path / "output", tmp_path / "holidays.csv", sleep_seconds=0,
        )


def test_scope_complete_is_false_when_any_selected_session_fails(tmp_path, monkeypatch):
    from research_model.data_sources import nse_bhavcopy_backfill as backfill_module

    calendar = tmp_path / "index_ohlcv.csv"
    make_calendar(calendar)
    holidays = tmp_path / "holidays.csv"
    make_holidays(holidays)

    def failed_capture(session_date, root, client=None):
        return {
            "session_date": session_date,
            "format": "UNKNOWN",
            "source_url": "https://archives.nseindia.com/missing.zip",
            "retrieved_url": "",
            "retrieved_at_utc": "2026-11-30T00:00:00Z",
            "byte_length": 0,
            "sha256": "",
            "archive_path": "",
            "status": "FAILED",
            "error": "HTTP 404",
        }

    monkeypatch.setattr(backfill_module, "probe_one", failed_capture)
    report = backfill_module.backfill_quarter(
        calendar, "NIFTY50", "2018-03-27", "2018-03-29",
        tmp_path / "failed-output", holidays, sleep_seconds=0,
    )

    assert report["sessions_selected"] == 2
    assert report["sessions_captured"] == 0
    assert report["sessions_failed"] == 2
    assert report["capture_complete"] is False
    assert report["scope_complete"] is False


def test_expected_weekday_sessions_do_not_depend_on_index_rows(tmp_path):
    calendar = tmp_path / "incomplete_index.csv"
    calendar.write_text(
        "date,index,close\\n2018-03-27,NIFTY50,1\\n", encoding="utf-8"
    )
    holidays = tmp_path / "holidays.csv"
    make_holidays(holidays)

    # 28 March is an expected weekday session even though the index file has
    # no row for it; index OHLCV gaps must not silently drop NSE sessions.
    assert load_session_dates(
        calendar, "NIFTY50", "2018-03-27", "2018-03-28", holidays
    ) == ["2018-03-27", "2018-03-28"]
