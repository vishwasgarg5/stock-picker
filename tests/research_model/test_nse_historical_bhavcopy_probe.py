import io
import zipfile

import pytest

from research_model.data_sources.nse_historical_bhavcopy_probe import probe_one, source_url_for


class Response:
    def __init__(self, content, status=200, url="https://archives.nseindia.com/sample.zip"):
        self.content = content
        self.status_code = status
        self.url = url

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class Client:
    def __init__(self, response):
        self.response = response

    def get(self, url, **kwargs):
        if url == "https://www.nseindia.com/":
            return Response(b"bootstrap")
        return self.response


def zipped_csv(name, content):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(name, content)
    return buffer.getvalue()


def test_legacy_and_udiff_routes_use_their_separate_date_formats():
    assert source_url_for(__import__("datetime").date(2018, 3, 28)).endswith("/2018/MAR/cm28MAR2018bhav.csv.zip")
    assert source_url_for(__import__("datetime").date(2024, 7, 5)).endswith("/2024/JUL/cm05JUL2024bhav.csv.zip")
    assert source_url_for(__import__("datetime").date(2024, 7, 8)).endswith("/BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip")


def test_valid_zip_csv_is_captured_with_sha_and_quarter_partition(tmp_path):
    payload = zipped_csv("cm28MAR2018bhav.csv", b"SYMBOL,SERIES,ISIN\nABC,EQ,INE000A01000\n")
    record = probe_one("2018-03-28", tmp_path, client=Client(Response(payload)))

    assert record["status"] == "CAPTURED_UNREVIEWED"
    assert record["archive_path"] == "nse/bhavcopy/year=2018/quarter=Q1/NSE_CM_bhavcopy_20180328.zip"
    assert (tmp_path / record["archive_path"]).read_bytes() == payload
    assert "SYMBOL" in record["first_csv_header"]


def test_html_or_invalid_zip_is_not_captured(tmp_path):
    record = probe_one("2020-03-31", tmp_path, client=Client(Response(b"<html>blocked</html>")))
    assert record["status"] == "SOURCE_UNAVAILABLE"
    assert not list(tmp_path.rglob("*.zip"))


def test_invalid_date_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Invalid session date"):
        probe_one("../2020-03-31", tmp_path)
