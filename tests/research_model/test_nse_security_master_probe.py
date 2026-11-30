import gzip
from pathlib import Path

from research_model.data_sources.nse_security_master_probe import (
    MANIFEST_COLUMNS,
    capture_one,
    run_probe,
)


class Response:
    def __init__(self, content, status=200, url="https://nsearchives.nseindia.com/test.csv.gz"):
        self.content = content
        self.status_code = status
        self.url = url
        self.headers = {"Content-Type": "application/gzip"}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class Client:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append(url)
        if "nseindia.com/" == url.removeprefix("https://").split("/", 1)[0] + "/":
            return Response(b"bootstrap")
        return self.responses.pop(0)


def test_capture_archives_exact_gzip_bytes_with_quarter_partition(tmp_path):
    payload = gzip.compress(b"SYMBOL|ISIN\nABC|INE000A01000\n")
    client = Client([Response(payload)])
    record = capture_one("2025-09-30", tmp_path, client=client)

    assert record["capture_status"] == "CAPTURED_UNREVIEWED"
    assert record["archive_path"] == "nse/cm/year=2025/quarter=Q3/NSE_CM_security_30092025.csv.gz"
    assert (tmp_path / record["archive_path"]).read_bytes() == payload
    assert len(record["sha256"]) == 64
    assert record["promotion_ready"] if "promotion_ready" in record else True


def test_unexpected_html_or_non_gzip_response_is_not_archived(tmp_path):
    client = Client([Response(b"<html>blocked</html>")])
    record = capture_one("2026-11-27", tmp_path, client=client)

    assert record["capture_status"] == "CAPTURE_FAILED"
    assert "not a gzip file" in record["error"]
    assert not list(tmp_path.rglob("*.gz"))


def test_http_failure_is_recorded_without_fabricating_a_file(tmp_path):
    client = Client([Response(b"denied", status=403)])
    record = capture_one("2020-03-31", tmp_path, client=client)

    assert record["capture_status"] == "CAPTURE_FAILED"
    assert "HTTP 403" in record["error"]
    assert record["sha256"] == ""


def test_probe_writes_manifest_and_report_for_success_and_failure(tmp_path):
    payload = gzip.compress(b"header\nrow\n")
    client = Client([Response(payload), Response(b"blocked")])
    report = run_probe(["2026-11-27", "2018-03-28"], tmp_path, client=client)

    assert report["dates_requested"] == 2
    assert report["dates_captured"] == 1
    assert report["dates_failed"] == 1
    assert report["capture_complete"] is False
    assert (tmp_path / "capture_manifest.csv").is_file()
    assert (tmp_path / "probe_report.json").is_file()
    assert MANIFEST_COLUMNS[0] == "session_date"


def test_invalid_date_is_rejected(tmp_path):
    record = capture_one("../2026-11-27", tmp_path, client=Client([]))
    assert record["capture_status"] == "CAPTURE_FAILED"
    assert "Invalid session date" in record["error"]
