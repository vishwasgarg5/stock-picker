import gzip

import pytest

from research_model.data_sources.nse_legacy_master_route_probe import (
    _month_path,
    probe_effective_month,
)


class Response:
    def __init__(self, content, status=200, url="https://archives.nseindia.com/file.gz"):
        self.content = content
        self.status_code = status
        self.url = url

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class Client:
    def __init__(self, responses):
        self.responses = list(responses)

    def get(self, url, **kwargs):
        if url == "https://www.nseindia.com/":
            return Response(b"bootstrap")
        return self.responses.pop(0)


def test_documented_monthly_master_path_uses_previous_month_end():
    assert _month_path("1999-03") == "199903/Masters/1999/Mar/19990228.gz"
    assert _month_path("2024-02") == "202402/Masters/2024/Feb/20240131.gz"


def test_route_probe_archives_first_valid_gzip_candidate(tmp_path):
    payload = gzip.compress(b"ISIN|SYMBOL|SERIES|NAME|DELETED\nINE000A01000|AAA|EQ|A Limited|N\n")
    client = Client([Response(payload)])
    record = probe_effective_month("2024-02", tmp_path, client=client)

    assert record["status"] == "CAPTURED_UNREVIEWED"
    assert record["document_relative_path"] == "202402/Masters/2024/Feb/20240131.gz"
    assert (tmp_path / record["archive_path"]).read_bytes() == payload


def test_non_gzip_http_200_is_not_accepted_as_archive(tmp_path):
    client = Client([Response(b"<html>not found</html>")] * 4)
    record = probe_effective_month("2020-03", tmp_path, client=client)
    assert record["status"] == "NOT_FOUND"
    assert "not a gzip archive" in record["error"]
    assert not list(tmp_path.rglob("*.gz"))


def test_invalid_effective_month_is_rejected():
    with pytest.raises(ValueError, match="Invalid effective month"):
        _month_path("../2024-02")
