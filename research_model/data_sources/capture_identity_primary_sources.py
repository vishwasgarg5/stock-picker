"""Capture discovered official 2018 identity-transition source pages/documents.

Discovery captures are evidence bytes only: they do not verify action terms, effective
dates, ISIN mappings, or authorize identity-history intervals.
"""
from __future__ import annotations

import csv
import hashlib
import json
import mimetypes
import re
import ssl
import certifi
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError

DISCOVERY = Path("data/research_model/reviews/year=2018/q1-q2/identity_transition_source_discovery.csv")
ROOT = Path("data/research_model/source_evidence/year=2018/q1-q2")
MANIFEST = ROOT / "capture_manifest.csv"
REPORT = ROOT / "capture_report.json"

FIELDS = [
    "document_id", "symbol", "source_class", "document_title", "canonical_url",
    "retrieved_url", "retrieved_at_utc", "content_type", "byte_length", "sha256",
    "archive_path", "capture_status", "http_status", "notes",
]


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def curl_fallback(url: str, headers: dict[str, str]) -> tuple[bytes, str, int, str]:
    """Fetch with curl as a final fallback; TLS and HTTPS redirect checks stay enabled."""
    with tempfile.TemporaryDirectory() as temporary_directory:
        output_path = Path(temporary_directory) / "response.bin"
        command = [
            "curl", "--silent", "--show-error", "--location",
            "--max-redirs", "10", "--connect-timeout", "20", "--max-time", "120",
            "--proto", "=https", "--proto-redir", "=https",
            "--cacert", certifi.where(), "--output", str(output_path),
            "--write-out", "\\n%{http_code}\\n%{content_type}\\n%{url_effective}",
        ]
        for name, value in headers.items():
            command.extend(["--header", f"{name}: {value}"])
        command.append(url)
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"curl fallback failed ({result.returncode}): {result.stderr.strip()}")
        metadata = result.stdout.strip().splitlines()
        if len(metadata) < 3:
            raise RuntimeError("curl fallback did not return HTTP metadata")
        http_status = int(metadata[-3])
        content_type = metadata[-2].split(";", 1)[0].strip().lower()
        final_url = metadata[-1].strip()
        body = output_path.read_bytes() if output_path.exists() else b""
        return body, final_url, http_status, content_type


def capture() -> dict:
    ROOT.mkdir(parents=True, exist_ok=True)
    with DISCOVERY.open("r", encoding="utf-8-sig", newline="") as handle:
        leads = list(csv.DictReader(handle))
    rows, failures, skipped = [], [], []
    existing_rows = []
    if MANIFEST.exists():
        with MANIFEST.open("r", encoding="utf-8-sig", newline="") as handle:
            existing_rows = list(csv.DictReader(handle))
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    for lead in leads:
        status = lead["discovery_status"]
        if status != "OFFICIAL_SOURCE_DISCOVERED_NOT_CAPTURED":
            skipped.append({"symbol": lead["symbol"], "reason": status})
            continue
        url = lead["source_url"]
        parsed = urlparse(url)
        if parsed.scheme != "https" or not parsed.netloc:
            failures.append({"symbol": lead["symbol"], "url": url, "error": "non-HTTPS source URL"})
            continue
        retrieved_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        try:
            headers = {
                "User-Agent": "stock-picker-research-evidence-capture/1.0",
                "Accept": "application/pdf,text/html,*/*",
            }
            browser_headers = {
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
                "Accept-Encoding": "identity",
                "Accept-Language": "en-US,en;q=0.9",
                "Referer": {
                    "FILATEX": "https://nsdl.co.in/",
                    "INDNIPPON": "https://indianippon.com/",
                    "UNIPLY": "https://uniplyindustrieslimited.com/",
                }.get(lead["symbol"], url),
                "Connection": "close",
            }
            body = b""
            final_url = url
            http_status = 0
            content_type = ""
            try:
                with urlopen(Request(url, headers=headers), timeout=45, context=ssl_context) as response:
                    body = response.read()
                    final_url = response.geturl()
                    http_status = response.status
                    content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
            except HTTPError as first_error:
                if first_error.code not in (403, 404, 415):
                    raise
                first_error.close()
                try:
                    with urlopen(Request(url, headers=browser_headers), timeout=60, context=ssl_context) as response:
                        body = response.read()
                        final_url = response.geturl()
                        http_status = response.status
                        content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
                except (HTTPError, ConnectionError, TimeoutError, OSError):
                    body, final_url, http_status, content_type = curl_fallback(url, browser_headers)
            except (ConnectionError, TimeoutError, OSError):
                # Retry with browser-like headers, then use curl with its normal TLS verification.
                response_context = None
                for retry in range(2):
                    time.sleep(2 * (retry + 1))
                    try:
                        response_context = urlopen(Request(url, headers=browser_headers), timeout=60, context=ssl_context)
                        break
                    except (HTTPError, ConnectionError, TimeoutError, OSError):
                        continue
                if response_context is not None:
                    with response_context as response:
                        body = response.read()
                        final_url = response.geturl()
                        http_status = response.status
                        content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
                else:
                    body, final_url, http_status, content_type = curl_fallback(url, browser_headers)
            if http_status != 200 or not body:
                raise ValueError(f"unexpected HTTP status/body: {http_status}/{len(body)}")
            if urlparse(final_url).scheme != "https":
                raise ValueError(f"redirected to non-HTTPS URL: {final_url}")
            if "pdf" in content_type and not body.startswith(b"%PDF-"):
                raise ValueError("PDF content-type response does not contain PDF magic bytes")
            if not any(token in content_type for token in ("pdf", "html", "octet-stream")):
                raise ValueError(f"unexpected content type: {content_type}")
            digest = hashlib.sha256(body).hexdigest()
            extension = ".pdf" if body.startswith(b"%PDF-") else (".html" if b"<html" in body[:4096].lower() or "html" in content_type else ".bin")
            archive_rel = f"{safe_name(lead['symbol'])}/{digest[:16]}{extension}"
            archive_path = ROOT / "archive" / archive_rel
            archive_path.parent.mkdir(parents=True, exist_ok=True)
            archive_path.write_bytes(body)
            rows.append({
                "document_id": f"2018_{safe_name(lead['symbol'])}_{digest[:12]}",
                "symbol": lead["symbol"],
                "source_class": lead["source_class"],
                "document_title": lead["source_title"],
                "canonical_url": url,
                "retrieved_url": final_url,
                "retrieved_at_utc": retrieved_at,
                "content_type": content_type,
                "byte_length": str(len(body)),
                "sha256": digest,
                "archive_path": f"archive/{archive_rel}",
                "capture_status": "CAPTURED_UNREVIEWED",
                "http_status": str(http_status),
                "notes": "Exact HTTP response bytes archived; source interpretation and effective-date mapping remain unreviewed.",
            })
        except Exception as exc:
            failures.append({"symbol": lead["symbol"], "url": url, "error": str(exc)})
        time.sleep(1.0)
    # Merge by canonical URL so a retry of only failed leads cannot erase
    # previously captured evidence from the versioned manifest.
    merged_by_url = {item["canonical_url"]: item for item in existing_rows}
    for item in rows:
        merged_by_url[item["canonical_url"]] = item
    merged_rows = sorted(
        merged_by_url.values(),
        key=lambda item: (item["symbol"], item["source_class"], item["canonical_url"]),
    )
    with MANIFEST.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(merged_rows)
    report = {
        "status": "CAPTURE_REVIEW_REQUIRED" if not failures else "CAPTURE_INCOMPLETE",
        "official_leads": sum(1 for x in leads if x["discovery_status"] == "OFFICIAL_SOURCE_DISCOVERED_NOT_CAPTURED"),
        "captured": len(merged_rows),
        "captured_this_run": len(rows),
        "previously_captured_preserved": len(existing_rows),
        "failed": len(failures),
        "skipped_non_official": skipped,
        "failures": failures,
        "all_captures_unreviewed": True,
        "identity_intervals_created": 0,
        "corporate_action_events_approved": 0,
        "manifest": str(MANIFEST),
    }
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return report


if __name__ == "__main__":
    result = capture()
    # Preserve partial evidence and its explicit CAPTURE_INCOMPLETE report.
    # Downstream archive/hash verification must still run.
    raise SystemExit(0)
