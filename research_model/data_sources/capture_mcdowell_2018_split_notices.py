"""Capture dated 2018 United Spirits share-split notices linked from Diageo's official notice board.

This is discovery/capture only. It never approves corporate actions or identity intervals.
TLS verification is mandatory; PDF signature and SHA-256 are checked.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import ssl
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

SOURCE_PAGE = "https://www.diageoindia.com/en/investors/shareholder-centre/notice-board"
ROOT = Path("data/research_model/source_evidence/year=2018/q1-q2")
OUT = ROOT / "archive" / "MCDOWELL-N"
MANIFEST = ROOT / "mcdowell_2018_split_notice_manifest.csv"
REPORT = ROOT / "mcdowell_2018_split_notice_report.json"

TARGETS = {
    "2018-04-13-board-outcome": "Board meeting outcome Share Split",
    "2018-06-05-postal-ballot-results": "Share split postal ballot results",
}

class AnchorParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []
        self.current = None

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "a":
            self.current = {"attrs": dict(attrs), "text": []}

    def handle_data(self, data):
        if self.current is not None:
            self.current["text"].append(data)

    def handle_endtag(self, tag):
        if tag.lower() == "a" and self.current is not None:
            item = self.current
            attrs = item["attrs"]
            label = " ".join(item["text"])
            label += " " + str(attrs.get("title", "")) + " " + str(attrs.get("aria-label", ""))
            self.items.append((label, attrs.get("href", "")))
            self.current = None

def get(url: str, context: ssl.SSLContext, referer: str | None = None):
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
        "Accept": "text/html,application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
    }
    if referer:
        headers["Referer"] = referer
    request = Request(url, headers=headers)
    with urlopen(request, timeout=60, context=context) as response:
        final = response.geturl()
        if urlparse(final).scheme != "https":
            raise ValueError(f"HTTPS downgrade rejected: {final}")
        return response.read(), response.headers.get("Content-Type", "").split(";")[0].lower(), final, response.status

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    context = ssl.create_default_context()
    try:
        import certifi
        context.load_verify_locations(certifi.where())
    except ImportError:
        pass

    page, content_type, final_page, status = get(SOURCE_PAGE, context)
    if status != 200 or "html" not in content_type:
        raise RuntimeError(f"Official notice board fetch failed: HTTP {status}, {content_type}")
    parser = AnchorParser()
    parser.feed(page.decode("utf-8", errors="replace"))

    rows, failures = [], []
    for document_id, phrase in TARGETS.items():
        matches = []
        for label, href in parser.items:
            normalized = re.sub(r"\\s+", " ", label).strip().lower()
            if phrase.lower() in normalized and href:
                matches.append((label.strip(), urljoin(final_page, href)))
        if not matches:
            failures.append({"document_id": document_id, "reason": "matching official PDF link not found"})
            continue
        # Prefer a direct PDF URL when the page exposes multiple matching anchors.
        label, url = next((x for x in matches if ".pdf" in x[1].lower()), matches[0])
        if urlparse(url).scheme != "https":
            failures.append({"document_id": document_id, "reason": "non-HTTPS link rejected", "url": url})
            continue
        try:
            body, ctype, final_url, http_status = get(url, context, final_page)
            if http_status != 200 or not body.startswith(b"%PDF-"):
                raise ValueError(f"not a valid PDF response: HTTP {http_status}, {ctype}, {len(body)} bytes")
            digest = hashlib.sha256(body).hexdigest()
            archive = OUT / f"{document_id}_{digest[:16]}.pdf"
            archive.write_bytes(body)
            rows.append({
                "document_id": document_id,
                "document_title": label,
                "source_page_url": SOURCE_PAGE,
                "canonical_url": url,
                "retrieved_url": final_url,
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "content_type": ctype,
                "http_status": http_status,
                "byte_length": len(body),
                "sha256": digest,
                "archive_path": str(archive.relative_to(ROOT)),
                "capture_status": "CAPTURED_UNREVIEWED",
            })
        except Exception as exc:
            failures.append({"document_id": document_id, "url": url, "reason": str(exc)})

    fields = ["document_id","document_title","source_page_url","canonical_url","retrieved_url",
              "retrieved_at_utc","content_type","http_status","byte_length","sha256","archive_path","capture_status"]
    with MANIFEST.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_page_url": SOURCE_PAGE,
        "source_page_sha256": hashlib.sha256(page).hexdigest(),
        "expected_documents": len(TARGETS),
        "captured_documents": len(rows),
        "failures": failures,
        "all_captures_unreviewed": True,
        "corporate_action_events_approved": 0,
        "identity_intervals_created": 0,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
