"""Capture dated 2018 United Spirits split notices from Diageo's official notice board.

Capture-only: never approves events or identity intervals. TLS verification is mandatory.
"""
from __future__ import annotations
import csv, hashlib, json, re, ssl
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlsplit, parse_qs
from urllib.request import Request, urlopen

SOURCE_PAGE = "https://www.diageoindia.com/en/investors/shareholder-centre/notice-board?page=8"
ROOT = Path("data/research_model/source_evidence/year=2018/q1-q2")
OUT = ROOT / "archive" / "MCDOWELL-N"
MANIFEST = ROOT / "mcdowell_2018_split_notice_manifest.csv"
REPORT = ROOT / "mcdowell_2018_split_notice_report.json"
TARGETS = {
    "2018-04-13-board-outcome": "board meeting outcome",
    "2018-06-05-postal-ballot-results": "share split postal ballot results",
}

class TableRowParser(HTMLParser):
    """Keep table-row text together with PDF anchors in that same row."""
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.anchor = [], None, None
    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "tr":
            self.row = {"text": [], "links": []}
        elif tag == "a" and self.row is not None:
            self.anchor = {"href": dict(attrs).get("href", ""), "text": []}
    def handle_data(self, data):
        if self.row is not None:
            self.row["text"].append(data)
        if self.anchor is not None:
            self.anchor["text"].append(data)
    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == "a" and self.anchor is not None:
            self.row["links"].append((self.anchor["href"], " ".join(self.anchor["text"])))
            self.anchor = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None

def get(url, context, referer=None):
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
        "Accept": "text/html,application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
    }
    if referer:
        headers["Referer"] = referer
    with urlopen(Request(url, headers=headers), timeout=60, context=context) as response:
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

    page, ctype, final_page, status = get(SOURCE_PAGE, context)
    if status != 200 or "html" not in ctype:
        raise RuntimeError(f"Official notice board fetch failed: HTTP {status}, {ctype}")
    parser = TableRowParser()
    parser.feed(page.decode("utf-8", errors="replace"))
    rows, failures = [], []

    for document_id, phrase in TARGETS.items():
        candidates = []
        for row in parser.rows:
            row_text = re.sub(r"\\s+", " ", re.sub(r"[\\u2010-\\u2015–—]+", " ", " ".join(row["text"]))).strip().lower()
            if phrase in row_text:
                for href, label in row["links"]:
                    if href and ".pdf" in href.lower():
                        candidates.append((label or row_text, urljoin(final_page, href)))
        if len(candidates) != 1:
            failures.append({
                "document_id": document_id,
                "reason": "expected exactly one PDF link in matching dated table row",
                "matching_pdf_links": len(candidates),
            })
            continue
        label, url = candidates[0]
        # Diageo wraps PDF downloads in pdf-viewer.aspx; fetch the underlying PDF.
        parsed = urlsplit(url)
        if parsed.path.lower().endswith("pdf-viewer.aspx"):
            src = parse_qs(parsed.query).get("src", [""])[0]
            if not src:
                failures.append({"document_id": document_id, "url": url, "reason": "PDF viewer URL has no src parameter"})
                continue
            url = urljoin("https://www.diageoindia.com", src)
        try:
            body, pdf_type, final_url, http_status = get(url, context, final_page)
            if http_status != 200 or not body.startswith(b"%PDF-"):
                raise ValueError(f"not a valid PDF: HTTP {http_status}, {pdf_type}, {len(body)} bytes")
            digest = hashlib.sha256(body).hexdigest()
            archive = OUT / f"{document_id}_{digest[:16]}.pdf"
            archive.write_bytes(body)
            rows.append({
                "document_id": document_id, "document_title": label,
                "source_page_url": SOURCE_PAGE, "canonical_url": url, "retrieved_url": final_url,
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "content_type": pdf_type, "http_status": http_status,
                "byte_length": len(body), "sha256": digest,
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
        "expected_documents": len(TARGETS), "captured_documents": len(rows),
        "failures": failures, "all_captures_unreviewed": True,
        "corporate_action_events_approved": 0, "identity_intervals_created": 0,
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if failures or len(rows) != len(TARGETS):
        raise SystemExit(f"INCOMPLETE_CAPTURE: {len(rows)}/{len(TARGETS)} documents captured")

if __name__ == "__main__":
    main()
