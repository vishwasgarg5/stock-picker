"""Read-only content inspection for captured 2018 identity evidence.

This report extracts evidence text and flags review needs. It never approves
corporate actions or creates identity-history intervals.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import subprocess
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path("data/research_model/source_evidence/year=2018/q1-q2")
MANIFEST = ROOT / "capture_manifest.csv"
OUT = Path("data/research_model/reviews/year=2018/q1-q2")
SYMBOLS = {
    "old_isin": {},
    "new_isin": {},
}
DISCOVERY = Path("data/research_model/reviews/year=2018/q1-q2/identity_transition_source_discovery.csv")
TERMS = re.compile(r"ISIN|sub.?div|split|face value|record date|ex.date|effective|INE[0-9A-Z]{9}", re.I)


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def run(command):
    return subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)


def pdf_text(path: Path) -> tuple[str, int, str]:
    info = run(["pdfinfo", str(path)]).stdout
    match = re.search(r"^Pages:\s+(\d+)", info, re.M)
    pages = int(match.group(1)) if match else 0
    text = run(["pdftotext", "-layout", str(path), "-"]).stdout
    method = "PDF_TEXT"
    if len(re.sub(r"\s+", "", text)) < 100:
        method = "OCR"
        chunks = []
        for page in range(1, pages + 1):
            prefix = str(path.parent / f".{path.stem}-page-{page}")
            run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", "220", "-png", "-singlefile", str(path), prefix])
            image_path = Path(prefix + ".png")
            chunks.append(run(["tesseract", str(image_path), "stdout", "--psm", "6"]).stdout)
            image_path.unlink(missing_ok=True)
        text = "\n".join(chunks)
    return text, pages, method


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with DISCOVERY.open(encoding="utf-8-sig", newline="") as f:
        discovery = {r["symbol"]: r for r in csv.DictReader(f)}
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    # Include separately captured dated United Spirits notices without rewriting
    # the original 11-source capture manifest.
    supplemental = ROOT / "mcdowell_2018_split_notice_manifest.csv"
    if supplemental.exists():
        with supplemental.open(encoding="utf-8-sig", newline="") as f:
            extra = list(csv.DictReader(f))
        for item in extra:
            item["symbol"] = "MCDOWELL-N"
            manifest.append(item)
    assert len(manifest) >= 10, f"Expected at least 10 captured evidence documents, found {len(manifest)}"
    rows = []
    for item in manifest:
        path = ROOT / item["archive_path"]
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        assert len(raw) == int(item["byte_length"]), item["document_id"]
        assert digest == item["sha256"], item["document_id"]
        pages = 0
        if raw.startswith(b"%PDF-"):
            text, pages, method = pdf_text(path)
        else:
            parser = TextExtractor()
            parser.feed(raw.decode("utf-8", errors="replace"))
            text = html.unescape(" ".join(parser.parts))
            method = "HTML_VISIBLE_TEXT"
        compact = re.sub(r"\s+", " ", text).strip()
        d = discovery[item["symbol"]]
        old_hit = d["old_isin"] in compact
        new_hit = d["new_isin"] in compact
        terms = [m.group(0) for m in TERMS.finditer(compact)]
        snippets = []
        for match in list(TERMS.finditer(compact))[:12]:
            snippets.append(compact[max(0, match.start()-100):min(len(compact), match.end()+180)])
        relevant = bool(old_hit or new_hit or re.search(r"sub.?div|face value|record date|ex.date", compact, re.I))
        rows.append({
            "symbol": item["symbol"],
            "document_id": item["document_id"],
            "sha256_verified": True,
            "extraction_method": method,
            "pdf_pages": pages,
            "extracted_characters": len(compact),
            "old_isin_found": old_hit,
            "new_isin_found": new_hit,
            "corporate_action_terms_found": relevant,
            "review_status": "CONTENT_REVIEW_REQUIRED" if relevant else "GENERIC_OR_UNCONFIRMED_SOURCE",
            "term_match_count": len(terms),
            "text_snippets": json.dumps(snippets, ensure_ascii=False),
            "archive_path": item["archive_path"],
        })
    fields = list(rows[0])
    with (OUT / "identity_transition_content_review.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "manifest_rows": len(manifest),
        "archives_hash_verified": len(rows),
        "pdf_ocr_documents": [r["symbol"] for r in rows if r["extraction_method"] == "OCR"],
        "content_review_required": [r["symbol"] for r in rows if r["review_status"] == "CONTENT_REVIEW_REQUIRED"],
        "generic_or_unconfirmed_sources": [r["symbol"] for r in rows if r["review_status"] == "GENERIC_OR_UNCONFIRMED_SOURCE"],
        "approved_corporate_action_events": 0,
        "identity_intervals_created": 0,
        "warning": "Text extraction is a triage aid only. Human source interpretation and venue-specific effective-date corroboration remain mandatory.",
    }
    (OUT / "identity_transition_content_review.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
