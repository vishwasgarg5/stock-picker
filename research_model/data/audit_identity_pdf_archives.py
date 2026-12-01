"""Extract searchable text metadata from every captured identity PDF.

This audit verifies archive bytes against capture_manifest.csv and reports PDF
text/ISIN observations. It does not determine source authority or approve
identity transitions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any

from pypdf import PdfReader

from research_model.data.validate_identity_history import valid_isin

ISIN_RE = re.compile(r"\b[A-Z]{2}[A-Z0-9]{9}[0-9]\b")


def _snippet(text: str, isin: str) -> str:
    index = text.find(isin)
    if index < 0:
        return ""
    return " ".join(text[max(0, index - 100): index + len(isin) + 100].split())


def audit(manifest_path: Path, archive_root: Path, candidates_path: Path | None = None) -> dict[str, Any]:
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    expected: dict[str, dict[str, str]] = {}
    if candidates_path and candidates_path.exists():
        with candidates_path.open("r", encoding="utf-8-sig", newline="") as handle:
            expected = {row["symbol"]: row for row in csv.DictReader(handle)}
    documents: list[dict[str, Any]] = []
    errors: list[str] = []
    for row in manifest:
        if "pdf" not in (row.get("content_type") or "").lower() and not row.get("archive_path", "").lower().endswith(".pdf"):
            continue
        relative = (row.get("archive_path") or "").strip()
        safe = bool(relative) and not PurePosixPath(relative).is_absolute() and ".." not in PurePosixPath(relative).parts and "\\" not in relative
        if not safe:
            errors.append(f"{row.get('document_id')}: unsafe archive path")
            continue
        path = (archive_root / relative).resolve()
        if not path.is_relative_to(archive_root.resolve()):
            errors.append(f"{row.get('document_id')}: archive path escapes root")
            continue
        if not path.is_file():
            errors.append(f"{row.get('document_id')}: archived PDF missing")
            continue
        data = path.read_bytes()
        actual_hash = hashlib.sha256(data).hexdigest()
        actual_size = len(data)
        if actual_size != int(row["byte_length"]):
            errors.append(f"{row.get('document_id')}: byte length mismatch")
        if actual_hash != row["sha256"].lower():
            errors.append(f"{row.get('document_id')}: SHA-256 mismatch")
        try:
            reader = PdfReader(BytesIO(data), strict=False)
            page_texts = [page.extract_text() or "" for page in reader.pages]
            normalized_pages = [" ".join(text.split()) for text in page_texts]
            normalized_text = "\n".join(normalized_pages)
            compact_pages = [re.sub(r"[^A-Z0-9]", "", text.upper()) for text in normalized_pages]
            compact_text = "".join(compact_pages)
            found_isins = sorted({
                isin for isin in ISIN_RE.findall(normalized_text) if valid_isin(isin)
            })
            candidate = expected.get(row.get("symbol", ""), {})
            old_isin = candidate.get("old_isin", "")
            new_isin = candidate.get("new_isin", "")
            old_pages = [index + 1 for index, text in enumerate(compact_pages) if old_isin and old_isin in text]
            new_pages = [index + 1 for index, text in enumerate(compact_pages) if new_isin and new_isin in text]
            isin_label_contexts = []
            for page_number, page_text in enumerate(normalized_pages, start=1):
                for match in re.finditer(r"ISIN", page_text, flags=re.IGNORECASE):
                    isin_label_contexts.append({
                        "page": page_number,
                        "context": " ".join(page_text[max(0, match.start() - 100):match.end() + 160].split()),
                    })
                    if len(isin_label_contexts) >= 8:
                        break
                if len(isin_label_contexts) >= 8:
                    break
            documents.append({
                "document_id": row["document_id"],
                "symbol": row["symbol"],
                "source_class": row["source_class"],
                "archive_path": relative,
                "byte_length": actual_size,
                "sha256": actual_hash,
                "page_count": len(reader.pages),
                "extracted_text_chars": len(normalized_text),
                "extracted_text_sha256": hashlib.sha256(normalized_text.encode("utf-8")).hexdigest(),
                "isin_candidates": found_isins,
                "expected_old_isin": old_isin,
                "expected_new_isin": new_isin,
                "old_isin_found": bool(old_isin and old_isin in compact_text),
                "new_isin_found": bool(new_isin and new_isin in compact_text),
                "old_isin_pages": old_pages,
                "new_isin_pages": new_pages,
                "old_isin_context": _snippet(normalized_text, old_isin) if old_isin else "",
                "new_isin_context": _snippet(normalized_text, new_isin) if new_isin else "",
                "isin_label_contexts": isin_label_contexts,
            })
        except Exception as exc:
            errors.append(f"{row.get('document_id')}: PDF text extraction failed: {type(exc).__name__}: {exc}")
    return {
        "status": "PASS" if not errors else "FAIL",
        "pdf_documents_audited": len(documents),
        "error_count": len(errors),
        "errors": errors,
        "interpretation": "Text extraction and byte integrity only; no authority or identity transition approval.",
        "documents": documents,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.manifest, args.archive_root, args.candidates)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
