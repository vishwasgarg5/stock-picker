"""Inventory research-critical datasets without treating normalized rows as source proof.

This module is deliberately read-only. It never downloads, repairs, or fabricates
market data. Its purpose is to make missing historical evidence explicit before
any point-in-time backtest is allowed to consume it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


DATASETS: tuple[dict[str, Any], ...] = (
    {
        "dataset": "current_nse_listing_master",
        "path": "data/nse_listing_master.csv",
        "required_columns": ["symbol", "isin", "listing_date", "listing_date_source", "verified_at_utc"],
        "identity": "current_snapshot_only",
    },
    {
        "dataset": "historical_listing_provenance",
        "path": "data/historical_listing_provenance.csv",
        "required_columns": ["symbol", "event_type", "evidence_exchange", "evidence_url", "classification_status"],
        "row_required_columns": ["symbol", "event_type", "classification_status"],
        "identity": "case_evidence_not_complete_identity_intervals",
    },
    {
        "dataset": "historical_index_membership",
        "path": "data/index_constituents_history.csv",
        "required_columns": ["index", "symbol", "as_of_date", "weight_pct", "weight_method", "source"],
        "identity": "snapshot_membership_not_complete_historical_intervals",
    },
    {
        "dataset": "point_in_time_fundamentals",
        "path": "data/fundamentals_history.csv",
        "required_columns": ["symbol"],
        "identity": "requires_publication_timestamp_and_source_lineage",
    },
    {
        "dataset": "execution_cost_evidence",
        "path": "data/execution_cost_evidence_manifest.csv",
        "required_columns": [
            "broker", "document_path", "document_sha256", "brokerage", "stt",
            "gst", "exchange_charges", "stamp_duty", "total_cost",
        ],
        "identity": "broker_source_document_required",
    },
    {
        "dataset": "corporate_action_event_history",
        "path": "data/corporate_action_events.csv",
        "required_columns": ["isin", "event_type", "ex_date", "source_url", "document_sha256"],
        "identity": "event_level_source_evidence_required",
    },
    {
        "dataset": "captured_source_document_manifest",
        "path": "research_model/schemas/historical_source_documents.csv",
        "required_columns": [
            "document_id", "source_id", "venue", "source_class", "canonical_url",
            "retrieved_url", "retrieved_at_utc", "content_type", "byte_length",
            "sha256", "archive_path", "capture_method", "capture_status",
        ],
        "row_required_columns": [
            "document_id", "source_id", "venue", "source_class", "canonical_url",
            "retrieved_url", "retrieved_at_utc", "content_type", "byte_length",
            "sha256", "archive_path", "capture_method", "capture_status",
        ],
        "identity": "captured_unreviewed_document_manifest_not_archive_byte_verification",
    },
    {
        "dataset": "identity_source_registry",
        "path": "research_model/schemas/identity_source_registry.csv",
        "required_columns": [
            "source_id", "venue", "source_class", "source_name", "canonical_url",
            "authority_scope", "available_fields", "effective_date_basis",
            "retrieval_method", "review_status", "reviewed_by", "reviewed_at_utc", "notes",
        ],
        "row_required_columns": ["source_id", "venue", "source_class", "source_name", "canonical_url", "review_status"],
        "identity": "discovery_registry_not_approved_authoritative_sources",
    },
    {
        "dataset": "security_identity_history_schema",
        "path": "research_model/schemas/security_identity_history.csv",
        "required_columns": [
            "venue", "source_id", "isin", "symbol", "series", "security_code",
            "valid_from", "valid_to", "source_name", "source_url",
            "source_document_sha256", "retrieved_at_utc", "evidence_reference",
            "verification_status", "reviewed_by", "reviewed_at_utc",
        ],
        "identity": "schema_template_only_no_identity_intervals",
    },
    {
        "dataset": "corporate_action_event_schema",
        "path": "research_model/schemas/corporate_action_events.csv",
        "required_columns": [
            "isin", "symbol", "series", "security_code", "action_type", "ex_date",
            "announcement_date", "record_date", "payment_date", "cash_amount",
            "currency", "split_numerator", "split_denominator", "source_name",
            "source_url", "source_document_sha256", "retrieved_at_utc",
            "evidence_reference", "verification_status", "reviewed_by", "reviewed_at_utc",
        ],
        "identity": "schema_template_only_no_corporate_action_events",
    },
    {
        "dataset": "point_in_time_security_identity",
        "path": "data/security_identity_history.csv",
        "required_columns": [
            "isin", "symbol", "exchange", "series", "effective_from",
            "effective_to", "evidence_url", "document_sha256", "retrieved_at_utc",
        ],
        "identity": "effective_dated_identity_intervals_required",
    },
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_csv(root: Path, specification: dict[str, Any]) -> dict[str, Any]:
    path = root / specification["path"]
    result: dict[str, Any] = {
        "dataset": specification["dataset"],
        "path": specification["path"],
        "identity_scope": specification["identity"],
        "required_columns": specification["required_columns"],
        "row_count": 0,
        "columns": [],
        "missing_columns": list(specification["required_columns"]),
        "invalid_required_rows": None,
        "sha256": None,
        "status": "MISSING",
        "evidence_grade": "NOT_INDEPENDENTLY_VERIFIED",
    }
    if not path.is_file():
        return result

    result["sha256"] = _sha256(path)
    if path.stat().st_size == 0:
        result["status"] = "EMPTY_FILE"
        return result

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames or []
            result["columns"] = columns
            row_required = specification.get("row_required_columns", specification["required_columns"])
            result["missing_columns"] = [
                column for column in specification["required_columns"] if column not in columns
            ]
            invalid_rows = 0
            row_count = 0
            for row in reader:
                row_count += 1
                if any(not str(row.get(column, "") or "").strip()
                       for column in row_required):
                    invalid_rows += 1
            result["row_count"] = row_count
            result["invalid_required_rows"] = invalid_rows
    except (OSError, UnicodeError, csv.Error) as exc:
        result["status"] = "PARSE_ERROR"
        result["error"] = str(exc)
        return result

    if result["missing_columns"]:
        result["status"] = "SCHEMA_INCOMPLETE"
    elif row_count == 0:
        result["status"] = "HEADER_ONLY"
    elif invalid_rows:
        result["status"] = "POPULATED_WITH_INVALID_ROWS"
    else:
        result["status"] = "POPULATED_UNVERIFIED"

    # A hash of a normalized CSV is not proof that its upstream exchange
    # document was archived and independently verified.
    return result


def build_inventory(root: str | Path) -> dict[str, Any]:
    repository_root = Path(root).resolve()
    records = [inspect_csv(repository_root, item) for item in DATASETS]
    counts: dict[str, int] = {}
    for record in records:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    return {
        "schema_version": 1,
        "inventory_type": "read_only_research_source_inventory",
        "repository_root": str(repository_root),
        "datasets_total": len(records),
        "status_counts": counts,
        "inventory_complete": all(record["status"] == "POPULATED_UNVERIFIED" for record in records),
        "promotion_ready": False,
        "promotion_blockers": [record["dataset"] for record in records],
        "datasets": records,
        "important_note": (
            "POPULATED_UNVERIFIED means rows and required columns exist; it does not "
            "mean source documents, point-in-time correctness, or historical completeness "
            "have been independently verified. A normalized-file SHA-256 is not a source "
            "document hash. This inventory is never a promotion approval; every listed "
            "dataset remains a promotion blocker until its source evidence is independently "
            "verified and the dedicated readiness gate records that verification."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_inventory(args.root)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
