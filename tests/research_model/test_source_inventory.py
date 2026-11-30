import csv
import json

from research_model.data_sources.source_inventory import build_inventory, inspect_csv


def test_missing_dataset_is_reported_as_missing(tmp_path):
    record = inspect_csv(tmp_path, {
        "dataset": "identity",
        "path": "data/identity.csv",
        "required_columns": ["isin", "symbol"],
        "identity": "effective_dated",
    })
    assert record["status"] == "MISSING"
    assert record["evidence_grade"] == "NOT_INDEPENDENTLY_VERIFIED"


def test_header_only_manifest_is_not_treated_as_evidence(tmp_path):
    path = tmp_path / "data" / "costs.csv"
    path.parent.mkdir()
    path.write_text("broker,document_sha256,total_cost\n", encoding="utf-8")
    record = inspect_csv(tmp_path, {
        "dataset": "costs",
        "path": "data/costs.csv",
        "required_columns": ["broker", "document_sha256", "total_cost"],
        "identity": "broker_docs",
    })
    assert record["status"] == "HEADER_ONLY"
    assert record["row_count"] == 0
    assert record["sha256"]


def test_invalid_required_fields_are_counted(tmp_path):
    path = tmp_path / "data" / "identity.csv"
    path.parent.mkdir()
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["isin", "symbol"])
        writer.writeheader()
        writer.writerow({"isin": "INE000A01000", "symbol": "AAA"})
        writer.writerow({"isin": "", "symbol": "BBB"})
    record = inspect_csv(tmp_path, {
        "dataset": "identity",
        "path": "data/identity.csv",
        "required_columns": ["isin", "symbol"],
        "identity": "effective_dated",
    })
    assert record["status"] == "POPULATED_WITH_INVALID_ROWS"
    assert record["row_count"] == 2
    assert record["invalid_required_rows"] == 1


def test_populated_normalized_file_never_claims_independent_verification(tmp_path):
    path = tmp_path / "data" / "listing.csv"
    path.parent.mkdir()
    path.write_text("symbol,isin\nAAA,INE000A01000\n", encoding="utf-8")
    record = inspect_csv(tmp_path, {
        "dataset": "listing",
        "path": "data/listing.csv",
        "required_columns": ["symbol", "isin"],
        "identity": "current_snapshot",
    })
    assert record["status"] == "POPULATED_UNVERIFIED"
    assert record["evidence_grade"] == "NOT_INDEPENDENTLY_VERIFIED"


def test_inventory_fails_closed_for_missing_critical_history(tmp_path):
    report = build_inventory(tmp_path)
    assert report["promotion_ready"] is False
    assert "corporate_action_event_history" in report["promotion_blockers"]
    assert "point_in_time_security_identity" in report["promotion_blockers"]
    assert "corporate_action_event_history" in report["promotion_blockers"]
    assert report["datasets_total"] == 11
    assert "normalized-file SHA-256" in report["important_note"]


def test_case_inventory_allows_intentionally_unresolved_evidence_fields(tmp_path):
    path = tmp_path / "data" / "cases.csv"
    path.parent.mkdir()
    path.write_text(
        "symbol,event_type,evidence_exchange,evidence_url,classification_status\n"
        "ABC,UNRESOLVED,,,NEEDS_REVIEW\n",
        encoding="utf-8",
    )
    record = inspect_csv(tmp_path, {
        "dataset": "cases",
        "path": "data/cases.csv",
        "required_columns": ["symbol", "event_type", "evidence_exchange", "evidence_url", "classification_status"],
        "row_required_columns": ["symbol", "event_type", "classification_status"],
        "identity": "case_inventory",
    })
    assert record["status"] == "POPULATED_UNVERIFIED"
    assert record["invalid_required_rows"] == 0
