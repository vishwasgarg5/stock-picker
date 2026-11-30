import csv
from pathlib import Path

REVIEW = (
    Path(__file__).parents[2]
    / "data"
    / "research_model"
    / "reviews"
    / "nse_mii_isin_exception_review.csv"
)


def test_mii_isin_exception_review_is_complete_and_fail_closed():
    with REVIEW.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    required = {
        "snapshot_date",
        "symbol",
        "series",
        "isin",
        "isin_status",
        "assessment_status",
        "assessment_note",
        "secondary_discovery_leads_only",
        "secondary_lead_limitation",
    }
    assert rows, "exception review ledger must not be empty"
    assert required.issubset(rows[0])

    keys = [(row["snapshot_date"], row["symbol"], row["series"]) for row in rows]
    assert len(keys) == len(set(keys)), "duplicate snapshot/security exception rows"

    # Discovery and checksum classification are not approvals. Every
    # exception remains unresolved until primary evidence is independently
    # captured and reviewed.
    forbidden = {"APPROVED", "VERIFIED", "WAIVED", "ACCEPTED"}
    for row in rows:
        status = row["assessment_status"].upper()
        assert not any(token in status for token in forbidden), row
        assert row["isin_status"] == "INVALID_FORMAT_OR_CHECKSUM"
        assert row["isin"]
        assert row["assessment_note"].strip()

    ceenik = [row for row in rows if row["symbol"] == "CEENIKEXPO"]
    ideaspace = [row for row in rows if row["symbol"] == "IDEASPACE"]
    debt = [row for row in rows if row["symbol"] == "61GJ28"]
    assert len(ceenik) == 4
    assert len(ideaspace) == 4
    assert len(debt) == 2

    for row in ceenik + ideaspace:
        assert row["secondary_discovery_leads_only"].startswith("https://")
        assert any(term in row["secondary_lead_limitation"].lower() for term in ("not", "neither"))
        assert "no mapping inferred" in row["secondary_lead_limitation"].lower() or (
            "do not replace" in row["secondary_lead_limitation"].lower()
        )

    # The official-reference match for the debt instrument is not a checksum
    # waiver; it remains an explicit unresolved exception.
    assert all(row["assessment_status"] == "OFFICIAL_REFERENCE_MATCH_CHECKSUM_EXCEPTION" for row in debt)

    # Lock the observed exchange values and their snapshot scope. This is a
    # provenance regression guard, not an assertion that any value is valid.
    expected = {
        "CEENIKEXPO": ("INE539101013", "EQ", "0", "1", "UNRESOLVED_CHECKSUM_EXCEPTION"),
        "IDEASPACE": ("311B01011", "RV", "0", "0", "UNRESOLVED_MALFORMED_IDENTIFIER"),
        "61GJ28": ("IN1520250085", "SG", "4", "0", "OFFICIAL_REFERENCE_MATCH_CHECKSUM_EXCEPTION"),
    }
    assert {row["snapshot_date"] for row in rows} == {
        "2024-02-05", "2024-02-06", "2025-09-30", "2026-11-27"
    }
    for symbol, (isin, series, type_flag, permitted, status) in expected.items():
        selected = [row for row in rows if row["symbol"] == symbol]
        assert selected, symbol
        assert all(row["isin"] == isin for row in selected), symbol
        assert all(row["series"] == series for row in selected), symbol
        assert all(row["security_type_flag_raw"] == type_flag for row in selected), symbol
        assert all(row["permitted_to_trade_raw"] == permitted for row in selected), symbol
        assert all(row["assessment_status"] == status for row in selected), symbol
