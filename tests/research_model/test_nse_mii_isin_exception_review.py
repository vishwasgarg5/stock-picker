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
