"""Tests for point-in-time security identity history validation."""
import csv
import tempfile
import unittest
from pathlib import Path

from research_model.data.validate_identity_history import REQUIRED_COLUMNS, validate_identity_history


def identity_row(**updates):
    row = {
        "venue": "NSE", "source_id": "NSE_DAILY_MII_SECURITY_FILE",
        "isin": "INE009A01021", "symbol": "INFY", "series": "EQ",
        "security_code": "500209", "valid_from": "2020-01-01", "valid_to": "2022-12-31",
        "source_name": "Official exchange master", "source_url": "https://example.invalid/master",
        "source_document_sha256": "2d3f5c42b11ca15a77af1f8cb0f078d4c5b4ec24302b10feda2542b9cf84c0c7", "retrieved_at_utc": "2023-01-01T00:00:00Z",
        "evidence_reference": "master-row-1", "verification_status": "PENDING",
        "reviewed_by": "", "reviewed_at_utc": "",
    }
    row.update(updates)
    return row


class IdentityHistoryTests(unittest.TestCase):
    def write_rows(self, directory, rows):
        path = Path(directory) / "identity.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def write_document_manifest(self, directory, capture_status="INDEPENDENTLY_REVIEWED", digest=None, archive_path="nse/master.csv", payload=b"official-source-bytes", byte_length=None, source_id="NSE_DAILY_MII_SECURITY_FILE", venue="NSE"):
        import hashlib
        root = Path(directory) / "archive"
        target = root / archive_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        row = {
            "document_id": "DOC-001", "source_id": source_id,
            "venue": venue, "canonical_url": "https://example.invalid/master",
            "retrieved_url": "https://example.invalid/master",
            "sha256": digest or hashlib.sha256(payload).hexdigest(),
            "capture_status": capture_status, "archive_path": archive_path,
            "byte_length": str(byte_length if byte_length is not None else len(payload)),
            "reviewed_by": "test reviewer" if capture_status == "INDEPENDENTLY_REVIEWED" else "",
            "reviewed_at_utc": "2026-01-01T00:00:00Z" if capture_status == "INDEPENDENTLY_REVIEWED" else "",
            "review_basis": "official source content inspected" if capture_status == "INDEPENDENTLY_REVIEWED" else "",
            "review_notes": "fixture review notes" if capture_status == "INDEPENDENTLY_REVIEWED" else "",
        }
        path = Path(directory) / "documents.csv"
        columns = ["document_id", "source_id", "venue", "canonical_url", "retrieved_url", "sha256", "capture_status", "archive_path", "byte_length", "reviewed_by", "reviewed_at_utc", "review_basis", "review_notes"]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerow(row)
        return path, root

    def test_identity_must_reference_manifested_independently_reviewed_document(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row()])
            manifest, archive_root = self.write_document_manifest(directory)
            report = validate_identity_history(identity, manifest, archive_root)
            self.assertEqual(report["error_count"], 0)
            self.assertTrue(report["source_document_manifest_checked"])

    def test_unreviewed_manifest_document_cannot_support_identity_row(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row()])
            manifest, archive_root = self.write_document_manifest(directory, capture_status="CAPTURED_UNREVIEWED")
            report = validate_identity_history(identity, manifest, archive_root)
            self.assertTrue(any("not independently reviewed" in error for error in report["errors"]))

    def test_identity_document_hash_must_exist_in_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row(source_document_sha256="c" * 64)])
            manifest, archive_root = self.write_document_manifest(directory)
            report = validate_identity_history(identity, manifest, archive_root)
            self.assertTrue(any("absent from supplied source-document manifest" in error for error in report["errors"]))

    def test_source_document_manifest_must_have_linkage_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row()])
            manifest = Path(directory) / "incomplete-documents.csv"
            manifest.write_text("sha256,capture_status\n" + "b" * 64 + ",INDEPENDENTLY_REVIEWED\n", encoding="utf-8")
            report = validate_identity_history(identity, manifest)
            self.assertTrue(any("source-document manifest missing required columns" in error for error in report["errors"]))
            self.assertGreater(report["error_count"], 0)

    def test_archive_bytes_are_verified_against_manifest_length_and_sha256(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row()])
            manifest, archive_root = self.write_document_manifest(directory)
            report = validate_identity_history(identity, manifest, archive_root)
            self.assertEqual(report["error_count"], 0)
            self.assertEqual(report["byte_verified_documents"], 1)
            self.assertEqual(report["archive_byte_integrity"], "CHECKED")

    def test_msei_venue_can_reference_an_independently_reviewed_msei_document(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row(venue="MSEI", source_id="MSEI_LISTING_CIRCULAR_2018")])
            manifest, archive_root = self.write_document_manifest(
                directory, source_id="MSEI_LISTING_CIRCULAR_2018", venue="MSEI"
            )
            report = validate_identity_history(identity, manifest, archive_root)
            self.assertEqual(report["error_count"], 0)
            self.assertEqual(report["structurally_valid_rows"], 1)

    def test_independently_reviewed_document_requires_review_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row()])
            manifest, archive_root = self.write_document_manifest(directory)
            with manifest.open("r", newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
                columns = list(rows[0])
            rows[0]["reviewed_by"] = ""
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            report = validate_identity_history(identity, manifest, archive_root)
            self.assertTrue(any("independently reviewed document missing reviewed_by" in error for error in report["errors"]))

    def test_missing_archived_document_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row()])
            manifest, archive_root = self.write_document_manifest(directory)
            (archive_root / "nse/master.csv").unlink()
            report = validate_identity_history(identity, manifest, archive_root)
            self.assertTrue(any("archived document is missing" in error for error in report["errors"]))

    def test_tampered_archive_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row()])
            manifest, archive_root = self.write_document_manifest(directory)
            (archive_root / "nse/master.csv").write_bytes(b"tampered-source-bytes")
            report = validate_identity_history(identity, manifest, archive_root)
            self.assertTrue(any("SHA-256 mismatch" in error for error in report["errors"]))

    def test_archive_byte_length_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row()])
            manifest, archive_root = self.write_document_manifest(directory, byte_length=1)
            report = validate_identity_history(identity, manifest, archive_root)
            self.assertTrue(any("byte length mismatch" in error for error in report["errors"]))

    def test_archive_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row()])
            manifest, archive_root = self.write_document_manifest(directory, archive_path="../outside.csv")
            report = validate_identity_history(identity, manifest, archive_root)
            self.assertTrue(any("safe relative POSIX path" in error for error in report["errors"]))

    def test_archive_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row()])
            manifest, archive_root = self.write_document_manifest(directory)
            outside = Path(directory) / "outside.csv"
            outside.write_bytes(b"official-source-bytes")
            archived = archive_root / "nse/master.csv"
            archived.unlink()
            archived.symlink_to(outside)
            report = validate_identity_history(identity, manifest, archive_root)
            self.assertTrue(any("escapes archive root" in error for error in report["errors"]))

    def test_archive_root_is_required_for_source_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row()])
            manifest, _ = self.write_document_manifest(directory)
            report = validate_identity_history(identity, manifest)
            self.assertTrue(any("archive_root is required" in error for error in report["errors"]))

    def test_empty_schema_is_review_required_without_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            report = validate_identity_history(self.write_rows(directory, []))
            self.assertEqual(report["status"], "REVIEW_REQUIRED")
            self.assertEqual(report["row_count"], 0)
            self.assertEqual(report["error_count"], 0)
            self.assertEqual(report["independent_verification"], "NOT_PERFORMED_BY_THIS_VALIDATOR")

    def test_sequential_symbol_intervals_for_same_isin_are_allowed(self):
        first = identity_row()
        second = identity_row(
            symbol="INFY2", valid_from="2023-01-01", valid_to="",
            evidence_reference="master-row-2",
        )
        with tempfile.TemporaryDirectory() as directory:
            report = validate_identity_history(self.write_rows(directory, [first, second]))
            self.assertEqual(report["overlapping_intervals"], 0)
            self.assertEqual(report["structurally_valid_rows"], 2)

    def test_overlapping_intervals_for_same_isin_are_flagged(self):
        first = identity_row(valid_to="2023-06-30")
        second = identity_row(symbol="OLDINFY", valid_from="2023-06-01", valid_to="")
        with tempfile.TemporaryDirectory() as directory:
            report = validate_identity_history(self.write_rows(directory, [first, second]))
            self.assertEqual(report["overlapping_intervals"], 1)
            self.assertTrue(any("overlapping validity interval" in error for error in report["errors"]))

    def test_bad_isin_and_reversed_dates_are_rejected(self):
        row = identity_row(isin="INE009A01022", valid_from="2024-01-01", valid_to="2023-01-01")
        with tempfile.TemporaryDirectory() as directory:
            report = validate_identity_history(self.write_rows(directory, [row]))
            self.assertGreaterEqual(report["error_count"], 2)
            self.assertEqual(report["structurally_valid_rows"], 0)

    def test_missing_evidence_is_rejected(self):
        row = identity_row(source_url="", source_document_sha256="bad", evidence_reference="")
        with tempfile.TemporaryDirectory() as directory:
            report = validate_identity_history(self.write_rows(directory, [row]))
            self.assertEqual(report["structurally_valid_rows"], 0)
            self.assertGreaterEqual(report["error_count"], 3)



    def test_same_isin_can_have_independent_nse_and_bse_intervals(self):
        nse = identity_row()
        bse = identity_row(
            venue="BSE", source_id="BSE_STANDARD_SECURITY_MASTER_FORMAT",
            symbol="500209", security_code="500209",
        )
        with tempfile.TemporaryDirectory() as directory:
            report = validate_identity_history(self.write_rows(directory, [nse, bse]))
            self.assertEqual(report["overlapping_intervals"], 0)
            self.assertEqual(report["structurally_valid_rows"], 2)
            self.assertEqual(report["venue_isin_count"], 2)
            self.assertEqual(report["isin_count"], 2)  # legacy alias

    def test_identity_source_id_must_match_manifest_even_when_venue_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row(source_id="BSE_STANDARD_SECURITY_MASTER_FORMAT")])
            manifest, archive_root = self.write_document_manifest(directory)
            report = validate_identity_history(identity, manifest, archive_root)
            self.assertTrue(any(
                "source_id and venue do not match" in error
                for error in report["errors"]
            ))

    def test_identity_venue_and_source_must_match_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            identity = self.write_rows(directory, [identity_row(venue="BSE")])
            manifest, archive_root = self.write_document_manifest(directory)
            report = validate_identity_history(identity, manifest, archive_root)
            self.assertTrue(any(
                "source_id and venue do not match" in error
                for error in report["errors"]
            ))


    def test_same_venue_symbol_series_cannot_overlap_across_different_isins(self):
        first = identity_row(
            isin="INE009A01021", symbol="REUSED", series="EQ",
            valid_from="2020-01-01", valid_to="2022-12-31",
        )
        second = identity_row(
            isin="INE115A01026", symbol="REUSED", series="EQ",
            valid_from="2022-06-01", valid_to="",
        )
        with tempfile.TemporaryDirectory() as directory:
            report = validate_identity_history(self.write_rows(directory, [first, second]))
            self.assertEqual(report["overlapping_venue_isin_intervals"], 0)
            self.assertEqual(report["overlapping_venue_symbol_series_intervals"], 1)
            self.assertTrue(any(
                "overlapping symbol/series identity" in error
                for error in report["errors"]
            ))

    def test_same_venue_symbol_series_can_be_reused_after_prior_interval_ends(self):
        first = identity_row(
            isin="INE009A01021", symbol="REUSED", series="EQ",
            valid_from="2020-01-01", valid_to="2022-05-31",
        )
        second = identity_row(
            isin="INE115A01026", symbol="REUSED", series="EQ",
            valid_from="2022-06-01", valid_to="",
        )
        with tempfile.TemporaryDirectory() as directory:
            report = validate_identity_history(self.write_rows(directory, [first, second]))
            self.assertEqual(report["overlapping_venue_symbol_series_intervals"], 0)
            self.assertEqual(report["error_count"], 0)


    def test_same_venue_security_code_cannot_overlap_across_different_isins(self):
        first = identity_row(
            isin="INE009A01021", symbol="FIRST", security_code="777001",
            valid_from="2020-01-01", valid_to="2022-12-31",
        )
        second = identity_row(
            isin="INE115A01026", symbol="SECOND", security_code="777001",
            valid_from="2022-06-01", valid_to="",
        )
        with tempfile.TemporaryDirectory() as directory:
            report = validate_identity_history(self.write_rows(directory, [first, second]))
            self.assertEqual(report["overlapping_venue_security_code_intervals"], 1)
            self.assertTrue(any(
                "overlapping security_code identity" in error
                for error in report["errors"]
            ))

    def test_same_venue_security_code_can_be_reused_after_prior_interval_ends(self):
        first = identity_row(
            isin="INE009A01021", symbol="FIRST", security_code="777001",
            valid_from="2020-01-01", valid_to="2022-05-31",
        )
        second = identity_row(
            isin="INE115A01026", symbol="SECOND", security_code="777001",
            valid_from="2022-06-01", valid_to="",
        )
        with tempfile.TemporaryDirectory() as directory:
            report = validate_identity_history(self.write_rows(directory, [first, second]))
            self.assertEqual(report["overlapping_venue_security_code_intervals"], 0)
            self.assertEqual(report["error_count"], 0)


    def test_normalized_manifest_contains_only_reviewed_and_registered_sources(self):
        root = Path(__file__).resolve().parents[2]
        review_path = root / "data/research_model/source_evidence/year=2018/q1-q2/identity_source_document_review.csv"
        manifest_path = root / "data/research_model/source_evidence/year=2018/q1-q2/identity_source_document_manifest.csv"
        registry_path = root / "research_model/schemas/identity_source_registry.csv"
        with review_path.open("r", newline="", encoding="utf-8") as handle:
            reviewed = list(csv.DictReader(handle))
        with manifest_path.open("r", newline="", encoding="utf-8") as handle:
            manifest = list(csv.DictReader(handle))
        with registry_path.open("r", newline="", encoding="utf-8") as handle:
            registry = {row["source_id"]: row for row in csv.DictReader(handle)}
        registered_ids = set(registry)
        accepted_decisions = {
            "ACCEPTED_IDENTITY_SOURCE",
            "ACCEPTED_IDENTITY_SNAPSHOT",
            "ACCEPTED_IDENTITY_SNAPSHOT_CONFLICTED",
        }
        accepted_ids = {row["document_id"] for row in reviewed if row["review_decision"] in accepted_decisions}
        manifest_ids = {row["document_id"] for row in manifest}
        self.assertEqual(len(reviewed), 45)
        self.assertEqual(len(manifest), 13)
        self.assertEqual(manifest_ids, accepted_ids)
        self.assertTrue({row["source_id"] for row in manifest}.issubset(registered_ids))
        for row in manifest:
            source = registry[row["source_id"]]
            self.assertEqual(row["venue"], source["venue"])
            self.assertEqual(source["review_status"], "REVIEWED_AUTHORITATIVE")

    def test_all_eleven_identity_transitions_remain_unresolved(self):
        root = Path(__file__).resolve().parents[2]
        candidates_path = root / "data/research_model/reviews/year=2018/q1-q2/identity_transition_candidates.csv"
        assessment_path = root / "data/research_model/reviews/year=2018/q1-q2/identity_transition_assessment.csv"
        history_path = root / "research_model/schemas/security_identity_history.csv"
        with candidates_path.open("r", newline="", encoding="utf-8") as handle:
            candidates = list(csv.DictReader(handle))
        with assessment_path.open("r", newline="", encoding="utf-8") as handle:
            assessments = list(csv.DictReader(handle))
        with history_path.open("r", newline="", encoding="utf-8") as handle:
            identity_rows = list(csv.DictReader(handle))
        self.assertEqual(len(candidates), 11)
        self.assertTrue(all(row["review_status"] == "UNREVIEWED" for row in candidates))
        self.assertEqual(len(assessments), 11)
        self.assertTrue(all(row["review_status"] == "UNRESOLVED" for row in assessments))
        self.assertEqual(identity_rows, [])

if __name__ == "__main__":
    unittest.main()
