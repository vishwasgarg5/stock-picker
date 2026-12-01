import csv
import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path

from research_model.data.audit_identity_bhavcopy_observations import audit


class IdentityBhavcopyObservationAuditTests(unittest.TestCase):
    def _write_csv(self, path: Path, rows: list[dict[str, str]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def _fixture(self, root: Path, old_isin: str = "INE000A01010") -> tuple[Path, Path, Path, Path]:
        archive_root = root / "data/research_model/nse/bhavcopy/year=2018/quarter=Q1"
        old_path = archive_root / "NSE_CM_bhavcopy_20180102.zip"
        new_path = archive_root / "NSE_CM_bhavcopy_20180103.zip"
        payloads = [
            ("2018-01-02", old_path, old_isin),
            ("2018-01-03", new_path, "INE000A01028"),
        ]
        manifest_rows = []
        for session_date, path, isin in payloads:
            path.parent.mkdir(parents=True, exist_ok=True)
            csv_payload = f"SYMBOL,SERIES,OPEN,ISIN\nABC,EQ,10.0,{isin}\n".encode()
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr(f"cm{session_date.replace('-', '')}.csv", csv_payload)
                archive.comment = b"test"
            data = path.read_bytes()
            manifest_rows.append({
                "session_date": session_date,
                "format": "LEGACY_NSE_CSV_ZIP",
                "source_url": f"https://archives.nseindia.com/{session_date}.zip",
                "retrieved_url": f"https://archives.nseindia.com/{session_date}.zip",
                "retrieved_at_utc": "2026-11-30T00:00:00Z",
                "byte_length": str(len(data)),
                "sha256": hashlib.sha256(data).hexdigest(),
                "archive_path": path.relative_to(root).as_posix(),
                "status": "CAPTURED_UNREVIEWED",
                "error": "",
                "identity_rows": "1",
                "invalid_isin_rows": "0",
                "missing_isin_rows": "0",
            })
        q1_manifest = root / "q1.csv"
        q2_manifest = root / "q2.csv"
        self._write_csv(q1_manifest, manifest_rows)
        self._write_csv(q2_manifest, [dict(manifest_rows[0], session_date="2018-04-02")])
        candidates = root / "candidates.csv"
        candidate = {
            "venue": "NSE",
            "symbol": "ABC",
            "series": "EQ",
            "old_isin": old_isin,
            "new_isin": "INE000A01028",
            "last_old_observed_on": "2018-01-02",
            "first_new_observed_on": "2018-01-03",
            "old_source_document_sha256": manifest_rows[0]["sha256"],
            "new_source_document_sha256": manifest_rows[1]["sha256"],
            "review_status": "UNREVIEWED",
        }
        self._write_csv(candidates, [candidate])
        return candidates, q1_manifest, q2_manifest, root

    def test_verifies_old_and_new_isin_rows_against_exact_nse_archives(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates, q1, q2, repo_root = self._fixture(root)
            report = audit(candidates, q1, q2, repo_root)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["candidate_transitions"], 1)
            self.assertEqual(report["observations_verified"], 2)
            self.assertTrue(all(row["isin_match"] for row in report["observations"]))
            self.assertEqual(report["transition_approval"], "NONE")

    def test_rejects_candidate_isin_that_does_not_match_daily_bhavcopy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates, q1, q2, repo_root = self._fixture(root)
            with candidates.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            rows[0]["old_isin"] = "INE000A01028"
            self._write_csv(candidates, rows)
            report = audit(candidates, q1, q2, repo_root)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(any("expected ISIN" in error for error in report["errors"]))

    def test_rejects_tampered_daily_archive_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            candidates, q1, q2, repo_root = self._fixture(root)
            archive_path = repo_root / "data/research_model/nse/bhavcopy/year=2018/quarter=Q1/NSE_CM_bhavcopy_20180102.zip"
            archive_bytes = archive_path.read_bytes()
            archive_path.write_bytes(archive_bytes[:-1] + b"X")
            report = audit(candidates, q1, q2, repo_root)
            self.assertEqual(report["status"], "FAIL")
            self.assertTrue(any("SHA-256 mismatch" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main()
