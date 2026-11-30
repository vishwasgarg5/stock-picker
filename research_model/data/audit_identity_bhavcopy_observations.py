"""Verify NSE 2018 daily bhavcopy observations referenced by identity candidates.

This verifies dated exchange-market-data observations only. It does not infer
corporate-action causality, establish security-master intervals, or approve
identity transitions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from io import StringIO
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_observation(path: Path, symbol: str, series: str) -> tuple[dict[str, str] | None, str]:
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(members) != 1:
            raise ValueError(f"expected exactly one CSV member in ZIP; found {len(members)}")
        member = members[0]
        content = archive.read(member).decode("utf-8-sig")
    reader = csv.DictReader(StringIO(content))
    if not reader.fieldnames:
        raise ValueError("bhavcopy CSV has no header")
    columns = {name.strip().upper(): name for name in reader.fieldnames}
    required = {"SYMBOL", "SERIES", "ISIN"}
    missing = sorted(required - set(columns))
    if missing:
        raise ValueError("bhavcopy CSV missing columns: " + ", ".join(missing))
    matches = [
        row for row in reader
        if (row.get(columns["SYMBOL"]) or "").strip().upper() == symbol.upper()
        and (row.get(columns["SERIES"]) or "").strip().upper() == series.upper()
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one {symbol}/{series} row; found {len(matches)}")
    row = {key.strip().upper(): (value or "").strip() for key, value in matches[0].items() if key}
    return {"symbol": row["SYMBOL"], "series": row["SERIES"], "isin": row["ISIN"]}, member


def audit(
    candidates_path: Path,
    q1_manifest_path: Path,
    q2_manifest_path: Path,
    repo_root: Path,
) -> dict[str, Any]:
    candidates = _read_csv(candidates_path)
    manifests = _read_csv(q1_manifest_path) + _read_csv(q2_manifest_path)
    manifest_by_date = {row["session_date"]: row for row in manifests}
    cache: dict[tuple[str, str, str], tuple[dict[str, str], str]] = {}
    observations: list[dict[str, Any]] = []
    errors: list[str] = []
    for candidate in candidates:
        symbol = candidate["symbol"].strip()
        series = candidate["series"].strip()
        for side, date_field, hash_field, isin_field in (
            ("last_old_observed", "last_old_observed_on", "old_source_document_sha256", "old_isin"),
            ("first_new_observed", "first_new_observed_on", "new_source_document_sha256", "new_isin"),
        ):
            session_date = candidate[date_field].strip()
            manifest = manifest_by_date.get(session_date)
            if manifest is None:
                errors.append(f"{symbol} {side} {session_date}: no daily bhavcopy manifest row")
                continue
            if manifest.get("status") not in {"CAPTURED", "CAPTURED_UNREVIEWED"}:
                errors.append(f"{symbol} {side} {session_date}: manifest status is {manifest.get('status')}")
                continue
            expected_sha = manifest["sha256"].strip().lower()
            if candidate[hash_field].strip().lower() != expected_sha:
                errors.append(f"{symbol} {side} {session_date}: candidate hash differs from daily manifest")
                continue
            relative = manifest["archive_path"].strip()
            path = (repo_root / relative).resolve()
            if not path.is_relative_to(repo_root.resolve()):
                errors.append(f"{symbol} {side} {session_date}: archive path escapes repository root")
                continue
            if not path.is_file():
                errors.append(f"{symbol} {side} {session_date}: archive missing at {relative}")
                continue
            data = path.read_bytes()
            actual_sha = _sha256(data)
            actual_size = len(data)
            if actual_size != int(manifest["byte_length"]):
                errors.append(f"{symbol} {side} {session_date}: byte length mismatch")
                continue
            if actual_sha != expected_sha:
                errors.append(f"{symbol} {side} {session_date}: SHA-256 mismatch")
                continue
            cache_key = (session_date, symbol, series)
            try:
                if cache_key not in cache:
                    cache[cache_key] = _extract_observation(path, symbol, series)
                observed, member = cache[cache_key]
            except Exception as exc:
                errors.append(f"{symbol} {side} {session_date}: cannot extract NSE row: {type(exc).__name__}: {exc}")
                continue
            expected_isin = candidate[isin_field].strip().upper()
            if observed["isin"].upper() != expected_isin:
                errors.append(
                    f"{symbol} {side} {session_date}: expected ISIN {expected_isin}, "
                    f"observed {observed['isin']}"
                )
            observations.append({
                "symbol": symbol,
                "series": series,
                "observation_type": side,
                "session_date": session_date,
                "expected_isin": expected_isin,
                "observed_isin": observed["isin"],
                "isin_match": observed["isin"].upper() == expected_isin,
                "archive_path": relative,
                "archive_byte_length": actual_size,
                "archive_sha256": actual_sha,
                "zip_member": member,
                "source_url": manifest["source_url"],
                "candidate_review_status": candidate["review_status"],
            })
    return {
        "status": "PASS" if not errors else "FAIL",
        "candidate_transitions": len(candidates),
        "observations_expected": len(candidates) * 2,
        "observations_verified": len(observations),
        "error_count": len(errors),
        "errors": errors,
        "transition_approval": "NONE",
        "interpretation": "Verifies NSE daily bhavcopy symbol/series/ISIN observations and source archive bytes only; does not resolve transitions.",
        "observations": observations,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--q1-manifest", required=True, type=Path)
    parser.add_argument("--q2-manifest", required=True, type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.candidates, args.q1_manifest, args.q2_manifest, args.repo_root)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
