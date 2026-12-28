import pandas as pd
import pytest

from src.listing_master import load_listing_master_snapshot, normalise_listing_master_frame


def test_listing_dates_normalise_iso_and_day_first_consistently():
    frame = pd.DataFrame({
        "symbol": ["ISO", "DAYFIRST"],
        "listing_date": ["2021-10-11", "11/10/2021"],
    })
    result = normalise_listing_master_frame(frame).set_index("symbol")
    assert result.loc["ISO", "listing_date"] == pd.Timestamp("2021-10-11")
    assert result.loc["DAYFIRST", "listing_date"] == pd.Timestamp("2021-10-11")


def test_conflicting_listing_dates_for_symbol_fail_closed():
    frame = pd.DataFrame({
        "symbol": ["ABC", " abc "],
        "listing_date": ["2021-10-11", "2021-11-10"],
    })
    with pytest.raises(ValueError, match="Conflicting listing dates for ABC"):
        normalise_listing_master_frame(frame)


def test_identical_duplicate_listing_rows_are_deduplicated():
    frame = pd.DataFrame({
        "symbol": ["ABC", " abc "],
        "listing_date": ["2021-10-11", "11/10/2021"],
    })
    result = normalise_listing_master_frame(frame)
    assert len(result) == 1
    assert result.iloc[0]["listing_date"] == pd.Timestamp("2021-10-11")


def test_snapshot_hash_is_stable_for_file_bytes(tmp_path):
    path = tmp_path / "listing.csv"
    path.write_text("symbol,listing_date" + chr(10) + "ABC,2021-10-11" + chr(10), encoding="utf-8")
    frame, metadata = load_listing_master_snapshot(path)
    assert metadata["snapshot_sha256"]
    assert frame.attrs["listing_master_snapshot"] == metadata

@pytest.mark.parametrize("raw_date", [
    "2021-10-11",
    "2021-10-11 00:00:00",
    pd.Timestamp("2021-10-11"),
])
def test_listing_date_normalization_is_idempotent(raw_date):
    frame = pd.DataFrame({"symbol": ["ABSLAMC"], "listing_date": [raw_date]})
    first = normalise_listing_master_frame(frame)
    second = normalise_listing_master_frame(first)

    assert first.loc[0, "listing_date"] == pd.Timestamp("2021-10-11")
    assert second.loc[0, "listing_date"] == pd.Timestamp("2021-10-11")


def test_loading_an_already_normalised_snapshot_preserves_iso_calendar_date():
    original = pd.DataFrame({
        "symbol": ["ABSLAMC"],
        "listing_date": ["2021-10-11"],
    })
    normalised = normalise_listing_master_frame(original)
    snapshot, _ = load_listing_master_snapshot(frame=normalised)

    assert snapshot.loc[0, "listing_date"] == pd.Timestamp("2021-10-11")


def test_independently_verified_reit_listing_dates_are_available_as_source_rows():
    from src.listing_master import verified_listing_date_overrides

    rows = {row["symbol"]: row for row in verified_listing_date_overrides()}
    assert rows["BAGMANE"]["listing_date"] == "2026-05-14"
    assert rows["BAGMANE"]["isin"] == "INE2OVN25015"
    assert rows["BIRET"]["listing_date"] == "2021-02-16"
    assert rows["BIRET"]["isin"] == "INE0FDU25010"
    assert rows["EMBASSY"]["listing_date"] == "2019-04-01"
    assert rows["EMBASSY"]["isin"] == "INE041025011"
    assert all(row["listing_date_source"].startswith("https://") for row in rows.values())


def test_verified_reit_listing_date_overrides_do_not_conflict_with_cache(tmp_path, monkeypatch):
    from src import listing_master

    monkeypatch.setattr(listing_master, "DATA", tmp_path)
    monkeypatch.setattr(listing_master, "FILE", tmp_path / "nse_listing_master.csv")
    existing = pd.DataFrame([
        {"symbol": "BAGMANE", "company_name": "Bagmane Prime Office REIT",
         "isin": "INE2OVN25015", "listing_date": "2026-05-14",
         "listing_date_source": "https://nsearchives.nseindia.com/content/circulars/CML74204.pdf",
         "verified_at_utc": "2026-12-28"},
    ])
    existing.to_csv(listing_master.FILE, index=False)
    # Reconciliation validates that a repeated official source row is idempotent.
    merged = listing_master.merge_verified_listing_date_overrides(existing)
    assert merged.loc[merged.symbol.eq("BAGMANE"), "listing_date"].iloc[0] == pd.Timestamp("2026-05-14")
    assert set(merged.symbol) >= {"BAGMANE", "BIRET", "EMBASSY"}


def test_verified_listing_overrides_prevent_unnecessary_nse_retries(tmp_path, monkeypatch):
    from src import listing_master

    monkeypatch.setattr(listing_master, "DATA", tmp_path)
    monkeypatch.setattr(listing_master, "FILE", tmp_path / "nse_listing_master.csv")

    class Session:
        def __init__(self):
            self.headers = {}
            self.quote_calls = 0

        def get(self, url, timeout, **kwargs):
            if url == listing_master.HOME:
                return object()
            self.quote_calls += 1
            raise AssertionError("verified override symbols must not be re-fetched")

    session = Session()
    result = listing_master.refresh_listing_master(
        ["BAGMANE", "BIRET", "EMBASSY"], session=session, delay_seconds=0
    )
    saved = pd.read_csv(listing_master.FILE).set_index("symbol")

    assert session.quote_calls == 0
    assert result["status"] == "PASS"
    assert result["symbols_cached"] == 3
    assert saved.loc["BAGMANE", "listing_date"] == "2026-05-14"
    assert saved.loc["BIRET", "listing_date"] == "2021-02-16"
    assert saved.loc["EMBASSY", "listing_date"] == "2019-04-01"
