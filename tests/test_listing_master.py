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
