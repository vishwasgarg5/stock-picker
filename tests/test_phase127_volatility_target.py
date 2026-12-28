import hashlib
import json

import numpy as np
import pandas as pd
import pytest

import src.phase127_volatility_target as phase
from src.accepted_research_panel import _canonical_panel_bytes
from src.pipeline import FEATURE_COLUMNS


def _panel(rows=110, symbols=24):
    rng = np.random.default_rng(127)
    dates = pd.bdate_range("2024-01-01", periods=rows)
    records = []
    for i, day in enumerate(dates[:-1]):
        for j in range(symbols):
            noise = rng.normal()
            row = {
                "date": day, "target_date": dates[i + 1], "symbol": f"S{j:03d}",
                "target_close_return": 0.001 * noise + 0.002 * rng.normal(),
                "volatility20": 0.02 + 0.001 * (j % 5),
            }
            for col in FEATURE_COLUMNS:
                row[col] = noise + rng.normal(scale=0.5)
            row["volatility20"] = 0.02 + 0.001 * (j % 5)
            records.append(row)
    return pd.DataFrame(records)


def _manifest(frame):
    return {
        "status": "ACCEPTED_RESEARCH_PANEL_BUILT",
        "ohlcv_sha256": "a" * 64,
        "listing_master_sha256": "b" * 64,
        "gap_evidence_sha256": "c" * 64,
        "code_commit_sha": "d" * 40,
        "panel_sha256": hashlib.sha256(_canonical_panel_bytes(frame)).hexdigest(),
        "n_panel_rows": len(frame),
        "n_panel_symbols": frame.symbol.nunique(),
        "n_feature_dates": frame.date.nunique(),
        "feature_columns": FEATURE_COLUMNS,
        "official_source_unavailable_pairs": 0,
        "invalid_ohlcv_rows": 0,
        "duplicate_keys": 0,
    }


def test_manifest_hashes_and_panel_bytes_are_required(tmp_path):
    frame = _panel(rows=55, symbols=2)
    manifest = _manifest(frame)
    panel_path, manifest_path = tmp_path / "panel.csv", tmp_path / "manifest.json"
    frame.to_csv(panel_path, index=False, date_format="%Y-%m-%d")
    manifest_path.write_text(json.dumps(manifest))
    loaded, got = phase.load_accepted_panel(
        panel_path, manifest_path, expected_ohlcv_sha256="a" * 64,
        expected_listing_master_sha256="b" * 64, expected_gap_evidence_sha256="c" * 64,
        expected_code_commit_sha="d" * 40)
    assert len(loaded) == len(frame)
    assert got["panel_sha256"] == manifest["panel_sha256"]


@pytest.mark.parametrize(("field", "expected", "message"), [
    ("ohlcv_sha256", "e" * 64, "ohlcv_sha256"),
    ("listing_master_sha256", "e" * 64, "listing_master_sha256"),
    ("gap_evidence_sha256", "e" * 64, "gap_evidence_sha256"),
    ("code_commit_sha", "e" * 40, "code_commit_sha"),
])
def test_manifest_frozen_input_mismatch_fails_closed(tmp_path, field, expected, message):
    frame = _panel(rows=55, symbols=2)
    manifest = _manifest(frame)
    panel_path, manifest_path = tmp_path / "panel.csv", tmp_path / "manifest.json"
    frame.to_csv(panel_path, index=False, date_format="%Y-%m-%d")
    manifest_path.write_text(json.dumps(manifest))
    values = {
        "expected_ohlcv_sha256": "a" * 64,
        "expected_listing_master_sha256": "b" * 64,
        "expected_gap_evidence_sha256": "c" * 64,
        "expected_code_commit_sha": "d" * 40,
    }
    values[{
        "ohlcv_sha256": "expected_ohlcv_sha256",
        "listing_master_sha256": "expected_listing_master_sha256",
        "gap_evidence_sha256": "expected_gap_evidence_sha256",
        "code_commit_sha": "expected_code_commit_sha",
    }[field]] = expected
    with pytest.raises(ValueError, match=message):
        phase.load_accepted_panel(panel_path, manifest_path, **values)


def test_panel_byte_hash_mismatch_fails_closed(tmp_path):
    frame = _panel(rows=55, symbols=2)
    manifest = _manifest(frame)
    panel_path, manifest_path = tmp_path / "panel.csv", tmp_path / "manifest.json"
    frame.to_csv(panel_path, index=False, date_format="%Y-%m-%d")
    manifest_path.write_text(json.dumps(manifest))
    mutated = frame.copy()
    mutated.loc[0, "target_close_return"] += 0.01
    mutated.to_csv(panel_path, index=False, date_format="%Y-%m-%d")
    with pytest.raises(ValueError, match="CSV hash"):
        phase.load_accepted_panel(
            panel_path, manifest_path, expected_ohlcv_sha256="a" * 64,
            expected_listing_master_sha256="b" * 64, expected_gap_evidence_sha256="c" * 64,
            expected_code_commit_sha="d" * 40)


def test_duplicate_panel_keys_fail_closed(tmp_path):
    frame = _panel(rows=55, symbols=2)
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    manifest = _manifest(frame)
    panel_path, manifest_path = tmp_path / "panel.csv", tmp_path / "manifest.json"
    frame.to_csv(panel_path, index=False, date_format="%Y-%m-%d")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="duplicate"):
        phase.load_accepted_panel(
            panel_path, manifest_path, expected_ohlcv_sha256="a" * 64,
            expected_listing_master_sha256="b" * 64, expected_gap_evidence_sha256="c" * 64,
            expected_code_commit_sha="d" * 40)


def test_phase127_uses_four_strict_chronological_folds(monkeypatch):
    class ConstantModel:
        def __init__(self, value):
            self.value = value

    def fake_fit(x, y):
        return {"models": [ConstantModel(float(np.mean(y)))], "weights": [1.0]}

    def fake_predict(model, x):
        return np.full(len(x), model["models"][0].value), np.zeros(len(x))

    monkeypatch.setattr(phase, "_fit_ensemble", fake_fit)
    monkeypatch.setattr(phase, "_ensemble_predict", fake_predict)
    summary, folds, sessions = phase.run_volatility_target(_panel(), 4)
    assert summary["folds_completed"] == 4
    assert summary["strict_no_lookahead"]
    assert len(sessions) >= 30
    assert folds.strict_label_cutoff.all()
    assert all(r["train_end_target_date"] < r["test_start_date"] for r in folds.to_dict("records"))
    assert "mean of daily cross-sectional MAE" in summary["primary_metric"]


def test_preregistered_gates_pass_only_when_all_conditions_pass():
    n = 40
    session = pd.DataFrame({
        "incumbent_mae": np.full(n, 0.010),
        "challenger_mae": np.full(n, 0.008),
        "incumbent_directional_accuracy": np.full(n, 0.55),
        "challenger_directional_accuracy": np.full(n, 0.57),
        "incumbent_rank_ic": np.full(n, 0.10),
        "challenger_rank_ic": np.full(n, 0.15),
        "incumbent_top10_bottom10_spread": np.full(n, 0.01),
        "challenger_top10_bottom10_spread": np.full(n, 0.02),
    })
    fold = pd.DataFrame({
        "incumbent_mae": [0.01] * 4,
        "challenger_mae": [0.008, 0.008, 0.008, 0.012],
    })
    result = phase._evaluate_preregistered_gates(session, fold)
    assert result["all_gates_pass"]
    assert result["gates"]["at_least_1pct_relative_mae_improvement"]
    assert result["gates"]["paired_95pct_moving_block_ci_excludes_zero"]
    assert result["gates"]["challenger_beats_incumbent_in_at_least_3_of_4_folds"]


def test_each_preregistered_performance_gate_is_enforced():
    n = 40
    session = pd.DataFrame({
        "incumbent_mae": np.full(n, 0.01), "challenger_mae": np.full(n, 0.0101),
        "incumbent_directional_accuracy": np.full(n, 0.60),
        "challenger_directional_accuracy": np.full(n, 0.50),
        "incumbent_rank_ic": np.full(n, 0.20), "challenger_rank_ic": np.full(n, 0.10),
        "incumbent_top10_bottom10_spread": np.full(n, 0.02),
        "challenger_top10_bottom10_spread": np.full(n, 0.01),
    })
    fold = pd.DataFrame({"incumbent_mae": [0.01] * 4, "challenger_mae": [0.011] * 4})
    result = phase._evaluate_preregistered_gates(session, fold)
    assert not result["all_gates_pass"]
    assert not result["gates"]["at_least_1pct_relative_mae_improvement"]
    assert not result["gates"]["paired_95pct_moving_block_ci_excludes_zero"]
    assert not result["gates"]["challenger_beats_incumbent_in_at_least_3_of_4_folds"]
    assert not result["gates"]["directional_accuracy_not_worse"]
    assert not result["gates"]["ranking_spearman_ic_improves"]
    assert not result["gates"]["top10_minus_bottom10_spread_improves"]


def test_less_than_30_oos_sessions_is_rejected():
    frame = _panel(rows=50, symbols=24)
    with pytest.raises(ValueError, match="30"):
        phase.run_volatility_target(frame, 4)
