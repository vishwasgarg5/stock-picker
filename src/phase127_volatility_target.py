from __future__ import annotations
"""Phase 127: pre-registered volatility-target experiment on the accepted panel only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .accepted_research_panel import _canonical_panel_bytes
from .pipeline import FEATURE_COLUMNS, _fit_ensemble, _ensemble_predict

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "phase127"
OUTPUT_JSON = OUTPUT_DIR / "summary.json"
OUTPUT_CSV = OUTPUT_DIR / "by_fold.csv"
OUTPUT_SESSION_CSV = OUTPUT_DIR / "by_session.csv"
OUTPUT_DECISION_JSON = OUTPUT_DIR / "decision.json"
BOOTSTRAP_SEED = 127
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_BLOCK_LENGTH = 5
MIN_OOS_SESSIONS = 30
MIN_RELATIVE_MAE_IMPROVEMENT = 0.01


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_accepted_panel(
    panel_path: Path,
    manifest_path: Path,
    *,
    expected_ohlcv_sha256: str,
    expected_listing_master_sha256: str,
    expected_gap_evidence_sha256: str,
    expected_code_commit_sha: str,
) -> tuple[pd.DataFrame, dict]:
    """Load only a manifest-bound accepted panel; never fall back to raw OHLCV."""
    panel_path, manifest_path = Path(panel_path), Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {
        "ohlcv_sha256": expected_ohlcv_sha256,
        "listing_master_sha256": expected_listing_master_sha256,
        "gap_evidence_sha256": expected_gap_evidence_sha256,
        "code_commit_sha": expected_code_commit_sha,
    }
    if manifest.get("status") != "ACCEPTED_RESEARCH_PANEL_BUILT":
        raise ValueError("Phase 127 requires ACCEPTED_RESEARCH_PANEL_BUILT manifest")
    for key, value in expected.items():
        if not value or manifest.get(key) != value:
            raise ValueError(f"Accepted panel manifest {key} does not match frozen input")
    for key in ("panel_sha256",):
        if not isinstance(manifest.get(key), str) or len(manifest[key]) != 64:
            raise ValueError(f"Accepted panel manifest has invalid {key}")
    frame = pd.read_csv(panel_path, parse_dates=["date", "target_date"])
    actual_panel_hash = _sha256(_canonical_panel_bytes(frame))
    if actual_panel_hash != manifest["panel_sha256"]:
        raise ValueError("Accepted panel CSV hash does not match manifest")
    required = {"date", "target_date", "symbol", "target_close_return", "volatility20", *FEATURE_COLUMNS}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Accepted panel missing required columns: {missing}")
    frame["date"] = pd.to_datetime(frame.date, errors="coerce").dt.normalize()
    frame["target_date"] = pd.to_datetime(frame.target_date, errors="coerce").dt.normalize()
    frame["symbol"] = frame.symbol.astype(str).str.upper().str.strip()
    if frame[["date", "target_date", "symbol"]].isna().any().any() or frame.symbol.eq("").any():
        raise ValueError("Accepted panel contains invalid keys or dates")
    if frame.duplicated(["date", "symbol"]).any():
        raise ValueError("Accepted panel contains duplicate date/symbol keys")
    if not (frame.target_date > frame.date).all():
        raise ValueError("Accepted panel contains non-forward target dates")
    if len(frame) != int(manifest.get("n_panel_rows", -1)):
        raise ValueError("Accepted panel row count does not match manifest")
    if frame.symbol.nunique() != int(manifest.get("n_panel_symbols", -1)):
        raise ValueError("Accepted panel symbol count does not match manifest")
    if frame.date.nunique() != int(manifest.get("n_feature_dates", -1)):
        raise ValueError("Accepted panel feature-date count does not match manifest")
    if manifest.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError("Accepted panel feature schema differs from Phase 127")
    if int(manifest.get("official_source_unavailable_pairs", -1)) != 0:
        raise ValueError("Accepted panel has unavailable official source evidence")
    if int(manifest.get("invalid_ohlcv_rows", -1)) != 0 or int(manifest.get("duplicate_keys", -1)) != 0:
        raise ValueError("Accepted panel manifest reports invalid or duplicate source rows")
    return frame, manifest


def _session_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    records = []
    for day, group in predictions.groupby("date", sort=True):
        actual = group.actual.to_numpy(float)
        incumbent = group.incumbent.to_numpy(float)
        challenger = group.challenger.to_numpy(float)
        ic_inc = group[["incumbent", "actual"]].corr(method="spearman").iloc[0, 1]
        ic_chal = group[["challenger", "actual"]].corr(method="spearman").iloc[0, 1]
        spread_inc = spread_chal = np.nan
        if len(group) >= 20:
            inc_rank = group.sort_values(["incumbent", "symbol"], ascending=[False, True], kind="mergesort")
            chal_rank = group.sort_values(["challenger", "symbol"], ascending=[False, True], kind="mergesort")
            spread_inc = float(inc_rank.actual.head(10).mean() - inc_rank.actual.tail(10).mean())
            spread_chal = float(chal_rank.actual.head(10).mean() - chal_rank.actual.tail(10).mean())
        records.append({
            "date": pd.Timestamp(day),
            "incumbent_mae": float(np.mean(np.abs(incumbent - actual))),
            "challenger_mae": float(np.mean(np.abs(challenger - actual))),
            "zero_baseline_mae": float(np.mean(np.abs(actual))),
            "incumbent_directional_accuracy": float(np.mean(np.sign(incumbent) == np.sign(actual))),
            "challenger_directional_accuracy": float(np.mean(np.sign(challenger) == np.sign(actual))),
            "incumbent_rank_ic": float(ic_inc) if np.isfinite(ic_inc) else np.nan,
            "challenger_rank_ic": float(ic_chal) if np.isfinite(ic_chal) else np.nan,
            "incumbent_top10_bottom10_spread": spread_inc,
            "challenger_top10_bottom10_spread": spread_chal,
            "symbols": int(len(group)),
        })
    return pd.DataFrame(records)


def _moving_block_bootstrap_ci(differences: np.ndarray, *, seed: int = BOOTSTRAP_SEED,
                               replicates: int = BOOTSTRAP_REPLICATES,
                               block_length: int = BOOTSTRAP_BLOCK_LENGTH) -> tuple[float, float]:
    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < MIN_OOS_SESSIONS:
        raise ValueError(f"Paired bootstrap requires at least {MIN_OOS_SESSIONS} sessions")
    if block_length < 1 or replicates < 100:
        raise ValueError("Invalid moving-block bootstrap configuration")
    rng = np.random.default_rng(seed)
    n = len(values)
    n_blocks = int(np.ceil(n / block_length))
    means = np.empty(replicates, dtype=float)
    starts_max = n - block_length
    for i in range(replicates):
        starts = rng.integers(0, starts_max + 1, size=n_blocks) if starts_max >= 0 else np.zeros(n_blocks, dtype=int)
        sample = np.concatenate([values[s:s + block_length] for s in starts])[:n]
        means[i] = sample.mean()
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _evaluate_preregistered_gates(session: pd.DataFrame, fold: pd.DataFrame) -> dict:
    if len(session) < MIN_OOS_SESSIONS:
        raise ValueError(f"Phase 127 requires at least {MIN_OOS_SESSIONS} distinct out-of-sample sessions")
    inc_mae = float(session.incumbent_mae.mean())
    chal_mae = float(session.challenger_mae.mean())
    relative_improvement = (inc_mae - chal_mae) / inc_mae if inc_mae > 0 else float("-inf")
    ci_low, ci_high = _moving_block_bootstrap_ci(
        (session.challenger_mae - session.incumbent_mae).to_numpy(float)
    )
    fold_wins = int((fold.challenger_mae < fold.incumbent_mae).sum())
    inc_da = float(session.incumbent_directional_accuracy.mean())
    chal_da = float(session.challenger_directional_accuracy.mean())
    inc_ic = float(session.incumbent_rank_ic.mean())
    chal_ic = float(session.challenger_rank_ic.mean())
    inc_spread = float(session.incumbent_top10_bottom10_spread.mean())
    chal_spread = float(session.challenger_top10_bottom10_spread.mean())
    gates = {
        "minimum_30_oos_sessions": len(session) >= MIN_OOS_SESSIONS,
        "at_least_1pct_relative_mae_improvement": relative_improvement >= MIN_RELATIVE_MAE_IMPROVEMENT,
        "paired_95pct_moving_block_ci_excludes_zero": ci_high < 0.0,
        "challenger_beats_incumbent_in_at_least_3_of_4_folds": fold_wins >= 3 and len(fold) == 4,
        "directional_accuracy_not_worse": chal_da >= inc_da,
        "ranking_spearman_ic_improves": np.isfinite(chal_ic) and np.isfinite(inc_ic) and chal_ic > inc_ic,
        "top10_minus_bottom10_spread_improves": np.isfinite(chal_spread) and np.isfinite(inc_spread) and chal_spread > inc_spread,
    }
    return {
        "gates": gates,
        "all_gates_pass": bool(all(gates.values())),
        "relative_mae_improvement": relative_improvement,
        "incumbent_mean_per_session_mae": inc_mae,
        "challenger_mean_per_session_mae": chal_mae,
        "paired_mae_difference_95pct_ci": [ci_low, ci_high],
        "folds_beating_incumbent": fold_wins,
        "folds_tested": int(len(fold)),
        "incumbent_directional_accuracy": inc_da,
        "challenger_directional_accuracy": chal_da,
        "incumbent_mean_daily_rank_ic": inc_ic,
        "challenger_mean_daily_rank_ic": chal_ic,
        "incumbent_mean_top10_bottom10_spread": inc_spread,
        "challenger_mean_top10_bottom10_spread": chal_spread,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": BOOTSTRAP_REPLICATES,
                      "block_length_sessions": BOOTSTRAP_BLOCK_LENGTH},
    }


def run_volatility_target(frame: pd.DataFrame, n_folds: int = 4) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    required = {"date", "target_date", "symbol", "target_close_return", "volatility20", *FEATURE_COLUMNS}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Phase 127 input missing columns: {missing}")
    if n_folds != 4:
        raise ValueError("Pre-registered Phase 127 requires exactly four chronological folds")
    x = frame.copy()
    x["date"] = pd.to_datetime(x.date, errors="coerce").dt.normalize()
    x["target_date"] = pd.to_datetime(x.target_date, errors="coerce").dt.normalize()
    x["symbol"] = x.symbol.astype(str).str.upper().str.strip()
    if x[["date", "target_date", "symbol"]].isna().any().any() or x.symbol.eq("").any():
        raise ValueError("Phase 127 has invalid observation keys")
    if x.duplicated(["date", "symbol"]).any():
        raise ValueError("Phase 127 duplicate date/symbol keys")
    for col in FEATURE_COLUMNS + ["target_close_return", "volatility20"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    numeric = x[FEATURE_COLUMNS + ["target_close_return", "volatility20"]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("Accepted panel contains non-finite model inputs or labels")
    if (x.target_close_return <= -1.0).any() or (x.volatility20 <= 0).any():
        raise ValueError("Accepted panel contains invalid return labels or volatility")
    if not (x.target_date > x.date).all():
        raise ValueError("Accepted panel contains non-forward labels")
    dates = np.array(sorted(x.date.unique()))
    initial = max(2, int(len(dates) * 0.60))
    test_dates = dates[initial:]
    if len(test_dates) < MIN_OOS_SESSIONS:
        raise ValueError(f"Phase 127 requires at least {MIN_OOS_SESSIONS} out-of-sample dates")
    blocks = [b for b in np.array_split(test_dates, 4) if len(b)]
    predictions = []
    fold_records = []
    for fold_number, block in enumerate(blocks, 1):
        start = pd.Timestamp(block[0])
        train = x.loc[x.target_date < start].copy()
        test = x.loc[x.date.isin(block)].copy()
        if len(train) < 500 or len(test) < 10:
            raise ValueError(f"Phase 127 insufficient rows in fold {fold_number}")
        train_scale = np.maximum(train.volatility20.to_numpy(float), 1e-4)
        test_scale = np.maximum(test.volatility20.to_numpy(float), 1e-4)
        normalized_model = _fit_ensemble(train[FEATURE_COLUMNS], pd.Series(
            train.target_close_return.to_numpy(float) / train_scale, index=train.index))
        normalized_prediction, _ = _ensemble_predict(normalized_model, test[FEATURE_COLUMNS])
        incumbent_model = _fit_ensemble(train[FEATURE_COLUMNS], train.target_close_return)
        incumbent_prediction, _ = _ensemble_predict(incumbent_model, test[FEATURE_COLUMNS])
        fold_prediction = test[["date", "target_date", "symbol", "target_close_return"]].copy()
        fold_prediction = fold_prediction.rename(columns={"target_close_return": "actual"})
        fold_prediction["incumbent"] = incumbent_prediction
        fold_prediction["challenger"] = normalized_prediction * test_scale
        fold_prediction["fold"] = fold_number
        predictions.append(fold_prediction)
        fold_records.append({"fold": fold_number, "train_rows": len(train), "test_rows": len(test),
                             "train_end_target_date": train.target_date.max().date().isoformat(),
                             "test_start_date": start.date().isoformat(),
                             "test_end_date": pd.Timestamp(block[-1]).date().isoformat(),
                             "strict_label_cutoff": bool(train.target_date.max() < start)})
    pred = pd.concat(predictions, ignore_index=True)
    session = _session_metrics(pred)
    fold_frame = pd.DataFrame(fold_records).merge(
        pred.assign(incumbent_abs=lambda z: (z.incumbent-z.actual).abs(),
                    challenger_abs=lambda z: (z.challenger-z.actual).abs())
        .groupby("fold", as_index=False).agg(
            incumbent_mae=("incumbent_abs", "mean"), challenger_mae=("challenger_abs", "mean")),
        on="fold", how="left")
    # Fold gate uses the same per-session primary metric, not row-weighted error.
    fold_session = pred[["fold", "date"]].drop_duplicates().merge(
        session[["date", "incumbent_mae", "challenger_mae"]], on="date", how="left")
    fold_session = fold_session.groupby("fold", as_index=False).agg(
        incumbent_mae=("incumbent_mae", "mean"), challenger_mae=("challenger_mae", "mean"))
    fold_frame = fold_frame.drop(columns=["incumbent_mae", "challenger_mae"]).merge(fold_session, on="fold")
    gate_result = _evaluate_preregistered_gates(session, fold_frame)
    summary = {
        "phase": 127, "status": "PHASE127_EVALUATION_COMPLETE",
        "input": "hash-validated accepted_research_panel.csv only",
        "rows": int(len(x)), "symbols": int(x.symbol.nunique()),
        "feature_dates": int(x.date.nunique()), "oos_sessions": int(len(session)),
        "folds_completed": int(len(fold_frame)),
        "strict_no_lookahead": bool(fold_frame.strict_label_cutoff.all()),
        "primary_metric": "mean of daily cross-sectional MAE values; each session equally weighted",
        "ranking_metrics": ["daily Spearman rank IC", "equal-weight top-10 minus bottom-10 next-session return spread"],
        "gate_result": gate_result,
        "performance_gate_met": gate_result["all_gates_pass"],
        "decision": "RESEARCH_CANDIDATE_ONLY" if gate_result["all_gates_pass"] else "NO_VOLATILITY_TARGET_QUALIFIED",
        "production": {"champion": "V1", "changed": False, "automatic_promotion": False},
    }
    return summary, fold_frame, session


def write_reports(summary: dict, fold: pd.DataFrame, session: pd.DataFrame,
                  output_dir: Path = OUTPUT_DIR) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    fold.to_csv(output_dir / "by_fold.csv", index=False)
    session.to_csv(output_dir / "by_session.csv", index=False)
    decision = {
        "phase": 127, "status": summary["status"], "decision": summary["decision"],
        "performance_gate_met": summary["performance_gate_met"],
        "gate_result": summary["gate_result"], "production": summary["production"],
        "authority": "RESEARCH_ONLY_NO_PRODUCTION_PROMOTION",
    }
    (output_dir / "decision.json").write_text(json.dumps(decision, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return decision


def run_from_artifact(panel_path: Path, manifest_path: Path, *, expected_ohlcv_sha256: str,
                      expected_listing_master_sha256: str, expected_gap_evidence_sha256: str,
                      expected_code_commit_sha: str, output_dir: Path = OUTPUT_DIR) -> dict:
    frame, manifest = load_accepted_panel(
        panel_path, manifest_path, expected_ohlcv_sha256=expected_ohlcv_sha256,
        expected_listing_master_sha256=expected_listing_master_sha256,
        expected_gap_evidence_sha256=expected_gap_evidence_sha256,
        expected_code_commit_sha=expected_code_commit_sha)
    summary, fold, session = run_volatility_target(frame, n_folds=4)
    summary["accepted_panel_manifest"] = {
        "panel_sha256": manifest["panel_sha256"],
        "ohlcv_sha256": manifest["ohlcv_sha256"],
        "listing_master_sha256": manifest["listing_master_sha256"],
        "gap_evidence_sha256": manifest["gap_evidence_sha256"],
        "code_commit_sha": manifest["code_commit_sha"],
    }
    return write_reports(summary, fold, session, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 127 on a hash-validated accepted panel")
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ohlcv-sha256", required=True)
    parser.add_argument("--listing-master-sha256", required=True)
    parser.add_argument("--gap-evidence-sha256", required=True)
    parser.add_argument("--code-commit-sha", required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    result = run_from_artifact(args.panel, args.manifest,
        expected_ohlcv_sha256=args.ohlcv_sha256,
        expected_listing_master_sha256=args.listing_master_sha256,
        expected_gap_evidence_sha256=args.gap_evidence_sha256,
        expected_code_commit_sha=args.code_commit_sha, output_dir=args.output_dir)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
