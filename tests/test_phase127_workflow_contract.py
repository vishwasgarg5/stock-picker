from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_legacy_forecast_workflow_does_not_run_phase127_without_artifacts():
    workflow = (ROOT / ".github/workflows/forecast-calibration-ci.yml").read_text(encoding="utf-8")
    assert "python -m src.phase127_volatility_target" not in workflow
    assert "data/phase127_volatility_target_" not in workflow


def test_canonical_phase127_workflow_supplies_all_frozen_inputs():
    workflow = (ROOT / ".github/workflows/accepted-research-panel-experiment.yml").read_text(encoding="utf-8")
    for argument in (
        "--panel", "--manifest", "--ohlcv-sha256", "--listing-master-sha256",
        "--gap-evidence-sha256", "--code-commit-sha",
    ):
        assert argument in workflow
    assert "outputs/accepted_research_panel/manifest.json" in workflow
    assert "outputs/phase127/" in workflow
