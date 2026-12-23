# Stock Picker Phases 32-40 — Diagnostic Dashboard

- Overall status: **REVIEW_REQUIRED**
- Production champion: **V1**
- V2 promotion: **No**
- Production model/ranking/risk changed: **No**

## Selection funnel
- Status: OBSERVED
- Details: {'status': 'OBSERVED', 'stages': 13, 'final_selected_rows': 3}

## Historical prediction replay
- Status: SCORED
- Scored rows: 380
- Holdout metrics: {'rows': 140, 'open_mape_pct': 69.0291708965558, 'high_mape_pct': 69.71766115774831, 'low_mape_pct': 70.6388625866775, 'close_mape_pct': 70.69906256307438, 'close_direction_accuracy_pct': 48.57142857142857, 'status': 'SCORED'}

## Trading evidence
- Promotion gate: NOT_ELIGIBLE_INSUFFICIENT_OR_UNFAVORABLE_EVIDENCE
- Matched sessions: 50; V2 executed trades: 3

## Data and news audits
- Data checks: 6
- News checks: 6

Note: saved-prediction replay is not a model-refit walk-forward backtest. These reports do not change strategy decisions.
