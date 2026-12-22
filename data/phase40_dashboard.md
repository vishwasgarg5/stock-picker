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
- Scored rows: 360
- Holdout metrics: {'rows': 140, 'open_mape_pct': 1.3827233501439065, 'high_mape_pct': 2.215545719991375, 'low_mape_pct': 2.3469819156628215, 'close_mape_pct': 2.8309241175695954, 'close_direction_accuracy_pct': 53.57142857142857, 'status': 'SCORED'}

## Trading evidence
- Promotion gate: NOT_ELIGIBLE_INSUFFICIENT_OR_UNFAVORABLE_EVIDENCE
- Matched sessions: 49; V2 executed trades: 3

## Data and news audits
- Data checks: 6
- News checks: 6

Note: saved-prediction replay is not a model-refit walk-forward backtest. These reports do not change strategy decisions.
