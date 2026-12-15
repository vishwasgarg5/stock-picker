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
- Scored rows: 275
- Holdout metrics: {'rows': 95, 'open_mape_pct': 0.46534366061167864, 'high_mape_pct': 1.600233839108792, 'low_mape_pct': 1.3194536390527907, 'close_mape_pct': 2.0151571543873392, 'close_direction_accuracy_pct': 53.68421052631579, 'status': 'SCORED'}

## Trading evidence
- Promotion gate: NOT_ELIGIBLE_INSUFFICIENT_OR_UNFAVORABLE_EVIDENCE
- Matched sessions: 44; V2 executed trades: 3

## Data and news audits
- Data checks: 6
- News checks: 6

Note: saved-prediction replay is not a model-refit walk-forward backtest. These reports do not change strategy decisions.
