# Stock Picker Phases 32-40 — Diagnostic Dashboard

- Overall status: **REVIEW_REQUIRED**
- Production champion: **V1**
- V2 promotion: **No**
- Production model/ranking/risk changed: **No**

## Selection funnel
- Status: OBSERVED
- Details: {'status': 'OBSERVED', 'stages': 13, 'final_selected_rows': 2}

## Historical prediction replay
- Status: INSUFFICIENT_HOLDOUT
- Scored rows: 180
- Holdout metrics: {'rows': 60, 'open_mape_pct': 0.4450763391077073, 'high_mape_pct': 1.4862361055578988, 'low_mape_pct': 1.2154968457949504, 'close_mape_pct': 1.9754576588815693, 'close_direction_accuracy_pct': 56.666666666666664, 'status': 'SCORED'}

## Trading evidence
- Promotion gate: NOT_ELIGIBLE_INSUFFICIENT_OR_UNFAVORABLE_EVIDENCE
- Matched sessions: 39; V2 executed trades: 2

## Data and news audits
- Data checks: 6
- News checks: 6

Note: saved-prediction replay is not a model-refit walk-forward backtest. These reports do not change strategy decisions.
