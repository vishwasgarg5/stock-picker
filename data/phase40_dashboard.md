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
- Scored rows: 320
- Holdout metrics: {'rows': 120, 'open_mape_pct': 0.6945949016900835, 'high_mape_pct': 1.6225908095494739, 'low_mape_pct': 1.506568768005282, 'close_mape_pct': 2.1078129946601796, 'close_direction_accuracy_pct': 55.833333333333336, 'status': 'SCORED'}

## Trading evidence
- Promotion gate: NOT_ELIGIBLE_INSUFFICIENT_OR_UNFAVORABLE_EVIDENCE
- Matched sessions: 47; V2 executed trades: 3

## Data and news audits
- Data checks: 6
- News checks: 6

Note: saved-prediction replay is not a model-refit walk-forward backtest. These reports do not change strategy decisions.
