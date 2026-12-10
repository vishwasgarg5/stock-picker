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
- Scored rows: 220
- Holdout metrics: {'rows': 80, 'open_mape_pct': 0.44911808661320723, 'high_mape_pct': 1.638375873893974, 'low_mape_pct': 1.25748574544149, 'close_mape_pct': 2.127262691220871, 'close_direction_accuracy_pct': 57.49999999999999, 'status': 'SCORED'}

## Trading evidence
- Promotion gate: NOT_ELIGIBLE_INSUFFICIENT_OR_UNFAVORABLE_EVIDENCE
- Matched sessions: 42; V2 executed trades: 2

## Data and news audits
- Data checks: 6
- News checks: 6

Note: saved-prediction replay is not a model-refit walk-forward backtest. These reports do not change strategy decisions.
