# V2 Stock-Selection Model Improvement Specification

**Status:** Research specification; not production authorization  
**Target:** Isolated V2 research branch  
**Baseline:** Main branch at the time this specification was started  
**Safety invariant:** V1 remains unchanged and authoritative. V2 remains shadow-only until every mandatory evidence and promotion gate passes and a separate production authorization is granted.

## 1. Objective

Evolve the research system from primarily next-session OHLC forecasting into a point-in-time, cross-sectional Indian-equity ranking and portfolio-research system.

The primary research question is:

> Using only information genuinely available at decision time, can the system rank eligible stocks so that a realistically executable, diversified portfolio earns positive risk-adjusted excess returns after all trading costs across multiple market regimes?

OHLC forecasting remains a supporting diagnostic, not the primary investment objective.

## 2. Evidence-based baseline and known limitations

The latest inspected Model Progress Audit (run 46365435384, 30 Nov 2026) reported 111 checks: 96 PASS, 0 FAIL, 3 BLOCKED and 12 REVIEW. The repository/evidence inventory job exited non-zero because mandatory readiness evidence remained blocked; the six regression groups passed. A successful regression suite is not proof of investment edge.

The main-branch historical coverage artifact inspected during this review reported:
- 501 universe symbols and 918,981 valid OHLCV rows;
- history from 2018-01-01 through 2026-11-27;
- 499 symbols meeting the 50-session training minimum;
- 498 verified listing dates and three unresolved dates (BAGMANE, BIRET, EMBASSY);
- six pre-listing anomalies and 350 listing-history cases requiring review;
- listing-master refresh status PARTIAL, with NSE API 403 responses and an unsuccessful MII security-master fallback parse.

The existing index-feature experiment reports improvements in aggregate metrics for the augmented feature set, but uses only 30 test sessions across three windows and reports incomplete index-feature availability. Treat this as a promising hypothesis, not promotion evidence.

Prior research readiness evidence identified missing verified point-in-time security identity, corporate-action and historical index-membership records. Re-run the evidence audit before treating those counts as current; do not infer that the gaps are closed merely because source specifications have been archived.

## 3. Non-negotiable research controls

1. **Point-in-time correctness:** Every feature, universe membership, security identity, fundamental and corporate action must have an effective date and an availability/known-at timestamp.
2. **No survivorship bias:** Reconstruct the eligible universe as it existed on each historical decision date, including delisted, suspended, renamed and merged securities where source evidence permits.
3. **No look-ahead leakage:** Fit transforms, imputers, feature selection, scaling and model parameters only on the training window.
4. **Purged chronological validation:** Purge or embargo overlapping forward-return labels at train/test boundaries.
5. **Corporate-action correctness:** Adjust labels and simulated holdings for splits, bonuses, dividends, rights, mergers and symbol/ISIN changes using verified event records.
6. **Execution realism:** Use next-tradable-session execution rules, liquidity constraints, price bands, suspensions, realistic slippage and complete applicable charges.
7. **Fail closed:** Missing or conflicting source evidence makes the affected symbol/date ineligible or REVIEW; never fabricate values or silently backfill evidence.
8. **Reproducibility:** Freeze data manifests, code SHA, dependency versions, random seeds, decision clock and model artifacts for every experiment.
9. **V1 isolation:** No V1 model, workflow, trading decision, production data or schedule is modified by this research specification.
10. **No gate weakening:** Evidence readiness and production promotion remain separate, explicit hard gates.

## 4. Target definition

Create independently versioned forward-return labels for 5, 10 and 20 exchange sessions.

For security i and decision date t:
- Calculate total-return-aware forward security return over horizon h using verified corporate-action handling.
- Calculate the benchmark return over the same horizon and convention.
- Define excess return as security total return minus benchmark total return.
- Preserve raw return, benchmark return, excess return, label start/end timestamps, corporate-action adjustment status and source lineage.

Use multiple benchmark views where appropriate:
- Nifty 50 for broad-market comparison;
- Nifty 500 for broad-universe comparison;
- relevant sector index for sector-relative evaluation.

Do not select one benchmark after seeing test results. Pre-register the primary benchmark and report all secondary comparisons.

## 5. Feature families

Implement one family at a time and retain a baseline comparison.

### 5.1 Price momentum and trend
- 1, 3, 6 and 12-month total-return momentum;
- 52-week high/low distance;
- moving-average trend and slope;
- cross-sectional and sector-relative momentum.

### 5.2 Risk and volatility
- realized volatility over multiple windows;
- downside volatility and drawdown;
- ATR and gap risk;
- market beta and residual volatility;
- liquidity-adjusted volatility.

### 5.3 Liquidity and tradability
- traded value and turnover;
- rolling median traded value;
- volume stability and abnormal volume;
- spread/impact proxy only where data supports it;
- capacity estimate against portfolio participation limits.

### 5.4 Quality, growth and value
- ROE, ROCE, operating margin, leverage and cash conversion;
- revenue, EBITDA and EPS growth;
- valuation ratios and earnings yield.

Fundamental features must use the actual public release/availability timestamp, not the financial period end date. Restatements must not overwrite what was known historically.

### 5.5 Market and sector regime
- benchmark trend, volatility and breadth;
- advance/decline and market participation;
- sector relative strength and sector volatility;
- regime labels computed causally from information available at t.

Feature family addition requires an ablation report showing incremental out-of-sample value, missingness, stability and turnover impact.

## 6. Model challengers

Keep the current HistGradientBoostingRegressor + ExtraTreesRegressor ensemble as a benchmark challenger, not an assumed winner.

Compare against:
- simple momentum and sector-relative ranking baselines;
- regularized linear/ridge models;
- gradient boosting regression;
- pairwise/listwise ranking approaches where sample size supports them;
- calibrated expected-return and uncertainty models.

Do not introduce deep learning unless simpler methods have been rigorously tested and a specific data structure justifies it.

Model selection must be based on rolling out-of-sample portfolio utility and ranking quality, not training fit. Ensemble weights must be estimated only inside each training window.

## 7. Validation design

Use expanding or rolling chronological walk-forward evaluation. Maintain a final untouched holdout period. Purge overlapping labels and embargo where necessary.

Report at minimum:
- daily cross-sectional Rank IC and its distribution;
- IC information ratio and confidence intervals using time-block-aware inference;
- top-minus-bottom quantile return spread;
- top-k precision/recall only as secondary diagnostics;
- net portfolio excess return;
- annualized return, volatility, Sharpe and Sortino;
- maximum drawdown and recovery time;
- turnover, capacity, exposure and transaction costs;
- benchmark-relative performance;
- results by year, bull/bear/sideways regime, volatility regime, sector and liquidity bucket;
- robustness to reasonable parameter perturbations.

Do not treat individual stock-day rows as independent observations. Use session-level or block/bootstrap methods that respect serial and cross-sectional dependence. Correct for multiple testing when many features, horizons or model variants are explored.

## 8. Portfolio construction and execution simulation

Build a deterministic daily portfolio simulator with:
- explicit rebalance schedule and holding horizon;
- configurable top-k or score-threshold selection;
- volatility-aware position sizing with per-name caps;
- sector and industry concentration limits;
- single-name and portfolio liquidity constraints;
- cash handling and no-trade rules;
- corporate-action-aware holdings and returns;
- next-session execution and realistic rejected/unfilled order handling;
- full brokerage, STT, exchange transaction charges, GST, stamp duty, SEBI charges where applicable, DP charges where relevant, and slippage/impact;
- turnover and capacity reporting.

Broker-specific costs must come from dated, source-backed broker documents. A fixed 0.10% round-trip assumption may remain a sensitivity scenario but must not be described as verified broker evidence.

## 9. Confidence and abstention

Calibrate predicted return distributions or probabilities using only out-of-sample predictions. Evaluate calibration by time period and regime.

The decision layer must support:
- BUY/eligible ranking only when expected net return exceeds a predeclared hurdle;
- NO_TRADE when uncertainty is high, data is incomplete, liquidity is insufficient or expected net return is not attractive;
- explicit reason codes for exclusions and abstentions.

A model score is not a probability unless calibration evidence demonstrates that interpretation.

## 10. Data and provenance contracts

Every source-backed dataset must record:
- source institution and exact source URL/document;
- retrieval timestamp and effective/publication date;
- original filename and SHA-256;
- parser version and schema version;
- exchange, segment, instrument identifiers and date range;
- row counts, validation outcome and rejected-row report;
- immutable raw archive location and normalized output location.

Partition normalized historical data by capability, exchange and year/quarter where appropriate. Keep raw source artifacts immutable. Build explicit reconciliation reports rather than silently overwriting old observations.

Mandatory datasets before historical ranking claims:
1. dated security masters and point-in-time identity history;
2. listing/delisting and suspension history;
3. corporate-action event history;
4. dated index constituent membership and official weights;
5. point-in-time fundamentals with publication timestamps;
6. OHLCV with source and adjustment conventions;
7. exchange calendar and instrument trading status;
8. broker and execution-cost evidence.

## 11. Proposed capability-based module boundaries

These are proposed names, not claims that these files already exist:
- `research_model/data_sources/`: source adapters, retrieval and raw archive manifests;
- `research_model/security_master/`: identity, listing and symbol history;
- `research_model/corporate_actions/`: event normalization and adjustment;
- `research_model/universe/`: point-in-time universe and membership;
- `research_model/features/`: individual factor-family builders;
- `research_model/labels/`: forward total-return and excess-return labels;
- `research_model/models/`: baseline and challenger estimators;
- `research_model/ranking/`: cross-sectional ranking and score calibration;
- `research_model/portfolio/`: portfolio construction, risk and execution;
- `research_model/backtesting/`: walk-forward orchestration and metrics;
- `research_model/evidence/`: manifests, readiness and promotion evidence;
- `tests/research_model/`: focused unit, contract, leakage and integration tests.

Keep modules small and single-purpose. Avoid moving or deleting existing files until dependency and workflow references are inventoried.

## 12. Suggested research acceptance gates

These are proposed minimum research gates and must be pre-registered before the relevant experiment. They are not claims of achieved performance and do not alone authorize production.

| Gate | Suggested initial criterion |
|---|---|
| Point-in-time data | All securities in evaluated universe have verified identity, eligibility and required source lineage |
| Leakage tests | All deterministic leakage and temporal-integrity tests pass |
| Walk-forward depth | At least 3 years of out-of-sample history and multiple distinct market regimes where data permits |
| Rank IC | Positive mean Rank IC with time-aware confidence interval supporting positive skill |
| Quantile spread | Top-minus-bottom spread positive after costs and stable across windows |
| Portfolio excess return | Positive net excess return against the pre-registered primary benchmark |
| Risk | Sharpe > 1.0 as an initial research target, with drawdown inside a separately approved risk budget |
| Stability | Positive net results in at least 70% of independent evaluation windows; investigate failures rather than hiding them |
| Costs | Full documented cost model plus conservative slippage sensitivity |
| Prospective evidence | At least 100 completed, independently recorded paper trades and at least 6 months of shadow observation; longer if sample diversity is inadequate |
| Governance | Zero mandatory BLOCKED items; no unresolved critical REVIEW items |
| Reproducibility | Independent rerun reproduces key outputs within predeclared tolerances |

A gate failure means no promotion. Thresholds may be revised only through documented, pre-experiment governance—not after observing a disappointing result.

## 13. Implementation sequence

1. Refresh current audit and capture a frozen V1 baseline without modifying V1.
2. Complete official dated security-master acquisition and parser tests.
3. Verify point-in-time security identity, listing/delisting and index membership.
4. Complete corporate-action history and return-adjustment tests.
5. Resolve or explicitly exclude all unresolved symbols and anomalies.
6. Implement point-in-time data contracts and quarterly partitions.
7. Build forward 5/10/20-session total-return and excess-return labels.
8. Implement causal feature families with availability timestamps.
9. Build simple ranking baselines and challenger models.
10. Implement purged walk-forward validation and leakage tests.
11. Implement portfolio simulation and complete cost accounting.
12. Run regime, sector, liquidity and parameter-robustness analysis.
13. Run prospective shadow paper trading and confidence calibration.
14. Generate an independent evidence-readiness report.
15. Consider production only through a separate explicit authorization after every hard gate passes.

## 14. First implementation milestone

The first coding milestone is data integrity, not a new estimator:
- enumerate current historical source artifacts and their coverage;
- identify exact missing dated NSE/BSE master, identity, corporate-action and constituent files;
- implement source-specific acquisition/parsing only after verifying official documented layouts;
- add fixture-based tests for each supported file format;
- preserve raw files and SHA-256 manifests;
- fail closed on unknown formats, ambiguous identifiers and incomplete date coverage.

Do not create synthetic historical records to fill gaps. Do not change the main branch, V1, production schedules or trading decisions in this milestone.

## 15. Definition of done

The specification is implemented only when:
- every required dataset has traceable point-in-time provenance;
- temporal leakage tests pass;
- the forward-return labels are independently reconciled;
- the ranking model demonstrates robust out-of-sample improvement over simple baselines;
- the portfolio simulation demonstrates net-of-cost performance under realistic constraints;
- prospective shadow evidence supports the historical result;
- independent evidence and governance gates pass;
- V1 remains unchanged until separate production authorization.

**Current disposition: V1 remains authoritative; V2 remains research/shadow-only.**
