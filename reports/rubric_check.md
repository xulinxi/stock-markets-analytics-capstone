# Rubric self-check (Evaluation Criteria, `projects/README.md`)

The rubric has **35 checkbox lines worth 36 points**: the last bonus line ("subjective
bonus from a peer reviewer") is worth 1–2 points. It is scored by peers, so it is listed
here but cannot be self-assessed.

**Status values**
- **met**: the evidence exists in the repository.
- **partly**: the work exists but the item's wording asks for more (usually a README section).
- **not yet**: not built, or (for profitability) not achieved.

**Notebook references** name the notebook pair, for example `02_modeling_{crypto,us_stocks}`,
and the section heading in it. Bold items are the mandatory ones for the 6-point minimum.

## Tally

| status | lines |
|---|---|
| met | 31 |
| partly | 3 |
| not yet | 0 |
| peer only | 1 |

(Round 1 of this check: 19 met / 3 partly / 12 not yet / 1 peer.)

**Minimum score:** all 6 bold (mandatory) items are met.

**Partly / not yet, explained:**
- **Exceptional profitability (partly; was "not yet" before Strategy v2):** v1's chosen
  strategy trails the equal-weight universe on test in both markets, and in the walk-forward
  check strategy (a) beats it in only 2 of 10 folds.

  Strategy v2 (`README.md` §10), frozen before its single test run, gives these test facts
  after costs:
  - **US:** +141.0% vs SPY total return +93.7%; CAGR 24.5% vs 17.9%; Sharpe 1.06 vs 0.85;
    max drawdown −18.9% vs −18.8%.
  - **Crypto:** −28.1% vs BTC −46.6%; Sharpe −0.93 vs −1.06; max drawdown −33.7% vs −53.1%.

  Caveats:
  - US v2 still trails the equal-weight universe (CAGR 33.0%), and fails its own drawdown
    criterion.
  - Crypto v2 lost money; a plain trend filter on BTC did better.
  - The design was made with knowledge of the test years, and both universes are
    survivorship-biased.
  - Only forward paper trading can confirm it.
- **Broker API (partly):** `src/broker.py` is a complete Alpaca *paper* client (dry run by
  default, `--execute` to submit). Its order logic is unit-tested with a mocked client
  and the dry run was executed. It has not been run against a real paper account,
  because that needs an account and keys.
- **Cloud (partly):** the GitHub Actions workflow and the Streamlit Community Cloud steps
  are prepared. Nothing has been deployed or run in the cloud yet; that needs a pushed
  repository (the snapshot is already published and linked in `config.py`).

## 1) Problem description (up to 4)

| item | status | evidence |
|---|---|---|
| **README describes the problem briefly** | met | `README.md` §1 Summary, §2 Problem description. |
| README with enough context and end goal | met | `README.md` §2 (context, end goal, output of each run). |
| New problem definition (not the weekly large-cap setup) | met | Hourly crypto with a 24-bar target, plus daily US stocks with a 5-bar target (`config.MARKETS`); `README.md` §2 explains why it is new. |
| Clear description of each step, findings, how to reproduce | met | `README.md` §3–11 (architecture, data, features, EDA, modelling, simulation, findings, exact commands, structure); notebook findings; `reports/review_findings.md`. |

## 2) Data sources (up to 4)

| item | status | evidence |
|---|---|---|
| **Data sources and features from the lectures** | met | `src/data_repo.py` (yfinance indexes, FRED `fetch_macro`); `src/transform.py` `_symbol_features` (growth_*, SMA, volatility, TA-Lib indicators and patterns). |
| 20+ new features with description | met | 62 crypto / 58 stock NEW features (87 distinct), each described in `src/transform.py` `FEATURE_DESCRIPTIONS` and listed in `README.md` §5. Includes the scale-free versions of the price-level indicators (round 2). |
| New data source (not YFinance / FRED) | met | Binance spot klines (`DataRepository.fetch_klines`, API plus monthly archive) and Crypto Fear & Greed from alternative.me (`fetch_fear_greed`). |
| Large dataset, more than 1M records | met | Crypto 2,311,024 rows and stocks 1,103,976 rows (`data/features_*.parquet`; printed in `01_eda_*`, cell 3). |

## 3) Data transformations and EDA (up to 3)

| item | status | evidence |
|---|---|---|
| **One data frame; feature sets defined (TO_PREDICT, NUMERIC, DUMMIES...)** | met | `src/transform.py` `TransformData.build_features` (one table per market); `src/train.py` `TrainModel.define_feature_sets` (GROWTH, TECHNICAL_*, CUSTOM_NUMERICAL, NEW_FEATURES, MACRO, NUMERICAL, CATEGORICAL, TO_PREDICT, TO_DROP) and `prepare_dataframe` (DUMMIES). |
| At least 5 new features from transformations (bins / manual) | met | `_categoricals`: `rsi_bin`, `volatility_regime` (terciles fitted on train), `volume_zscore_bin`, `session`, `is_weekend`, `month_wom`, `fear_greed_class`; plus ratio features (wick ratios, Bollinger %B, relative strength). |
| EDA: target description, correlations with TO_PREDICT | met | `01_eda_*`: "Target distribution", "Correlation of numerical features and dummies with the targets", "A few market views". |

## 4) Modelling (up to 5)

| item | status | evidence |
|---|---|---|
| **One lecture model (DecisionTree, RandomForest)** | met | `src/train.py` `tune_and_fit` (DT, RF). |
| More than one lecture model used for predictions | met | `pred5_clf_dt_best`, `pred6_clf_rf_best` (`predict_all`). |
| Custom decision rules on higher-probability events | met | `pred10/11` (absolute threshold chosen on validation) and `pred12/13` (per-bar rank cut-off), in `predict_all`; `02_modeling_*` "Thresholds (validation only)". |
| Hyperparameter tuning | met | DT depth 1–20, RF depth × trees grid, LR C, XGB random search (`tune_and_fit`, `data/results/<m>/tuning_*.csv`, `02_modeling_*` "Tuning curves"). |
| New models (XGBoost, regression, DNN...) | met | XGBoost and logistic regression (`tune_and_fit`, `pred7`, `pred8`); XGB learning curve in `02_modeling_*`. |

## 5) Trading simulation (up to 8)

| item | status | evidence |
|---|---|---|
| **Vector simulations and approximate returns on capital** | met | `src/simulate.py` `vector_sims` (`capital_75pct`, `cagr_approx`); `03_simulation_*` section 1. |
| Two or more strategies; `sim1_`, `sim2_` fields for each prediction | met | Per-row `sim1_{gross_rev,fees,net_rev}_predN` and `sim2_*` for every pred column (`vector_sims(return_rows=True)`, `data/results/<m>/vector_sims_rows.parquet`); `03_simulation_*` section 3c checks that they sum to the summary; test `test_vector_sim_columns_sum_to_summary`. |
| Exact simulation with reinvestment and capital use | met | `Simulator.run`: bar-by-bar event loop, cash per tranche, gains reinvested, unused slots kept in cash; `tests/test_simulate.py`. |
| Profitability vs benchmark: CAGR, Sharpe, max drawdown, rolling returns | met | `compute_metrics`, `benchmarks`; `03_simulation_*` section 3 (metrics table, equity curves, rolling returns). |
| Best strategy has advanced features | met | v1: both markets chose `b_stops` (`frozen_params.json`): per-bar rank filter plus an absolute probability filter, top-k with equal weight, take profit 10% (stocks also stop loss 10%), next-open entry, gap-aware exits. v2 risk management and portfolio weighting (`src/simulate.py` levers, `config_v2.yaml`): inverse-volatility weights with a per-name cap and no leverage, rank-band (hysteresis) holding, cost-aware entry (expected excess > 2 × round-trip cost), re-weighting band, regime-scaled exposure, core / satellite / cash with drift-band rebalancing at the next open. Each is tested on synthetic data in `tests/test_levers.py`. |
| New strategy (long-short, 1-3-5 positions, market conditions...) | met | v1: `c_long_short`, `e_max_{1,3,5}_positions`, `d_regime` (benchmark SMA200, breadth, volatility regimes) in `run_all`. v2: regime-based core + satellite, a market-condition strategy with 4 regimes from SMA position and the volatility percentile, with 2-point confirmation (`src/regime.py`, `src/strategy_v2.py`, `notebooks/04_strategy_v2_*`). It has a pre-registered grid, a frozen configuration and a single test run against 4 comparators, plus stress tests. |
| Exceptional profitability vs a realistic benchmark | partly | **v1 facts:** crypto test −77.1% vs BTC −50.9% and equal-weight −59.7%; stocks test CAGR 18.0% vs SPY total return 17.9% and equal-weight 33.0%; walk-forward: strategy (a) beats equal-weight in 2 of 10 folds. **v2 facts (single frozen test run):** US +141.0% vs SPY +93.7% (Sharpe 1.06 vs 0.85, max DD −18.9% vs −18.8%); crypto −28.1% vs BTC −46.6% (Sharpe −0.93 vs −1.06). **Caveats:** US v2 trails equal-weight (33.0% CAGR) and fails its drawdown criterion; crypto v2 lost money and trails a plain BTC trend filter; designed with knowledge of the test years; survivorship-biased universes. |
| Deep exploratory analysis of predictions; debug errors; ideas | met | `03_simulation_*` section 5 (precision vs base rate by month, weekday, hour, volatility regime, sentiment and symbol), "20 worst false positives", findings with improvement ideas; walk-forward section 3b. |

## 6) Automation (up to 5)

| item | status | evidence |
|---|---|---|
| **Notebooks exported to scripts; one notebook runs the whole workflow** | met | `src/*.py` modules; `main.py` CLI; `notebooks/00_end_to_end_workflow.ipynb` calls `src/pipeline.py` for download, transform, train / predict, simulate and latest trades (both markets, `FAST` switch); executed with outputs. |
| Dependencies managed (file and README) | met | Pinned `requirements.txt`; `README.md` §11 (venv, activation, macOS libomp, TA-Lib wheels). Verified by a fresh-venv install. |
| Re-run via cron, predictions for the latest data | met | `scripts/run_pipeline.sh` (venv, logs, exit code) with a documented crontab (crypto hourly at minute 5, stocks weekdays after the US close). Run once by hand; deliberately not installed. Each run writes `reports/latest_signals_<market>.csv` for the newest bar. |
| Two regimes (from file / from sources) | met | `main.py --mode fast` (stored data / snapshot) and `--mode full` (incremental download from the APIs); same switch as `FAST` in notebook 00. |
| Incremental loading and transformation with storage | met | `pipeline.fetch` (`DataRepository.fetch`: only new bars into DuckDB) and `pipeline.transform` (incremental features into parquet); every run is logged in the DuckDB `run_log` table. |

## 7) Bonus (up to 7)

| item | status | evidence |
|---|---|---|
| Code well designed and commented | met | Modules with docstrings stating the leakage rules (`src/transform.py`, `src/train.py`, `src/simulate.py`, `src/regime.py`, `src/strategy_v2.py`); 87 pytest tests, including a regression test that reproduces every stored v1 strategy metric exactly and a test that the README v1 vs v2 table matches the stored results. |
| Broker API trading | partly | `src/broker.py`: Alpaca paper-only client (dry run by default, `--execute` to submit); order building unit-tested with a mocked client; dry run executed for v1 signals and for v2 target weights (`--strategy v2`). Not run against a real paper account. |
| Monitoring / dashboard / bot | met | `dashboard/app.py` (Streamlit: "Today at a glance" with the regime in plain words and the v2 target allocation, v1 BUY signals with probability and threshold, v1 and v2 vs buy-and-hold on test with the same table as README §1.1, equity curves, regime timeline; detail tabs for data freshness, run log, model metrics, all strategies, walk-forward and v2 tables), run headless for both markets with no exceptions, screenshot `reports/figures/dashboard.png`; `src/notify.py` Telegram (dry run without secrets; includes the v2 regime and allocation). |
| Containerisation | met | `Dockerfile` (python:3.11-slim, libgomp1, non-root, fast-mode CMD) and `.dockerignore`. Built and run: `docker build -t sma-capstone .`, then `docker run --rm -v "$PWD/data:/app/data" -v "$PWD/reports:/app/reports" sma-capstone`; both markets finished `[OK]` in fast mode (exit 0) and wrote `reports/latest_signals_*.csv`. |
| Cloud deployment | partly | `.github/workflows/scheduled_pipeline.yml` (manual `workflow_dispatch`; the 6-hour schedule is commented out by default because each run downloads the ~2.2 GB snapshot) and Streamlit Community Cloud steps in `README.md` §11. Prepared only; it has not run in the cloud. |
| Subjective peer bonus (1–2 points) | peer only | Not self-assessable. |
