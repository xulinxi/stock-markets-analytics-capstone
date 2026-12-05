# Independent review of the capstone pipeline

Scope: `config.py`, `main.py`, `src/*.py`, `notebooks/build_notebooks.py` and the stored
outputs in `data/`. Every claim below was checked against the code and, where possible,
against the data or a test. Line numbers marked **(before)** refer to the code as it was
before this review; the others refer to the current files.

**Important context.** The test period had already been seen before this review (the
notebooks say so). The fixes below change features, accounting and the selection rule.
None of them used test-period results to choose a parameter, but the test period is no
longer a pristine hold-out. The walk-forward check (C2) is the better evidence on
stability.

## Summary

| # | Severity | Area | Finding | Status |
|---|---|---|---|---|
| A1 | high | leakage | Stock BTC features are constant 0 over all of train and live in validation and test | fixed (removed) |
| A2 | medium | leakage | Volatility-regime thresholds were fitted on data up to 2023, which for stocks includes all of validation and the start of test | fixed (train rows only) |
| A3 | medium | leakage / split | Split boundaries derived from the latest bar, so they move on every data update | fixed (frozen in `config.SPLIT_DATES`) |
| A4 | medium | feature drift | Price-level features are far outside the train range on test (stocks: about 36% of test rows) | fixed in round 2 (scale-free versions; drift now about 2%) |
| A5 | low | leakage | `days_since_dividend` NaN is filled with 0 ("dividend today"); `get_dummies` over all rows | documented |
| A6 | low | integrity | Incremental-vs-full check: one row in 5,920 differs for two TA-Lib candle patterns | documented |
| B1 | medium | backtest | Shorts did not pay the entry fee; short mark-to-market ignored fee and accrued borrow | fixed + tested |
| B2 | medium | backtest | Short losses were unbounded, so a tranche (and equity) could go negative | fixed (short loss capped at its collateral, budget floored at 0) + tested |
| B3 | high | method / data | Survivorship and hindsight bias: both universes are today's survivors | documented, cannot fix with this data |
| B4 | low | backtest | Exits use the global bar grid; across a symbol's own gaps the exit waits for the next valid close | verified correct + tested |
| C1 | high | method | Strategy chosen on validation with 71 trades (+145% validation, −75% test) | fixed (minimum trades, Sharpe, simpler on ties) |
| C2 | medium | method | No robustness check across time | added walk-forward (5 folds) |
| C3 | low | modelling | XGB stops after 2–21 trees | round 2: regularised search with a 50-tree floor |
| C7 | medium | method | Score model chosen on validation only (crypto RF), while walk-forward favoured another model | round 2: chosen by mean walk-forward AUC over folds that end before test |
| C4 | medium | rubric | No per-row `sim1_*` / `sim2_*` fields | fixed |
| C5 | medium | reproducibility | Crypto features / models stale relative to the macro start change | regenerated |
| C6 | medium | testing | No unit tests for the simulator or leakage | added `tests/` (pytest) |

After round 1, everything rated high or medium was fixed except A4 and B3. Round 2 (the
owner's decisions, see "Round 2" below) fixed A4, re-tuned XGB (C3) and changed how the
score model is chosen (C7). B3 stays a stated limitation: it needs point-in-time
constituent data that the project does not have.

## Round 2: owner decisions

1. **Hindsight / survivorship bias (B3):** kept as a stated limitation in the notebooks
   and the README.
2. **Scale-free price-level features (A4):** the raw lecture columns (`sma10`, `sma20`,
   `macd`, `macdsignal`, `macdhist`, `apo`, `mom`, `atr`, `obv`, `ad`) stay in the
   feature table (`LECTURE_RAW_PRICE_LEVEL` in `src/transform.py`), together with the raw
   `avg_trade_size` (crypto) and `dollar_volume` (stocks). They are no longer model
   inputs. New model inputs: `<x>_to_close` for the seven price-unit indicators,
   `obv_zscore_*` and `ad_zscore_*` (rolling z-score), and crypto
   `avg_trade_size_ratio_720h`. `natr` already covers `atr`. Share of test rows outside
   the train 1st–99th percentile: stocks 36–38% before, 1.7–2.2% after; crypto 0.5–5.8%
   after.
3. **XGB search:** max_depth 2–4, learning rate 0.02–0.05, min_child_weight 50–500,
   subsample and colsample 0.5–0.8, reg_lambda 1–10, 15 trials. Early stopping on
   validation AUC (patience 50), with a floor of 50 trees. `model_metrics.csv` has a
   `degenerate` flag (share of positive predictions above 99% or below 1%). A degenerate
   rule is reported as such and not as a working predictor.
4. **Score model rule:** per market, the model with the best mean walk-forward AUC over
   the folds that end before the test period (folds 1–4). Crypto: XGB 0.5295, RF 0.5288,
   LR 0.5167, DT 0.5045 → **XGB** (effectively tied with RF). Stocks: LR 0.5195, RF
   0.5151, XGB 0.5103, DT 0.5051 → **LR**. The rule is printed in notebooks 02 and 03.
5. **Short loss cap (B2):** kept, described as forced liquidation at a 100% loss of the
   stake. Real gaps can exceed it.

None of these choices used test-period numbers. The test period had been seen before, as
stated above.

## A. Data leakage

### A1 (high): stock BTC features are a time proxy
- **Where:** `src/transform.py:169` (before) created `btc_growth_{1,5,21}d` for stocks, and
  `src/transform.py:531` (before) joined them from BTC daily closes.
- **Evidence:** BTC data starts in 2020, and the stock training period is 2000-01 to 2018-11.
  On train these features are 100% NaN, which `prepare_dataframe` fills with 0. Share of
  non-zero values: train 0%, validation 72%, test 100%. The train-only models cannot use
  them, but the train+validation models used for test can, and there "0" means "before
  2020". The before-review feature importances confirm it: RF gave `btc_growth_21d`
  0.013, DT gave `btc_growth_5d` 0.011.
- **Fix:** removed from the stock feature set and the join (`src/transform.py`, docstring
  lines 41–43). Stocks still have 49 NEW features (crypto 52).
- **Same pattern elsewhere:** a scan of every feature and dummy for "train std = 0 or under 1%
  non-zero, but over 5% non-zero on validation or test" found nothing else in either market.

### A2 (medium): volatility-regime thresholds fitted beyond train
- **Where:** `config.py:102` (before) set `VOL_REGIME_CUTOFF = "2023-01-01"`, used at
  `src/transform.py:592` (before).
- **Evidence:**
  - Stocks: train ends 2018-11-04, so the terciles used validation (2018-11 to 2022-11) and the
    first month of test. Old thresholds were 0.2046 / 0.3235 (917,000 rows); new
    train-only thresholds are 0.1978 / 0.3163 (726,594 rows).
  - Crypto: 2023-01-01 is inside train, so there was no leak, only a smaller fit
    sample. Thresholds moved from 0.989 / 1.387 to 0.800 / 1.154 (1,552,984 train rows).
- **Fix:** `src/transform.py` `_categoricals` fits on `ts < config.SPLIT_DATES[market]["val_start"]`,
  and `src/train.py:prepare_dataframe` asserts the stored cutoff is not after the
  validation start. `tests/test_no_lookahead.py::test_volatility_thresholds_fitted_on_train_only`
  recomputes the quantiles from train rows.
- **Other fitted objects:**
  - `StandardScaler` sits inside the LR pipeline and is fitted on train only for
    the validation model. The test checks `n_samples_seen_` equals the train row count.
  - Imputation is a constant 0, so nothing is fitted.
  - There is no feature selection step.
  - Decision thresholds (`pred10–13`), the score model and all strategy sweeps use
    validation rows and the train-only model's probabilities (`src/train.py:predict_all`,
    `src/simulate.py:choose_score_model`, `run_all`).
  - No test-period number feeds an automated choice.

### A3 (medium): moving split boundaries
- **Where:** `src/train.py:150–151` (before) computed the splits as
  `val_start = start + 0.70 * (max_ts - start)`.
- **Evidence:** every `fetch` moves `max_ts`, so after each update some former test rows
  become validation rows and could feed threshold and strategy choices. It would also
  break before/after comparability.
- **Fix:** `config.SPLIT_DATES` freezes the boundaries at their current values (crypto
  2024-11-06 / 2025-11-20; stocks 2018-11-05 / 2022-11-19), so new bars extend test. The
  embargo logic is unchanged and verified:
  `tests/test_no_lookahead.py::test_embargo_targets_do_not_cross_boundaries` checks per
  symbol, row-based (so data gaps count), that the last train target ends before the
  first validation bar, and the last validation target before the first test bar.

### A4 (medium, documented): non-stationary price-level features
- **Where:** `src/transform.py` lines 347–348 (`sma10`, `sma20`), 356/363/367 (`apo`, `macd*`,
  `mom`), 380 (`atr`), plus `dollar_volume` and `avg_trade_size`.
- **Evidence:** share of test rows outside the train 1st–99th percentile range:
  - Stocks: `macdsignal` 38%, `atr` 38%, `sma10`/`sma20` 36%, `mom` 36%, `cpi_core_yoy` 73%
    (a real 2022–23 inflation regime, not a bug), `yield_spread_10y_2y` 27%.
  - Crypto: `gold_growth_20d` 26%, `dgs10` 23%, `avg_trade_size` 20%.

  Trees put all out-of-range values in an edge leaf, so these features partly act as time
  or price-level proxies.
- **Round 1:** not fixed, because they are course "lecture" features.
- **Round 2 (fixed):** the raw columns stay in the table but are excluded from the model
  inputs. Their scale-free versions are used instead; see "Round 2" above.

### A5 (low)
- `days_since_dividend` is NaN before a stock's first dividend in the data (19.5% of
  train rows). It becomes 0 after the NaN→0 fill, which is the same value as "ex-dividend
  today".
- `pd.get_dummies` (`src/train.py:134` (before)) builds the dummy set from all rows. This
  only decides which columns exist, never their values, so there is no leak.

### A6 (low)
`python -m src.checks` reports `incremental vs full` mismatches in `cdlmorningstar` and
`cdlmarubozu` on 1 of 5,920 recent crypto rows. TA-Lib pattern functions use a body-size
average whose warm-up depends on where the series starts. This is harmless and documented.

### Look-ahead proof
- **Code inspection:**
  - All rolling windows and `shift(n)` calls use n > 0 and look back, except the
    targets and `future_*` columns (`src/transform.py:464–472`).
  - Cross-sectional features group by the same `ts` (`_cross_sectional`).
  - Daily data is joined with a strict as-of join (`allow_exact_matches=False`).
  - FRED daily data is shifted +1 day; monthly data is lagged 2 months.
  - Crypto uses the previous day's index and Fear & Greed values.
- **Tests:** `src/checks.py` and `tests/test_no_lookahead.py::test_truncation_no_lookahead`
  show that features built on bars up to T equal the full-history features for every
  row up to T: `{}` mismatches for crypto (SOL, DOGE, plus BTC/ETH context) and for
  stocks (AAPL, KO, JPM). `test_feature_lists_exclude_future_columns` checks that no
  `future`/target column is a feature and that stocks have no `btc_` column.

## B. Backtest realism (`src/simulate.py`)

**Verified correct (now pinned by tests):**
- Entry at the next bar's open and exit at the close of `signal bar + hold_bars`.
- A missing open means no fill and the cash is kept; a missing close at exit time means
  the position waits for the next valid close.
- Stops are walked bar by bar. A gap through the stop fills at the open. The stop is
  checked in the entry bar (after the open), and the stop takes precedence over the take
  profit inside one bar.
- Fees and slippage on both sides of longs.
- `max_positions`; equal long/short legs.
- Equity marked to market at every bar's close.
- Annualisation: 24 × 365 (crypto), 252 (stocks); risk-free 0 (crypto), average Fed
  funds over the split (stocks).
- Tranche logic: capital is split into `ceil(hold / rebalance)` tranches. A tranche's cash
  comes back at the exit close and is reused for the order placed on that close
  (`test_tranches_split_capital_and_reuse_cash_after_exit`).
- End of data: positions still open at the last bar are closed at the last valid close
  (`end_of_period`), and no new orders are placed within `hold_bars` of the end.

### B1 (medium): short entry fee missing
- **Where:** `src/simulate.py:258` (before) used
  `proceeds = alloc + qty*(entry − exit) − qty*exit*fee − borrow`, while
  `qty = alloc*(1 − fee)/entry`. The entry fee only shrank `qty`; the full `alloc` was returned.
- **Evidence:** a flat-price short returned `alloc*(1 − f(1 − f))` instead of
  `alloc*(1 − f)²` (one fee instead of two). The mark-to-market at line 282 (before) also
  ignored fees and accrued borrow.
- **Fix:** `Simulator._position_value` (one formula for exit and mark-to-market) deducts the
  entry fee from the collateral, the exit fee on close, and borrow per bar held.
  `test_short_pays_both_fees_both_slippages_and_borrow` checks it against a hand
  computation.

### B2 (medium): unbounded short loss
- **Where:** `src/simulate.py:258` and `:329` (before).
- **Evidence:** a short that rose more than about 100% returned negative proceeds, so the
  tranche's cash and the equity curve could go below zero.
- **What it did not do:** the next order from a negative budget did not create cash. The
  fill loop refunds any order with `alloc <= 0` at the next open, so it was only an
  untidy round trip.
- **Stored results were not affected:** the worst short in them was crypto −10% and
  stocks −15%. It was a latent bug.
- **Fix:**
  - `_short_liquidation_price` force-covers a short when closing it would return nothing
    (`reason = "liquidation"`).
  - Every short exit, including a stop gapped through at the open, is floored at zero
    proceeds, so a short loses at most its collateral. This is optimistic about gap risk;
    see open questions.
  - Order budgets use `max(0, cash)`, and `run()` returns `min_cash`.
  - Tests: `test_short_liquidated_when_collateral_is_lost`,
    `test_short_gapped_through_stop_loses_at_most_its_collateral` and
    `test_cash_never_negative_on_random_prices`.

### B3 (high, documented): survivorship and hindsight bias
- **Stocks:** `config.US_STOCKS` is today's 190 largest US companies (including NVDA, PLTR,
  APP, HOOD, SNDK), applied back to 2000. The universe is chosen by its future success.
- **Crypto:** validated symbols drop coins that stopped trading (EOS, MKR, MATIC).
- **Effect:** both long strategies and the equal-weight benchmark are flattered. This
  cannot be fixed without point-in-time membership data and is stated in both findings
  sections.

### Benchmarks
- Same window, same start capital, entry cost only.
- Stored SPY is total return: over the test window SPY +96.95% vs ^GSPC +87.09%,
  so dividends are included.
- `equal_weight_buy_hold` buys once, at the second bar's open, equal dollars in every
  symbol with a price at that bar, and never rebalances. Symbols listed later are excluded.

## C. Method soundness

### C1 (high): selection on a tiny sample
- **Before:** finals and sweeps were ranked by validation Sharpe (then CAGR) with no
  sample-size guard. Crypto picked `b_stops`: top-1 coin, 71 validation trades,
  +145% validation, −75% test.
- **After:**
  - `config.MIN_TRADES` (crypto 300, stocks 200). Configurations below it are ineligible
    in every sweep and in the final choice.
  - Ranking by Sharpe rounded to 2 decimals. On a tie the simpler configuration wins:
    the earlier sweep value, or the earlier entry in `STRATEGY_ORDER`.
  - If no sweep value is eligible, the base value is kept.
  - Rule stored in `frozen_params.json["selection_rule"]`; tested by
    `test_strategy_choices_use_validation_only`.

### C2 (medium): walk-forward added
`src/walk_forward.py` runs:
- 6 equal time blocks (5 folds) with an expanding training window and an embargo of
  `horizon_bars`.
- The already-chosen hyperparameters and the frozen strategy (a). LR, XGB and the
  strategy's score model (RF for crypto) are refit per fold.
- Output: `data/results/<market>/walk_forward.csv` and
  `reports/figures/<market>/walk_forward.png`, shown in notebook 03, section 3b.

Results are below.

### C3 (low): XGB early stopping
- **Setup:** AUC on validation, 50 patience rounds, learning rate from {0.03, 0.05, 0.1}. This
  is sensible.
- **Learning curve** (`data/results/<market>/xgb_learning_curve.csv`, notebook 02):
  - Crypto: train AUC rises 0.58 → 0.85 over 300 rounds, while validation AUC peaks at
    0.552 around round 10 and then falls to about 0.53–0.54.
  - Stocks: validation AUC stays at 0.51–0.53 throughout.
- **Verdict:** the early stop is a genuine validation peak, not a setup error. More trees
  only fit noise. The models are "underfit" only in the sense that there is little signal.
- **Weakness:** picking the trial by precision of the top 10% among 10 noisy trials gives
  degenerate choices. Stocks XGB has 2 trees, and its `pred8` (p > 0.5) is positive on
  100% of test rows. It is left as is; the rank-based rules are the usable signal.
- **Round 2:** regularised search (see "Round 2" above) with a 50-tree floor. Chosen
  configuration in both markets: depth 4, learning rate 0.02, subsample 0.8, colsample
  0.65, min_child_weight 50, reg_lambda 3. Crypto stops at 105 trees, stocks at 59 trees.
  Stocks `pred8` (p > 0.5) is still positive on 99% of validation rows because the base
  rate is 55%; it is flagged `degenerate` and described as such.

### C4 (medium): per-row simulation fields
`vector_sims(..., return_rows=True)` builds the following for every validation and test
row and pred column:
- `sim1_gross_rev_predN`, `sim1_fees_predN` and `sim1_net_rev_predN`.
- `sim2_*`, the same fields for the top-k picks per bar.

They are saved to `data/results/<market>/vector_sims_rows.parquet`. The summary table is
their sum: `test_vector_sim_columns_sum_to_summary`, plus a check cell in notebook 03.

### C5 (medium): regenerated outputs
Crypto and stock features, models, predictions, simulations and notebooks were
regenerated in one pass:

```bash
python main.py --market <m> --steps transform --full
python -m src.checks
python -m src.train <m>
python -m src.simulate <m>
python -m src.walk_forward <m>
python notebooks/build_notebooks.py
pytest
```

No `fetch` was run, so the data is unchanged.

**Reproducibility check:** a second run regenerated these files and reproduced the stored
outputs exactly:
- both feature tables;
- stock training (models, `predictions_us_stocks.parquet`, all stock tuning, metrics and
  threshold CSVs);
- both simulations (`strategy_*`, `vector_sims*`, `score_model_choice`, trades).

All compared files were identical. Crypto training (15 minutes) was not repeated, so
`predictions_crypto.parquet` and the crypto tuning and metrics CSVs were not
independently regenerated; they come from the same code with fixed seeds.

### C6 (medium): tests
`tests/test_simulate.py` (16 synthetic tests with hand-computed answers) and
`tests/test_no_lookahead.py` (leakage checks on the real data; skipped if the data or
models are absent). `pytest` was added to `requirements.txt`.

## Before / after: headline numbers

Model AUC, validation / test (validation = train-only model, test = train+validation model):

| market | model | before | after |
|---|---|---|---|
| crypto | LR | 0.535 / 0.529 | 0.537 / 0.532 |
| crypto | RF | 0.543 / 0.506 | 0.542 / 0.505 |
| crypto | XGB | 0.554 / 0.482 | 0.555 / 0.482 |
| stocks | LR | 0.546 / 0.526 | 0.546 / 0.526 |
| stocks | RF | 0.521 / 0.519 | 0.528 / 0.512 |
| stocks | XGB | 0.524 / 0.515 | 0.537 / 0.499 |

Base rates (validation / test): crypto 0.494 / 0.455; stocks 0.551 / 0.548.

Strategy chosen on validation, and its test result:

| market | | strategy | validation trades | validation total / Sharpe | test total / CAGR / Sharpe / max DD |
|---|---|---|---|---|---|
| crypto | before | b_stops (top-1, RF p ≥ 0.54, take profit 10%) | 71 | +145.4% / 1.80 | −74.6% / −73.3% / −2.18 / −74.7% |
| crypto | after | b_stops (top-5, RF rank > 0.5 and p ≥ 0.52, take profit 10%) | 567 | +145.3% / 1.85 | −68.7% / −67.3% / −2.12 / −68.7% |
| stocks | before | d_regime (top-5 LR p ≥ 0.54, breadth > 50%) | 511 | +186.2% / 1.72 | +27.9% / 6.3% / 0.19 / −22.5% |
| stocks | after | d_regime (top-5 LR p ≥ 0.54, breadth > 50%) | 512 | +188.8% / 1.74 | +29.7% / 6.7% / 0.22 / −21.6% |

Benchmarks (unchanged; same windows):

| market | split | buy & hold (BTC / SPY total return) | equal-weight buy-once |
|---|---|---|---|
| crypto | validation | +14.8% (Sharpe 0.52) | +34.8% (0.77) |
| crypto | test | −50.9% (−1.26) | −59.7% (−1.18) |
| stocks | validation | +55.0% (0.55) | +84.3% (0.70) |
| stocks | test | +93.7% (0.86), CAGR 17.9% | +214.0% (1.22), CAGR 33.0% |

Other test results after the fixes (not chosen on validation; shown for context only):
- Crypto `d_regime`: +9.8%.
- Stocks `a_long_topk`: +135.6% (CAGR 23.8%, Sharpe 1.03).
- Stocks `e_max_1_positions`: +1,122%. It has 151 trades and is ineligible under the new
  rule; its result comes from a handful of trades in names chosen with hindsight.

### Round 2 (decisions 2–4): before → after

"Before" is the state after round 1 (the "after" column above).

Model AUC, validation / test:

| market | model | round 1 | round 2 |
|---|---|---|---|
| crypto | LR | 0.537 / 0.532 | 0.537 / 0.533 |
| crypto | RF | 0.542 / 0.505 | 0.534 / 0.510 |
| crypto | XGB | 0.555 / 0.482 | 0.544 / 0.512 |
| stocks | LR | 0.546 / 0.526 | 0.546 / 0.523 |
| stocks | RF | 0.528 / 0.512 | 0.526 / 0.508 |
| stocks | XGB | 0.537 / 0.499 (2 trees) | 0.525 / 0.518 (59 trees) |

Score model: crypto RF → **XGB**; stocks LR → **LR** (unchanged).

Strategy chosen on validation, and its test result:

| market | | strategy | validation trades | validation total / Sharpe | test total / CAGR / Sharpe / max DD |
|---|---|---|---|---|---|
| crypto | round 1 | b_stops (top-5, RF rank > 0.5 and p ≥ 0.52, take profit 10%) | 567 | +145.3% / 1.85 | −68.7% / −67.3% / −2.12 / −68.7% |
| crypto | round 2 | b_stops (top-5, XGB rank > 0.7 and p ≥ 0.5, take profit 10%) | 792 | +7.2% / 0.41 | −77.1% / −75.8% / −2.40 / −77.1% |
| stocks | round 1 | d_regime (top-5 LR p ≥ 0.54, breadth > 50%) | 512 | +188.8% / 1.74 | +29.7% / 6.7% / 0.22 / −21.6% |
| stocks | round 2 | b_stops (top-3 LR p ≥ 0.56, weekly, stop loss and take profit 10%) | 417 | +144.6% / 1.10 | +94.2% / 18.0% / 0.76 / −25.3% |

Benchmarks are unchanged (table above). Other round-2 test results, for context only:
crypto `d_regime` −37.4%; stocks `a_long_topk` +128.1%; stocks `e_max_1_positions`
+252% (ineligible).

**Reading:** the crypto validation result collapsed from +145% to +7%. Round 2 changed
three things at once (scale-free features, the XGB search, and the score model RF → XGB),
so the drop cannot be attributed to any single one. Under the round-2 setup no crypto
strategy has a convincing validation edge, and the test loss is about as bad as before. The stocks result moved
from one validation-chosen variant to another. Its test CAGR (18.0%) now matches SPY
(17.9%) but stays far below the equal-weight universe (33.0%).

## Walk-forward summary (frozen parameters, 5 expanding-window folds; round 2)

Lift = precision of the per-bar top-10% picks minus the base rate. Every model is refitted
on each fold's expanding train window. The score model is chosen by the mean AUC of folds
1–4 (those that end before the test period starts).

**Crypto.** Strategy (a): top-5 by XGB, rebalanced daily.

| fold (test window) | DT AUC / lift | RF AUC / lift | LR AUC / lift | XGB AUC / lift | strategy (a) | equal-weight |
|---|---|---|---|---|---|---|
| 2021-02 → 2022-04 | 0.503 / +0.009 | 0.528 / +0.007 | 0.497 / +0.006 | 0.513 / +0.003 | -75.4% | +145.9% |
| 2022-04 → 2023-06 | 0.495 / +0.008 | 0.521 / +0.000 | 0.519 / +0.012 | 0.524 / -0.002 | -51.0% | -67.9% |
| 2023-06 → 2024-08 | 0.507 / -0.001 | 0.532 / -0.002 | 0.514 / +0.012 | 0.542 / +0.000 | +38.4% | +57.2% |
| 2024-08 → 2025-10 | 0.514 / -0.005 | 0.535 / +0.019 | 0.537 / +0.017 | 0.540 / +0.013 | -4.1% | +60.6% |
| 2025-10 → 2026-12 (overlaps test) | 0.497 / +0.001 | 0.501 / +0.026 | 0.518 / +0.017 | 0.509 / +0.005 | -72.2% | -63.7% |

**Stocks.** Strategy (a): top-5 by LR, rebalanced weekly.

| fold (test window) | DT AUC / lift | RF AUC / lift | LR AUC / lift | XGB AUC / lift | strategy (a) | equal-weight |
|---|---|---|---|---|---|---|
| 2004-06 → 2008-12 | 0.496 / -0.001 | 0.507 / +0.021 | 0.503 / +0.026 | 0.500 / +0.010 | -2.3% | +23.3% |
| 2008-12 → 2013-06 | 0.494 / +0.004 | 0.520 / +0.006 | 0.520 / +0.014 | 0.509 / +0.007 | +196.1% | +184.5% |
| 2013-06 → 2017-12 | 0.512 / -0.004 | 0.512 / +0.004 | 0.511 / +0.005 | 0.513 / -0.010 | +24.2% | +130.2% |
| 2017-12 → 2022-06 | 0.519 / -0.006 | 0.522 / +0.008 | 0.543 / +0.009 | 0.519 / +0.001 | +45.6% | +93.6% |
| 2022-06 → 2026-12 (overlaps test) | 0.504 / +0.002 | 0.521 / +0.007 | 0.528 / +0.011 | 0.514 / +0.005 | +99.7% | +205.1% |

**Caveats:**
- In the early folds, the `volatility_regime` dummies use thresholds fitted on the whole
  main-split train period, which lies partly after those folds.
- Logistic regression is fitted on a 300k/400k-row subsample per fold (the main run uses
  all train rows).
- Neither changes the conclusion below.

**Reading:**
- Logistic regression has a small but positive cross-sectional lift in every fold of
  both markets (crypto +0.6 to +1.7 pp, stocks +0.5 to +2.6 pp).
- The tree models' lifts are mixed and often about zero.
- Strategy (a) beats the equal-weight buy-and-hold in **2 of 10 folds** (crypto 2022–23,
  where it lost less; stocks 2008–13). The ranking edge is real but too small to beat
  costs plus the simple "hold the whole universe" benchmark.

## Runtimes (this machine, one pass, round 2)

| step | crypto | stocks |
|---|---|---|
| transform (full) | 13 s | 7 s |
| train (tuning + final fits) | 915 s | 633 s |
| walk-forward models (5 folds × 4 models) | 170 s | 146 s |
| simulate | 36 s | 12 s |
| walk-forward strategy | a few s | 3 s |

`src.checks` took 4 s. Building the seven notebooks took 75 s, and `pytest` (36 tests, all
passed) took 7 s. `python main.py --market all --mode fast` (stored models, newest-bar
signals, simulation) took 46 s.

## Open questions (round 1) and how they were resolved

1. Survivorship / hindsight bias → kept as a stated limitation (decision 1).
2. Scale-free price-level features → done (decision 2).
3. Degenerate stocks XGB (2 trees) → regularised search with a 50-tree floor; the
   remaining degenerate p > 0.5 rule is flagged (decision 3).
4. Score model → chosen by mean walk-forward AUC over folds that end before test
   (decision 4). Crypto switched from RF to XGB, not to LR: under this rule, XGB and RF
   lead and LR is third, although LR has the most consistent top-10% lift.
5. Short loss cap → kept and described as forced liquidation at a 100% loss (decision 5).
