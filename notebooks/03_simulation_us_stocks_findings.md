## Findings (US stocks)

**Prediction quality.**
- Logistic regression is the best and most stable model: AUC 0.546 on validation, 0.523
  on test. It is also the score model chosen by the walk-forward rule (mean AUC 0.520 over
  the four folds before test; RF 0.515, XGB 0.510, DT 0.505).
- The regularised XGB (59 trees) reaches AUC 0.525 on validation and 0.518 on test.
- XGB's p > 0.5 rule `pred8` is degenerate: it is positive for 99% of validation rows and
  98% of test rows, because the base rate is 55%. It must not be read as a working
  predictor; the rank rules are its usable output.
- The absolute probability rules collapse on test: `pred11` fires on no test row, and the
  train-only RF picks 9.5% of validation rows above 0.63 but only 3.2% of test rows. This
  is a regime change in the inputs, not refit miscalibration.
- The top-10% LR picks per day were right 55.9% of the time on test, against a 54.8% base
  rate.

**Strategy chosen on validation.** It must make at least 200 validation trades and is
ranked by Sharpe. The winner is `b_stops`: top-3 by LR score (probability at least 0.56),
rebalanced weekly, stop loss 10% and take profit 10%.
- Validation: 417 trades, +144.6% (Sharpe 1.10).
- Test: +94.2%, CAGR 18.0% (Sharpe 0.76, max drawdown −25%). That ties SPY total return
  on CAGR (17.9%, Sharpe 0.86) but is far below the equal-weight universe (33.0%).
- The average trade was similar on both splits (+0.71% validation, +0.82% test).
- A single-position variant shows +252% on test from 110 trades (median trade +0.6%),
  driven by a few trades in SNDK, APP and CVNA. That is luck plus hindsight bias, and it
  is ineligible under the minimum-trades rule.
- Market-neutral long-short (c) made only 5.6% CAGR on test in a strong bull market.

**Walk-forward (5 expanding folds 2004–2026, frozen parameters).**
- LR has a positive lift in every fold (+0.5 to +2.6 pp).
- Strategy (a) beat the equal-weight universe in one fold (2009–2013: +196% vs +184%) and
  trailed it in the other four.

**Where the edge concentrates (test, top-10% LR picks):**
- High-volatility regime: +2.2 pp.
- June, July and December: +3 to +4 pp. April, May and September are negative.
- By symbol it is very uneven and the counts are small. PM and XOM are strong; AMZN, INTC
  and CVNA are weak.

**Worst false positives** are high-volatility names during single-stock news: SNDK in
mid-2026, APP in early 2025, UNH in April–May 2025, HOOD in February 2025.

### Improvement ideas
1. **Benchmark against the equal-weight universe**, which is the honest hurdle for a
   "pick from today's large caps" strategy.
2. **Use point-in-time index membership** to remove survivorship bias before trusting any
   return.
3. **Calibrate probabilities** and retrain walk-forward every quarter.
4. **Add earnings-date and analyst-revision features:** the worst errors are single-stock
   news events.
5. **Size by inverse volatility** to reduce the damage from high-volatility false
   positives.

### Limitations
- **Survivorship bias:** the universe is today's 190 largest US companies, so the whole
  history is chosen with hindsight. Delisted firms are absent. This strongly flatters
  long-only results and the equal-weight buy-and-hold.
- **Adjusted prices:** prices are dividend- and split-adjusted. The price-level
  indicators are therefore only used as scale-free ratios.
- **No BTC features:** BTC data starts in 2020, after the training period, so those
  features were removed.
- **Simple fills:** there is no market-impact model. Fills happen at the next open plus a
  fixed slippage.
- **Test period already seen:** it was seen before the review changes, so the
  walk-forward folds are the more reliable evidence.
