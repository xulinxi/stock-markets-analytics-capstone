## Findings (crypto)

**Prediction quality.** The signal is weak and unstable.
- Validation looked promising: XGB AUC 0.544, and the probability rule `pred11` had
  precision 0.63 against a base rate of 0.49.
- On test (Nov 2025 to Dec 2026, a falling market with a 45.5% base rate) AUC drops to
  0.51 for RF and XGB.
- Logistic regression is the most stable model: AUC 0.538 on validation, 0.533 on test.
- The per-bar rank rule `pred13` (XGB) is only 1.9 pp above the base rate on validation.
  Most of `pred11`'s apparent validation edge is market timing from slow features, not
  coin picking.
- The score model chosen by the walk-forward rule is XGB (mean AUC 0.530 over the four
  folds before test; RF 0.529, LR 0.517). XGB and RF are effectively tied.
- XGB's per-bar top-10% picks hit 45.9% on test against a 45.5% base rate. There is no
  usable coin-picking edge in the test year.

**Strategy chosen on validation.** It must make at least 300 validation trades and is
ranked by Sharpe. The winner is `b_stops`: top-5 coins by XGB score (rank above 0.7,
probability at least 0.5), equal weight, rebalanced daily, take profit 10%.
- Validation: 792 trades, only +7.2% (Sharpe 0.41), already below buy-and-hold BTC (+14.8%)
  and the equal-weight universe (+34.8%).
- Test: −77.1% (Sharpe −2.40), against BTC −50.9%, equal-weight −59.7%, and cash.
- The average trade fell from +0.14% on validation to −0.58% on test. One round trip
  costs 0.30%, so daily rebalancing turns a tiny gross edge into a large net loss.
- The market-regime variant (d, trade only when BTC is above its 200-day average) lost
  least (−37.4%), mostly by staying in cash.

**Walk-forward (5 expanding folds, frozen parameters).**
- LR has a positive lift in all five folds (+0.6 to +1.7 pp).
- RF and XGB lifts are near zero in most folds.
- Strategy (a) beat the equal-weight universe only in the 2022–23 bear fold (−51% vs −68%,
  i.e. it lost less). In the other four folds it trailed by 8 to 221 pp.

**Where the edge concentrates (test, top-10% XGB picks).** It hardly does: the edges by
month, hour, weekday and sentiment are all within ±3 pp, except Extreme Greed (+3.9 pp on
only 96 picks).
- Strongest coins: AAVE, NEAR, AVAX.
- Weakest coins: FIL, VET, CRV, ENJ.

**Worst false positives** are "falling knives" during Extreme Fear (index 11–13) with
market breadth near 0, which kept falling another 20–50%. Examples: ZEC in June 2026, and
COMP, SUSHI and BCH on 4 December 2026.

### Improvement ideas
1. **Trade less.** Hold longer (3–7 days), or demand a much larger expected edge, so costs
   are a small fraction of the gross edge. Use maker (limit) orders to cut fees.
2. **Calibrate probabilities** instead of using absolute thresholds, or predict the
   excess return over BTC.
3. **Block "falling knife" entries:** no new longs when breadth is below 0.2 and BTC's 24h
   growth is below 0.97.
4. **Retrain walk-forward** (e.g. monthly) instead of one refit, to adapt to regime changes.
5. **Add perpetual-futures data:** funding rates and open interest capture crowd
   positioning better than spot data.

### Limitations
- **Survivorship bias:** the universe is chosen with hindsight. Only coins still listed
  today are included (EOS, MKR and MATIC were dropped because they stopped trading). This
  flatters long strategies.
- **Exchange gaps:** Binance outages leave about 1,000 missing hours, which make
  row-based windows slightly longer in time.
- **Simple fills:** there is no order-book impact model. Fills assume the bar's open plus
  a fixed slippage, and small-cap coins could cost more.
- **Short losses:** a short is force-liquidated at a 100% loss of its stake. In reality a
  gap can exceed that.
- **Test period already seen:** it was seen before the review changes, so the
  walk-forward folds are the more reliable evidence.
