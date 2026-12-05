## Findings (crypto)

**What was frozen.** The ML signal (XGBoost on the relative target) with version A: BTC core fixed at 60%, satellite gated by regime. The regime uses SMA 20/100 days and a high-volatility threshold of 0.75. The satellite holds 5 coins. Out of 32 pre-registered cells, this one has the 2nd-best own Sharpe on development; it was chosen because its neighbours also did well.

**Development period (2022-03-01 → 2025-11-20).**
- v2 A: Sharpe 0.64 against 0.61 for BTC buy and hold. Max drawdown −55% against −67%.
- The simple long-SMA gate on BTC alone did better: Sharpe 0.85, drawdown −37%.
- The satellite turned over about 77% a month, above the 50% limit.
- So on development, v2 already missed two of the four pass criteria: drawdown and satellite turnover. Nothing was changed after seeing this.

**Test period (2025-11-21 → 2026-12-04, single run, a bear year for crypto).**
- v2 A lost 28%, against −47% for BTC.
- Sharpe was −0.93 against −1.06, max drawdown −34% against −53%, and satellite turnover 28% a month.
- It passes all four criteria, but only relative to a falling benchmark: the strategy still lost money.
- Version B (core cut to 0% in R4) ended flat at −0.2%. The long-SMA gate alone ended at +0.6%.
- The satellite itself had a Sharpe of −0.90 on test, against 0.59 on development. So the relative-target model, whose walk-forward AUC was 0.554 (folds 0.504–0.585), did not carry over to this year.

**Stress tests.** Doubling costs or delaying execution by one more day changes the test result by only 1–2 percentage points of return.

**Honest reading.**
1. Almost all of v2's protection came from holding less BTC (60% core plus cash in bad regimes), not from picking coins.
2. A plain trend filter on BTC was as good or better in both periods.
3. One bear year is a very small sample.
4. The universe is today's listed coins (survivorship bias).
5. Only forward paper trading from the freeze date can show whether any of this holds.
