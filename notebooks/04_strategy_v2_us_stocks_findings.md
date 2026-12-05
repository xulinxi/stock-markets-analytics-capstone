## Findings (US stocks)

**What was frozen.** Momentum (6-month return skipping the last month) with version B: the full allocation table, so the core drops to 35% in R4. The regime uses SMA 50/200 days and a high-volatility threshold of 0.75. The satellite holds 5 names. Out of 48 pre-registered cells, this one has the 4th-best own Sharpe on development; it was chosen because its neighbours also did well. The ML signal on the relative target was weak (walk-forward AUC 0.522, top-decile lift about 2 points) and was not chosen.

**Development period (2005 → 2022-11-28).**
- v2 B: Sharpe 0.77 against 0.47 for SPY. Max drawdown −31% against −55%.
- All four pass criteria were met on development.

**Test period (2022-11-29 → 2026-12-04, single run).**
- v2 B returned +141% against +94% for SPY.
- Sharpe 1.06 against 0.85, CAGR 24.5% against 17.9%.
- Max drawdown was −18.9% against −18.8%, so it **fails** the drawdown criterion (limit −13.1%).
- Satellite turnover was 13% a month. 3 of the 4 criteria pass.
- Version A (core always 70%) did slightly better on test (+155%, Sharpe 1.10) but was not the frozen choice.
- Doubled costs and one extra day of delay leave the result almost unchanged.

**Honest reading.**
1. **The edge is the satellite**, 5 momentum stocks with a test Sharpe of 1.26. It is exactly the piece most flattered by survivorship bias: the universe is today's large US companies, so past winners are over-represented.
2. **Little drawdown protection.** Regime switching added little drawdown protection in this rising market. The test drawdown matched SPY's, and the static and gated comparators had smaller drawdowns.
3. **The dividend sleeve did not qualify.** Its drawdown in R3/R4 was 0.84× SPY's, against a limit of 0.8×.
4. **The evidence is not clean.** The design was made knowing that 2023–2025 were strong years for US large caps. Only forward paper trading from the freeze date is clean evidence.
