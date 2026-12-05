"""v1 baseline vs Strategy v2 on test: one table, read from the stored result files only.

Used by the README table (``scripts/make_comparison_table.py``), the dashboard's
"How good is this?" block and ``tests/test_stored_results.py``, so the three cannot
show different numbers. Nothing is recomputed here.

Sources (test period, after costs):
* v1 chosen, v2 frozen and buy-and-hold of the market proxy M come from
  ``v2_test_metrics.csv`` (base costs, no extra delay). That file evaluates all of
  them on the same daily window and the same capital, so these rows compare directly.
* The equal-weight universe comes from the v1 simulation (``strategy_metrics.csv``),
  which uses the same test start; for crypto it runs on hourly bars.
"""

from __future__ import annotations

import pandas as pd

import config

MARKET_LABEL = {"crypto": "Crypto", "us_stocks": "US stocks"}
PROXY = {"crypto": "BTC", "us_stocks": "SPY"}
METRICS = ["total_return", "cagr", "sharpe", "max_drawdown"]


def _frozen_version(market: str) -> str:
    from src.strategy_v2 import frozen_cfg
    return str(frozen_cfg(market)["version"])


def comparison_table(market: str) -> pd.DataFrame:
    """Rows: v2 (headline), v1 chosen (baseline), buy & hold M, equal-weight universe.

    Columns: ``strategy``, ``role``, ``total_return``, ``cagr``, ``sharpe``, ``max_drawdown``
    (fractions, not percent). Raises ``FileNotFoundError`` when the result files are missing.
    """
    res = config.DATA_DIR / "results" / market
    tm = pd.read_csv(res / "v2_test_metrics.csv")
    tm = tm[(tm["cost_mult"] == 1.0) & (tm["extra_delay_bars"] == 0)].set_index("strategy")
    sm = pd.read_csv(res / "strategy_metrics.csv")
    sm = sm[sm["split"] == "test"].set_index("strategy")
    v1_name = sm.index[sm["best_on_validation"].astype(bool)][0]
    version = _frozen_version(market)
    rows = [
        (f"Strategy v2 (version {version}, frozen)", "headline", tm.loc[f"v2_{version}"]),
        (f"v1 chosen on validation ({v1_name})", "baseline", tm.loc["v1_chosen"]),
        (f"Buy and hold {PROXY[market]}", "benchmark", tm.loc["M_buy_hold"]),
        ("Equal-weight universe", "benchmark", sm.loc["equal_weight_buy_hold"]),
    ]
    return pd.DataFrame([{"strategy": n, "role": r, **{k: float(s[k]) for k in METRICS}}
                         for n, r, s in rows])


def _pct(x: float) -> str:
    return f"{x:+.1%}".replace("-", "−")


def _signed(x: float) -> str:
    return f"{x:.2f}".replace("-", "−")


def markdown_table(market: str) -> str:
    """The README table for one market (v2 row in bold)."""
    df = comparison_table(market)
    lines = ["| strategy | role | total return | CAGR | Sharpe | max drawdown |",
             "|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        cells = [r["strategy"], r["role"], _pct(r["total_return"]), _pct(r["cagr"]),
                 _signed(r["sharpe"]), _pct(r["max_drawdown"])]
        if r["role"] == "headline":
            cells = [f"**{c}**" for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def markdown_block() -> str:
    """Both markets, as inserted between the README markers."""
    parts = []
    for m in ("us_stocks", "crypto"):
        parts.append(f"**{MARKET_LABEL[m]}** (test period, after costs)\n\n{markdown_table(m)}")
    return "\n\n".join(parts)
