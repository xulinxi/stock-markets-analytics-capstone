"""Market regime of Strategy v2, computed from a market proxy M (past data only).

M is SPY (adjusted close = total return) for US stocks and BTCUSDT resampled to
daily bars at UTC 00:00 for crypto.

At every decision point (US: the last trading day of each week; crypto: every
daily close) the raw regime is

* R1 calm bull:     close above the short AND the long SMA, volatility not high
* R2 volatile bull: close above both SMAs, volatility high
* R3 mixed:         close above exactly one of the two SMAs
* R4 bear:          close below both SMAs

"Volatility high" = the 20-day realised volatility is at or above the
``high_vol_q`` percentile of its own trailing ``vol_pct_window`` days (the
current value included; full window required). SMAs are in days on daily
closes, or in weeks on weekly (decision-point) closes.

Confirmation: a new raw regime is adopted only once it has shown on
``confirm`` consecutive decision points; until a first regime is confirmed the
regime is NaN (treated as cash by the combiner). Between decision points the
adopted regime is carried forward. Everything at bar t uses closes up to t; the
combiner trades on it at the open of t+1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config

REGIMES = ["R1", "R2", "R3", "R4"]
REGIME_NAMES = {"R1": "calm bull", "R2": "volatile bull", "R3": "mixed", "R4": "bear"}


# ============================================================================ market proxy
def market_proxy(market: str, db_path=None) -> pd.DataFrame:
    """Daily open / close of M indexed by date (US: SPY adjusted; crypto: BTCUSDT, UTC days)."""
    import duckdb
    with duckdb.connect(str(db_path or config.DB_PATH), read_only=True) as con:
        if market == "us_stocks":
            d = con.execute("SELECT date, open, close FROM indexes_daily WHERE symbol='SPY' "
                            "ORDER BY date").df()
            d.index = pd.to_datetime(d.pop("date"))
            return d.astype(float)
        h = con.execute("SELECT open_time, open, close FROM klines WHERE symbol=? ORDER BY open_time",
                        [config.BTC_SYMBOL]).df()
    return daily_from_hourly(h.rename(columns={"open_time": "ts"}))[["open", "close"]]


def daily_from_hourly(h: pd.DataFrame) -> pd.DataFrame:
    """Hourly bars (ts = bar open time, UTC) -> daily bars per UTC date.

    open = first hour's open, close = last hour's close (the price at the next
    00:00), high / low over the day. Only complete days (24 hourly bars) are kept,
    so the last, still running day never appears.
    """
    h = h.sort_values("ts")
    day = h["ts"].dt.floor("D")
    agg = {"open": "first", "close": "last"}
    if "high" in h:
        agg.update({"high": "max", "low": "min"})
    d = h.groupby(day).agg(agg)
    n = h.groupby(day)["close"].size()
    d = d[n == 24]
    d.index.name = None
    return d


# ============================================================================ regime
def decision_points(index: pd.DatetimeIndex, frequency: str) -> pd.Series:
    """Boolean per bar: is this bar's close a decision point?

    ``daily``: every bar. ``weekly``: the last bar of each ISO week; the final bar
    counts only if it is a Friday or later (otherwise its week is still running).
    """
    if frequency == "daily":
        return pd.Series(True, index=index)
    if frequency != "weekly":
        raise ValueError(frequency)
    wk = pd.Series(index.to_period("W-SUN"), index=index)
    last = wk != wk.shift(-1)
    if len(index):
        last.iloc[-1] = index[-1].weekday() >= 4
    return last


def regime_series(close: pd.Series, *, sma_short: int, sma_long: int, sma_unit: str = "days",
                  frequency: str = "daily", vol_window: int = 20, vol_pct_window: int = 756,
                  high_vol_q: float = 0.85, confirm: int = 2) -> pd.DataFrame:
    """Regime per bar of a daily close series (see module docstring).

    Returns a DataFrame indexed like ``close`` with: ``decision`` (bool),
    ``sma_short``, ``sma_long``, ``above_short``, ``above_long``, ``vol``,
    ``vol_pct``, ``high_vol``, ``raw`` (raw regime at decision points) and
    ``regime`` (confirmed, carried forward; NaN before the first confirmation).
    """
    close = close.astype(float).dropna().sort_index()
    dec = decision_points(close.index, frequency)
    if sma_unit == "days":
        s_short = close.rolling(sma_short, min_periods=sma_short).mean()
        s_long = close.rolling(sma_long, min_periods=sma_long).mean()
    elif sma_unit == "weeks":
        wc = close[dec]                                       # closes at decision points
        s_short = wc.rolling(sma_short, min_periods=sma_short).mean().reindex(close.index)
        s_long = wc.rolling(sma_long, min_periods=sma_long).mean().reindex(close.index)
    else:
        raise ValueError(sma_unit)
    lr = np.log(close).diff()
    vol = lr.rolling(vol_window, min_periods=vol_window).std()
    vol_pct = vol.rolling(vol_pct_window, min_periods=vol_pct_window).apply(
        lambda w: float((w <= w[-1]).mean()), raw=True)
    a_s, a_l = close > s_short, close > s_long
    high = vol_pct >= high_vol_q
    ok = s_short.notna() & s_long.notna() & vol_pct.notna()
    raw = pd.Series(np.select([a_s & a_l & ~high, a_s & a_l & high, a_s ^ a_l],
                              ["R1", "R2", "R3"], "R4"), index=close.index, dtype=object)
    raw = raw.where(ok & dec)

    adopted, cur, streak_val, streak = [], np.nan, None, 0
    for t, r in raw.items():
        if isinstance(r, str):
            streak = streak + 1 if r == streak_val else 1
            streak_val = r
            if r != cur and streak >= confirm:
                cur = r
        adopted.append(cur)
    out = pd.DataFrame({"decision": dec, "sma_short": s_short, "sma_long": s_long,
                        "above_short": a_s.where(ok), "above_long": a_l.where(ok), "vol": vol,
                        "vol_pct": vol_pct, "high_vol": high.where(ok), "raw": raw,
                        "regime": pd.Series(adopted, index=close.index, dtype=object)})
    return out


def long_sma_gate(close: pd.Series, *, sma_long: int, sma_unit: str = "days",
                  frequency: str = "daily") -> pd.Series:
    """Comparator (c): "on" when the close is above the long SMA at a decision point
    (no confirmation), "off" below it, carried forward; NaN before the SMA exists."""
    close = close.astype(float).dropna().sort_index()
    dec = decision_points(close.index, frequency)
    if sma_unit == "days":
        s = close.rolling(sma_long, min_periods=sma_long).mean()
    else:
        s = close[dec].rolling(sma_long, min_periods=sma_long).mean().reindex(close.index)
    lab = pd.Series(np.where(close > s, "on", "off"), index=close.index, dtype=object)
    lab = lab.where(dec & s.notna())
    return lab.ffill()


def allocation_table(base: dict[str, list[float]], version: str) -> dict[str, dict[str, float]]:
    """Allocation per regime from ``{regime: [core, satellite, cash]}`` (percent or share).

    Version "B": the table as given. Version "A": the core weight is the R1 core in
    every regime; only the satellite follows the table and the rest is cash.
    """
    def norm(x):
        x = [float(v) for v in x]
        return [v / 100 for v in x] if sum(x) > 1.5 else x
    tbl = {k: norm(v) for k, v in base.items()}
    for k, (c, s, z) in tbl.items():
        if abs(c + s + z - 1) > 1e-9:
            raise ValueError(f"{k}: weights must sum to 1, got {c + s + z}")
    if version == "B":
        return {k: {"core": c, "sat": s} for k, (c, s, _) in tbl.items()}
    if version == "A":
        core = tbl["R1"][0]
        return {k: {"core": core, "sat": min(s, 1 - core)} for k, (_, s, _) in tbl.items()}
    raise ValueError(version)
