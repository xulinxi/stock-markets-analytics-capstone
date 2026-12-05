"""Strategy v2 regime logic on synthetic series (src/regime.py)."""

import numpy as np
import pandas as pd
import pytest

from src.regime import (allocation_table, daily_from_hourly, decision_points, long_sma_gate,
                        regime_series)


def _close(values, start="2024-01-01"):
    return pd.Series(np.asarray(values, dtype=float), index=pd.date_range(start, periods=len(values)))


def test_classification_and_two_point_confirmation():
    # SMA 2 / 4 on a path that goes up, then down; tiny vol window so vol is defined
    up = [100, 101, 102, 103, 104, 105, 106]
    down = [100, 95, 90, 85, 80]
    c = _close(up + down)
    r = regime_series(c, sma_short=2, sma_long=4, vol_window=2, vol_pct_window=2,
                      high_vol_q=1.01, confirm=2)          # q > 1: vol is never "high"
    raw = r["raw"].dropna()
    assert raw.iloc[0] == "R1"                             # first defined point: above both
    # adoption needs two consecutive equal raw values
    first = raw.index[0]
    assert pd.isna(r.loc[first, "regime"])
    assert r["regime"].iloc[list(r.index).index(first) + 1] == "R1"
    assert r["raw"].iloc[-1] == "R4" and r["regime"].iloc[-1] == "R4"
    # a single-point blip does not switch the adopted regime
    c2 = _close(up + [104.5] + up[-2:] + [107, 108])
    r2 = regime_series(c2, sma_short=2, sma_long=4, vol_window=2, vol_pct_window=2,
                       high_vol_q=1.01, confirm=2)
    blip = r2["raw"].iloc[7]
    assert blip != "R1" and r2["regime"].iloc[7] == "R1" and r2["regime"].iloc[8] == "R1"


def test_mixed_and_volatile_regimes():
    # above long, below short -> R3; high vol percentile -> R2
    c = _close([100] * 10 + [101, 103, 110, 108])
    r = regime_series(c, sma_short=2, sma_long=8, vol_window=2, vol_pct_window=3,
                      high_vol_q=0.5, confirm=1)
    assert r["raw"].iloc[-1] == "R3"                       # 108 < SMA2 109, > SMA8 102.75
    assert r["raw"].iloc[-2] == "R2"                       # 110 above both, vol at its 3-bar high
    assert bool(r["high_vol"].iloc[-2])


def test_regime_has_no_lookahead():
    rng = np.random.RandomState(0)
    c = _close(100 * np.cumprod(1 + rng.normal(0, 0.02, 400)))
    kw = dict(sma_short=10, sma_long=40, vol_window=20, vol_pct_window=100, high_vol_q=0.75)
    base = regime_series(c, **kw)
    for t in (150, 250, 380):
        pert = c.copy()
        pert.iloc[t + 1:] *= np.linspace(0.5, 2.0, len(pert) - t - 1)
        r = regime_series(pert, **kw)
        pd.testing.assert_frame_equal(r.iloc[:t + 1], base.iloc[:t + 1])
    g0 = long_sma_gate(c, sma_long=40)
    pert = c.copy()
    pert.iloc[201:] *= 0.3
    pd.testing.assert_series_equal(long_sma_gate(pert, sma_long=40).iloc[:201], g0.iloc[:201])


def test_weekly_decisions_and_weekly_sma():
    idx = pd.bdate_range("2024-01-01", periods=15)           # Mon..Fri x 3
    dp = decision_points(idx, "weekly")
    assert list(idx[dp]) == [pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-12"),
                             pd.Timestamp("2024-01-19")]
    assert not decision_points(idx[:-1], "weekly").iloc[-1]   # Thursday: week still running
    c = pd.Series(np.arange(15, dtype=float) + 100, index=idx)
    r = regime_series(c, sma_short=1, sma_long=2, sma_unit="weeks", frequency="weekly",
                      vol_window=2, vol_pct_window=2, high_vol_q=1.01, confirm=1)
    assert r.loc["2024-01-19", "sma_long"] == pytest.approx((109 + 114) / 2)
    assert list(r["raw"].dropna().index) == [pd.Timestamp("2024-01-12"), pd.Timestamp("2024-01-19")]
    assert pd.isna(r.loc["2024-01-11", "regime"])           # nothing before the 2nd week
    assert (r.loc["2024-01-15":"2024-01-18", "regime"] == r.loc["2024-01-12", "raw"]).all()


def test_allocation_table_versions():
    base = {"R1": [70, 30, 0], "R2": [70, 15, 15], "R3": [70, 10, 20], "R4": [35, 0, 65]}
    b = allocation_table(base, "B")
    assert b["R4"] == {"core": 0.35, "sat": 0.0}
    a = allocation_table(base, "A")
    assert a["R4"] == {"core": 0.70, "sat": 0.0} and a["R2"] == {"core": 0.70, "sat": 0.15}
    with pytest.raises(ValueError):
        allocation_table({"R1": [70, 40, 0]}, "B")


def test_daily_from_hourly_keeps_complete_utc_days():
    ts = pd.date_range("2024-01-01", periods=24 * 2 + 5, freq="h")
    h = pd.DataFrame({"ts": ts, "open": np.arange(len(ts)) + 0.5, "close": np.arange(len(ts)) + 1.0})
    d = daily_from_hourly(h)
    assert list(d.index) == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")]
    assert d.loc["2024-01-01", "open"] == 0.5 and d.loc["2024-01-01", "close"] == 24.0
