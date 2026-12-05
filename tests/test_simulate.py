"""Hand-computed checks of the exact simulator (src/simulate.py).

Each test builds a tiny hourly price frame (crypto market settings, risk-free 0).
Only bar 0 carries a signal (split = "validation"); every other bar has split
"other", so exactly one rebalance happens: orders are placed at bar 0's close,
filled at bar 1's open and closed at the close of bar 0 + hold_bars unless a
stop / take profit / liquidation fires first.
"""

import numpy as np
import pandas as pd
import pytest

from src.simulate import SimulationParams, Simulator, compute_metrics, vector_sims

CAP = 10_000.0


def frame(bars: dict[str, list[tuple]], scores: dict[str, float]) -> pd.DataFrame:
    """bars: symbol -> list of (open, high, low, close); scores: symbol -> rank at bar 0."""
    rows = []
    for sym, ohlc in bars.items():
        for i, (o, h, l, c) in enumerate(ohlc):
            rows.append({"symbol": sym, "ts": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=i),
                         "open": o, "high": h, "low": l, "close": c,
                         "split": "validation" if i == 0 else "other",
                         "score": scores[sym] if i == 0 else 0.0,
                         "rank": scores[sym] if i == 0 else 0.0,
                         "volatility_regime": "mid"})
    return pd.DataFrame(rows)


def params(**kw) -> SimulationParams:
    base = dict(initial_capital=CAP, score_col="score", rank_col="rank", threshold=0.5,
                top_k=1, fee=0.0, slippage=0.0, borrow_per_bar=0.0, max_positions=100,
                weighting="equal", rebalance_every_bars=2, hold_bars=2, side="long")
    base.update(kw)
    return SimulationParams(**base)


def run(bars, scores, **kw):
    sim = Simulator(frame(bars, scores), "crypto", "validation")
    return sim.run(params(**kw))


FLAT = [(100, 100, 100, 100)] * 4


def test_winning_long_enters_next_open_exits_horizon_close():
    bars = {"A": [(100, 100, 100, 100), (100, 106, 99, 105), (105, 111, 104, 110),
                  (110, 110, 110, 110)]}
    r = run(bars, {"A": 0.9}, fee=0.001, slippage=0.0005)
    t = r["trades"].iloc[0]
    assert t["entry_ts"] == pd.Timestamp("2024-01-01 01:00")       # bar 1 open
    assert t["exit_ts"] == pd.Timestamp("2024-01-01 02:00")        # close of bar 0 + 2
    assert t["reason"] == "time"
    entry = 100 * 1.0005
    qty = CAP * 0.999 / entry
    proceeds = qty * 110 * 0.9995 * 0.999
    assert t["entry_price"] == pytest.approx(entry)
    assert t["pnl"] == pytest.approx(proceeds - CAP)
    assert r["equity"].iloc[-1] == pytest.approx(proceeds)
    # mark to market: bar 1 equity = qty * close of bar 1
    assert r["equity"].iloc[1] == pytest.approx(qty * 105)


def test_stop_loss_exit_at_stop_level():
    bars = {"A": [(100, 100, 100, 100), (100, 101, 99, 100), (99, 100, 90, 95),
                  (95, 95, 95, 95)]}
    t = run(bars, {"A": 0.9}, stop_loss=0.05)["trades"].iloc[0]
    assert t["reason"] == "stop_loss"
    assert t["exit_price"] == pytest.approx(95.0)
    assert t["pnl"] == pytest.approx(-500.0)


def test_gap_through_stop_fills_at_open():
    bars = {"A": [(100, 100, 100, 100), (100, 101, 99, 100), (80, 82, 78, 81),
                  (81, 81, 81, 81)]}
    t = run(bars, {"A": 0.9}, stop_loss=0.05)["trades"].iloc[0]
    assert t["reason"] == "stop_loss"
    assert t["exit_price"] == pytest.approx(80.0)                  # not 95
    assert t["pnl"] == pytest.approx(-2000.0)


def test_stop_checked_in_entry_bar_after_entry():
    bars = {"A": [(100, 100, 100, 100), (100, 101, 90, 98), (98, 98, 98, 98),
                  (98, 98, 98, 98)]}
    t = run(bars, {"A": 0.9}, stop_loss=0.05)["trades"].iloc[0]
    assert t["exit_ts"] == pd.Timestamp("2024-01-01 01:00")
    assert t["exit_price"] == pytest.approx(95.0)


def test_take_profit_and_stop_first_when_both_in_one_bar():
    tp_bars = {"A": [(100, 100, 100, 100), (100, 101, 99, 100), (101, 120, 100, 110),
                     (110, 110, 110, 110)]}
    t = run(tp_bars, {"A": 0.9}, take_profit=0.05)["trades"].iloc[0]
    assert (t["reason"], t["exit_price"]) == ("take_profit", pytest.approx(105.0))
    both = {"A": [(100, 100, 100, 100), (100, 101, 99, 100), (100, 120, 90, 110),
                  (110, 110, 110, 110)]}
    t = run(both, {"A": 0.9}, take_profit=0.05, stop_loss=0.05)["trades"].iloc[0]
    assert (t["reason"], t["exit_price"]) == ("stop_loss", pytest.approx(95.0))


def test_losing_short_in_long_short():
    bars = {"A": FLAT, "B": [(100, 100, 100, 100), (100, 100, 100, 100), (100, 111, 100, 110),
                             (110, 110, 110, 110)]}
    r = run(bars, {"A": 0.9, "B": 0.1}, side="long_short")
    tr = r["trades"].set_index("side")
    assert tr.loc["long", "alloc"] == pytest.approx(CAP / 2)        # equal legs
    assert tr.loc["short", "alloc"] == pytest.approx(CAP / 2)
    assert tr.loc["short", "pnl"] == pytest.approx(-500.0)          # 50 shares * -10
    assert tr.loc["long", "pnl"] == pytest.approx(0.0)
    assert r["equity"].iloc[-1] == pytest.approx(CAP - 500)


def test_short_pays_both_fees_both_slippages_and_borrow():
    f, s, b = 0.001, 0.0005, 0.0002
    bars = {"A": FLAT, "B": FLAT}
    r = run(bars, {"A": 0.9, "B": 0.1}, side="long_short", fee=f, slippage=s, borrow_per_bar=b)
    tr = r["trades"].set_index("side")
    alloc = CAP / 2
    entry, exit_ = 100 * (1 - s), 100 * (1 + s)                      # sell low, buy back high
    qty = alloc * (1 - f) / entry
    expected = alloc * (1 - f) + qty * (entry - exit_) - qty * exit_ * f - alloc * b * 2
    assert tr.loc["short", "pnl"] == pytest.approx(expected - alloc)
    # same size of round-trip cost as the long leg, plus borrow
    long_cost = -tr.loc["long", "pnl"]
    assert -tr.loc["short", "pnl"] == pytest.approx(long_cost + alloc * b * 2, rel=1e-3)


def test_short_liquidated_when_collateral_is_lost():
    bars = {"A": FLAT, "B": [(100, 100, 100, 100), (100, 100, 100, 100), (100, 300, 100, 300),
                             (300, 300, 300, 300)]}
    r = run(bars, {"A": 0.9, "B": 0.1}, side="long_short")
    t = r["trades"].set_index("side").loc["short"]
    assert t["reason"] == "liquidation"
    assert t["pnl"] == pytest.approx(-CAP / 2)                      # loses the collateral, not more
    assert r["min_cash"] >= -1e-9


def test_short_gapped_through_stop_loses_at_most_its_collateral():
    bars = {"A": FLAT, "B": [(100, 100, 100, 100), (100, 100, 100, 100), (400, 400, 400, 400),
                             (400, 400, 400, 400)]}
    r = run(bars, {"A": 0.9, "B": 0.1}, side="long_short", short_stop=0.05)
    t = r["trades"].set_index("side").loc["short"]
    assert t["reason"] == "stop_loss" and t["exit_price"] == pytest.approx(400.0)
    assert t["pnl"] == pytest.approx(-CAP / 2)
    assert r["min_cash"] >= -1e-9


def test_tranches_split_capital_and_reuse_cash_after_exit():
    # hold 2 bars, rebalance every bar -> 2 tranches of CAP / 2; signals on bars 0, 1 and 2
    rows = []
    for i in range(6):
        rows.append({"symbol": "A", "ts": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=i),
                     "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
                     "split": "validation" if i <= 2 else "other", "score": 0.9, "rank": 0.9,
                     "volatility_regime": "mid"})
    sim = Simulator(pd.DataFrame(rows), "crypto", "validation")
    r = sim.run(params(rebalance_every_bars=1, hold_bars=2, max_positions=100))
    tr = r["trades"].sort_values("entry_ts")
    assert list(tr["alloc"]) == pytest.approx([CAP / 2] * 3)
    # tranche 0 trades on bars 0 and 2: its first trade exits at bar 2's close, and the
    # cash is reused for the order placed on that same close (filled at bar 3's open)
    assert list(tr["entry_ts"].dt.hour) == [1, 2, 3]
    assert list(tr["exit_ts"].dt.hour) == [2, 3, 4]
    assert r["equity"].iloc[-1] == pytest.approx(CAP)


def test_fee_and_slippage_arithmetic_on_flat_price():
    f, s = 0.001, 0.0005
    t = run({"A": FLAT}, {"A": 0.9}, fee=f, slippage=s)["trades"].iloc[0]
    expected = CAP * (1 - f) ** 2 * (1 - s) / (1 + s)
    assert t["pnl"] + CAP == pytest.approx(expected)


def test_max_positions_limits_open_trades():
    bars = {k: FLAT for k in "ABCDE"}
    r = run(bars, {k: 0.9 for k in "ABCDE"}, top_k=5, max_positions=2)
    assert len(r["trades"]) == 2
    # unfilled slots stay in cash: 2 of 5 equal slots invested
    assert r["trades"]["alloc"].sum() == pytest.approx(CAP * 2 / 5)


def test_missing_open_keeps_cash_and_missing_close_delays_exit():
    nan = np.nan
    bars = {"A": [(100, 100, 100, 100), (nan, nan, nan, nan), (100, 100, 100, 100), FLAT[0]]}
    r = run(bars, {"A": 0.9})
    assert r["trades"].empty and r["equity"].iloc[-1] == pytest.approx(CAP)
    bars = {"A": [(100, 100, 100, 100), (100, 100, 100, 100), (nan, nan, nan, nan),
                  (120, 120, 120, 120), (120, 120, 120, 120)]}
    t = run(bars, {"A": 0.9})["trades"].iloc[0]
    assert t["exit_ts"] == pd.Timestamp("2024-01-01 03:00") and t["exit_price"] == 120


def test_cash_never_negative_on_random_prices():
    rng = np.random.RandomState(0)
    n, syms = 200, list("ABCDEFGH")
    rows = []
    for k in syms:
        c = 100 * np.cumprod(1 + rng.normal(0, 0.03, n))
        o = np.r_[100, c[:-1]]
        for i in range(n):
            rows.append({"symbol": k, "ts": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=i),
                         "open": o[i], "high": max(o[i], c[i]) * 1.01, "low": min(o[i], c[i]) * 0.99,
                         "close": c[i], "split": "validation" if i < n - 10 else "other",
                         "score": rng.rand(), "rank": rng.rand(), "volatility_regime": "mid"})
    df = pd.DataFrame(rows)
    sim = Simulator(df, "crypto", "validation")
    for side in ("long", "long_short"):
        r = sim.run(params(top_k=3, rebalance_every_bars=1, hold_bars=4, side=side,
                           weighting="proba", fee=0.001, slippage=0.0005, stop_loss=0.05))
        assert r["min_cash"] >= -1e-9
        assert np.isfinite(r["equity"]).all()


def test_sharpe_annualisation_uses_bars_per_year():
    idx = pd.date_range("2024-01-01", periods=1001, freq="h")
    ret = np.tile([0.01, -0.005], 500)
    eq = pd.Series(CAP * np.r_[1, np.cumprod(1 + ret)], index=idx)
    m = compute_metrics(eq, "crypto")
    r = eq.pct_change().dropna()
    assert m["sharpe"] == pytest.approx(r.mean() / r.std() * np.sqrt(24 * 365))


def test_vector_sim_columns_sum_to_summary():
    bars = {"A": [(100, 100, 100, 100), (100, 100, 100, 110)] * 3,
            "B": [(100, 100, 100, 100), (100, 100, 100, 95)] * 3}
    df = frame(bars, {"A": 0.9, "B": 0.8})
    df["split"] = "test"
    df["growth_future_h"] = [1.1, 1.0, 1.0, 1.0, 1.0, 1.0, 0.95, 1.0, 1.0, 1.0, 1.0, 1.0]
    df["growth_next_open_h"] = df["growth_future_h"]
    df["rsi"] = 50.0
    df["pred8_clf_xgb_best"] = (df["score"] > 0.5).astype("int8")
    df["proba_xgb"] = df["score"]
    summ, rows = vector_sims(df, "crypto", ["pred8_clf_xgb_best"], "test", top_k=1,
                             return_rows=True)
    s1 = summ.set_index("sim").loc["sim1"]
    assert s1["trades"] == 2
    assert s1["gross"] == pytest.approx(10 - 5)
    assert rows["sim1_gross_rev_pred8"].sum() == pytest.approx(s1["gross"])
    assert rows["sim1_net_rev_pred8"].sum() == pytest.approx(s1["net_approx"])
    assert rows["sim2_net_rev_pred8"].sum() == pytest.approx(summ.set_index("sim").loc["sim2", "net_approx"])
    assert (rows["sim1_fees_pred8"] <= 0).all()
