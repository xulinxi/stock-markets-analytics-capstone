"""Hand-computed checks of the strategy levers (src/simulate.py, src/portfolio.py,
src/train.py relative target). Synthetic hourly frames, crypto market settings.
"""

import numpy as np
import pandas as pd
import pytest

from src.portfolio import combine_sleeves, core_satellite
from src.simulate import (SimInputs, SimulationParams, Simulator, add_trade_costs, build_edge_map,
                          inv_vol_weights, worst_month)
from src.train import add_relative_target, future_looking

CAP = 10_000.0
T0 = pd.Timestamp("2024-01-01")
YEAR_H = 365.25 * 24


def ts(i):
    return T0 + pd.Timedelta(hours=i)


def frame(prices: dict, scores: dict, n_signal: int, extra: dict | None = None) -> pd.DataFrame:
    """prices: sym -> list of closes (flat bars: O=H=L=C) or (o, h, l, c) tuples;
    scores: sym -> list per bar (or a constant); bars < n_signal are "validation"."""
    rows = []
    for sym, px in prices.items():
        for i, x in enumerate(px):
            o, h, l, c = x if isinstance(x, tuple) else (x, x, x, x)
            sc = scores[sym][i] if isinstance(scores[sym], list) else scores[sym]
            r = {"symbol": sym, "ts": ts(i), "open": o, "high": h, "low": l, "close": c,
                 "split": "validation" if i < n_signal else "other", "score": sc, "rank": sc,
                 "volatility_regime": "mid"}
            for k, v in (extra or {}).get(sym, {}).items():
                r[k] = v
            rows.append(r)
    return pd.DataFrame(rows)


def params(**kw) -> SimulationParams:
    base = dict(initial_capital=CAP, score_col="score", rank_col="rank", threshold=0.5,
                top_k=1, fee=0.0, slippage=0.0, borrow_per_bar=0.0, max_positions=100,
                weighting="equal", rebalance_every_bars=2, hold_bars=2, side="long")
    base.update(kw)
    return SimulationParams(**base)


# --------------------------------------------------------------- 1. hold_bars
def test_hold_bars_and_rebalance_timing_with_tranches():
    df = frame({"A": [100.0] * 12}, {"A": 0.9}, n_signal=8)
    r = Simulator(df, "crypto", "validation").run(params(hold_bars=4, rebalance_every_bars=2))
    t = r["trades"]
    # 2 tranches (4 / 2): signals on bars 0, 2, 4, 6 -> enter next open, exit close of signal + 4
    assert list(t["entry_ts"]) == [ts(1), ts(3), ts(5), ts(7)]
    assert sorted(t["exit_ts"]) == [ts(4), ts(6), ts(8), ts(10)]
    assert (t["alloc"] == CAP / 2).all() and (t["reason"] == "time").all()
    assert (t["bars_held"] == 4).all()


def test_tail_bars_allows_holding_longer_than_the_horizon():
    df = frame({"A": [100.0 + i for i in range(40)]}, {"A": 0.9}, n_signal=1)
    p = params(hold_bars=30, rebalance_every_bars=30)
    # default window = last signal + horizon (24) bars: a 30-bar hold cannot start
    assert Simulator(df, "crypto", "validation").run(p)["trades"].empty
    t = Simulator(df, "crypto", "validation", tail_bars=31).run(p)["trades"].iloc[0]
    assert (t["entry_ts"], t["exit_ts"], t["reason"]) == (ts(1), ts(30), "time")
    assert t["pnl"] == pytest.approx(CAP / 101 * 130 - CAP)


# ------------------------------------------------------------- 2. hysteresis
HYST_SCORES = {"A": [0.9, 0.9, 0.6, 0.6, 0.1, 0.1, 0.1, 0.1],
               "B": [0.5, 0.5, 0.9, 0.9, 0.6, 0.6, 0.6, 0.6],
               "C": [0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9]}


def _hyst(exit_rank):
    df = frame({s: [100.0] * 8 for s in "ABC"}, HYST_SCORES, n_signal=6)
    return Simulator(df, "crypto", "validation").run(
        params(engine="book", top_k=1, exit_rank=exit_rank, rebalance_every_bars=2))


def test_hysteresis_keeps_name_inside_band_and_counts_turnover():
    r = _hyst(exit_rank=2)
    t = r["trades"]
    # bar 0: buy A; bar 2: A is rank 2 <= 2 -> kept; bar 4: A rank 3 -> sold, C bought
    assert list(t["symbol"]) == ["A", "C"]
    assert (t.iloc[0]["entry_ts"], t.iloc[0]["exit_ts"], t.iloc[0]["reason"]) == (ts(1), ts(5), "rank_exit")
    assert (t.iloc[1]["entry_ts"], t.iloc[1]["reason"]) == (ts(5), "end_of_period")
    years = 7 / YEAR_H
    m = r["metrics"]
    assert m["traded_value"] == pytest.approx(4 * CAP)          # 2 buys + 2 sells
    assert m["turnover"] == pytest.approx(4 * CAP / 2 / CAP / years)
    assert m["avg_holding_bars"] == pytest.approx((5 + 3) / 2)   # A: bars 1-5, C: bars 5-7
    # without a band every rank change trades: A -> B -> C
    r0 = _hyst(exit_rank=None)
    assert list(r0["trades"]["symbol"]) == ["A", "B", "C"]
    assert r0["metrics"]["traded_value"] == pytest.approx(6 * CAP)
    assert r0["metrics"]["turnover"] == pytest.approx(1.5 * m["turnover"])


def test_book_sells_before_buys_and_never_borrows():
    # A falls 50% while held: the replacement C can only use the cash A returned
    sc = {"A": [0.9, 0.9, 0.1, 0.1, 0.1], "C": [0.1, 0.1, 0.9, 0.9, 0.9]}
    df = frame({"A": [100, 100, 100, 50, 50], "C": [100.0] * 5}, sc, n_signal=3)
    r = Simulator(df, "crypto", "validation").run(params(engine="book", top_k=1))
    t = r["trades"].set_index("symbol")
    assert t.loc["A", "exit_price"] == 50 and t.loc["A", "exit_ts"] == ts(3)
    assert t.loc["C", "alloc"] == pytest.approx(CAP / 2)           # 50% of the planned buy
    assert r["min_cash"] >= -1e-9


# ------------------------------------------------------------ 3. cost-aware
def test_cost_aware_filter_blocks_sub_cost_trades_edge_col():
    extra = {"A": {"edge": 0.005}, "B": {"edge": 0.0061}}
    df = frame({"A": [100.0] * 4, "B": [100.0] * 4}, {"A": 0.95, "B": 0.9}, 1, extra)
    p = params(top_k=2, fee=0.001, slippage=0.0005, edge_col="edge", min_edge_multiple=2.0)
    # round trip = 2 * 0.0015 = 0.003; needs edge > 0.006 -> only B
    t = Simulator(df, "crypto", "validation").run(p)["trades"]
    assert list(t["symbol"]) == ["B"]
    t_off = Simulator(df, "crypto", "validation").run(params(top_k=2, fee=0.001, slippage=0.0005))["trades"]
    assert sorted(t_off["symbol"]) == ["A", "B"]


def test_edge_map_from_training_rows_and_filter():
    train = pd.DataFrame({"rank": [0.05, 0.15, 0.95, 0.91, 0.85, 0.82],
                          "ret": [-0.01, 0.0, 0.010, 0.012, 0.004, 0.002]})
    em = build_edge_map(train, "rank", "ret", n_bins=10)
    assert em["mean"][9] == pytest.approx(0.011) and em["mean"][8] == pytest.approx(0.003)
    assert em["mean"][0] == pytest.approx(-0.01) and np.isnan(em["mean"][5])
    df = frame({"A": [100.0] * 4, "B": [100.0] * 4}, {"A": 0.95, "B": 0.85}, 1)
    p = params(top_k=2, fee=0.001, slippage=0.0005, min_edge_multiple=2.0)
    t = Simulator(df, "crypto", "validation").run(p, SimInputs(edge_map=em))["trades"]
    assert list(t["symbol"]) == ["A"]          # 0.011 > 0.006 > 0.003
    with pytest.raises(ValueError):
        Simulator(df, "crypto", "validation").run(p)


# ------------------------------------------------------------- 4. vol sizing
def test_inverse_vol_weights_cap_and_vol_target():
    w = inv_vol_weights(np.array([0.1, 0.2, 0.4]), top_k=3)
    np.testing.assert_allclose(w, [4 / 7, 2 / 7, 1 / 7])
    np.testing.assert_allclose(inv_vol_weights(np.array([0.1, 0.1]), top_k=4), [0.25, 0.25])
    vols = {"A": 0.1, "B": 0.2, "C": 0.4}
    extra = {k: {"vol": v} for k, v in vols.items()}
    df = frame({k: [100.0] * 4 for k in vols}, {"A": 0.9, "B": 0.8, "C": 0.7}, 1, extra)
    sim = Simulator(df, "crypto", "validation")
    t = sim.run(params(top_k=3, weighting="inv_vol", vol_col="vol", max_weight=0.4))["trades"]
    a = t.set_index("symbol")["alloc"]
    np.testing.assert_allclose(a[["A", "B", "C"]], CAP * np.array([0.4, 2 / 7, 1 / 7]))
    # vol target 0.1 with estimate sum(w * vol) (correlation 1) -> scale, never > 1
    est = 0.4 * 0.1 + 2 / 7 * 0.2 + 1 / 7 * 0.4
    t = sim.run(params(top_k=3, weighting="inv_vol", vol_col="vol", max_weight=0.4,
                       target_vol=0.1))["trades"]
    a2 = t.set_index("symbol")["alloc"]
    np.testing.assert_allclose(a2[["A", "B", "C"]], a[["A", "B", "C"]] * 0.1 / est)
    t = sim.run(params(top_k=3, weighting="inv_vol", vol_col="vol", target_vol=5.0))["trades"]
    assert t["alloc"].sum() == pytest.approx(CAP)                 # no leverage
    # book engine uses the same sizing
    t = sim.run(params(engine="book", top_k=3, weighting="inv_vol", vol_col="vol", max_weight=0.4))["trades"]
    np.testing.assert_allclose(t.set_index("symbol")["alloc"][["A", "B", "C"]], a[["A", "B", "C"]])


# ------------------------------------------------------------ 5. regime gate
def _gate_frame():
    px = [(100 + i, 100 + i, 100 + i, 100.5 + i) for i in range(10)]   # open != previous close
    return frame({"A": px}, {"A": 0.9}, n_signal=8)


def test_gate_off_closes_at_next_open_and_blocks_entries():
    sim = Simulator(_gate_frame(), "crypto", "validation")
    risk = pd.Series([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], index=[ts(i) for i in range(10)])
    t = sim.run(params(), SimInputs(risk_on=risk))["trades"]
    # signal bar 0 -> held bars 1-2 (time exit); signal bar 2 -> entry bar 3;
    # gate off at bar 3's close -> sold at bar 4's OPEN; no entries afterwards
    assert list(t["entry_ts"]) == [ts(1), ts(3)]
    last = t.iloc[-1]
    assert (last["exit_ts"], last["reason"], last["exit_price"]) == (ts(4), "risk_off", 104)
    # half exposure: entries use half the budget; a cut 1 -> 0.5 halves the open position
    half = pd.Series([1, 1, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], index=risk.index)
    t = sim.run(params(), SimInputs(risk_on=half))["trades"]
    cut = t[t["reason"] == "risk_off"].iloc[0]
    full = t[(t["entry_ts"] == ts(3)) & (t["reason"] == "time")].iloc[0]
    assert cut["alloc"] == pytest.approx(full["alloc"]) and cut["exit_ts"] == ts(4)
    later = t[t["entry_ts"] == ts(5)].iloc[0]
    assert later["alloc"] < 0.5 * CAP * 1.2                       # half of the tranche cash


@pytest.mark.parametrize("engine", ["tranche", "book"])
def test_gate_has_no_lookahead(engine):
    rng = np.random.RandomState(1)
    n = 30
    prices = {}
    for k in "ABCD":
        c = 100 * np.cumprod(1 + rng.normal(0, 0.02, n))
        o = np.r_[100, c[:-1]] * (1 + rng.normal(0, 0.005, n))
        prices[k] = [(o[i], max(o[i], c[i]), min(o[i], c[i]), c[i]) for i in range(n)]
    scores = {k: list(rng.rand(n)) for k in "ABCD"}
    sim = Simulator(frame(prices, scores, n_signal=n - 3), "crypto", "validation")
    p = params(engine=engine, top_k=2, rebalance_every_bars=1, hold_bars=3, fee=0.001,
               slippage=0.0005, exit_rank=3 if engine == "book" else None)
    idx = [ts(i) for i in range(n)]
    base = pd.Series(rng.choice([0, 0.5, 1], n), index=idx)
    eq0 = sim.run(p, SimInputs(risk_on=base))["equity"]
    for t_ in range(2, n - 2, 3):
        pert = base.copy()
        pert.iloc[t_:] = 1 - pert.iloc[t_:]                      # change the gate from bar t on
        eq1 = sim.run(p, SimInputs(risk_on=pert))["equity"]
        np.testing.assert_allclose(eq1.iloc[:t_ + 1], eq0.iloc[:t_ + 1], rtol=0, atol=1e-9)


def test_gate_moves_to_defensive_asset_at_next_open():
    df = frame({"A": [100.0] * 8}, {"A": 0.9}, n_signal=6)
    sim = Simulator(df, "crypto", "validation")
    idx = [ts(i) for i in range(8)]
    risk = pd.Series([1, 1, 1, 0, 0, 0, 0, 0], index=idx)
    dfn = pd.DataFrame({"open": [50, 50, 50, 50, 40, 44, 44, 44],
                        "close": [50, 50, 50, 50, 40, 44, 44, 44.0]}, index=idx)
    p = params(engine="book", gate_mode="defensive")
    r = sim.run(p, SimInputs(risk_on=risk, defensive=dfn))
    a = r["trades"].iloc[0]
    assert (a["exit_ts"], a["reason"]) == (ts(4), "risk_off")
    d = r["defensive_trades"]
    assert (d.iloc[0]["side"], d.iloc[0]["ts"], d.iloc[0]["value"]) == ("buy", ts(4), pytest.approx(CAP))
    qty = CAP / 40
    np.testing.assert_allclose(r["equity"].iloc[4:].to_numpy(), qty * np.array([40, 44, 44, 44]))
    with pytest.raises(ValueError):
        sim.run(p, SimInputs(risk_on=risk))


# --------------------------------------------------------- 6. core-satellite
def test_core_satellite_arithmetic_with_rebalancing_cost():
    idx = [ts(i) for i in range(4)]
    core = pd.Series([100, 110, 110, 121.0], index=idx)
    tac = pd.Series([CAP, CAP, 1.2 * CAP, 1.2 * CAP], index=idx)
    out = core_satellite(core, tac, 0.5, check_every_bars=2, cost_rate=0.01)
    eq = out["equity"]
    # t0: core bought with 1% cost -> 9950 split 4975 / 4975
    assert eq.iloc[0] == pytest.approx(9950)
    assert eq.iloc[1] == pytest.approx(4975 * 1.1 + 4975)
    # t2: periodic rebalance; 248.75 moved each way -> cost 4.975
    v_core, v_tac = 4975 * 1.1, 4975 * 1.2
    V = v_core + v_tac
    assert eq.iloc[2] == pytest.approx(V - 0.01 * 2 * (V / 2 - v_core))
    assert eq.iloc[3] == pytest.approx(eq.iloc[2] / 2 * 1.1 + eq.iloc[2] / 2)
    rb = out["rebalances"]
    assert list(rb["reason"]) == ["initial", "periodic"] and rb["cost"].iloc[1] == pytest.approx(4.975)
    # drift band: 5% drift band not exceeded by a 2.4% drift -> no rebalance at t2
    out = core_satellite(core, tac, 0.5, check_every_bars=2, drift_band=0.05, cost_rate=0.01)
    assert list(out["rebalances"]["reason"]) == ["initial"]


# --------------------------------------------------------- 7. sleeve combiner
def test_sleeve_combiner_switches_on_regime_with_costs():
    idx = [ts(i) for i in range(6)]
    a = pd.Series(CAP * 1.1 ** np.arange(6), index=idx)                 # +10% every bar
    b = pd.Series(CAP * 0.9 ** np.arange(6), index=idx)                 # -10% every bar
    reg = pd.Series(["on", "on", "off", "off", "mixed", "mixed"], index=idx)
    alloc = {"on": {"A": 1.0}, "off": {"cash": 1.0}, "mixed": {"A": 0.5, "B": 0.25}}
    out = combine_sleeves({"A": a, "B": b}, regime=reg, allocation=alloc, cost_rate=0.01,
                          market="crypto")
    eq = out["equity"]
    assert eq.iloc[1] == pytest.approx(11_000)
    # label "off" at bar 2's close: bar 2 return still earned, then all to cash (1% on 12100)
    assert eq.iloc[2] == pytest.approx(12_100 - 121)
    assert eq.iloc[3] == pytest.approx(11_979)                          # bar 3 return not earned
    # bar 4 "mixed": 75% moved into A and B
    e4 = 11_979 - 0.01 * 0.75 * 11_979
    assert eq.iloc[4] == pytest.approx(e4)
    assert eq.iloc[5] == pytest.approx(e4 * (0.5 * 1.1 + 0.25 * 0.9 + 0.25))
    assert out["metrics"]["n_switches"] == 2
    np.testing.assert_allclose(out["weights"].iloc[4][["A", "B", "cash"]], [0.5, 0.25, 0.25])
    with pytest.raises(KeyError):
        combine_sleeves({"A": a}, regime=reg, allocation={"on": {"A": 1.0}})


# ---------------------------------------------------------------- 8. metrics
def test_extra_metrics_costs_worst_month_and_benchmark():
    df = frame({"A": [100, 100, 110, 110]}, {"A": 0.9}, 1)
    sim = Simulator(df, "crypto", "validation")
    bench = pd.Series(CAP, index=sim.times)
    r = sim.run(params(fee=0.001, slippage=0.0005), SimInputs(benchmark=bench))
    t = r["trades"].iloc[0]
    qty = CAP * 0.999 / 100.05
    assert t["gross_pnl"] == pytest.approx(qty * 10)
    assert t["costs"] == pytest.approx(qty * 10 - t["pnl"])
    m = r["metrics"]
    assert m["costs_pct_gross_profit"] == pytest.approx(t["costs"] / t["gross_pnl"])
    # held at bar 1's close only (exited at bar 2's close, before marking): 1 of 4 closes
    assert m["exposure_time"] == pytest.approx(1 / 4) == m["time_in_market"]
    assert m["worst_month"] == pytest.approx(r["equity"].iloc[-1] / CAP - 1)
    ret = r["equity"].pct_change().dropna()
    assert m["excess_return"] == pytest.approx(ret.mean() * 24 * 365)
    assert m["information_ratio"] == pytest.approx(ret.mean() / ret.std() * np.sqrt(24 * 365))
    idx = pd.date_range("2024-01-31", periods=3, freq="ME")
    assert worst_month(pd.Series([100, 90, 99.0], index=idx)) == pytest.approx(-0.1)
    assert add_trade_costs(pd.DataFrame(), params()).empty


# --------------------------------------------------------- relative target
def test_relative_target_values_and_no_leakage_into_features():
    rows = []
    closes = {"A": [100, 110, 121, 121], "B": [100, 100, 100, 100], "C": [100, 90, 99, 99]}
    for s, cl in closes.items():
        for i, c in enumerate(cl):
            rows.append({"symbol": s, "ts": ts(i), "close": float(c), "growth_1h": np.nan if i == 0 else 1.0})
    df = pd.DataFrame(rows).sample(frac=1, random_state=0)      # order must not matter
    before = df.copy()
    out = add_relative_target(df, [1, 2])
    pd.testing.assert_frame_equal(df, before)                   # inputs untouched
    pd.testing.assert_frame_equal(out[df.columns], before)       # feature columns unchanged
    o = out.set_index(["symbol", "ts"])
    assert o.loc[("A", ts(0)), "is_outperform_future_1b"] == 1.0  # 1.1 > median 1.0
    assert o.loc[("B", ts(0)), "is_outperform_future_1b"] == 0.0  # equal to median
    assert o.loc[("C", ts(1)), "is_outperform_future_1b"] == 0.0  # 1.1 vs median 1.1 (A, C)
    assert o.loc[("A", ts(0)), "is_outperform_future_2b"] == 1.0  # 1.21 vs median 1.0
    assert o.loc[("C", ts(0)), "is_outperform_future_2b"] == 0.0  # 0.99
    assert o.loc[("A", ts(1)), "is_outperform_future_2b"] == 0.0  # 1.1 ties the median (A, C)
    assert np.isnan(o.loc[("A", ts(3)), "is_outperform_future_1b"])
    assert np.isnan(o.loc[("A", ts(2)), "is_outperform_future_2b"])
    # the target depends on future prices only through its own columns
    df2 = df.copy()
    df2.loc[(df2["symbol"] == "C") & (df2["ts"] == ts(3)), "close"] = 1000.0
    out2 = add_relative_target(df2, [1])
    assert out2.set_index(["symbol", "ts"]).loc[("C", ts(2)), "is_outperform_future_1b"] == 1.0
    # and the leakage guard of TrainModel rejects the new columns as features
    new = [c for c in out.columns if c not in df.columns]
    assert sorted(future_looking(new)) == sorted(new)
    assert future_looking(["growth_1h", "rsi"]) == []


# ------------------------------------------------------- review follow-ups
def test_gate_trims_relative_to_sizing_exposure_not_previous_bar():
    # sized at 0.5; gate 0.5 -> 1 -> 0.5 must not cut the position (it was never above 0.5)
    df = frame({"A": [100.0] * 10}, {"A": 0.9}, n_signal=8)
    idx = [ts(i) for i in range(10)]
    risk = pd.Series([0.5, 0.5, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5], index=idx)
    for engine in ("tranche", "book"):
        p = params(engine=engine, hold_bars=6, rebalance_every_bars=6)
        t = Simulator(df, "crypto", "validation").run(p, SimInputs(risk_on=risk))["trades"]
        assert "risk_off" not in set(t["reason"]), engine
        assert t.iloc[0]["alloc"] == pytest.approx(CAP / 2)


def test_tranche_engine_rejects_book_only_settings():
    sim = Simulator(frame({"A": [100.0] * 4}, {"A": 0.9}, 1), "crypto", "validation")
    for kw in ({"exit_rank": 3}, {"gate_mode": "defensive"}):
        with pytest.raises(ValueError):
            sim.run(params(**kw))
    with pytest.raises(ValueError):
        sim.run(params(engine="book", side="long_short"))


def test_combiner_is_in_cash_before_the_first_regime_label():
    idx = [ts(i) for i in range(4)]
    a = pd.Series(CAP * 1.1 ** np.arange(4), index=idx)
    reg = pd.Series(["on"], index=[ts(2)])                         # first known at bar 2
    out = combine_sleeves({"A": a}, regime=reg, allocation={"on": {"A": 1.0}})
    np.testing.assert_allclose(out["equity"].to_numpy(), [CAP, CAP, CAP, CAP * 1.1])


def test_run_sleeves_two_param_sets_fixed_weights():
    from src.portfolio import run_sleeves
    sc = {"A": 0.9, "B": 0.8}
    df = frame({"A": [100, 100, 110, 110, 110], "B": [100, 100, 90, 90, 90]}, sc, n_signal=1)
    sim = Simulator(df, "crypto", "validation")
    out = run_sleeves(sim, {"top1": (params(top_k=1), None),
                            "top2": (params(top_k=2), None)},
                      weights={"top1": 0.5, "top2": 0.25})
    e1 = out["sleeve_runs"]["top1"]["equity"]
    e2 = out["sleeve_runs"]["top2"]["equity"]
    assert e1.iloc[-1] == pytest.approx(11_000) and e2.iloc[-1] == pytest.approx(10_000)
    exp = CAP * (0.5 * e1 / CAP + 0.25 * e2 / CAP + 0.25)
    np.testing.assert_allclose(out["equity"].to_numpy(), exp.to_numpy())


def test_run_all_output_schema_pinned_to_v1():
    from src import simulate as S
    p = params(engine="book", exit_rank=5, vol_col="v", target_vol=0.2)
    assert list(S._v1_params(p)) == list(S.V1_PARAM_FIELDS)
    df = frame({"A": [100, 100, 110, 110]}, {"A": 0.9}, 1)
    m = Simulator(df, "crypto", "validation").run(params())["metrics"]
    assert list(S._v1_metrics(m)) == list(S.V1_METRIC_KEYS)


# ----------------------------------------- next-open combiner, resize, retry
def test_combiner_next_open_execution_and_delay():
    idx = [ts(i) for i in range(4)]
    a_close = pd.Series([100, 110, 121, 121.0], index=idx)
    a_open = pd.Series([100, 105, 115, 130.0], index=idx)
    reg = pd.Series(["on", "on", "off", "off"], index=idx)
    alloc = {"on": {"A": 1.0}, "off": {"cash": 1.0}}
    out = combine_sleeves({"A": a_close}, regime=reg, allocation=alloc, execution="next_open",
                          opens={"A": a_open}, cost_rate=0.01, charge_initial=("A",))
    eq = out["equity"]
    # "on" at bar 0's close -> bought at bar 1's open (105) with 1% cost; bar 0 in cash
    assert eq.iloc[0] == pytest.approx(CAP)
    units = CAP * 0.99 / 105
    assert eq.iloc[1] == pytest.approx(units * 110)
    # "off" at bar 2's close -> sold at bar 3's OPEN (130), not at bar 2's close
    assert eq.iloc[2] == pytest.approx(units * 121)
    assert eq.iloc[3] == pytest.approx(units * 130 * 0.99)
    assert list(out["rebalances"]["ts"]) == [ts(1), ts(3)]
    # one extra bar of delay: bought at bar 2's open, sale would be at bar 4 (outside)
    d = combine_sleeves({"A": a_close}, regime=reg, allocation=alloc, execution="next_open",
                        opens={"A": a_open}, cost_rate=0.01, charge_initial=("A",), delay_bars=1)
    assert d["equity"].iloc[1] == pytest.approx(CAP)
    assert d["equity"].iloc[3] == pytest.approx(CAP * 0.99 / 115 * 121)


def test_combiner_counts_turnover_costs_and_exposure_inside_sleeves():
    df = frame({"A": [100.0] * 8, "B": [100.0] * 8}, HYST_SCORES | {"B": [0.5] * 8, "A": [0.9] * 8},
               n_signal=6)
    sim = Simulator(df, "crypto", "validation")
    p = params(engine="book", top_k=1, rebalance_every_bars=2, fee=0.001)
    from src.portfolio import run_sleeves
    out = run_sleeves(sim, {"sat": (p, None)}, weights={"sat": 0.5}, execution="next_open",
                      market="crypto")
    r = out["sleeve_runs"]["sat"]
    fl = r["fills"]
    assert list(fl["side"]) == ["buy", "sell"]                  # bought bar 1, sold at the end
    # the portfolio owns about half of the sleeve -> half of its trading and costs
    assert out["internal_traded"].sum() == pytest.approx(0.5 * fl["value"].sum(), rel=2e-3)
    assert out["internal_costs"].sum() == pytest.approx(0.5 * fl["costs"].sum(), rel=2e-3)
    m = out["metrics"]
    assert m["costs_paid"] == pytest.approx(out["internal_costs"].sum() + out["rebalances"]["cost"].sum())
    # exposure: 0 at bar 0 (cash), ~0.5 while the sleeve holds A, 0 after the final sale
    ex = out["exposure"]
    assert ex.iloc[0] == 0 and ex.iloc[2] == pytest.approx(0.5, rel=2e-3) and ex.iloc[-1] == 0
    assert m["exposure_capital"] == pytest.approx(ex.mean())


def test_book_resize_band_reweights_held_names_and_tops_up_after_gate():
    vols = {"A": 0.1, "B": 0.1}
    df = frame({"A": [100, 100, 100, 200, 200, 200, 200, 200], "B": [100.0] * 8},
               {"A": 0.9, "B": 0.8}, n_signal=6, extra={k: {"vol": v} for k, v in vols.items()})
    sim = Simulator(df, "crypto", "validation")
    p = params(engine="book", top_k=2, rebalance_every_bars=2, weighting="inv_vol", vol_col="vol",
               resize_band=0.05)
    t = sim.run(p)["fills"]
    # bar 0: 50/50; A doubles -> at bar 4's rebalance A is 2/3 of equity: cut back to 1/2
    resize = t[(t["ts"] == ts(5))]
    assert set(zip(resize["symbol"], resize["side"])) == {("A", "sell"), ("B", "buy")}
    eq4 = 5000 / 100 * 200 + 5000
    assert resize.set_index("symbol").loc["B", "value"] == pytest.approx(eq4 / 2 - 5000)
    # without the band nothing is traded at bar 4 (kept names are never resized)
    t0 = sim.run(params(engine="book", top_k=2, rebalance_every_bars=2, weighting="inv_vol",
                        vol_col="vol"))["fills"]
    assert t0[t0["ts"] == ts(5)].empty
    # gate 0.5 at the start, back to 1 at bar 3 -> topped up at the next rebalance (bar 4)
    risk = pd.Series([0.5, 0.5, 0.5, 1, 1, 1, 1, 1], index=[ts(i) for i in range(8)])
    df2 = frame({"A": [100.0] * 8, "B": [100.0] * 8}, {"A": 0.9, "B": 0.8}, n_signal=6,
                extra={k: {"vol": v} for k, v in vols.items()})
    f = Simulator(df2, "crypto", "validation").run(p, SimInputs(risk_on=risk))["fills"]
    buys5 = f[(f["ts"] == ts(5)) & (f["side"] == "buy")].set_index("symbol")["value"]
    np.testing.assert_allclose(buys5[["A", "B"]], [2500, 2500])


def test_book_sell_without_price_is_retried_next_bar():
    nan = float("nan")
    sc = {"A": [0.9, 0.9, 0.1, 0.1, 0.1, 0.1], "C": [0.1, 0.1, 0.9, 0.9, 0.9, 0.9]}
    df = frame({"A": [100, 100, 100, nan, 120, 120], "C": [100.0] * 6}, sc, n_signal=4)
    df = df.dropna(subset=["open"])                       # A has no bar 3 at all
    r = Simulator(df, "crypto", "validation").run(params(engine="book", top_k=1))
    a = r["trades"].set_index("symbol").loc["A"]
    assert (a["exit_ts"], a["exit_price"], a["reason"]) == (ts(4), 120, "rank_exit")


def test_book_entry_rank_cap_blocks_entries_below_top_n():
    # B is ranked 2nd but fails the edge filter; C (ranked 3rd) must not take its place
    extra = {"A": {"edge": 0.01}, "B": {"edge": 0.0}, "C": {"edge": 0.01}}
    df = frame({k: [100.0] * 4 for k in "ABC"}, {"A": 0.9, "B": 0.8, "C": 0.7}, 1, extra)
    sim = Simulator(df, "crypto", "validation")
    p = params(engine="book", top_k=2, edge_col="edge", min_edge_multiple=1.0, fee=0.001)
    assert sorted(sim.run(p)["trades"]["symbol"]) == ["A", "C"]
    assert list(sim.run(replace_entry(p, 2))["trades"]["symbol"]) == ["A"]


def replace_entry(p, k):
    import dataclasses
    return dataclasses.replace(p, entry_rank=k)
