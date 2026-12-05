"""Combining strategies at the portfolio level: sleeve combiner and core-satellite.

Works on per-bar equity curves (one per sleeve), so any strategy run by
``src.simulate.Simulator`` (or a buy-and-hold price series) can be a sleeve.

Model
-----
* Each sleeve's return is taken from its own equity curve, which is assumed to
  scale linearly with the capital given to it (true for the simulator, which has
  no lot sizes or capacity limits). Sleeves do not share cash; money moved into
  or out of a sleeve is charged ``cost_rate`` per dollar (a proxy for trading
  its holdings pro rata).
* ``"cash"`` is a reserved sleeve name with 0% return.
* Execution:
  - ``execution="next_open"`` (needs ``opens``: each non-cash sleeve's value at
    every bar's open): a target decided at bar t's close is traded at the OPEN of
    bar t+1+delay_bars. Between the close of t and the open of t+1 the old weights
    earn the overnight move, after the trade the new weights earn the intraday
    move. Before the first trade the portfolio is in cash.
  - ``execution="close"`` (return level): the rebalance is booked at t's close
    and the new weights earn from bar t+1. Kept for series without open prices.
* Rebalancing happens when the target changes (regime switch), and at every
  ``check_every_bars``-th bar when the largest weight drift exceeds
  ``drift_band`` (``drift_band=None``: always rebalance at a check bar).
* Cost of a rebalance: ``cost_rate * sum(|dollar change|)`` over non-cash
  sleeves, taken from the portfolio before the new weights are applied.
* ``internal``: per sleeve, the trading inside it (``fills`` with ts / value /
  costs, from the book engine) and its gross exposure / equity per bar. Inside
  trading is scaled by the share of the sleeve the portfolio owns (portfolio
  value in the sleeve / sleeve equity) and added to the portfolio's traded value
  and costs; exposure is the value-weighted exposure of the sleeves (sleeves
  without ``exposure``: 1, cash: 0). The sleeve's own costs are already inside
  its equity curve, so they are reported, not charged again.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.simulate import _years, benchmark_metrics, compute_metrics, worst_month

CASH = "cash"


def _align(s: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(index.union(s.index)).ffill().reindex(index)


def combine_sleeves(sleeves: dict[str, pd.Series], *, weights: dict[str, float] | None = None,
                    regime: pd.Series | None = None,
                    allocation: dict[object, dict[str, float]] | None = None,
                    check_every_bars: int | None = None, drift_band: float | None = None,
                    cost_rate: float = 0.0, charge_initial: tuple[str, ...] = (),
                    initial_capital: float = 10_000.0, index: pd.DatetimeIndex | None = None,
                    execution: str = "close", opens: dict[str, pd.Series] | None = None,
                    delay_bars: int = 0, internal: dict[str, dict] | None = None,
                    market: str | None = None, benchmark: pd.Series | None = None,
                    rf_annual: float = 0.0) -> dict:
    """Combine sleeve equity curves into one portfolio.

    Args:
        sleeves: name -> equity (or price) curve at each bar's close.
        weights: fixed target weights per sleeve (may include ``"cash"``); or
        regime + allocation: per-bar label series (known at the bar's close) and a
            table ``label -> {sleeve: weight}`` (weights summing to <= 1; the rest
            is cash). Labels missing from the table raise ``KeyError``; bars before
            the first label (or NaN labels) are held entirely in cash (no back-fill).
        check_every_bars / drift_band: periodic drift check (module docstring).
        cost_rate: cost per dollar moved into or out of a non-cash sleeve.
        charge_initial: sleeves whose first purchase is charged ``cost_rate``
            (a raw index core; a simulated sleeve already paid its entry costs).
        index: bar grid (default: intersection of the sleeves' indexes).
        execution / opens / delay_bars: see module docstring (delay only with next_open).
        internal: name -> {"fills": DataFrame(ts, value, costs), "exposure": Series}.
        market, benchmark, rf_annual: when ``market`` is given, metrics are added.

    Returns:
        dict with ``equity``, ``weights`` (actual weights at each close),
        ``exposure`` (per bar), ``rebalances`` (ts, reason, traded, cost) and,
        with ``market``, ``metrics``.
    """
    if (weights is None) == (allocation is None):
        raise ValueError("give exactly one of weights or (regime, allocation)")
    if execution not in ("close", "next_open"):
        raise ValueError(f"unknown execution {execution!r}")
    names_in = [k for k in sleeves if k != CASH]
    if index is None:
        index = None
        for k in names_in:
            index = sleeves[k].index if index is None else index.intersection(sleeves[k].index)
    C = pd.DataFrame({k: _align(sleeves[k], index) for k in names_in}, index=index)
    if execution == "next_open":
        if opens is None or set(opens) < set(names_in):
            raise ValueError("next_open execution needs opens for every sleeve")
        O = pd.DataFrame({k: _align(opens[k], index) for k in names_in}, index=index)
        O = O.fillna(C.shift(1))
    elif delay_bars:
        raise ValueError("delay_bars needs execution='next_open'")
    C[CASH] = 1.0
    names = list(C.columns)
    Cn = C.to_numpy(dtype=float)
    On = O.assign(**{CASH: 1.0})[names].to_numpy(dtype=float) if execution == "next_open" else None
    n = len(C)

    if weights is not None:
        labels = None
    else:
        if regime is None:
            raise ValueError("allocation needs a regime series")
        labels = _align(regime, index).to_numpy(dtype=object)

    def target(t: int) -> np.ndarray:
        if labels is not None and pd.isna(labels[t]):
            return np.array([1.0 if k == CASH else 0.0 for k in names])
        tbl = weights if labels is None else allocation[labels[t]]
        unknown = set(tbl) - set(names)
        if unknown:
            raise KeyError(f"no sleeve named {sorted(unknown)}")
        w = np.array([float(tbl.get(k, 0.0)) for k in names])
        if w.sum() > 1 + 1e-9 or (w < 0).any():
            raise ValueError(f"weights must be >= 0 and sum to <= 1: {tbl}")
        w[names.index(CASH)] += 1.0 - w.sum()
        return w

    non_cash = np.array([k != CASH for k in names])
    init = np.array([k in charge_initial for k in names])
    bought = np.zeros(len(names), dtype=bool)       # sleeve purchased at least once
    log = []

    def trade(v: np.ndarray, new: np.ndarray, ts, reason: str) -> np.ndarray:
        V = v.sum()
        dv = new * V - v
        traded = float(np.abs(dv[non_cash]).sum())
        # the portfolio's first allocation charges only charge_initial sleeves (a simulated
        # sleeve's curve already paid its entry costs); every later move is charged
        if not bought.any():
            reason = "initial"
            charged = np.where(init, np.abs(dv), 0.0) * non_cash
        else:
            charged = np.abs(dv) * non_cash
        cost = cost_rate * float(charged.sum())
        bought[new > 0] = True
        log.append({"ts": ts, "reason": reason, "traded": traded, "cost": cost})
        return new * (V - cost)

    eq, W = np.empty(n), np.zeros((n, len(names)))
    if execution == "close":
        tgt = target(0)
        v = tgt * initial_capital
        if (init & (tgt > 0)).any():
            v = np.zeros(len(names))
            v[names.index(CASH)] = initial_capital
            v = trade(v, tgt, index[0], "initial")
        else:
            bought[tgt > 0] = True
        eq[0], W[0] = v.sum(), v / v.sum()
        for t in range(1, n):
            v = v * (Cn[t] / Cn[t - 1])
            new, reason = _decide(v, tgt, target(t), t, check_every_bars, drift_band)
            if reason is not None and v.sum() > 0:
                v = trade(v, new, index[t], reason)
                tgt = new
            eq[t] = v.sum()
            W[t] = v / eq[t] if eq[t] > 0 else 0.0
    else:
        v = np.zeros(len(names))
        v[names.index(CASH)] = initial_capital
        tgt = v / initial_capital
        pending = None                                  # (exec bar, target, reason)
        for t in range(n):
            if t > 0:
                v = v * (On[t] / Cn[t - 1])             # overnight: old weights
            if pending is not None and pending[0] == t and v.sum() > 0:
                v = trade(v, pending[1], index[t], pending[2])
                pending = None
            if t > 0:
                v = v * (Cn[t] / On[t])                 # intraday: new weights
            eq[t] = v.sum()
            W[t] = v / eq[t] if eq[t] > 0 else 0.0
            if t + 1 + delay_bars < n:
                ref = pending[1] if pending is not None else tgt
                # while a trade is pending only a new target counts (no drift re-check)
                new, reason = _decide(v, ref, target(t), t,
                                      check_every_bars if pending is None else None, drift_band)
                if reason is not None:
                    pending = (t + 1 + delay_bars, new, reason)
                    tgt = new
    equity = pd.Series(eq, index=index, name="equity")
    wdf = pd.DataFrame(W, index=index, columns=names)
    rb = pd.DataFrame(log, columns=["ts", "reason", "traded", "cost"])

    # exposure and trading inside the sleeves (scaled by the portfolio's share)
    expo = pd.Series(0.0, index=index)
    in_traded = pd.Series(0.0, index=index)
    in_costs = pd.Series(0.0, index=index)
    for k in names_in:
        val = wdf[k] * equity                            # portfolio dollars in sleeve k
        info = (internal or {}).get(k, {})
        e_k = _align(info["exposure"], index).fillna(0.0) if "exposure" in info else 1.0
        expo += wdf[k] * e_k
        if "fills" in info and len(info["fills"]):
            share = (val / C[k]).replace([np.inf, -np.inf], 0.0).fillna(0.0)
            f = info["fills"].groupby("ts")[["value", "costs"]].sum()
            f = f.reindex(index).fillna(0.0)
            in_traded += f["value"] * share
            in_costs += f["costs"] * share
    out = {"equity": equity, "weights": wdf, "exposure": expo, "rebalances": rb,
           "internal_traded": in_traded, "internal_costs": in_costs}
    if market is not None:
        m = compute_metrics(equity, market, rf_annual=rf_annual)
        years = _years(equity)
        traded = float(rb["traded"].sum() + in_traded.sum())
        costs = float(rb["cost"].sum() + in_costs.sum())
        pnl = float(equity.iloc[-1] - initial_capital)
        m.update({"traded_value": traded,
                  "turnover": traded / 2 / float(equity.mean()) / years,
                  "costs_paid": costs, "gross_profit": pnl + costs,
                  "costs_pct_gross_profit": costs / (pnl + costs) if pnl + costs > 0 else np.nan,
                  "exposure_time": float((expo > 1e-12).mean()),
                  "exposure_capital": float(expo.mean()),
                  "worst_month": worst_month(equity),
                  "n_rebalances": len(rb), "n_switches": int((rb["reason"] == "switch").sum())})
        if benchmark is not None:
            m.update(benchmark_metrics(equity, benchmark, market))
        out["metrics"] = m
    return out


def _decide(v, tgt, new, t, check_every_bars, drift_band):
    """(target, reason) to trade, or (tgt, None)."""
    if not np.allclose(new, tgt):
        return new, "switch"
    if check_every_bars and t % check_every_bars == 0:
        V = v.sum()
        drift = np.abs(v / V - tgt).max() if V > 0 else 0.0
        if drift_band is None or drift > drift_band + 1e-12:
            return new, ("drift" if drift_band is not None else "periodic")
    return tgt, None


def core_satellite(core: pd.Series, tactical: pd.Series, core_weight: float, *,
                   check_every_bars: int | None = None, drift_band: float | None = None,
                   cost_rate: float = 0.0, initial_capital: float = 10_000.0,
                   charge_core_entry: bool = True, **kw) -> dict:
    """``core_weight`` in a buy-and-hold core (price / total-return series) and the rest
    in the tactical strategy's equity curve, rebalanced per ``check_every_bars`` /
    ``drift_band`` with ``cost_rate`` on every dollar moved (core entry charged too)."""
    if not 0.0 <= core_weight <= 1.0:
        raise ValueError("core_weight must be in [0, 1]")
    return combine_sleeves({"core": core, "tactical": tactical},
                           weights={"core": core_weight, "tactical": 1.0 - core_weight},
                           check_every_bars=check_every_bars, drift_band=drift_band,
                           cost_rate=cost_rate, initial_capital=initial_capital,
                           charge_initial=("core",) if charge_core_entry else (), **kw)


def run_sleeves(sim, sleeves: dict[str, tuple], **combine_kw) -> dict:
    """Run several strategies on one Simulator and combine them.

    Args:
        sim: ``src.simulate.Simulator``.
        sleeves: name -> ``(SimulationParams, SimInputs | None)``, or name -> Series
            (an equity / price curve used as is, e.g. a core index).
        **combine_kw: passed to ``combine_sleeves`` (weights or regime + allocation,
            costs, ...). ``index`` defaults to the simulator's bar grid. With
            ``execution="next_open"``, book-engine sleeves supply their open values
            and fills automatically (price-series sleeves need ``opens``).

    Returns:
        ``combine_sleeves`` output plus ``sleeve_runs`` (name -> simulator result).
    """
    curves, runs = {}, {}
    opens = dict(combine_kw.pop("opens", None) or {})
    internal = dict(combine_kw.pop("internal", None) or {})
    for name, spec in sleeves.items():
        if isinstance(spec, pd.Series):
            curves[name] = spec
            continue
        params, inputs = spec
        r = sim.run(params, inputs)
        runs[name] = r
        curves[name] = r["equity"]
        if "equity_open" in r:
            opens.setdefault(name, r["equity_open"])
        info = {"exposure": r["gross_exposure"] / r["equity"]}
        if "fills" in r:
            info["fills"] = r["fills"]
        internal.setdefault(name, info)
    combine_kw.setdefault("index", sim.times)
    out = combine_sleeves(curves, opens=opens or None, internal=internal, **combine_kw)
    out["sleeve_runs"] = runs
    return out
