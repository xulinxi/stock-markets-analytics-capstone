"""Trading simulations on the prediction tables (both markets).

Two levels, as in the course:

1. Vector simulations (``vector_sims``): for every pred column, ``sim1`` invests
   $100 in each positive prediction and holds it for the horizon; ``sim2`` only
   takes the ``top_k`` best-scored positives per bar. These use the course's
   APPROXIMATE timing (enter at the signal bar's close, exit after
   ``horizon_bars`` at the close, i.e. ``growth_future_h``); a realistic net
   column (enter at the next bar's open) is shown next to it.

2. Exact simulation (``simulate``): an event loop over bars in time order with
   a real cash balance. A signal computed on bar t (its close) is executed at
   the OPEN of bar t+1 and exited at the CLOSE of bar t+horizon, unless a stop
   loss / take profit is hit first. Stops are checked on each bar's Low/High in
   order; if both levels are inside the same bar the stop is assumed first; a
   gap through a level fills at the bar's open. Capital is split into
   ``horizon / rebalance_every_bars`` tranches; each tranche trades on its own
   rebalance bars, reinvests its gains, and unused cash earns 0%. Fees and
   slippage are paid on both sides; shorts pay a borrow cost per bar held.

Protocol: every parameter is chosen on the VALIDATION split (whose probabilities
come from the train-only model) and then frozen and run on TEST. A configuration
must make at least ``config.MIN_TRADES[market]`` trades on validation to be
chosen; eligible ones are ranked by Sharpe and simpler ones win ties.

Shorts post their allocation as collateral; the entry fee is taken from it, and
the position is force-covered (``reason = "liquidation"``) when closing it would
return nothing, so a short can never lose more than its allocation.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config

BARS_PER_DAY = {"crypto": 24, "us_stocks": 1, "crypto_daily": 1}
# Extra bar grids used by Strategy v2 (daily crypto bars at UTC 00:00); the v1
# markets are read from config.MARKETS unchanged.
EXTRA_MARKETS = {"crypto_daily": {**config.MARKETS["crypto"], "bar": "1d", "suffix": "d",
                                  "horizon_bars": 7, "periods_per_year": 365}}


def market_cfg(market: str) -> dict:
    """Settings of a market key: config.MARKETS, or EXTRA_MARKETS (e.g. crypto_daily)."""
    return config.MARKETS[market] if market in config.MARKETS else EXTRA_MARKETS[market]


# ============================================================================
# data
# ============================================================================
def load_predictions(market: str) -> pd.DataFrame:
    """Prediction table of a market with realised next-open entry columns added."""
    df = pd.read_parquet(config.DATA_DIR / f"predictions_{market}.parquet")
    df = df.sort_values(["symbol", "ts"]).reset_index(drop=True)
    hz = config.MARKETS[market]["horizon_bars"]
    g = df.groupby("symbol")
    df["next_open"] = g["open"].shift(-1)
    df["close_at_exit"] = g["close"].shift(-hz)
    # realistic per-trade growth: buy next bar's open, sell close of bar t+horizon
    df["growth_next_open_h"] = df["close_at_exit"] / df["next_open"]
    return df


def score_column(market: str, pred_col: str) -> str:
    """Score used to rank positives of a pred column (sim2 / tie handling)."""
    head = pred_col.split("_")[0]
    model_of = {"pred5": "proba_dt", "pred6": "proba_rf", "pred7": "proba_lr", "pred8": "proba_xgb",
                "pred10": "proba_rf", "pred11": "proba_xgb", "pred12": "proba_rf",
                "pred13": "proba_xgb"}
    if head in model_of:
        return model_of[head]
    momentum = "growth_24h" if market == "crypto" else "growth_5d"
    return {"pred0": "neg_rsi", "pred4": f"{momentum}_rank_pct"}.get(head, momentum)


# ============================================================================
# 1. vector simulations (course style)
# ============================================================================
def vector_sims(df: pd.DataFrame, market: str, pred_cols: list[str], split: str,
                top_k: int, invest: float = 100.0, return_rows: bool = False):
    """sim1 / sim2 per pred column on one split (approximate timing, course style).

    For every row and pred column ``predN_*`` the course's per-row fields are built:
    ``sim1_gross_rev_predN`` (= invest * (growth_future_h - 1) when predN == 1),
    ``sim1_fees_predN`` (= -invest * 2 * (fee + slippage), negative) and
    ``sim1_net_rev_predN``; ``sim2_*`` are the same for the ``top_k`` best-scored
    positives of each bar only. The summary table sums these columns.

    Returns:
        summary DataFrame, or ``(summary, rows)`` when ``return_rows`` is True
        (``rows`` = keys + split + every ``sim*`` column of this split).
    """
    c = config.COSTS[market]
    hz = config.MARKETS[market]["horizon_bars"]
    d = df[(df["split"] == split) & df["growth_future_h"].notna()].copy()
    d["neg_rsi"] = -d["rsi"]
    n_days = max(1.0, (d["ts"].max() - d["ts"].min()).total_seconds() / 86400)
    years = n_days / 365.25
    cost = invest * 2 * (c["fee"] + c["slippage"])
    gross_all = invest * (d["growth_future_h"].to_numpy() - 1)
    gross_next_open = invest * (d["growth_next_open_h"].to_numpy() - 1)
    all_ts = np.sort(d["ts"].unique())
    sim_cols, summary = {}, []
    for col in pred_cols:
        tag = col.split("_")[0]                                     # predN
        is_pos = d[col].to_numpy() == 1
        sc = score_column(market, col)
        pos = d[is_pos]
        top_idx = (pos.sort_values(["ts", sc, "symbol"], ascending=[True, False, True])
                   .groupby("ts").head(top_k).index)
        is_top = d.index.isin(top_idx)
        for sim, mask in (("sim1", is_pos), ("sim2", is_top)):
            gross = np.where(mask, gross_all, 0.0)
            fees = np.where(mask, -cost, 0.0)
            sim_cols[f"{sim}_gross_rev_{tag}"] = gross.astype("float32")
            sim_cols[f"{sim}_fees_{tag}"] = fees.astype("float32")
            sim_cols[f"{sim}_net_rev_{tag}"] = (gross + fees).astype("float32")
            n = int(mask.sum())
            g, net = float(gross.sum()), float((gross + fees).sum())
            net_next_open = float(np.where(mask, gross_next_open, 0.0).sum()) - cost * n
            # capital in use: trades opened in the last `hz` bars, 75th percentile over bars
            per_bar = d.loc[mask, "ts"].value_counts().reindex(all_ts, fill_value=0).sort_index()
            concurrent = per_bar.rolling(hz, min_periods=1).sum() * invest
            capital = float(np.percentile(concurrent, 75)) if n else 0.0
            cagr = ((capital + net) / capital) ** (1 / years) - 1 if capital > 0 and capital + net > 0 else np.nan
            summary.append({"split": split, "pred": col, "sim": sim, "trades": n,
                            "avg_trades_per_day": n / n_days, "gross": g, "fees": cost * n,
                            "net_approx": net, "net_next_open": net_next_open,
                            "net_per_trade": net / n if n else np.nan,
                            "capital_75pct": capital, "cagr_approx": cagr})
    out = pd.DataFrame(summary)
    if not return_rows:
        return out
    rows = pd.concat([d[["symbol", "ts", "split"]].reset_index(drop=True),
                      pd.DataFrame(sim_cols)], axis=1)
    return out, rows


# ============================================================================
# 2. exact simulation
# ============================================================================
@dataclass
class SimulationParams:
    """Parameters of one exact simulation run."""
    initial_capital: float = 10_000.0
    score_col: str = "proba_xgb"           # ranking score (higher = more bullish)
    rank_col: str = "proba_xgb_rank_pct"   # per-bar percentile of the score
    threshold: float = 0.8                 # long candidates need rank_col > threshold
    abs_threshold: float | None = None     # optional: also need score_col >= abs_threshold
    top_k: int = 3
    fee: float = 0.001
    slippage: float = 0.0005
    borrow_per_bar: float = 0.0
    stop_loss: float | None = None         # e.g. 0.05 = exit 5% below entry (longs)
    take_profit: float | None = None
    short_stop: float | None = None        # stop for the short leg (price rises)
    max_positions: int = 100
    weighting: str = "equal"               # equal | proba
    rebalance_every_bars: int = 24
    hold_bars: int = 24
    side: str = "long"                     # long | long_short
    regime_filter: str | None = None       # None | bench_sma200 | breadth_gt_50 | high_vol_only | low_vol_only
    # ---- strategy levers (all off by default; see "strategy levers" below) ----
    engine: str = "tranche"                # tranche (time exits) | book (rank-band rebalancing)
    exit_rank: int | None = None           # book: keep a held name while its rank <= exit_rank
    edge_col: str | None = None            # per-row expected return used by the cost-aware filter
    min_edge_multiple: float | None = None  # enter only if edge > multiple * round-trip cost
    vol_col: str | None = None             # per-row realised volatility (weighting="inv_vol", target_vol)
    max_weight: float | None = None        # cap per position, as a share of the budget
    target_vol: float | None = None        # portfolio vol target, same units as vol_col (never > 1x)
    gate_mode: str = "cash"                # risk_on gate off-share: cash | defensive (book engine)
    resize_band: float | None = None       # book: re-weight held names off target by > band
    entry_rank: int | None = None          # book: new names must rank <= entry_rank by score


@dataclass
class SimInputs:
    """Series inputs of a run (kept out of SimulationParams so params stay scalar / JSON-able).

    risk_on: per-bar exposure in [0, 1] (bool or 0 / 0.5 / 1) indexed by ts, computed
        from data up to that bar's close. The value at bar t acts at the open of t+1.
        Missing values (before the first one, NaN) count as 0 (risk off).
    defensive: price series (close) or DataFrame with ``open`` / ``close`` of the asset
        held with the risk-off share when ``gate_mode == "defensive"`` (book engine).
        Without ``open``, the open of bar t is taken as the close of t-1.
    edge_map: {"edges": [...], "mean": [...]} from ``build_edge_map`` (fitted on
        training data only): bins of a per-bar rank column -> mean forward return.
    benchmark: equity (or price) series for excess return / tracking error / IR.
    """
    risk_on: pd.Series | None = None
    defensive: pd.Series | pd.DataFrame | None = None
    edge_map: dict | None = None
    benchmark: pd.Series | None = None


@dataclass
class _Pos:
    symbol: str
    side: int          # +1 long, -1 short
    qty: float
    entry_price: float
    alloc: float       # cash committed
    entry_i: int
    exit_i: int
    tranche: int
    signal_ts: pd.Timestamp
    score: float
    expo: float = 1.0  # risk_on exposure the position was sized at (gate trims down to e)


class Simulator:
    """Exact bar-by-bar simulation over one split of a market's predictions."""

    def __init__(self, df: pd.DataFrame, market: str, split: str, tail_bars: int | None = None):
        """Prepare price panels for the split (plus the bars needed to exit).

        Args:
            df: output of ``load_predictions``.
            market: market key.
            split: "validation" or "test" (signals only come from this split).
            tail_bars: bars kept after the last signal so positions can exit; default
                the target horizon. Use ``>= hold_bars`` when holding longer than it.
        """
        self.market, self.split = market, split
        self.cfg = market_cfg(market)
        sig = df[df["split"] == split]
        t0, t1 = sig["ts"].min(), sig["ts"].max()
        hz = self.cfg["horizon_bars"] if tail_bars is None else tail_bars
        all_ts = np.sort(df["ts"].unique())
        i1 = min(np.searchsorted(all_ts, np.datetime64(t1)) + hz + 1, len(all_ts))
        self.times = pd.DatetimeIndex(all_ts[np.searchsorted(all_ts, np.datetime64(t0)):i1])
        self.last_signal_ts = t1
        sub = df[(df["ts"] >= self.times[0]) & (df["ts"] <= self.times[-1])]
        self.symbols = sorted(sub["symbol"].unique())
        pv = {k: sub.pivot(index="ts", columns="symbol", values=k).reindex(index=self.times, columns=self.symbols)
              for k in ("open", "high", "low", "close")}
        self.O, self.H, self.L, self.C = (pv[k].to_numpy() for k in ("open", "high", "low", "close"))
        self.sym_idx = {s: j for j, s in enumerate(self.symbols)}
        self.signals = sig
        self._df = df
        self._ctx = None       # market regime inputs, built only when a regime filter needs them
        # risk-free rate for Sharpe: 0 for crypto, average Fed funds over the split for stocks
        self.rf_annual = float(sig["fedfunds"].mean() / 100) if market == "us_stocks" else 0.0

    @property
    def market_ctx(self) -> pd.DataFrame:
        """Benchmark-above-SMA200 and breadth per bar (lazy: only regime filters use it)."""
        if self._ctx is None:
            self._ctx = self._market_context(self._df)
        return self._ctx

    def _market_context(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-bar market regime inputs (benchmark SMA200 and breadth), known at the bar's close."""
        if self.market == "crypto":
            btc = df[df["symbol"] == config.BTC_SYMBOL].set_index("ts")["close"].sort_index()
            sma = btc.rolling(200 * 24, min_periods=200 * 24).mean()
            above = (btc > sma)
            breadth = df.groupby("ts")["market_breadth_24h"].first()
        else:
            import duckdb
            with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
                sp = con.execute("SELECT date, close FROM indexes_daily WHERE symbol='^GSPC' ORDER BY date").df()
            sp = sp.set_index(pd.to_datetime(sp["date"]))["close"]
            above = sp > sp.rolling(200, min_periods=200).mean()
            breadth = df.groupby("ts")["market_breadth_21d"].first()
        ctx = pd.DataFrame({"bench_above_sma200": above.reindex(self.times, method="ffill"),
                            "breadth": breadth.reindex(self.times)})
        return ctx

    # ------------------------------------------------------------------ run
    def run(self, p: SimulationParams, inputs: SimInputs | None = None) -> dict:
        """Run one simulation; returns equity curve, trade log and metrics.

        ``p.engine == "book"`` runs the rank-band rebalancing engine (``_run_book``);
        the default tranche engine below is the original one, with the optional
        levers (gate, cost-aware filter, vol sizing) applied only when switched on.
        """
        if p.engine == "book":
            return self._run_book(p, inputs)
        if p.engine != "tranche":
            raise ValueError(f"unknown engine {p.engine!r}")
        if p.exit_rank is not None or p.gate_mode != "cash":
            raise ValueError("exit_rank and gate_mode='defensive' need engine='book'")
        expo = self._exposure(inputs)
        edge_map = inputs.edge_map if inputs is not None else None
        trim = None                 # gate: share of each position kept at the next open
        n_bars = len(self.times)
        n_tr = max(1, math.ceil(p.hold_bars / p.rebalance_every_bars))
        cash = np.full(n_tr, p.initial_capital / n_tr)
        min_cash = float(cash.min())
        open_pos: list[_Pos] = []
        pending: list[tuple] = []   # orders to fill at next bar's open
        trades, equity = [], np.empty(n_bars)
        in_market = np.zeros(n_bars, dtype=bool)
        sig_by_ts = {ts: g for ts, g in self.signals.groupby("ts")}
        time_pos = {t: i for i, t in enumerate(self.times)}
        last_sig_i = time_pos.get(self.last_signal_ts, n_bars - 1)

        gross_val = np.zeros(n_bars)

        for i in range(n_bars):
            # 0) gate: trim positions held before this bar (decided at the previous close)
            if trim is not None:
                open_pos = self._apply_trim(open_pos, trim, i, p, cash, trades)
                trim = None
            # 1) fill orders placed on the previous bar at this bar's open
            for (tr, sym, side, alloc, sig_i, sig_ts, score) in pending:
                j = self.sym_idx[sym]
                o = self.O[i, j]
                if not np.isfinite(o) or alloc <= 0:
                    cash[tr] += alloc        # cannot trade: money stays in cash
                    continue
                price = o * (1 + side * p.slippage)
                qty = alloc * (1 - p.fee) / price
                open_pos.append(_Pos(sym, side, qty, price, alloc, i, sig_i + p.hold_bars, tr,
                                     sig_ts, score))
                if expo is not None:
                    open_pos[-1].expo = float(expo[sig_i])
            pending = []

            # 2) stops / take profits / time exits on this bar
            still = []
            for pos in open_pos:
                j = self.sym_idx[pos.symbol]
                o, h, l, c = self.O[i, j], self.H[i, j], self.L[i, j], self.C[i, j]
                exit_price, reason = None, None
                if np.isfinite(l):
                    if pos.side == 1:
                        sl = pos.entry_price * (1 - p.stop_loss) if p.stop_loss else None
                        tp = pos.entry_price * (1 + p.take_profit) if p.take_profit else None
                        if sl is not None and l <= sl:
                            exit_price, reason = (min(o, sl) if i > pos.entry_i else sl), "stop_loss"
                        elif tp is not None and h >= tp:
                            exit_price, reason = (max(o, tp) if i > pos.entry_i else tp), "take_profit"
                    else:
                        stop = p.short_stop if p.short_stop else p.stop_loss
                        sl = pos.entry_price * (1 + stop) if stop else None
                        tp = pos.entry_price * (1 - p.take_profit) if p.take_profit else None
                        # forced cover once the loss would exceed the collateral (alloc)
                        liq = self._short_liquidation_price(pos, p, i)
                        if sl is not None and sl <= liq and h >= sl:
                            exit_price, reason = (max(o, sl) if i > pos.entry_i else sl), "stop_loss"
                        elif h >= liq:
                            exit_price, reason = (max(o, liq) if i > pos.entry_i else liq), "liquidation"
                        elif tp is not None and l <= tp:
                            exit_price, reason = (min(o, tp) if i > pos.entry_i else tp), "take_profit"
                if exit_price is None and i >= pos.exit_i and np.isfinite(c):
                    exit_price, reason = c, "time"
                if exit_price is None and i == n_bars - 1:
                    last = self.C[:i + 1, j]
                    exit_price, reason = last[np.isfinite(last)][-1], "end_of_period"
                if exit_price is None:
                    still.append(pos)
                    continue
                fill = exit_price * (1 - pos.side * p.slippage)
                bars_held = i - pos.entry_i + 1
                proceeds = self._position_value(pos, p, fill, bars_held, closing=True)
                if pos.side == -1:
                    # a short never returns less than nothing (collateral lost); a gap beyond
                    # the liquidation / stop level is not charged (optimistic for gap risk)
                    proceeds = max(proceeds, 0.0)
                cash[pos.tranche] += proceeds
                min_cash = min(min_cash, float(cash.min()))
                trades.append({"symbol": pos.symbol, "side": "long" if pos.side == 1 else "short",
                               "signal_ts": pos.signal_ts, "entry_ts": self.times[pos.entry_i],
                               "exit_ts": self.times[i], "entry_price": pos.entry_price,
                               "exit_price": fill, "alloc": pos.alloc, "pnl": proceeds - pos.alloc,
                               "return": proceeds / pos.alloc - 1, "bars_held": bars_held,
                               "reason": reason, "score": pos.score})
            open_pos = still

            # 3) new signals on this bar (executed next bar)
            tr = (i // p.rebalance_every_bars) % n_tr
            ts = self.times[i]
            if (i % p.rebalance_every_bars == 0 and i <= last_sig_i and i + p.hold_bars < n_bars
                    and ts in sig_by_ts and self._regime_ok(i, p)
                    and (expo is None or expo[i] > 0)):
                if expo is None and edge_map is None:
                    pending = self._orders(sig_by_ts[ts], p, tr, cash, i, ts, len(open_pos))
                else:
                    pending = self._orders(sig_by_ts[ts], p, tr, cash, i, ts, len(open_pos),
                                           exposure=1.0 if expo is None else float(expo[i]),
                                           edge_map=edge_map)
                min_cash = min(min_cash, float(cash.min()))
            if expo is not None and any(pos.expo > expo[i] for pos in open_pos):
                trim = float(expo[i])

            # 4) mark to market at the close
            value = cash.sum() + sum(a[3] for a in pending)
            for pos in open_pos:
                c = self.C[i, self.sym_idx[pos.symbol]]
                if not np.isfinite(c):
                    col = self.C[:i + 1, self.sym_idx[pos.symbol]]
                    c = col[np.isfinite(col)][-1]
                # value if closed at this close (before exit costs), incl. accrued borrow
                value += self._position_value(pos, p, c, i - pos.entry_i + 1, closing=False)
                gross_val[i] += pos.qty * c
            equity[i] = value
            in_market[i] = len(open_pos) > 0

        eq = pd.Series(equity, index=self.times, name="equity")
        tl = add_trade_costs(pd.DataFrame(trades), p)
        metrics = compute_metrics(eq, self.market, tl, in_market, self.rf_annual)
        metrics.update(extra_metrics(eq, self.market, tl, gross_val,
                                     inputs.benchmark if inputs is not None else None))
        return {"equity": eq, "trades": tl, "in_market": in_market, "min_cash": min_cash,
                "gross_exposure": pd.Series(gross_val, index=self.times), "metrics": metrics}

    @staticmethod
    def _position_value(pos: _Pos, p: SimulationParams, price: float, bars_held: int,
                        closing: bool) -> float:
        """Cash a position returns at ``price`` (exit fee only when ``closing``).

        Long: qty * price. Short: the collateral net of the entry fee, plus the
        price gain on ``qty`` shares, minus borrow for every bar held. The entry
        fee is already inside ``qty`` (long) or deducted from the collateral
        (short), so both sides pay fee + slippage on entry and on exit.
        """
        exit_fee = p.fee if closing else 0.0
        if pos.side == 1:
            return pos.qty * price * (1 - exit_fee)
        borrow = pos.alloc * p.borrow_per_bar * bars_held
        return (pos.alloc * (1 - p.fee) + pos.qty * (pos.entry_price - price)
                - pos.qty * price * exit_fee - borrow)

    @staticmethod
    def _short_liquidation_price(pos: _Pos, p: SimulationParams, i: int) -> float:
        """Price at which closing the short would return zero (all collateral lost)."""
        bars_held = i - pos.entry_i + 1
        borrow = pos.alloc * p.borrow_per_bar * bars_held
        num = pos.alloc * (1 - p.fee) - borrow + pos.qty * pos.entry_price
        return num / (pos.qty * (1 + p.fee) * (1 + p.slippage))

    # ------------------------------------------------------------ levers
    def _exposure(self, inputs: SimInputs | None) -> np.ndarray | None:
        """risk_on gate on the bar grid: value known at bar i's close, in [0, 1]; missing = 0."""
        if inputs is None or inputs.risk_on is None:
            return None
        s = inputs.risk_on.astype(float).sort_index()
        s = s[~s.index.duplicated(keep="last")]
        e = s.reindex(self.times.union(s.index)).ffill().reindex(self.times)
        return np.clip(e.fillna(0.0).to_numpy(dtype=float), 0.0, 1.0)

    def _close_part(self, pos: _Pos, frac: float, i: int, mid: float, reason: str,
                    p: SimulationParams) -> tuple[float, dict, _Pos | None]:
        """Close ``frac`` of a position at mid price ``mid``; returns (proceeds, trade, rest)."""
        part = dataclasses.replace(pos, qty=pos.qty * frac, alloc=pos.alloc * frac)
        fill = mid * (1 - pos.side * p.slippage)
        bars_held = i - pos.entry_i + 1
        proceeds = self._position_value(part, p, fill, bars_held, closing=True)
        if pos.side == -1:
            proceeds = max(proceeds, 0.0)
        trade = {"symbol": pos.symbol, "side": "long" if pos.side == 1 else "short",
                 "signal_ts": pos.signal_ts, "entry_ts": self.times[pos.entry_i],
                 "exit_ts": self.times[i], "entry_price": pos.entry_price, "exit_price": fill,
                 "alloc": part.alloc, "pnl": proceeds - part.alloc,
                 "return": proceeds / part.alloc - 1 if part.alloc > 0 else np.nan,
                 "bars_held": bars_held, "reason": reason, "score": pos.score}
        rest = None
        if frac < 1.0:
            rest = dataclasses.replace(pos, qty=pos.qty * (1 - frac), alloc=pos.alloc * (1 - frac),
                                       expo=pos.expo * (1 - frac))
        return proceeds, trade, rest

    def _apply_trim(self, open_pos: list[_Pos], level: float, i: int, p: SimulationParams,
                    cash: np.ndarray, trades: list) -> list[_Pos]:
        """Gate cut at this bar's open: a position sized at exposure ``pos.expo`` above
        ``level`` keeps ``level / pos.expo`` of its size (0 = sold); others are untouched."""
        out = []
        for pos in open_pos:
            o = self.O[i, self.sym_idx[pos.symbol]]
            if pos.expo <= level + 1e-12:
                out.append(pos)
                continue
            keep = level / pos.expo if pos.expo > 0 else 0.0
            if not np.isfinite(o):
                out.append(pos)              # no price: cannot trade this bar
                continue
            proceeds, trade, rest = self._close_part(pos, 1.0 - keep, i, o, "risk_off", p)
            cash[pos.tranche] += proceeds
            trades.append(trade)
            if rest is not None:
                out.append(rest)
        return out

    # ------------------------------------------------------------ book engine
    def _run_book(self, p: SimulationParams, inputs: SimInputs | None) -> dict:
        """Single-book, long-only rebalancing with a rank band (hysteresis).

        At each rebalance bar t (every ``rebalance_every_bars``, signal bars only),
        decided at t's close and traded at t+1's open:

        * every symbol with a finite score is ranked by score (1 = best, ties by symbol);
        * a held name is kept while its rank <= ``exit_rank`` (default ``top_k``: no
          band) and sold otherwise; kept names are NOT resized (only changes trade);
        * free slots up to ``min(top_k, max_positions)`` are filled with the best
          candidates passing the entry filters (``rank_col > threshold``,
          ``abs_threshold``, cost-aware edge), sized as ``weight * equity * exposure``
          (weights: equal 1/top_k, proba, or inv_vol, then ``max_weight`` / ``target_vol``);
        * at the open, sells are executed before buys and buys are scaled down to
          the cash available (never borrow).

        Gate: every position remembers the exposure e it was sized at; when e(t) falls
        below it, the position is cut to e(t)/e_sized of its size at t+1's open
        (0 = all out). New buys use e(t); kept names are not topped up when e rises. With ``gate_mode="defensive"``, (1 - e) of equity is held
        in ``inputs.defensive``, adjusted whenever e changes. Stops / take profits
        work as in the tranche engine; ``hold_bars`` is not used (holding ends when
        the name leaves the band). Everything is closed at the last bar's close.
        """
        if p.side != "long":
            raise ValueError("book engine is long-only")
        n_bars = len(self.times)
        expo = self._exposure(inputs)
        e_arr = np.ones(n_bars) if expo is None else expo
        edge_map = inputs.edge_map if inputs is not None else None
        dpx = None
        if p.gate_mode == "defensive":
            if inputs is None or inputs.defensive is None:
                raise ValueError("gate_mode='defensive' needs inputs.defensive")
            dpx = _defensive_panel(inputs.defensive, self.times)
        elif p.gate_mode != "cash":
            raise ValueError(f"unknown gate_mode {p.gate_mode!r}")
        band = p.exit_rank if p.exit_rank is not None else p.top_k
        slots_max = min(p.top_k, p.max_positions)
        sig_by_ts = {ts: g for ts, g in self.signals.groupby("ts")}
        time_pos = {t: i for i, t in enumerate(self.times)}
        last_sig_i = time_pos.get(self.last_signal_ts, n_bars - 1)

        cash = np.array([p.initial_capital])          # 1-element array: _apply_trim API
        book: dict[str, _Pos] = {}
        dqty = 0.0                                    # defensive units
        trades, dtrades = [], []
        sells: dict[str, tuple[float, str]] = {}      # symbol -> (fraction, reason) at next open
        buys: list[tuple] = []                        # (symbol, dollars, score, exposure)
        dtarget = None                                # defensive dollar change at next open
        equity, gross_val = np.empty(n_bars), np.zeros(n_bars)
        equity_open = np.empty(n_bars)
        in_market = np.zeros(n_bars, dtype=bool)
        min_cash = float(cash[0])
        fills = []                                    # every equity fill: ts, symbol, side, value, costs

        def dtrade(i, qty, mid, side):                # defensive fill: side +1 buy, -1 sell
            fill = mid * (1 + side * p.slippage)
            if side == 1:
                alloc = qty * fill / (1 - p.fee)
                dtrades.append({"symbol": "__defensive__", "side": "buy", "ts": self.times[i],
                                "value": alloc, "costs": alloc - qty * mid})
                return -alloc
            proceeds = qty * fill * (1 - p.fee)
            dtrades.append({"symbol": "__defensive__", "side": "sell", "ts": self.times[i],
                            "value": proceeds, "costs": qty * mid - proceeds})
            return proceeds

        for i in range(n_bars):
            # 0) value at the open, before trading (for next-open execution in a combiner)
            equity_open[i] = (cash[0] + self._book_value(book, i, at_open=True)
                              + (dqty * dpx[0][i] if dqty and np.isfinite(dpx[0][i]) else
                                 (dqty * dpx[1][i - 1] if dqty else 0.0)))
            # 1) open: sells first, then buys capped by cash
            retry = {}
            for sym, (frac, reason) in sells.items():
                pos = book.get(sym)
                if pos is None:
                    continue
                o = self.O[i, self.sym_idx[sym]]
                if not np.isfinite(o):
                    retry[sym] = (frac, reason)          # no price: retried on the next bar
                    continue
                proceeds, trade, rest = self._close_part(pos, frac, i, o, reason, p)
                cash[0] += proceeds
                trades.append(trade)
                fills.append({"ts": self.times[i], "symbol": sym, "side": "sell", "value": proceeds,
                              "costs": pos.qty * frac * o - proceeds})
                if rest is None:
                    del book[sym]
                else:
                    book[sym] = rest
            sells = retry
            if dtarget is not None and dpx is not None and np.isfinite(dpx[0][i]):
                if dtarget < 0 and dqty > 0:
                    q = min(dqty, -dtarget / dpx[0][i])
                    cash[0] += dtrade(i, q, dpx[0][i], -1)
                    dqty -= q
            want = sum(b[1] for b in buys)
            if dtarget is not None and dtarget > 0:
                want += dtarget
            scale = min(1.0, max(0.0, cash[0]) / want) if want > 0 else 0.0
            for sym, dollars, score, e_buy in buys:
                j = self.sym_idx[sym]
                o = self.O[i, j]
                alloc = dollars * scale
                if not np.isfinite(o) or alloc <= 0:
                    continue
                price = o * (1 + p.slippage)
                qty = alloc * (1 - p.fee) / price
                if sym in book:                          # top-up of a held name (resize_band)
                    old = book[sym]
                    q2, a2 = old.qty + qty, old.alloc + alloc
                    book[sym] = dataclasses.replace(old, qty=q2, alloc=a2,
                                                    entry_price=a2 * (1 - p.fee) / q2, expo=e_buy)
                else:
                    book[sym] = _Pos(sym, 1, qty, price, alloc, i, n_bars, 0,
                                     self.times[i - 1], score, e_buy)
                cash[0] -= alloc
                fills.append({"ts": self.times[i], "symbol": sym, "side": "buy", "value": alloc,
                              "costs": alloc - qty * o})
            if dtarget is not None and dtarget > 0 and dpx is not None and np.isfinite(dpx[0][i]):
                alloc = dtarget * scale
                q = alloc * (1 - p.fee) / (dpx[0][i] * (1 + p.slippage))
                cash[0] += dtrade(i, q, dpx[0][i], 1)
                dqty += q
            buys, dtarget = [], None
            min_cash = min(min_cash, float(cash[0]))

            # 2) stops / take profits; end of period
            for sym in list(book):
                pos = book[sym]
                j = self.sym_idx[sym]
                o, h, l, c = self.O[i, j], self.H[i, j], self.L[i, j], self.C[i, j]
                exit_mid, reason = None, None
                if np.isfinite(l):
                    sl = pos.entry_price * (1 - p.stop_loss) if p.stop_loss else None
                    tp = pos.entry_price * (1 + p.take_profit) if p.take_profit else None
                    if sl is not None and l <= sl:
                        exit_mid, reason = (min(o, sl) if i > pos.entry_i else sl), "stop_loss"
                    elif tp is not None and h >= tp:
                        exit_mid, reason = (max(o, tp) if i > pos.entry_i else tp), "take_profit"
                if exit_mid is None and i == n_bars - 1:
                    col = self.C[:i + 1, j]
                    exit_mid, reason = col[np.isfinite(col)][-1], "end_of_period"
                if exit_mid is not None:
                    proceeds, trade, _ = self._close_part(pos, 1.0, i, exit_mid, reason, p)
                    cash[0] += proceeds
                    trades.append(trade)
                    fills.append({"ts": self.times[i], "symbol": sym, "side": "sell",
                                  "value": proceeds, "costs": pos.qty * exit_mid - proceeds})
                    del book[sym]
            if i == n_bars - 1 and dqty > 0:
                cash[0] += dtrade(i, dqty, dpx[1][i], -1)
                dqty = 0.0

            # 3) decisions at the close (traded at the next open)
            if i < n_bars - 1:
                e, e_prev = e_arr[i], (e_arr[i - 1] if i > 0 else 1.0)
                ts = self.times[i]
                equity_now = cash[0] + self._book_value(book, i) + (dqty * dpx[1][i] if dqty else 0.0)
                if (i % p.rebalance_every_bars == 0 and i <= last_sig_i and ts in sig_by_ts):
                    g = sig_by_ts[ts]
                    g = g[np.isfinite(g[p.score_col])].sort_values([p.score_col, "symbol"],
                                                                   ascending=[False, True])
                    rank = {s_: k + 1 for k, s_ in enumerate(g["symbol"])}
                    for sym in book:
                        if e <= 0 or rank.get(sym, np.inf) > band:
                            sells[sym] = (1.0, "rank_exit" if e > 0 else "risk_off")
                    kept = [s_ for s_ in book if s_ not in sells]
                    free = slots_max - len(kept)
                    if p.resize_band is not None and e > 0:
                        self._resize_orders(g, kept, free, book, p, e, i, equity_now, edge_map,
                                            sells, buys, rank)
                    elif e > 0 and free > 0:
                        cand = g[(g[p.rank_col] > p.threshold) & ~g["symbol"].isin(book)]
                        if p.entry_rank is not None:
                            cand = cand[cand["symbol"].map(rank) <= p.entry_rank]
                        if p.abs_threshold is not None:
                            cand = cand[cand[p.score_col] >= p.abs_threshold]
                        if p.min_edge_multiple is not None:
                            cand = cand[edge_ok(cand, p, edge_map, side=1)]
                        sel = cand.head(free)
                        if not sel.empty:
                            if p.weighting == "proba":
                                sc = sel[p.score_col].to_numpy(dtype=float)
                                w = sc / sc.mean() / p.top_k
                            elif p.weighting == "inv_vol":
                                w = inv_vol_weights(sel[p.vol_col].to_numpy(dtype=float), p.top_k)
                            else:
                                w = np.full(len(sel), 1 / p.top_k)
                            if p.max_weight is not None or p.target_vol is not None:
                                w = cap_and_target(w, sel, p, kept_vol=self._kept_vol(
                                    book, kept, g, p, i, equity_now))
                            w = w / max(1.0, w.sum())
                            for (_, r), wi in zip(sel.iterrows(), w):
                                buys.append((r["symbol"], wi * e * equity_now, float(r[p.score_col]), e))
                for sym, pos in book.items():          # gate cut: shrink to the new exposure
                    if sym not in sells and pos.expo > e + 1e-12:
                        sells[sym] = (1.0 - (e / pos.expo if pos.expo > 0 else 0.0), "risk_off")
                if dpx is not None and (e != e_prev or i == 0):
                    dval = dqty * dpx[1][i] if dqty else 0.0
                    dtarget = (1.0 - e) * equity_now - dval
                    if abs(dtarget) < 1e-9:
                        dtarget = None

            # 4) mark to market
            bv = self._book_value(book, i)
            gross_val[i] = bv
            equity[i] = cash[0] + bv + (dqty * dpx[1][i] if dqty else 0.0)
            in_market[i] = bool(book)

        eq = pd.Series(equity, index=self.times, name="equity")
        tl = add_trade_costs(pd.DataFrame(trades), p)
        dl = pd.DataFrame(dtrades)
        fl = pd.DataFrame(fills, columns=["ts", "symbol", "side", "value", "costs"])
        metrics = compute_metrics(eq, self.market, tl, in_market, self.rf_annual)
        metrics.update(extra_metrics(eq, self.market, tl, gross_val,
                                     inputs.benchmark if inputs is not None else None,
                                     other_trades=dl))
        return {"equity": eq, "trades": tl, "defensive_trades": dl, "fills": fl,
                "in_market": in_market, "min_cash": min_cash,
                "equity_open": pd.Series(equity_open, index=self.times),
                "gross_exposure": pd.Series(gross_val, index=self.times), "metrics": metrics}

    def _book_value(self, book: dict, i: int, at_open: bool = False) -> float:
        """Value of the book at bar i's close (or open; missing prices -> last known close)."""
        v = 0.0
        for sym, pos in book.items():
            j = self.sym_idx[sym]
            if at_open and np.isfinite(self.O[i, j]):
                v += pos.qty * self.O[i, j]
                continue
            col = self.C[:i + 1 if not at_open else i, j]
            ok = col[np.isfinite(col)]
            v += pos.qty * (ok[-1] if len(ok) else pos.entry_price)
        return v

    def _resize_orders(self, g, kept, free, book, p, e, i, equity_now, edge_map, sells, buys, rank):
        """Book engine with ``resize_band``: target weights for kept + new names together
        (same sizing rule), new names bought, kept names traded only when their weight is
        off target by more than ``resize_band`` (share of equity); covers top-ups after
        the gate rises."""
        new = pd.DataFrame(columns=g.columns)
        if free > 0:
            cand = g[(g[p.rank_col] > p.threshold) & ~g["symbol"].isin(book)]
            if p.entry_rank is not None:
                cand = cand[cand["symbol"].map(rank) <= p.entry_rank]
            if p.abs_threshold is not None:
                cand = cand[cand[p.score_col] >= p.abs_threshold]
            if p.min_edge_multiple is not None:
                cand = cand[edge_ok(cand, p, edge_map, side=1)]
            new = cand.head(free)
        allsel = pd.concat([g[g["symbol"].isin(kept)], new])
        if allsel.empty:
            return
        if p.weighting == "inv_vol":
            w = inv_vol_weights(allsel[p.vol_col].to_numpy(dtype=float), p.top_k)
        elif p.weighting == "proba":
            sc = allsel[p.score_col].to_numpy(dtype=float)
            w = sc / sc.mean() / p.top_k
        else:
            w = np.full(len(allsel), 1 / p.top_k)
        if p.max_weight is not None or p.target_vol is not None:
            w = cap_and_target(w, allsel, p)
        w = w / max(1.0, w.sum())
        for (_, r), wi in zip(allsel.iterrows(), w):
            sym, tgt = r["symbol"], wi * e * equity_now
            if sym in book:
                col = self.C[:i + 1, self.sym_idx[sym]]
                cur = book[sym].qty * col[np.isfinite(col)][-1]
                if abs(tgt - cur) > p.resize_band * equity_now:
                    if tgt < cur:
                        sells[sym] = (1.0 - tgt / cur, "resize")
                    else:
                        buys.append((sym, tgt - cur, float(r[p.score_col]), e))
            else:
                buys.append((sym, tgt, float(r[p.score_col]), e))

    def _kept_vol(self, book, kept, g, p, i, equity_now) -> float:
        """sum(weight * vol) of the kept names (for the vol target of new entries)."""
        if p.target_vol is None or not kept or equity_now <= 0:
            return 0.0
        vol = g.set_index("symbol")[p.vol_col]
        tot = 0.0
        for sym in kept:
            v = vol.get(sym, np.nan)
            if np.isfinite(v):
                c = self.C[:i + 1, self.sym_idx[sym]]
                tot += book[sym].qty * c[np.isfinite(c)][-1] / equity_now * v
        return tot

    def _regime_ok(self, i: int, p: SimulationParams) -> bool:
        if p.regime_filter == "bench_sma200":
            v = self.market_ctx["bench_above_sma200"].iloc[i]
            return bool(v) if pd.notna(v) else False
        if p.regime_filter == "breadth_gt_50":
            v = self.market_ctx["breadth"].iloc[i]
            return bool(v > 0.5) if pd.notna(v) else False
        return True

    def _orders(self, g: pd.DataFrame, p: SimulationParams, tr: int, cash: np.ndarray,
                i: int, ts, n_open: int, exposure: float = 1.0,
                edge_map: dict | None = None) -> list[tuple]:
        """Pick candidates on one bar and reserve tranche cash for them.

        ``exposure`` (risk_on gate) scales the tranche budget; ``edge_map`` / ``edge_col``
        feed the cost-aware filter when ``min_edge_multiple`` is set.
        """
        g = g[np.isfinite(g[p.score_col])]
        if p.regime_filter == "high_vol_only":
            g = g[g["volatility_regime"] == "high"]
        elif p.regime_filter == "low_vol_only":
            g = g[g["volatility_regime"] == "low"]
        slots = max(0, p.max_positions - n_open)
        k = min(p.top_k, slots)
        if k == 0:
            return []
        cand = g[g[p.rank_col] > p.threshold]
        if p.abs_threshold is not None:
            cand = cand[cand[p.score_col] >= p.abs_threshold]
        if p.min_edge_multiple is not None:
            cand = cand[edge_ok(cand, p, edge_map, side=1)]
        longs = (cand
                 .sort_values([p.score_col, "symbol"], ascending=[False, True]).head(k))
        legs = [(longs, 1)]
        if p.side == "long_short":
            # market-neutral: shorts only alongside longs, same count -> equal dollars per leg
            if longs.empty:
                return []
            shorts = g[(g[p.rank_col] < 1 - p.threshold) & ~g["symbol"].isin(longs["symbol"])]
            if p.min_edge_multiple is not None:
                shorts = shorts[edge_ok(shorts, p, edge_map, side=-1)]
            shorts = shorts.sort_values([p.score_col, "symbol"], ascending=[True, True])
            n = min(len(longs), len(shorts))
            if n == 0:
                return []
            longs, shorts = longs.head(n), shorts.head(n)
            legs = [(longs, 1), (shorts, -1)]
        budget = max(0.0, float(cash[tr]))    # never size orders from a negative balance
        if exposure != 1.0:
            budget *= exposure
        leg_budget = budget / len(legs)
        orders = []
        for sel, side in legs:
            if sel.empty:
                continue
            if p.weighting == "proba":
                s = sel[p.score_col].to_numpy(dtype=float)
                s = s if side == 1 else (1 - s)
                w = s / s.mean() / p.top_k          # unfilled slots stay in cash
            elif p.weighting == "inv_vol":
                w = inv_vol_weights(sel[p.vol_col].to_numpy(dtype=float), p.top_k)
            else:
                w = np.full(len(sel), 1 / p.top_k)
            if p.max_weight is not None or p.target_vol is not None:
                w = cap_and_target(w, sel, p)
            w = w / max(1.0, w.sum())
            for (_, r), wi in zip(sel.iterrows(), w):
                alloc = leg_budget * wi
                orders.append((tr, r["symbol"], side, alloc, i, ts, float(r[p.score_col])))
        cash[tr] -= sum(o[3] for o in orders)
        return orders


# ============================================================================
# strategy levers: helpers
# ============================================================================
def _defensive_panel(d, times: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """(open, close) arrays of the defensive asset on the bar grid (ffill; open = prev close if absent)."""
    if isinstance(d, pd.Series):
        d = pd.DataFrame({"close": d})
    d = d.sort_index()
    close = d["close"].reindex(times.union(d.index)).ffill().reindex(times)
    if "open" in d:
        op = d["open"].reindex(times)
        op = op.fillna(close.shift(1))
    else:
        op = close.shift(1)
    return op.to_numpy(dtype=float), close.to_numpy(dtype=float)


def build_edge_map(train: pd.DataFrame, rank_col: str, return_col: str, n_bins: int = 10) -> dict:
    """Mean forward return per bin of a per-bar rank column, fitted on TRAINING rows only.

    Args:
        train: rows of the fitting period only (never validation / test). The score
            must be out-of-sample on these rows: v1's ``proba_*`` on train rows are
            in-sample (``in_sample = 1``) and would overstate the edge.
        rank_col: per-bar percentile in [0, 1] (e.g. ``proba_xgb_rank_pct``).
        return_col: forward return of the trade (e.g. ``growth_future_h - 1``).
        n_bins: equal-width bins on [0, 1] (10 = deciles of the cross-section).

    Returns:
        ``{"edges": [...n_bins + 1], "mean": [...n_bins]}`` (NaN for empty bins).
    """
    edges = np.linspace(0, 1, n_bins + 1)
    d = train[[rank_col, return_col]].dropna()
    b = np.clip(np.digitize(d[rank_col].to_numpy(), edges[1:-1], right=True), 0, n_bins - 1)
    mean = pd.Series(d[return_col].to_numpy()).groupby(b).mean().reindex(range(n_bins))
    return {"edges": edges.tolist(), "mean": mean.tolist()}


def expected_edge(rows: pd.DataFrame, p: SimulationParams, edge_map: dict | None) -> np.ndarray:
    """Expected return per row: ``p.edge_col`` if set, else ``edge_map`` on ``p.rank_col``."""
    if p.edge_col is not None:
        return rows[p.edge_col].to_numpy(dtype=float)
    if edge_map is None:
        raise ValueError("min_edge_multiple needs edge_col or inputs.edge_map")
    edges, mean = np.asarray(edge_map["edges"]), np.asarray(edge_map["mean"], dtype=float)
    b = np.clip(np.digitize(rows[p.rank_col].to_numpy(dtype=float), edges[1:-1], right=True),
                0, len(mean) - 1)
    return mean[b]


def edge_ok(rows: pd.DataFrame, p: SimulationParams, edge_map: dict | None, side: int) -> np.ndarray:
    """Cost-aware entry: side * expected return > min_edge_multiple * round-trip cost."""
    rt = 2 * (p.fee + p.slippage)
    e = side * expected_edge(rows, p, edge_map)
    return np.nan_to_num(e, nan=-np.inf) > p.min_edge_multiple * rt


def inv_vol_weights(vol: np.ndarray, top_k: int) -> np.ndarray:
    """Weights proportional to 1 / vol over the selected names, summing to n / top_k
    (unfilled slots stay in cash, as with equal weights). Non-finite or <= 0 vol -> 0."""
    inv = np.where(np.isfinite(vol) & (vol > 0), 1.0 / np.where(vol > 0, vol, 1.0), 0.0)
    if inv.sum() <= 0:
        return np.zeros(len(vol))
    return inv / inv.sum() * len(vol) / top_k


def cap_and_target(w: np.ndarray, sel: pd.DataFrame, p: SimulationParams,
                   kept_vol: float = 0.0) -> np.ndarray:
    """Per-position cap (excess stays in cash, not redistributed), then the vol target.

    Portfolio vol is estimated as ``sum(w * vol)`` (+ ``kept_vol`` of positions already
    held), i.e. assuming correlation 1 between names: an upper bound, so the target
    is met or undershot. Scale = min(1, room / estimate): never above 1x (no leverage).
    """
    w = np.asarray(w, dtype=float).copy()
    if p.max_weight is not None:
        w = np.minimum(w, p.max_weight)
    if p.target_vol is not None:
        vol = sel[p.vol_col].to_numpy(dtype=float)
        est = float(np.nansum(w * vol))
        room = max(0.0, p.target_vol - kept_vol)
        if est > 0:
            w = w * min(1.0, room / est)
    return w


def add_trade_costs(tl: pd.DataFrame, p: SimulationParams) -> pd.DataFrame:
    """Add ``gross_pnl`` (at mid prices) and ``costs`` (= gross_pnl - pnl: fees,
    slippage and borrow) to a trade log. Empty logs are returned unchanged."""
    if tl.empty:
        return tl
    s = np.where(tl["side"] == "long", 1.0, -1.0)
    qty = tl["alloc"] * (1 - p.fee) / tl["entry_price"]
    entry_mid = tl["entry_price"] / (1 + s * p.slippage)
    exit_mid = tl["exit_price"] / (1 - s * p.slippage)
    tl = tl.copy()
    tl["gross_pnl"] = s * qty * (exit_mid - entry_mid)
    tl["costs"] = tl["gross_pnl"] - tl["pnl"]
    return tl


def _years(eq: pd.Series) -> float:
    return max((eq.index[-1] - eq.index[0]).total_seconds() / (365.25 * 86400), 1e-9)


def worst_month(eq: pd.Series) -> float:
    """Lowest calendar-month return of an equity curve (first month vs the start value)."""
    eq = eq.dropna()
    if len(eq) < 2:
        return np.nan
    m = eq.resample("ME").last()
    prev = m.shift(1)
    prev.iloc[0] = eq.iloc[0]
    return float((m / prev - 1).min())


def benchmark_metrics(eq: pd.Series, bench: pd.Series, market: str) -> dict:
    """Annualised excess return (mean active return), tracking error and information ratio."""
    ppy = market_cfg(market)["periods_per_year"]
    b = bench.reindex(eq.index.union(bench.index)).ffill().reindex(eq.index)
    act = (eq.pct_change() - b.pct_change()).dropna()
    if len(act) < 2:
        return {"excess_return": np.nan, "tracking_error": np.nan, "information_ratio": np.nan}
    ex, te = act.mean() * ppy, act.std() * np.sqrt(ppy)
    return {"excess_return": float(ex), "tracking_error": float(te),
            "information_ratio": float(ex / te) if te > 0 else np.nan}


def extra_metrics(eq: pd.Series, market: str, trades: pd.DataFrame | None = None,
                  gross_exposure: np.ndarray | None = None, benchmark: pd.Series | None = None,
                  other_trades: pd.DataFrame | None = None) -> dict:
    """Turnover, holding time, exposure, costs vs gross profit, worst month, active metrics.

    * ``traded_value``: buys (alloc) + sells (proceeds) of every trade, plus
      ``other_trades["value"]`` (e.g. defensive-asset trades).
    * ``turnover``: one-way annual turnover = traded_value / 2 / mean equity / years.
    * ``avg_holding_bars`` / ``avg_holding_days``: mean ``bars_held`` per trade row.
    * ``exposure_time``: share of bars with gross position value > 0;
      ``exposure_capital``: mean gross position value / equity.
    * ``costs_pct_gross_profit``: costs paid / gross profit (NaN when gross profit <= 0).
    """
    out = {}
    eq = eq.dropna()
    years = _years(eq) if len(eq) else np.nan
    has = trades is not None and not trades.empty
    traded = 0.0
    costs, gross = 0.0, 0.0
    if has:
        traded += float(trades["alloc"].sum() + (trades["alloc"] + trades["pnl"]).sum())
        if "costs" in trades:
            costs += float(trades["costs"].sum())
            gross += float(trades["gross_pnl"].sum())
    if other_trades is not None and not other_trades.empty:
        traded += float(other_trades["value"].sum())
        costs += float(other_trades["costs"].sum())
    mean_eq = float(eq.mean()) if len(eq) else np.nan
    out["traded_value"] = traded
    out["turnover"] = traded / 2 / mean_eq / years if len(eq) > 1 and mean_eq > 0 else np.nan
    out["avg_holding_bars"] = float(trades["bars_held"].mean()) if has else np.nan
    out["avg_holding_days"] = out["avg_holding_bars"] / BARS_PER_DAY[market] if has else np.nan
    if gross_exposure is not None and len(eq):
        g = np.asarray(gross_exposure, dtype=float)[-len(eq):]
        out["exposure_time"] = float(np.mean(g > 0))
        out["exposure_capital"] = float(np.mean(np.where(eq.to_numpy() > 0, g / eq.to_numpy(), 0.0)))
    out["costs_paid"] = costs
    out["gross_profit"] = gross
    out["costs_pct_gross_profit"] = costs / gross if gross > 0 else np.nan
    out["worst_month"] = worst_month(eq)
    if benchmark is not None:
        out.update(benchmark_metrics(eq, benchmark, market))
    return out


# ============================================================================
# metrics and benchmarks
# ============================================================================
def compute_metrics(eq: pd.Series, market: str, trades: pd.DataFrame | None = None,
                    in_market: np.ndarray | None = None, rf_annual: float = 0.0) -> dict:
    """Return / risk metrics of an equity curve (per-bar)."""
    ppy = market_cfg(market)["periods_per_year"]
    eq = eq.dropna()
    ret = eq.pct_change().dropna()
    years = max((eq.index[-1] - eq.index[0]).total_seconds() / (365.25 * 86400), 1e-9)
    total = eq.iloc[-1] / eq.iloc[0] - 1
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1 if eq.iloc[-1] > 0 else -1.0
    vol = ret.std() * np.sqrt(ppy)
    excess = ret - rf_annual / ppy
    sharpe = excess.mean() / ret.std() * np.sqrt(ppy) if ret.std() > 0 else np.nan
    dd = eq / eq.cummax() - 1
    mdd = dd.min()
    n_days = max(1.0, years * 365.25)
    out = {"total_return": total, "cagr": cagr, "ann_vol": vol, "sharpe": sharpe,
           "max_drawdown": mdd, "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
           "final_equity": eq.iloc[-1]}
    if trades is not None:
        n = len(trades)
        out.update({"trades": n, "win_rate": float((trades["pnl"] > 0).mean()) if n else np.nan,
                    "avg_trades_per_day": n / n_days})
    if in_market is not None:
        out["time_in_market"] = float(np.mean(in_market))
    return out


def benchmarks(df: pd.DataFrame, market: str, sim: Simulator, capital: float) -> dict[str, pd.Series]:
    """Buy-and-hold benchmarks on the simulator's bar grid, same start capital, one entry fee."""
    c = config.COSTS[market]
    times = sim.times
    out = {}
    entry_cost = 1 - c["fee"] - c["slippage"]
    if market == "crypto":
        j = sim.sym_idx[config.BTC_SYMBOL]
        px = pd.Series(sim.C[:, j], index=times).ffill()
        out["buy_hold_btc"] = capital * entry_cost * px / sim.O[1, j]
    else:
        import duckdb
        with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
            spy = con.execute("SELECT date, open, close FROM indexes_daily WHERE symbol='SPY' ORDER BY date").df()
        spy.index = pd.to_datetime(spy["date"])
        px = spy["close"].reindex(times).ffill()
        out["buy_hold_spy_total_return"] = capital * entry_cost * px / spy["open"].reindex(times).iloc[1]
    # equal weight of the symbols tradable at the start, bought at the second bar's open
    C = pd.DataFrame(sim.C, index=times, columns=sim.symbols).ffill()
    start_open = pd.Series(sim.O[1], index=sim.symbols)
    ok = start_open.notna() & C.iloc[-1].notna()
    units = capital * entry_cost / ok.sum() / start_open[ok]
    out["equal_weight_buy_hold"] = (C.loc[:, ok] * units).sum(axis=1)
    out["equal_weight_buy_hold"].iloc[0] = capital
    out["cash"] = pd.Series(capital, index=times)
    for k in out:
        out[k].iloc[0] = capital
    return out


def default_params(market: str, score_model: str) -> SimulationParams:
    """Base configuration (strategy a) for a market, before validation sweeps."""
    c, m = config.COSTS[market], config.MARKETS[market]
    return SimulationParams(
        score_col=f"proba_{score_model}", rank_col=f"proba_{score_model}_rank_pct",
        threshold=0.8, top_k=3 if market == "crypto" else 5,
        fee=c["fee"], slippage=c["slippage"], borrow_per_bar=c["borrow_per_bar"],
        max_positions=100, weighting="proba", rebalance_every_bars=m["horizon_bars"],
        hold_bars=m["horizon_bars"], side="long")


def replace(p: SimulationParams, **kw) -> SimulationParams:
    """Copy of params with some fields changed."""
    return dataclasses.replace(p, **kw)


# ============================================================================
# driver: validation sweeps -> frozen test run
# ============================================================================
SWEEPS = {
    "crypto": {"threshold": [0.5, 0.7, 0.8, 0.9], "top_k": [1, 3, 5, 10],
               "rebalance_every_bars": [6, 12, 24], "weighting": ["equal", "proba"],
               "abs_threshold": [None, 0.50, 0.52, 0.54, 0.56, 0.58],
               "stop_loss": [None, 0.03, 0.05, 0.10], "take_profit": [None, 0.03, 0.05, 0.10],
               "short_stop": [None, 0.05, 0.10]},
    "us_stocks": {"threshold": [0.5, 0.7, 0.8, 0.9], "top_k": [3, 5, 10, 20],
                  "rebalance_every_bars": [1, 5], "weighting": ["equal", "proba"],
                  "abs_threshold": [None, 0.52, 0.54, 0.56, 0.58, 0.60],
                  "stop_loss": [None, 0.03, 0.05, 0.10], "take_profit": [None, 0.03, 0.05, 0.10],
                  "short_stop": [None, 0.05, 0.10]},
}
REGIMES = ["bench_sma200", "breadth_gt_50", "high_vol_only", "low_vol_only"]


def choose_score_model_validation(df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Former rule (kept for reference): top-10% per-bar precision on VALIDATION.

    Replaced by ``src.walk_forward.choose_score_model`` (mean AUC over walk-forward
    folds that end before the test period), which is less dependent on one window.
    """
    val = df[(df["split"] == "validation") & df["growth_future_h"].notna()]
    rows = []
    for m in ("dt", "rf", "lr", "xgb"):
        r = val.groupby("ts")[f"proba_{m}"].rank(pct=True, method="first")
        y = val["is_positive_growth_future"].astype(float)
        rows.append({"model": m, "precision_top10pct_per_bar": y[r > 0.9].mean(),
                     "precision_top20pct_per_bar": y[r > 0.8].mean(), "base_rate": y.mean()})
    t = pd.DataFrame(rows).sort_values(["precision_top10pct_per_bar", "model"], ascending=[False, True])
    return t.iloc[0]["model"], t


# Selection rule (validation only). A configuration is eligible only with at least
# config.MIN_TRADES[market] trades on validation; eligible ones are ranked by
# Sharpe rounded to SHARPE_DECIMALS, and on a tie the simpler configuration wins
# (the earlier value of a sweep list, or the earlier strategy in STRATEGY_ORDER).
SHARPE_DECIMALS = 2
STRATEGY_ORDER = ["a_long_topk", "e_max_1_positions", "e_max_3_positions", "e_max_5_positions",
                  "d_regime", "b_stops", "c_long_short"]       # simplest first


def _key(m: dict, min_trades: int) -> tuple:
    """Sort key: (eligible, rounded Sharpe). Higher is better; ties keep the simpler config."""
    s = m["sharpe"]
    ok = m.get("trades", 0) >= min_trades and np.isfinite(s)
    return (ok, round(float(s), SHARPE_DECIMALS) if ok else -np.inf)


# run_all writes the v1 result files; their schema is pinned to the v1 fields so a
# re-run stays byte-compatible with the stored results (the lever fields / metrics
# added later are available from Simulator.run but are not written here).
V1_PARAM_FIELDS = ("initial_capital", "score_col", "rank_col", "threshold", "abs_threshold", "top_k",
                   "fee", "slippage", "borrow_per_bar", "stop_loss", "take_profit", "short_stop",
                   "max_positions", "weighting", "rebalance_every_bars", "hold_bars", "side",
                   "regime_filter")
V1_METRIC_KEYS = ("total_return", "cagr", "ann_vol", "sharpe", "max_drawdown", "calmar",
                  "final_equity", "trades", "win_rate", "avg_trades_per_day", "time_in_market")
V1_TRADE_COLS = ("symbol", "side", "signal_ts", "entry_ts", "exit_ts", "entry_price", "exit_price",
                 "alloc", "pnl", "return", "bars_held", "reason", "score")


def _v1_params(p: SimulationParams) -> dict:
    d = dataclasses.asdict(p)
    return {k: d[k] for k in V1_PARAM_FIELDS}


def _v1_metrics(m: dict) -> dict:
    return {k: v for k, v in m.items() if k in V1_METRIC_KEYS}


def run_all(market: str, verbose: bool = True) -> dict:
    """Vector sims, validation sweeps, frozen test runs, benchmarks; saves CSV / parquet."""
    import json
    import time

    t_start = time.time()
    out_dir = config.DATA_DIR / "results" / market
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_predictions(market)
    for m in ("dt", "lr"):
        df[f"proba_{m}_rank_pct"] = df.groupby("ts")[f"proba_{m}"].rank(pct=True, method="first")
    meta = json.load(open(config.DATA_DIR / "models" / market / "meta.json"))
    pred_cols = meta["pred_cols"]

    # 1) vector sims
    top_k = 3 if market == "crypto" else 5
    parts = [vector_sims(df, market, pred_cols, s, top_k, return_rows=True)
             for s in ("validation", "test")]
    vec = pd.concat([p[0] for p in parts], ignore_index=True)
    vec.to_csv(out_dir / "vector_sims.csv", index=False)
    sim_rows = pd.concat([p[1] for p in parts], ignore_index=True)
    sim_rows.to_parquet(out_dir / "vector_sims_rows.parquet", index=False, compression="zstd")

    # 2) exact sims: sweeps on validation
    # score model: best mean walk-forward AUC over folds ending before the test period
    from src import walk_forward
    model, model_table = walk_forward.choose_score_model(market)
    model_table.to_csv(out_dir / "score_model_choice.csv", index=False)
    sims = {s: Simulator(df, market, s) for s in ("validation", "test")}
    sw = SWEEPS[market]
    log = []

    def evaluate(name, p, split="validation"):
        r = sims[split].run(p)
        row = {"strategy": name, "split": split, **_v1_params(p), **_v1_metrics(r["metrics"])}
        log.append(row)
        return r

    min_trades = config.MIN_TRADES[market]

    def sweep(name, base, param, values):
        """Try each value (simplest first); keep the base if no value is eligible."""
        best_p, best_k = base, (False, -np.inf)
        for v in values:
            p = replace(base, **{param: v})
            k = _key(evaluate(f"{name}:sweep_{param}", p)["metrics"], min_trades)
            if k[0] and k > best_k:          # strict: ties keep the earlier (simpler) value
                best_p, best_k = p, k
        return best_p

    base = default_params(market, model)
    pa = base
    for param in ("threshold", "abs_threshold", "top_k", "rebalance_every_bars", "weighting"):
        pa = sweep("a_long_topk", pa, param, sw[param])
    pb = sweep("b_stops", pa, "stop_loss", sw["stop_loss"])
    pb = sweep("b_stops", pb, "take_profit", sw["take_profit"])
    pc = sweep("c_long_short", replace(pa, side="long_short"), "short_stop", sw["short_stop"])
    pd_ = sweep("d_regime", pa, "regime_filter", REGIMES)
    finals = {"a_long_topk": pa, "b_stops": pb, "c_long_short": pc, "d_regime": pd_}
    for k in (1, 3, 5):
        finals[f"e_max_{k}_positions"] = replace(pa, max_positions=k, top_k=k)
    pd.DataFrame(log).to_csv(out_dir / "strategy_sweeps_validation.csv", index=False)

    # 3) frozen finals on validation and test (+ benchmarks)
    rows, curves, trade_logs = [], {}, []
    for split, sim in sims.items():
        for name, p in finals.items():
            r = sim.run(p)
            rows.append({"strategy": name, "split": split, "kind": "strategy", **_v1_metrics(r["metrics"])})
            curves[(split, name)] = r["equity"]
            if not r["trades"].empty:
                trade_logs.append(r["trades"][list(V1_TRADE_COLS)].assign(strategy=name, split=split))
        for name, eq in benchmarks(df, market, sim, base.initial_capital).items():
            rows.append({"strategy": name, "split": split, "kind": "benchmark",
                         **compute_metrics(eq, market, rf_annual=sim.rf_annual)})
            curves[(split, name)] = eq
    metrics = pd.DataFrame(rows)
    val = metrics[(metrics["split"] == "validation") & (metrics["kind"] == "strategy")]
    keys = {r["strategy"]: _key(r, min_trades) for _, r in val.iterrows()}
    order = sorted(keys, key=lambda k: STRATEGY_ORDER.index(k) if k in STRATEGY_ORDER else 99)
    val_best = order[0]
    for name in order:                     # strict >: on a tie the simpler strategy stays
        if keys[name] > keys[val_best]:
            val_best = name
    metrics["eligible_on_validation"] = metrics["strategy"].map(lambda k: keys.get(k, (None,))[0])
    metrics["best_on_validation"] = metrics["strategy"] == val_best
    metrics.to_csv(out_dir / "strategy_metrics.csv", index=False)
    eq_df = pd.concat({f"{s}|{n}": v for (s, n), v in curves.items()}, axis=1)
    eq_df.columns = [str(c) for c in eq_df.columns]
    eq_df.to_parquet(out_dir / "equity_curves.parquet")
    trades = pd.concat(trade_logs, ignore_index=True) if trade_logs else pd.DataFrame()
    trades.to_parquet(out_dir / "trades.parquet", index=False)
    with open(out_dir / "frozen_params.json", "w") as fh:
        json.dump({"score_model": model, "best_on_validation": val_best,
                   "selection_rule": {"min_trades": min_trades, "metric": "sharpe",
                                      "sharpe_decimals": SHARPE_DECIMALS,
                                      "tie_break": "simpler configuration"},
                   **{k: _v1_params(v) for k, v in finals.items()}}, fh, indent=1, default=str)
    if verbose:
        print(f"{market}: score model {model}, best on validation {val_best}, "
              f"{time.time() - t_start:.0f}s")
    return {"metrics": metrics, "vector": vec, "finals": finals, "model": model}


if __name__ == "__main__":
    import sys

    res = run_all(sys.argv[1] if len(sys.argv) > 1 else "us_stocks")
    cols = ["strategy", "split", "total_return", "cagr", "sharpe", "max_drawdown", "trades",
            "win_rate", "time_in_market", "eligible_on_validation", "best_on_validation"]
    pd.set_option("display.width", 200)
    print(res["metrics"][cols].round(3).to_string())
