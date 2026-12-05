"""Strategy v2: regime-based core + satellite (both markets), an addition to v1.

Rules, candidate values and the protocol are pre-registered in ``config_v2.yaml``.

Pieces
------
* Bar grid: daily. US stocks: trading days (adjusted OHLC from ``stocks_daily``);
  crypto: UTC days built from the hourly klines (open at 00:00, close at the next
  00:00), market key ``crypto_daily`` (365 periods per year).
* Regime of the market proxy M (``src.regime``), decided at the close of t,
  traded at the open of t+1 by the combiner (``src.portfolio``).
* Core: buy and hold M. Satellite: book engine of ``src.simulate`` (top N by
  score, exit beyond ``exit_rank``, inverse-volatility weights with a cap,
  re-weighting band, cost-aware entry). Cash earns 0.
* Satellite signals: ``momentum`` or ``ml`` (relative target
  ``is_outperform_future`` scored out of sample by an expanding-window
  walk-forward on the development period, embargo = target horizon, and one
  final model trained on all pre-test rows for the test period and live use).

Steps (``python -m src.strategy_v2 <market> <step>``)
-----------------------------------------------------
``ml``     walk-forward scores + final model           -> data/results/<m>/v2_ml_*.{csv,parquet}
``grid``   development grid (pre-registered values)    -> v2_grid_dev.csv
``freeze`` choose the robust cell, write config_v2.yaml (frozen + timestamp)
``test``   the single test run + comparators + stress  -> v2_test_*.csv (refuses a 2nd run)
``report`` dev / test tables and curves for the notebook (re-reads saved files)
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import config
from src import regime as rg
from src.portfolio import combine_sleeves
from src.simulate import SimInputs, SimulationParams, Simulator, build_edge_map, market_cfg
from src.train import add_relative_target

CONFIG_PATH = config.PROJECT_DIR / "config_v2.yaml" if hasattr(config, "PROJECT_DIR") else \
    Path(__file__).resolve().parents[1] / "config_v2.yaml"
SEED = 42


def load_cfg() -> dict:
    with open(CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


def res_dir(market: str) -> Path:
    d = config.DATA_DIR / "results" / market
    d.mkdir(parents=True, exist_ok=True)
    return d


def bar_key(market: str) -> str:
    """Market key of the daily bar grid used by the simulator / metrics."""
    return "crypto_daily" if market == "crypto" else "us_stocks"


# ============================================================================ data
def daily_panel(market: str) -> pd.DataFrame:
    """Daily OHLC per symbol (long: symbol, ts, open, high, low, close)."""
    import duckdb
    with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
        if market == "us_stocks":
            d = con.execute("SELECT symbol, date AS ts, open, high, low, close FROM stocks_daily "
                            "ORDER BY symbol, date").df()
            d["ts"] = pd.to_datetime(d["ts"])
            return d
        h = con.execute("SELECT symbol, open_time AS ts, open, high, low, close FROM klines "
                        "ORDER BY symbol, open_time").df()
    parts = []
    for s, g in h.groupby("symbol"):
        dd = rg.daily_from_hourly(g)
        dd["symbol"] = s
        parts.append(dd.rename_axis("ts").reset_index())
    return pd.concat(parts, ignore_index=True)[["symbol", "ts", "open", "high", "low", "close"]]


def add_signal_inputs(panel: pd.DataFrame, cfg_m: dict) -> pd.DataFrame:
    """Momentum score and realised volatility per symbol (data up to each bar's close)."""
    sat = cfg_m["satellite"]
    p = panel.sort_values(["symbol", "ts"]).copy()
    g = p.groupby("symbol")["close"]
    lb, skip = sat["momentum"]["lookback"], sat["momentum"]["skip"]
    p["momentum"] = g.shift(skip) / g.shift(lb + skip) - 1 if skip else g.shift(0) / g.shift(lb) - 1
    ret = g.pct_change()
    p["vol"] = ret.groupby(p["symbol"]).transform(
        lambda r: r.rolling(sat["vol_window"], min_periods=sat["vol_window"]).std())
    return p


def proxy(market: str) -> pd.DataFrame:
    """Daily open / close of M."""
    return rg.market_proxy(market)


def fedfunds_daily(index: pd.DatetimeIndex) -> pd.Series:
    """Fed funds rate (percent) as known on each date (monthly series, 2-month lag as in v1)."""
    import duckdb
    with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
        m = con.execute("SELECT date, value FROM macro WHERE series='FEDFUNDS' ORDER BY date").df()
    s = pd.Series(m["value"].to_numpy(), index=pd.to_datetime(m["date"]))
    s.index = s.index + pd.DateOffset(months=config.MONTHLY_AVAILABILITY_LAG_MONTHS)
    u = pd.DatetimeIndex(index.unique())
    m = s.reindex(u.union(s.index)).ffill().reindex(u)
    return pd.Series(m.reindex(index).to_numpy(), index=index)


def rf_annual(market: str, index: pd.DatetimeIndex) -> float:
    """Risk-free rate for Sharpe: 0 for crypto, mean Fed funds over the window for stocks."""
    if market != "us_stocks":
        return 0.0
    return float(fedfunds_daily(index).mean() / 100)


# ============================================================================ ML signal
def _ml_frame(market: str, horizon: int) -> tuple[pd.DataFrame, list[str]]:
    """Daily feature rows (v1 features, encoded like the v1 training matrix) + relative target.

    Crypto uses the 23:00 UTC hourly row of each day (its close = the daily close).
    The target columns never enter the feature list (``src.train.future_looking``).
    """
    from src.train import future_looking
    from src.transform import feature_spec
    meta = json.load(open(config.DATA_DIR / "models" / market / "meta.json"))
    feats = meta["features"]
    spec = feature_spec(market)
    path = config.MARKETS[market]["features_path"]
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(path).schema.names)
    cols = ["symbol", "ts", "close"] + [c for c in feats if c in have] + \
        [c for c in spec["categorical"] if c in have and c not in feats]
    cols = list(dict.fromkeys(cols))
    filters = [("hour", "==", 23)] if market == "crypto" else None
    df = pd.read_parquet(path, columns=cols, filters=filters)
    if market == "crypto":
        df["ts"] = df["ts"].dt.floor("D")
    df = df.sort_values(["symbol", "ts"]).reset_index(drop=True)
    num = [c for c in feats if c in df.columns]
    X = df[num].replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    dummies = pd.get_dummies(df[spec["categorical"]].astype(str), prefix=spec["categorical"],
                             dtype="int8")
    X = pd.concat([X, dummies], axis=1).reindex(columns=feats, fill_value=0).astype("float32")
    assert not future_looking(feats), "future-looking columns among the features"
    base = add_relative_target(df[["symbol", "ts", "close"]], [horizon])
    out = pd.concat([base.reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    return out, feats


def _make_model(market: str, name: str):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier
    chosen = json.load(open(config.DATA_DIR / "models" / market / "meta.json"))["chosen"][name]
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, **chosen))
    return XGBClassifier(tree_method="hist", random_state=SEED, n_jobs=-1, **chosen)


def _folds(dates: np.ndarray, first_oos: str, end: pd.Timestamp, freq: str) -> list[tuple]:
    step = {"yearly": "YS", "quarterly": "QS"}[freq]
    starts = pd.date_range(pd.Timestamp(first_oos), end, freq=step)
    if len(starts) == 0 or starts[0] > pd.Timestamp(first_oos):
        starts = starts.insert(0, pd.Timestamp(first_oos))
    bounds = list(starts) + [end]
    return [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if a < b]


def _train_mask(df: pd.DataFrame, dpos: pd.Series, start: pd.Timestamp, all_dates: np.ndarray,
                embargo: int, row_step: int, ycol: str) -> np.ndarray:
    """Training rows: target known before ``start`` (date position + embargo < start's)."""
    s_pos = int(np.searchsorted(all_dates, np.datetime64(start)))
    m = (dpos + embargo < s_pos) & df[ycol].notna()
    if row_step > 1:
        m &= (dpos % row_step == 0)
    return m.to_numpy()


def _lift(d: pd.DataFrame, col: str, ycol: str) -> tuple[float, float]:
    r = d.groupby("ts")[col].rank(pct=True, method="first")
    y = d[ycol].astype(float)
    prec = float(y[r > 0.9].mean())
    return prec, prec - float(y.mean())


def run_ml(market: str, verbose: bool = True) -> pd.DataFrame:
    """Walk-forward out-of-sample scores on the development period + final models.

    Writes ``v2_ml_folds.csv`` (AUC and top-decile lift per fold and model),
    ``v2_ml_scores.parquet`` (symbol, ts, proba_lr, proba_xgb: out-of-sample
    before the test start, final model from it) and ``data/models/<m>/v2_<model>.joblib``.
    """
    import joblib
    from sklearn.metrics import roc_auc_score
    cfg = load_cfg()["markets"][market]
    ml = cfg["satellite"]["ml"]
    h = ml["horizon"]
    ycol, gcol = f"is_outperform_future_{h}b", f"growth_future_{h}b"
    t0 = time.time()
    df, feats = _ml_frame(market, h)
    all_dates = np.sort(df["ts"].unique())
    dpos = pd.Series(np.searchsorted(all_dates, df["ts"].to_numpy()), index=df.index)
    test_start = pd.Timestamp(cfg["test_start"])
    folds = _folds(all_dates, ml["first_oos"], test_start, ml["retrain"])
    X = df[feats].to_numpy(dtype=np.float32)
    rows, scores = [], {m: np.full(len(df), np.nan) for m in ml["models"]}
    for a, b in folds:
        tr = _train_mask(df, dpos, a, all_dates, ml["embargo"], ml["train_row_step"], ycol)
        te = ((df["ts"] >= a) & (df["ts"] < b)).to_numpy()
        if tr.sum() < 1000 or te.sum() == 0:
            continue
        y = df.loc[tr, ycol].astype(int).to_numpy()
        for name in ml["models"]:
            mdl = _make_model(market, name)
            mdl.fit(X[tr], y)
            scores[name][te] = mdl.predict_proba(X[te])[:, 1]
            ev = te & df[ycol].notna().to_numpy() & (dpos.to_numpy() + h < np.searchsorted(all_dates, np.datetime64(test_start)))
            d = df.loc[ev, ["ts", ycol]].assign(score=scores[name][ev])
            auc = roc_auc_score(d[ycol].astype(int), d["score"]) if d[ycol].nunique() > 1 else np.nan
            prec, lift = _lift(d, "score", ycol)
            rows.append({"fold_start": a, "fold_end": b, "model": name, "train_rows": int(tr.sum()),
                         "eval_rows": int(ev.sum()), "auc": auc, "precision_top10": prec,
                         "lift_top10": lift})
        if verbose:
            print(f"  fold {a.date()}..{b.date()} train {int(tr.sum())} rows "
                  f"({time.time() - t0:.0f}s)", flush=True)
    # final models: all rows whose target ends before the test start
    tr = _train_mask(df, dpos, test_start, all_dates, ml["embargo"], ml["train_row_step"], ycol)
    te = (df["ts"] >= test_start).to_numpy()
    y = df.loc[tr, ycol].astype(int).to_numpy()
    mdir = config.DATA_DIR / "models" / market
    for name in ml["models"]:
        mdl = _make_model(market, name)
        mdl.fit(X[tr], y)
        if te.any():
            scores[name][te] = mdl.predict_proba(X[te])[:, 1]
        joblib.dump(mdl, mdir / f"v2_{name}.joblib")
    folds_df = pd.DataFrame(rows)
    folds_df.to_csv(res_dir(market) / "v2_ml_folds.csv", index=False)
    out = df[["symbol", "ts", ycol, gcol]].copy()
    for name in ml["models"]:
        out[f"proba_{name}"] = scores[name].astype("float32")
    out.to_parquet(res_dir(market) / "v2_ml_scores.parquet", index=False)
    with open(mdir / "v2_meta.json", "w") as fh:
        json.dump({"features": feats, "target": ycol, "horizon": h,
                   "final_train_rows": int(tr.sum()), "final_train_end_before": str(test_start.date()),
                   "models": ml["models"], "trained_at": datetime.now(timezone.utc).isoformat()},
                  fh, indent=1)
    if verbose:
        print(folds_df.groupby("model")[["auc", "lift_top10"]].mean().round(4).to_string(),
              f"\n{market}: ml walk-forward done in {time.time() - t0:.0f}s", flush=True)
    return folds_df


def choose_ml_model(market: str) -> tuple[str, pd.DataFrame]:
    """Pre-registered rule: the model with the higher mean dev-fold AUC."""
    f = pd.read_csv(res_dir(market) / "v2_ml_folds.csv")
    t = f.groupby("model").agg(mean_auc=("auc", "mean"), mean_lift_top10=("lift_top10", "mean"),
                               folds=("auc", "size")).reset_index()
    t = t.sort_values(["mean_auc", "model"], ascending=[False, True]).reset_index(drop=True)
    return str(t.iloc[0]["model"]), t


# ============================================================================ satellite
class Data:
    """Everything a market's v2 runs need, loaded once."""

    def __init__(self, market: str):
        self.market = market
        self.cfg = load_cfg()["markets"][market]
        self.key = bar_key(market)
        c = config.COSTS[market]
        self.fee, self.slip = c["fee"], c["slippage"]
        self.M = proxy(market)
        self.dev_start = pd.Timestamp(self.cfg["dev_start"])
        self.test_start = pd.Timestamp(self.cfg["test_start"])
        panel = add_signal_inputs(daily_panel(market), self.cfg)
        h = self.cfg["satellite"]["ml"]["horizon"]
        panel = add_relative_target(panel, [h])
        gcol = f"growth_future_{h}b"
        panel["excess_future"] = panel[gcol] - panel.groupby("ts")[gcol].transform("median")
        sc_path = res_dir(market) / "v2_ml_scores.parquet"
        if sc_path.exists():
            sc = pd.read_parquet(sc_path).drop(columns=[c for c in pd.read_parquet(sc_path).columns
                                                        if "future" in c])
            panel = panel.merge(sc, on=["symbol", "ts"], how="left")
        if market == "us_stocks":
            panel["fedfunds"] = fedfunds_daily(pd.DatetimeIndex(panel["ts"])).to_numpy()
        panel["volatility_regime"] = "mid"
        self.panel = panel
        self.h = h
        self._sleeves: dict = {}
        self._regimes: dict = {}

    # windows -------------------------------------------------------------
    def window(self, split: str) -> tuple[pd.Timestamp, pd.Timestamp]:
        if split == "dev":
            return self.dev_start, self.test_start - pd.Timedelta(days=1)
        fz = (load_cfg().get("frozen") or {}).get(self.market) or {}
        end = pd.Timestamp(fz["test_end"]) if fz.get("test_end") else self.panel["ts"].max()
        return self.test_start, end

    def score_col(self, signal: str) -> str:
        if signal == "momentum":
            return "momentum"
        fz = (load_cfg().get("frozen") or {}).get(self.market) or {}
        model = fz.get("ml_model") or choose_ml_model(self.market)[0]
        return f"proba_{model}"

    def edge_map(self, signal: str) -> dict:
        """Score-rank decile -> mean future excess return (vs the cross-sectional median),
        fitted on development rows whose target ends before the test start; ML uses
        only out-of-sample walk-forward scores."""
        col = self.score_col(signal)
        d = self.panel[["symbol", "ts", col, "excess_future"]].dropna()
        dates = np.sort(self.panel["ts"].unique())
        cut = dates[max(0, np.searchsorted(dates, np.datetime64(self.test_start)) - self.h - 1)]
        lo = self.dev_start if signal == "momentum" else pd.Timestamp(self.cfg["satellite"]["ml"]["first_oos"])
        d = d[(d["ts"] >= lo) & (d["ts"] <= cut)].copy()
        d["rank"] = d.groupby("ts")[col].rank(pct=True, method="first")
        em = build_edge_map(d, "rank", "excess_future", n_bins=10)
        em.update({"signal": signal, "score_col": col, "fit_start": str(lo.date()),
                   "fit_end": str(pd.Timestamp(cut).date()), "rows": int(len(d))})
        return em

    # satellite ---------------------------------------------------------------
    def sat_params(self, signal: str, n: int, cost_mult: float = 1.0) -> SimulationParams:
        s = self.cfg["satellite"]
        return SimulationParams(
            initial_capital=10_000.0, score_col=self.score_col(signal), rank_col="score_rank",
            threshold=0.0, top_k=n, max_positions=n, fee=self.fee * cost_mult,
            slippage=self.slip * cost_mult, borrow_per_bar=0.0, weighting="inv_vol",
            rebalance_every_bars=s["rebalance_every_bars"], hold_bars=s["rebalance_every_bars"],
            side="long", engine="book", exit_rank=s["exit_rank"], vol_col="vol",
            max_weight=s["max_weight"], resize_band=s["resize_band"], entry_rank=n,
            # cost-stress runs keep the entry threshold at the BASE round-trip cost
            min_edge_multiple=s["min_edge_multiple"] / cost_mult)

    def sat_frame(self, split: str, signal: str, delay: int = 0) -> pd.DataFrame:
        a, b = self.window(split)
        col = self.score_col(signal)
        cols = ["symbol", "ts", "open", "high", "low", "close", "vol", col, "volatility_regime"]
        if self.market == "us_stocks":
            cols.append("fedfunds")
        d = self.panel[cols].copy()
        if delay:                               # act one bar late on the same information
            g = d.groupby("symbol")
            d[col] = g[col].shift(delay)
            d["vol"] = g["vol"].shift(delay)
        d = d[(d["ts"] >= a) & (d["ts"] <= b)]
        d["score_rank"] = d.groupby("ts")[col].rank(pct=True, method="first")
        d["split"] = split
        return d

    def sleeve(self, split: str, signal: str, n: int, cost_mult: float = 1.0, delay: int = 0) -> dict:
        k = (split, signal, n, cost_mult, delay)
        if k not in self._sleeves:
            df = self.sat_frame(split, signal, delay)
            sim = Simulator(df, self.key, split, tail_bars=0)
            r = sim.run(self.sat_params(signal, n, cost_mult), SimInputs(edge_map=self.edge_map(signal)))
            r["times"] = sim.times
            r["monthly_turnover"] = satellite_monthly_turnover(r)
            self._sleeves[k] = r
        return self._sleeves[k]

    # regime ------------------------------------------------------------------
    def regime(self, sma_i: int, q: float) -> pd.DataFrame:
        k = (sma_i, q)
        if k not in self._regimes:
            sh, lo, unit = self.cfg["regime_grid"]["sma"][sma_i]
            self._regimes[k] = rg.regime_series(
                self.M["close"], sma_short=sh, sma_long=lo, sma_unit=unit,
                frequency=self.cfg["decision_frequency"], vol_window=self.cfg["vol_window"],
                vol_pct_window=self.cfg["vol_pct_window"], high_vol_q=q, confirm=self.cfg["confirm"])
        return self._regimes[k]

    # combined ------------------------------------------------------------------
    def combine(self, split: str, sat: dict | None, labels: pd.Series | None, alloc: dict | None,
                weights: dict | None = None, cost_mult: float = 1.0, delay: int = 0) -> dict:
        a, b = self.window(split)
        idx = self.M.index[(self.M.index >= a) & (self.M.index <= b)]
        sleeves, opens, internal = {"core": self.M["close"]}, {"core": self.M["open"]}, {}
        if sat is not None:
            idx = idx.intersection(sat["times"])
            sleeves["sat"] = sat["equity"]
            opens["sat"] = sat["equity_open"]
            internal["sat"] = {"fills": sat["fills"],
                               "exposure": sat["gross_exposure"] / sat["equity"]}
        core_cfg = self.cfg["core"]
        return combine_sleeves(
            sleeves, weights=weights, regime=labels if weights is None else None,
            allocation=alloc if weights is None else None,
            check_every_bars=core_cfg["check_every_bars"], drift_band=core_cfg["drift_band"],
            cost_rate=(self.fee + self.slip) * cost_mult, charge_initial=("core",),
            index=idx, execution="next_open", opens=opens, delay_bars=delay, internal=internal,
            market=self.key, benchmark=self.M["close"], rf_annual=rf_annual(self.market, idx))

    def run_cell(self, split: str, sma_i: int, q: float, version: str, signal: str, n: int,
                 cost_mult: float = 1.0, delay: int = 0) -> dict:
        sat = self.sleeve(split, signal, n, cost_mult, delay)
        alloc = rg.allocation_table(self.cfg["allocation"], version)
        labels = self.regime(sma_i, q)["regime"]
        out = self.combine(split, sat, labels, alloc, cost_mult=cost_mult, delay=delay)
        out["metrics"]["satellite_monthly_turnover"] = sat["monthly_turnover"]
        out["metrics"]["satellite_sharpe"] = sat["metrics"]["sharpe"]
        out["metrics"]["satellite_trades"] = sat["metrics"]["trades"]
        out["labels"] = labels
        return out


def satellite_monthly_turnover(r: dict) -> float:
    """Average monthly one-way turnover of a satellite run: traded value / 2 / mean equity / months."""
    eq = r["equity"]
    months = max((eq.index[-1] - eq.index[0]).days / 30.4375, 1e-9)
    return float(r["fills"]["value"].sum() / 2 / eq.mean() / months) if len(r["fills"]) else 0.0


def grid_cells(cfg_m: dict) -> list[dict]:
    """Every pre-registered combination, in the simplicity order of the selection rule."""
    g, sat = cfg_m["regime_grid"], cfg_m["satellite"]
    ns = sorted(sat["n_names"], key=lambda n: (n != sat["default_n"], n))
    cells = []
    for signal in sat["signals"]:
        for version in cfg_m["versions"]:
            for sma_i in range(len(g["sma"])):
                for q in g["high_vol_q"]:
                    for n in ns:
                        cells.append({"signal": signal, "version": version, "sma_i": sma_i,
                                      "high_vol_q": q, "n": n})
    return cells


KEEP = ["total_return", "cagr", "ann_vol", "sharpe", "max_drawdown", "calmar", "final_equity",
        "turnover", "costs_paid", "costs_pct_gross_profit", "exposure_time", "exposure_capital",
        "worst_month", "excess_return", "tracking_error", "information_ratio", "n_rebalances",
        "n_switches", "satellite_monthly_turnover", "satellite_sharpe", "satellite_trades"]


def run_grid(market: str, verbose: bool = True) -> pd.DataFrame:
    """Development-period grid over the pre-registered values -> v2_grid_dev.csv."""
    t0 = time.time()
    D = Data(market)
    cells = grid_cells(D.cfg)
    rows = []
    for k, c in enumerate(cells):
        out = D.run_cell("dev", c["sma_i"], c["high_vol_q"], c["version"], c["signal"], c["n"])
        sma = D.cfg["regime_grid"]["sma"][c["sma_i"]]
        rows.append({"cell": k, **c, "sma": f"{sma[0]}/{sma[1]} {sma[2]}",
                     "score_col": D.score_col(c["signal"]),
                     **{m: out["metrics"].get(m, np.nan) for m in KEEP}})
    g = pd.DataFrame(rows)
    g["neighbourhood_sharpe"] = neighbourhood_mean(g, D.cfg)
    g.to_csv(res_dir(market) / "v2_grid_dev.csv", index=False)
    if verbose:
        print(f"{market}: {len(g)} cells in {time.time() - t0:.0f}s", flush=True)
    return g


def neighbourhood_mean(g: pd.DataFrame, cfg_m: dict) -> pd.Series:
    """Mean dev Sharpe of each cell and its one-dimension neighbours."""
    ns = sorted(cfg_m["satellite"]["n_names"])
    qs = cfg_m["regime_grid"]["high_vol_q"]
    out = []
    for _, r in g.iterrows():
        same = lambda d, **kw: d[np.logical_and.reduce([d[k] == v for k, v in kw.items()])]  # noqa: E731
        base = {k: r[k] for k in ("signal", "version", "sma_i", "high_vol_q", "n")}
        vals = [r["sharpe"]]
        for dim in base:
            others = []
            if dim == "n":
                i = ns.index(r["n"])
                others = [ns[j] for j in (i - 1, i + 1) if 0 <= j < len(ns)]
            elif dim == "high_vol_q":
                others = [q for q in qs if q != r["high_vol_q"]]
            else:
                others = [v for v in g[dim].unique() if v != r[dim]]
            for v in others:
                kw = {**base, dim: v}
                m = same(g, **kw)
                vals += list(m["sharpe"])
        out.append(float(np.nanmean(vals)))
    return pd.Series(out, index=g.index)


def choose_cell(g: pd.DataFrame) -> pd.Series:
    """Highest neighbourhood Sharpe (2 decimals); ties -> earliest (simplest) cell."""
    key = g["neighbourhood_sharpe"].round(2)
    best = key.max()
    return g[key == best].sort_values("cell").iloc[0]


# ============================================================================ freeze
def freeze(market: str) -> dict:
    """Choose the robust cell and the ML model; write them into config_v2.yaml with a timestamp."""
    g = pd.read_csv(res_dir(market) / "v2_grid_dev.csv")
    best = choose_cell(g)
    model, mt = choose_ml_model(market)
    cfg = load_cfg()
    frozen = dict(cfg.get("frozen") or {})
    import hashlib
    sha = lambda f: hashlib.sha256((res_dir(market) / f).read_bytes()).hexdigest()[:16]  # noqa: E731
    D = Data(market)
    frozen[market] = {
        "frozen_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "signal": str(best["signal"]), "ml_model": model,
        "test_end": str(D.panel["ts"].max().date()),
        "turnover_definition": "one-way: traded value / 2 / mean equity, per year (satellite: per month)",
        "stress_tests": "2x fee and slippage everywhere (entry threshold kept at base cost); "
                        "one extra bar of execution delay (satellite signals and regime switches)",
        "sha256_16": {"v2_grid_dev.csv": sha("v2_grid_dev.csv"),
                      "v2_ml_scores.parquet": sha("v2_ml_scores.parquet")},
        "version": str(best["version"]), "sma": list(cfg["markets"][market]["regime_grid"]["sma"][int(best["sma_i"])]),
        "sma_i": int(best["sma_i"]), "high_vol_q": float(best["high_vol_q"]), "n": int(best["n"]),
        "grid_cells_tried": int(len(g)),
        "dev_sharpe": float(best["sharpe"]),
        "dev_neighbourhood_sharpe": float(best["neighbourhood_sharpe"]),
        "dev_rank_by_own_sharpe": int((g["sharpe"] > best["sharpe"]).sum() + 1)}
    _write_frozen(frozen, status="frozen")
    return frozen[market]


def _write_frozen(frozen: dict, status: str) -> None:
    text = CONFIG_PATH.read_text()
    head = text[:text.index("\nfrozen:") + 1]
    head = "\n".join((f"status: {status}" + line[len(line.split("#")[0].rstrip()):]
                      if line.startswith("status:") else line) for line in head.split("\n"))
    block = yaml.safe_dump({"frozen": frozen}, sort_keys=False, default_flow_style=None)
    CONFIG_PATH.write_text(head + block)


# ============================================================================ evaluation
def frozen_cfg(market: str) -> dict:
    fz = (load_cfg().get("frozen") or {}).get(market)
    if not fz:
        raise RuntimeError(f"{market}: no frozen configuration in config_v2.yaml (run grid + freeze)")
    return fz


def v1_curve(market: str, split: str) -> pd.Series | None:
    """v1's validation-chosen strategy equity curve on daily bars (stored v1 results)."""
    res = config.DATA_DIR / "results" / market
    path = res / "equity_curves.parquet"
    if not path.exists():
        return None
    best = json.load(open(res / "frozen_params.json"))["best_on_validation"]
    col = f"{'test' if split == 'test' else 'validation'}|{best}"
    eq = pd.read_parquet(path)[col].dropna()
    if market == "crypto":                        # value at each day's last hourly close
        eq = eq.groupby(eq.index.floor("D")).last()
    return eq


def evaluate(D: Data, split: str, fz: dict, cost_mult: float = 1.0, delay: int = 0) -> dict:
    """Frozen v2 (both versions) + comparators on one window. Returns runs and a metrics table."""
    sma_i, q, n, signal = fz["sma_i"], fz["high_vol_q"], fz["n"], fz["signal"]
    runs = {}
    for version in ("A", "B"):
        runs[f"v2_{version}"] = D.run_cell(split, sma_i, q, version, signal, n, cost_mult, delay)
    main = runs[f"v2_{fz['version']}"]
    # (a) buy and hold M
    runs["M_buy_hold"] = D.combine(split, None, None, None, weights={"core": 1.0}, cost_mult=cost_mult,
                                   delay=delay)
    # (b) static core + cash with the same average exposure as the chosen v2
    x = float(main["metrics"]["exposure_capital"])
    runs["static_core_cash"] = D.combine(split, None, None, None, weights={"core": round(x, 4)},
                                         cost_mult=cost_mult, delay=delay)
    runs["static_core_cash"]["metrics"]["core_weight"] = round(x, 4)
    # (c) M with the long-SMA gate alone
    sh, lo, unit = D.cfg["regime_grid"]["sma"][sma_i]
    gate = rg.long_sma_gate(D.M["close"], sma_long=lo, sma_unit=unit,
                            frequency=D.cfg["decision_frequency"])
    runs["M_long_sma_gate"] = D.combine(split, None, gate, {"on": {"core": 1.0}, "off": {}},
                                        cost_mult=cost_mult, delay=delay)
    rows = []
    for name, r in runs.items():
        rows.append({"strategy": name, "split": split, **{m: r["metrics"].get(m, np.nan) for m in KEEP}})
    # (d) v1 chosen strategy, its own stored curve over the overlapping window (base costs only)
    if cost_mult == 1.0 and delay == 0:
        v1 = v1_curve(D.market, split)
        if v1 is not None:
            a, b = main["equity"].index[0], main["equity"].index[-1]
            v1 = v1[(v1.index >= a) & (v1.index <= b)]
            if len(v1) > 20:
                from src.simulate import compute_metrics, extra_metrics
                v1 = v1 / v1.iloc[0] * 10_000.0
                m = compute_metrics(v1, D.key, rf_annual=rf_annual(D.market, v1.index))
                m.update(extra_metrics(v1, D.key, benchmark=D.M["close"]))
                for k in ("turnover", "costs_pct_gross_profit", "exposure_time", "exposure_capital"):
                    m[k] = np.nan                       # not recoverable from the stored curve
                rows.append({"strategy": "v1_chosen", "split": split,
                             **{k: m.get(k, np.nan) for k in KEEP},
                             "note": f"v1 {('validation' if split == 'dev' else 'test')} curve "
                                     f"{v1.index[0].date()}..{v1.index[-1].date()}"})
                runs["v1_chosen"] = {"equity": v1, "metrics": m}
    t = pd.DataFrame(rows)
    t.insert(2, "cost_mult", cost_mult)
    t.insert(3, "extra_delay_bars", delay)
    return {"runs": runs, "table": t}


def regime_breakdown(r: dict, M: pd.Series, labels: pd.Series) -> pd.DataFrame:
    """Per regime in force (label of the previous close): share of time, return of v2 and M."""
    eq = r["equity"]
    ret = eq.pct_change().dropna()
    mret = M.reindex(eq.index).pct_change().reindex(ret.index)
    lab = labels.reindex(eq.index).shift(1).reindex(ret.index).fillna("none")
    rows = []
    for k, g in ret.groupby(lab):
        rows.append({"regime": k, "name": rg.REGIME_NAMES.get(k, "no regime yet"),
                     "share_of_time": len(g) / len(ret),
                     "v2_total_return": float((1 + g).prod() - 1),
                     "M_total_return": float((1 + mret[g.index]).prod() - 1),
                     "v2_mean_daily_return": float(g.mean()), "M_mean_daily_return": float(mret[g.index].mean()),
                     "bars": len(g)})
    return pd.DataFrame(rows).sort_values("regime")


def pass_fail(test_table: pd.DataFrame, version: str, crit: dict) -> pd.DataFrame:
    t = test_table[(test_table["cost_mult"] == 1.0) & (test_table["extra_delay_bars"] == 0)].set_index("strategy")
    v, m = t.loc[f"v2_{version}"], t.loc["M_buy_hold"]
    rows = [
        ("max drawdown <= 0.7 x M's", f"{v['max_drawdown']:.3f} vs limit {crit['max_drawdown_ratio'] * m['max_drawdown']:.3f}",
         abs(v["max_drawdown"]) <= crit["max_drawdown_ratio"] * abs(m["max_drawdown"])),
        ("Sharpe >= M's", f"{v['sharpe']:.3f} vs {m['sharpe']:.3f}", v["sharpe"] >= m["sharpe"]),
        ("CAGR >= M's - 2 pp", f"{v['cagr']:.3f} vs limit {m['cagr'] - crit['cagr_shortfall_max']:.3f}",
         v["cagr"] >= m["cagr"] - crit["cagr_shortfall_max"]),
        ("satellite monthly turnover < 50%", f"{v['satellite_monthly_turnover']:.3f}",
         v["satellite_monthly_turnover"] < crit["satellite_monthly_turnover_max"]),
    ]
    return pd.DataFrame(rows, columns=["criterion", "value", "pass"])


def _save_split(D: Data, split: str, fz: dict) -> dict:
    base = evaluate(D, split, fz)
    stress = [evaluate(D, split, fz, cost_mult=2.0)["table"], evaluate(D, split, fz, delay=1)["table"]]
    table = pd.concat([base["table"]] + [s[s["strategy"].str.startswith("v2_") | (s["strategy"] == "M_buy_hold")]
                                        for s in stress], ignore_index=True)
    main = base["runs"][f"v2_{fz['version']}"]
    br = regime_breakdown(main, D.M["close"], main["labels"])
    curves = pd.DataFrame({k: r["equity"] for k, r in base["runs"].items()})
    w = main["weights"].add_prefix("w_")
    w["exposure"] = main["exposure"]
    w["regime"] = main["labels"].reindex(w.index)
    tag = split
    out = res_dir(D.market)
    table.to_csv(out / f"v2_{tag}_metrics.csv", index=False)
    br.to_csv(out / f"v2_{tag}_regime_breakdown.csv", index=False)
    curves.to_parquet(out / f"v2_{tag}_curves.parquet")
    w.to_parquet(out / f"v2_{tag}_weights.parquet")
    sat = D.sleeve(split, fz["signal"], fz["n"])
    sat["trades"].to_csv(out / f"v2_{tag}_satellite_trades.csv", index=False)
    return {"table": table, "breakdown": br, "curves": curves}


def run_dev_report(market: str) -> dict:
    """Frozen configuration on the development period (+ comparators, stress tests)."""
    D = Data(market)
    fz = frozen_cfg(market)
    r = _save_split(D, "dev", fz)
    reg = D.regime(fz["sma_i"], fz["high_vol_q"])
    reg.to_parquet(res_dir(market) / "v2_regimes.parquet")
    return r


def run_test(market: str, force: bool = False) -> dict:
    """The single test-period run of the frozen configuration (refuses a second run)."""
    out = res_dir(market)
    marker = out / "v2_test_metrics.csv"
    if marker.exists() and not force:
        raise RuntimeError(f"{market}: the test period was already run once ({marker.name}); "
                           "pass force=True only to reproduce it, never to tune")
    run_dev_report(market)
    D = Data(market)
    fz = frozen_cfg(market)
    r = _save_split(D, "test", fz)
    crit = load_cfg()["pass_criteria"]
    pf = pass_fail(r["table"], fz["version"], crit)
    pf.to_csv(out / "v2_test_pass_fail.csv", index=False)
    cfg = load_cfg()
    frozen = cfg["frozen"]
    frozen[market]["test_run_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    done = all(frozen[m].get("test_run_at") for m in frozen)
    _write_frozen(frozen, status="test_run_done" if done else "frozen")
    r["pass_fail"] = pf
    return r


# ============================================================================ live allocation
def latest_scores(market: str, signal: str, D: "Data") -> pd.DataFrame:
    """Score per symbol on the newest complete bar (momentum, or the final v2 ML model)."""
    last = D.panel["ts"].max()
    cur = D.panel[D.panel["ts"] == last][["symbol", "ts", "close", "momentum", "vol"]].copy()
    if signal == "momentum":
        cur["score"] = cur["momentum"]
        return cur
    import joblib
    fz = frozen_cfg(market)
    df, feats = _ml_frame(market, D.h)
    df = df[df["ts"] == df["ts"].max()]
    mdl = joblib.load(config.DATA_DIR / "models" / market / f"v2_{fz['ml_model']}.joblib")
    sc = pd.DataFrame({"symbol": df["symbol"].to_numpy(),
                       "score": mdl.predict_proba(df[feats].to_numpy(dtype=np.float32))[:, 1]})
    return cur.merge(sc, on="symbol", how="left")


def latest_allocation(market: str, write: bool = True) -> dict:
    """Current regime and target weights (core / satellite names / cash) of the frozen v2.

    The satellite list is the target for a FRESH start (top N by score passing the
    cost filter, inverse-volatility weights capped); a running book keeps a held
    name while its rank stays within ``exit_rank`` (the ``rank`` column) and
    rebalances every ``rebalance_every_bars`` bars. Writes
    ``reports/latest_allocation_<market>.csv``.
    """
    from src.simulate import cap_and_target, expected_edge, inv_vol_weights
    fz = frozen_cfg(market)
    D = Data(market)
    reg = D.regime(fz["sma_i"], fz["high_vol_q"])
    last = reg.dropna(subset=["regime"]).iloc[-1] if reg["regime"].notna().any() else None
    label = last["regime"] if last is not None else None
    alloc = rg.allocation_table(D.cfg["allocation"], fz["version"])
    w = alloc.get(label, {"core": 0.0, "sat": 0.0}) if label else {"core": 0.0, "sat": 0.0}
    cur = latest_scores(market, fz["signal"], D)
    cur = cur[np.isfinite(cur["score"])].sort_values(["score", "symbol"], ascending=[False, True])
    cur["rank"] = np.arange(1, len(cur) + 1)
    p = D.sat_params(fz["signal"], fz["n"])
    em = D.edge_map(fz["signal"])
    cur["score_rank"] = cur["score"].rank(pct=True, method="first")
    pick = cur[cur["rank"] <= fz["n"]]
    ok = expected_edge(pick.rename(columns={"score_rank": p.rank_col}), p, em) > \
        p.min_edge_multiple * 2 * (p.fee + p.slippage)
    pick = pick[ok]
    ws = inv_vol_weights(pick["vol"].to_numpy(dtype=float), p.top_k) if len(pick) else np.array([])
    if len(pick):
        ws = cap_and_target(ws, pick, p)
        ws = ws / max(1.0, ws.sum())
    ts = str(D.M.index[-1].date())
    proxy_sym = "SPY" if market == "us_stocks" else config.BTC_SYMBOL
    rows = [{"component": "core", "symbol": proxy_sym, "weight_in_portfolio": w["core"],
             "weight_in_satellite": np.nan, "rank": np.nan, "score": np.nan}]
    for (_, r), wi in zip(pick.iterrows(), ws):
        rows.append({"component": "satellite", "symbol": r["symbol"],
                     "weight_in_portfolio": w["sat"] * wi, "weight_in_satellite": wi,
                     "rank": int(r["rank"]), "score": float(r["score"])})
    invested = sum(r["weight_in_portfolio"] for r in rows)
    rows.append({"component": "cash", "symbol": "CASH", "weight_in_portfolio": max(0.0, 1 - invested),
                 "weight_in_satellite": np.nan, "rank": np.nan, "score": np.nan})
    out = pd.DataFrame(rows)
    out.insert(0, "ts", ts)
    out.insert(1, "market", market)
    out.insert(2, "regime", label)
    out.insert(3, "regime_name", rg.REGIME_NAMES.get(label, "undetermined"))
    out.insert(4, "version", fz["version"])
    out["target_core"], out["target_satellite"] = w["core"], w["sat"]
    out["target_cash"] = 1 - w["core"] - w["sat"]
    out["latest_raw_regime"] = last["raw"] if last is not None else None
    out["exit_rank"] = D.cfg["satellite"]["exit_rank"]
    if write:
        path = config.PROJECT_DIR / "reports" / f"latest_allocation_{market}.csv"
        out.to_csv(path, index=False)
    return {"ts": ts, "regime": label, "regime_name": rg.REGIME_NAMES.get(label, "undetermined"),
            "core": w["core"], "satellite": w["sat"], "cash": 1 - w["core"] - w["sat"],
            "satellite_names": {r["symbol"]: round(r["weight_in_portfolio"], 4)
                                for r in rows if r["component"] == "satellite"},
            "table": out}


# ============================================================================ dividend sleeve (US)
def split_adjusted_close(g: pd.DataFrame) -> pd.Series:
    """Close adjusted for splits only (not for dividends), rebuilt from the dividend- and
    split-adjusted close of one symbol (sorted by date) and its split-adjusted dividends.

    Going back in time with factor F (adj = F x close, F = 1 on the last date): at an
    ex-dividend date t with dividend D, close(t-1) = adj(t-1) / F(t) + D and
    F(t-1) = adj(t-1) / close(t-1) (the usual (1 - D / close) back-adjustment). The
    later dividends used here only rescale earlier prices; the yield at t still uses
    dividends paid up to t.
    """
    adj = g["close"].to_numpy(dtype=float)
    div = g["dividends"].fillna(0).to_numpy(dtype=float)
    out = np.empty(len(adj))
    F = 1.0
    out[-1] = adj[-1]
    for t in range(len(adj) - 1, 0, -1):
        if div[t] > 0 and np.isfinite(adj[t - 1]):
            c = adj[t - 1] / F + div[t]
            F = adj[t - 1] / c
            out[t - 1] = c
        else:
            out[t - 1] = adj[t - 1] / F
    return pd.Series(out, index=g.index)


def dividend_eligibility(g: pd.DataFrame, lag: int = 252, tol: float = 0.95) -> pd.DataFrame:
    """Trailing-12-month dividend, yield and the no-cut rule for one symbol (rows = trading days)."""
    ttm = g["dividends"].fillna(0).rolling(lag, min_periods=lag).sum()
    no_cut = pd.Series(True, index=g.index)
    for k in range(3):
        a, b = ttm.shift(k * lag), ttm.shift((k + 1) * lag)
        no_cut &= (a >= tol * b) & b.notna()
    px = split_adjusted_close(g)
    return pd.DataFrame({"ttm_div": ttm, "yield": ttm / px, "no_cut": no_cut,
                         "eligible": (ttm > 0) & no_cut}, index=g.index)


def dividend_sleeve(market: str = "us_stocks", start=None, end=None, cost_rate: float | None = None,
                    every: int = 63) -> dict:
    """Equal-weight top third by trailing yield of the eligible stocks, rebalanced every
    ``every`` trading days (decided at the close, traded at the next open; costs on
    turnover). Returns equity at closes and opens on the trading-day grid."""
    import duckdb
    with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
        d = con.execute("SELECT symbol, date AS ts, open, close, dividends FROM stocks_daily "
                        "ORDER BY symbol, date").df()
    d["ts"] = pd.to_datetime(d["ts"])
    parts = [pd.concat([g[["symbol", "ts", "open", "close"]], dividend_eligibility(g)], axis=1)
             for _, g in d.groupby("symbol", sort=True)]
    d = pd.concat(parts)
    c = config.COSTS[market]
    cost_rate = c["fee"] + c["slippage"] if cost_rate is None else cost_rate
    O = d.pivot(index="ts", columns="symbol", values="open")
    C = d.pivot(index="ts", columns="symbol", values="close")
    Y = d.pivot(index="ts", columns="symbol", values="yield")
    E = d.pivot(index="ts", columns="symbol", values="eligible").fillna(False).astype(bool)
    idx = C.index
    if start is not None:
        idx = idx[idx >= pd.Timestamp(start)]
    if end is not None:
        idx = idx[idx <= pd.Timestamp(end)]
    Cf = C.ffill()
    V, units, cash = 10_000.0, pd.Series(dtype=float), 10_000.0
    eq, eq_open, picks_log = [], [], []
    pending = None
    for k, t in enumerate(idx):
        o = O.loc[t].fillna(Cf.loc[t])
        val_open = cash + float((units * o.reindex(units.index)).sum()) if len(units) else cash
        if pending is not None:
            tgt = pending
            new_units = (val_open / len(tgt)) / o[tgt] if len(tgt) else pd.Series(dtype=float)
            old_val = (units * o.reindex(units.index)).reindex(new_units.index.union(units.index)).fillna(0)
            new_val = (new_units * o[new_units.index]).reindex(old_val.index).fillna(0)
            cost = cost_rate * float((new_val - old_val).abs().sum())
            scale = (val_open - cost) / val_open if val_open > 0 else 0
            units, cash = new_units * scale, 0.0 if len(tgt) else val_open - cost
            pending = None
        eq_open.append(val_open)
        eq.append(cash + float((units * Cf.loc[t].reindex(units.index)).sum()) if len(units) else cash)
        if k % every == 0 and k + 1 < len(idx):
            ok = E.loc[t] & Y.loc[t].notna() & C.loc[t].notna()
            y = Y.loc[t][ok].sort_values(ascending=False)
            pending = list(y.index[: int(np.ceil(len(y) / 3))]) if len(y) else []
            picks_log.append({"ts": t, "eligible": int(ok.sum()), "held": len(pending)})
    return {"equity": pd.Series(eq, index=idx), "equity_open": pd.Series(eq_open, index=idx),
            "picks": pd.DataFrame(picks_log)}


def _dd_in(ret: pd.Series, mask: pd.Series) -> float:
    r = ret[mask.reindex(ret.index).fillna(False)]
    if r.empty:
        return np.nan
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def run_dividend(market: str = "us_stocks") -> pd.DataFrame:
    """Backtest the dividend sleeve alone on the development period and test whether it
    qualifies (max drawdown inside R3 / R4 <= 0.8 x SPY's, chosen regime definition)."""
    if market != "us_stocks":
        raise ValueError("the dividend sleeve is US only")
    D = Data(market)
    fz = frozen_cfg(market)
    a, b = D.window("dev")
    ds = dividend_sleeve(start=a, end=b)
    lab = D.regime(fz["sma_i"], fz["high_vol_q"])["regime"].reindex(ds["equity"].index).shift(1)
    ret = ds["equity"].pct_change().dropna()
    mret = D.M["close"].reindex(ds["equity"].index).pct_change().dropna()
    bad = lab.isin(["R3", "R4"])
    from src.simulate import compute_metrics
    m = compute_metrics(ds["equity"], "us_stocks", rf_annual=rf_annual(market, ds["equity"].index))
    mm = compute_metrics(D.M["close"].reindex(ds["equity"].index), "us_stocks",
                         rf_annual=rf_annual(market, ds["equity"].index))
    dd_s, dd_m = _dd_in(ret, bad), _dd_in(mret, bad)
    q = bool(abs(dd_s) <= 0.8 * abs(dd_m)) if np.isfinite(dd_s) and np.isfinite(dd_m) else False
    t = pd.DataFrame([
        {"series": "dividend_sleeve", "max_dd_in_R3_R4": dd_s, **{k: m[k] for k in ("cagr", "sharpe", "max_drawdown")},
         "avg_names": float(ds["picks"]["held"].mean())},
        {"series": "SPY", "max_dd_in_R3_R4": dd_m, **{k: mm[k] for k in ("cagr", "sharpe", "max_drawdown")}}])
    t["qualifies"] = q
    t["rule"] = "max DD inside R3/R4 <= 0.8 x SPY's"
    t.to_csv(res_dir(market) / "v2_dividend_dev.csv", index=False)
    ds["picks"].to_csv(res_dir(market) / "v2_dividend_picks_dev.csv", index=False)
    print(t.to_string())
    return t


if __name__ == "__main__":
    import sys
    mkt, step = sys.argv[1], sys.argv[2]
    {"ml": run_ml, "grid": run_grid, "freeze": freeze, "test": run_test,
     "dividend": run_dividend, "latest": latest_allocation}[step](mkt)
