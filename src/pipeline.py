"""End-to-end workflow steps shared by ``main.py`` and ``notebooks/00_end_to_end_workflow``.

Two regimes
-----------
* ``full``: incremental download from the APIs -> incremental transform ->
  (optional retrain with ``retrain=True``) -> refresh predictions for every bar
  with the saved models -> simulate -> signals for the newest bar.
* ``fast``: no download, no transform, no training. Uses the files in ``data/``
  (restored from the snapshot, see ``scripts/download_snapshot.py``): scores the
  newest bar of the stored feature table with the saved models, re-runs the
  simulation tables from the stored predictions and writes the signals.

Every run writes ``reports/latest_signals_<market>.csv`` and appends one row per
market to the ``run_log`` table in DuckDB.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import duckdb
import joblib
import numpy as np
import pandas as pd

import config
from src.transform import feature_spec

SIGNALS_DIR = config.PROJECT_DIR / "reports"
ALL_STEPS = ["fetch", "transform", "train", "predict", "simulate", "strategy_v2", "notify"]


# ============================================================================ steps
def fetch(market: str) -> dict:
    """Incremental download of the market's price bars and side tables into DuckDB."""
    from src.data_repo import DataRepository
    repo = DataRepository(market=market)
    stats = repo.fetch()
    repo.persist()
    stats.pop("new_rows_per_symbol", None)
    return stats


def transform(market: str, full: bool = False) -> dict:
    """Incremental (crypto) or full feature computation; writes the feature parquet."""
    from src.data_repo import DataRepository
    from src.transform import TransformData
    t = TransformData(repo=DataRepository(market=market))
    t.transform(mode="full" if full else "incremental")
    t.persist()
    return {"mode": t.mode_used, "rows": len(t.features_df), **t.stats}


def train(market: str) -> dict:
    """Retune and refit all models, then the walk-forward fold models (score-model choice)."""
    from src import walk_forward
    from src.train import TrainModel
    sample = 400_000 if market == "crypto" else 300_000
    tm = TrainModel(market, tuning_sample=sample)
    tm.run(retune=True)
    walk_forward.fold_models(market, verbose=False)
    return {"chosen": tm.chosen, "timings": tm.timings}


def refresh_predictions(market: str) -> dict:
    """Recompute the prediction table for every bar (new bars included) with the saved models."""
    from src.train import TrainModel
    tm = TrainModel(market)
    tm.run(retune=False)
    return {"rows": len(tm.df_full), "last_bar": str(tm.df_full["ts"].max())}


def simulate(market: str, with_walk_forward: bool = False) -> pd.DataFrame:
    """Vector + exact simulations from the stored predictions; returns the metrics table."""
    from src import simulate as sim
    res = sim.run_all(market, verbose=False)
    if with_walk_forward:
        from src import walk_forward
        walk_forward.run(market, verbose=False)
    return res["metrics"]


# ============================================================================ signals
def latest_features(market: str) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Newest bar of the feature table, encoded exactly like the training matrix."""
    meta = json.load(open(config.DATA_DIR / "models" / market / "meta.json"))
    feats = meta["features"]
    path = config.MARKETS[market]["features_path"]
    last_ts = pd.read_parquet(path, columns=["ts"])["ts"].max()
    df = pd.read_parquet(path, filters=[("ts", "==", last_ts)])
    spec = feature_spec(market)
    num = [c for c in feats if c in df.columns]
    X = df[num].replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    dummies = pd.get_dummies(df[spec["categorical"]].astype(str), prefix=spec["categorical"],
                             dtype="int8")
    X = pd.concat([X, dummies], axis=1).reindex(columns=feats, fill_value=0).astype("float32")
    return df, X.to_numpy(), feats


def _regime_ok(market: str, df_last: pd.DataFrame, regime: str | None) -> bool:
    """Same regime filters as the simulator, evaluated on the newest bar."""
    if regime in (None, "high_vol_only", "low_vol_only"):
        return True                                      # vol filters act per symbol
    if regime == "breadth_gt_50":
        col = "market_breadth_24h" if market == "crypto" else "market_breadth_21d"
        return bool(df_last[col].iloc[0] > 0.5)
    if regime == "bench_sma200":
        if market == "crypto":
            path = config.MARKETS[market]["features_path"]
            btc = pd.read_parquet(path, columns=["symbol", "ts", "close"],
                                  filters=[("symbol", "==", config.BTC_SYMBOL)])
            s = btc.sort_values("ts")["close"]
            return bool(s.iloc[-1] > s.tail(200 * 24).mean())
        with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
            sp = con.execute("SELECT close FROM indexes_daily WHERE symbol='^GSPC' "
                             "ORDER BY date DESC LIMIT 200").df()["close"]
        return bool(sp.iloc[0] > sp.mean())
    return True


def make_signals(market: str) -> pd.DataFrame:
    """Score the newest bar with the validation-chosen strategy's model and rules.

    Writes ``reports/latest_signals_<market>.csv`` with columns
    ts, symbol, close, score, rank, action (BUY / no_trade / regime_off).
    """
    res = config.DATA_DIR / "results" / market
    frozen = json.load(open(res / "frozen_params.json"))
    best = frozen["best_on_validation"]
    p = frozen[best]
    model_name = p["score_col"].replace("proba_", "")
    model = joblib.load(config.DATA_DIR / "models" / market / f"{model_name}_trainval.joblib")
    df, X, _ = latest_features(market)
    out = df[["ts", "symbol", "close"]].copy()
    out["score"] = model.predict_proba(X)[:, 1]
    out["rank"] = out["score"].rank(pct=True, method="first")
    cand = out[out["rank"] > p["threshold"]]
    if p.get("abs_threshold") is not None:
        cand = cand[cand["score"] >= p["abs_threshold"]]
    if p.get("regime_filter") in ("high_vol_only", "low_vol_only"):
        want = "high" if p["regime_filter"] == "high_vol_only" else "low"
        ok_sym = df.loc[df["volatility_regime"] == want, "symbol"]
        cand = cand[cand["symbol"].isin(ok_sym)]
    k = min(p["top_k"], p["max_positions"])
    picks = cand.sort_values(["score", "symbol"], ascending=[False, True]).head(k)
    regime_on = _regime_ok(market, df, p.get("regime_filter"))
    out["action"] = "no_trade"
    if regime_on:
        out.loc[picks.index, "action"] = "BUY"
    else:
        out["action"] = "regime_off"
    out["strategy"] = best
    out["hold_bars"] = p["hold_bars"]
    out = out.sort_values("score", ascending=False).reset_index(drop=True)
    SIGNALS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(SIGNALS_DIR / f"latest_signals_{market}.csv", index=False)
    return out


def strategy_v2_allocation(market: str) -> dict:
    """Strategy v2 (frozen in config_v2.yaml): current regime and target weights.

    Writes ``reports/latest_allocation_<market>.csv`` next to the v1 signals. Needs
    ``data/market.duckdb`` (market proxy and daily prices); a failure here is
    reported in the summary but does not fail the v1 part of the run.
    """
    try:
        from src.strategy_v2 import latest_allocation
        a = latest_allocation(market)
        return {k: v for k, v in a.items() if k != "table"}
    except Exception as e:  # noqa: BLE001 - v2 is an add-on; keep the v1 run alive
        return {"error": f"{type(e).__name__}: {e}"}


def v2_test_vs_benchmark(market: str) -> dict:
    """Stored single-test-run result of the frozen v2 next to the market benchmark M.

    Reads ``data/results/<market>/v2_test_metrics.csv`` (base costs, no extra delay);
    nothing is recomputed. Returns {} when the file or the frozen config is missing.
    """
    try:
        from src.strategy_v2 import frozen_cfg
        version = frozen_cfg(market)["version"]
        tm = pd.read_csv(config.DATA_DIR / "results" / market / "v2_test_metrics.csv")
        tm = tm[(tm["cost_mult"] == 1.0) & (tm["extra_delay_bars"] == 0)].set_index("strategy")
        v, b = tm.loc[f"v2_{version}"], tm.loc["M_buy_hold"]
        return {"version": version, "total_return": float(v["total_return"]),
                "sharpe": float(v["sharpe"]), "benchmark": BENCHMARK_LABEL[market],
                "benchmark_total_return": float(b["total_return"]),
                "benchmark_sharpe": float(b["sharpe"])}
    except Exception:  # noqa: BLE001 - display-only extra
        return {}


BENCHMARK_LABEL = {"crypto": "BTC buy & hold", "us_stocks": "SPY buy & hold"}


# ============================================================================ run log
def log_run(row: dict) -> None:
    """Append one row to the ``run_log`` table in DuckDB (created if missing)."""
    with duckdb.connect(str(config.DB_PATH)) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS run_log (
            run_ts TIMESTAMP, market VARCHAR, mode VARCHAR, steps VARCHAR, status VARCHAR,
            latest_bar TIMESTAMP, n_buy INTEGER, seconds DOUBLE, message VARCHAR)""")
        con.execute("INSERT INTO run_log VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [row["run_ts"], row["market"], row["mode"], row["steps"], row["status"],
                     row.get("latest_bar"), row.get("n_buy"), row["seconds"], row.get("message", "")])


def data_freshness(market: str) -> dict:
    """Latest stored bar and age in hours for a market (from DuckDB)."""
    table, col = (("klines", "open_time") if market == "crypto" else ("stocks_daily", "date"))
    try:
        with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
            last = con.execute(f"SELECT max({col}) FROM {table}").fetchone()[0]
    except (duckdb.Error, OSError):   # fast mode without the database: use the feature table
        last = pd.read_parquet(config.MARKETS[market]["features_path"], columns=["ts"])["ts"].max()
    last = pd.Timestamp(last)
    age = (pd.Timestamp.now(tz="UTC").tz_localize(None) - last).total_seconds() / 3600
    return {"latest_bar": str(last), "age_hours": round(age, 1)}


# ============================================================================ driver
def run(market: str, mode: str = "fast", steps: list[str] | None = None,
        retrain: bool = False) -> dict:
    """Run the requested steps for one market; returns a summary dict.

    Args:
        market: ``crypto`` or ``us_stocks``.
        mode: ``full`` (download + transform + refresh predictions) or ``fast``
            (stored files only).
        steps: subset of ``ALL_STEPS``; ``None`` = every step valid for the mode.
            In fast mode fetch / transform / train are skipped even if requested.
        retrain: with ``full`` (or an explicit ``train`` step), retune and refit the models.
    """
    t0 = time.time()
    steps = list(steps or ALL_STEPS)
    if mode == "fast":
        steps = [s for s in steps if s not in ("fetch", "transform", "train")]
    elif "train" in steps and not retrain:
        steps.remove("train")
    summary: dict = {"market": market, "mode": mode, "steps": steps}
    status, msg = "ok", ""
    try:
        if "fetch" in steps:
            summary["fetch"] = fetch(market)
        if "transform" in steps:
            summary["transform"] = transform(market)
        if "train" in steps:
            summary["train"] = train(market)
        if "predict" in steps:
            if mode == "full":
                summary["predictions"] = refresh_predictions(market)
            sig = make_signals(market)
            summary["latest_bar"] = str(sig["ts"].iloc[0])
            summary["buy"] = sig.loc[sig["action"] == "BUY", "symbol"].tolist()
            summary["regime_off"] = bool((sig["action"] == "regime_off").any())
        if "simulate" in steps:
            m = simulate(market, with_walk_forward="train" in steps)
            best = m[(m["best_on_validation"]) & (m["split"] == "test")].iloc[0]
            summary["strategy"] = {"name": best["strategy"], "test_total_return": best["total_return"],
                                   "test_sharpe": best["sharpe"]}
            bm = m[(m["split"] == "test") & (m["kind"] == "benchmark")
                   & m["strategy"].str.startswith("buy_hold")]
            if len(bm):
                summary["strategy"].update({
                    "benchmark": BENCHMARK_LABEL[market],
                    "evaluation": "hourly bars" if market == "crypto" else "daily bars",
                    "benchmark_total_return": float(bm["total_return"].iloc[0]),
                    "benchmark_sharpe": float(bm["sharpe"].iloc[0])})
        if "strategy_v2" in steps:
            summary["v2"] = strategy_v2_allocation(market)
            if "error" not in summary["v2"]:
                summary["v2"]["test"] = v2_test_vs_benchmark(market)
        summary["freshness"] = data_freshness(market)
    except Exception as e:  # noqa: BLE001 - logged and re-raised after the run log
        status, msg = "error", f"{type(e).__name__}: {e}"
        summary["error"] = msg
    summary["seconds"] = round(time.time() - t0, 1)
    summary["status"] = status
    log_run({"run_ts": datetime.now(timezone.utc).replace(tzinfo=None), "market": market,
             "mode": mode, "steps": ",".join(steps), "status": status,
             "latest_bar": summary.get("latest_bar"), "n_buy": len(summary.get("buy", [])),
             "seconds": summary["seconds"], "message": msg})
    if "notify" in steps:
        from src.notify import notify_run
        notify_run(summary)
    if status != "ok":
        raise RuntimeError(msg)
    return summary
