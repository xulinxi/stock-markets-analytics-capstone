"""Walk-forward robustness check (expanding window), both markets.

Two parts, run in this order (``main.py --steps train`` does both around the simulation)::

    python -m src.walk_forward crypto models     # after src.train: fold models, score-model choice
    python -m src.simulate crypto                 # uses that choice
    python -m src.walk_forward crypto strategy   # frozen strategy (a) on every fold

The whole history is cut into ``N_BLOCKS`` equal time blocks. Fold k trains on
every bar before block k (minus an embargo of ``horizon_bars`` bars, so no
training target reaches into the fold) and is scored on block k. Hyperparameters
are the ones already chosen on validation (``meta.json``) and the strategy is
the frozen strategy (a) of ``frozen_params.json``.

Per fold: ROC AUC and the precision lift of the per-bar top-10% picks over the
base rate for all four models, and strategy (a)'s return / Sharpe next to the
equal-weight buy-and-hold benchmark of the same window.

One choice IS made here: the score model used by the strategies is the model
with the highest mean AUC over the folds whose bars and targets end before the
test period starts (``choose_score_model``), so it never uses test data.
Otherwise this is evidence about stability over time, not a selection tool. Folds that
overlap the validation split are not out-of-sample for the strategy
parameters (they were chosen there), and folds that overlap the test split
reuse a period whose results had already been seen.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
from src.simulate import SimulationParams, Simulator, benchmarks, compute_metrics
from src.train import SEED, TARGET, TrainModel

N_BLOCKS = 6                       # 6 blocks -> 5 folds (block 0 is only ever training)
TUNING_SAMPLE = {"crypto": 400_000, "us_stocks": 300_000}


def _lift_top10(d: pd.DataFrame, col: str) -> tuple[float, float]:
    """Precision of the per-bar top-10% scores and its lift over the base rate."""
    r = d.groupby("ts")[col].rank(pct=True, method="first")
    y = d[TARGET].astype(float)
    prec = float(y[r > 0.9].mean())
    return prec, prec - float(y.mean())


MODELS = ["dt", "rf", "lr", "xgb"]


def _paths(market: str):
    res = config.DATA_DIR / "results" / market
    return res, res / "walk_forward_models.csv", res / "walk_forward_probas.parquet"


def fold_models(market: str, verbose: bool = True) -> pd.DataFrame:
    """Part 1: refit every model per fold (fixed hyperparameters) and score each fold.

    Saves ``walk_forward_models.csv`` (fold x model: AUC, top-10% precision and lift)
    and the fold probabilities (``walk_forward_probas.parquet``) for part 2.
    """
    t_start = time.time()
    res_dir, models_csv, probas_path = _paths(market)
    tm = TrainModel(market)
    df = tm.prepare_dataframe()
    with open(tm.models_dir / "meta.json") as fh:
        tm.chosen = json.load(fh)["chosen"]
    tm.tuning_info = {"rf_max_samples": 200_000}
    X = tm._matrix()
    y_all = df[TARGET].to_numpy()
    hz = tm.cfg["horizon_bars"]
    times = np.sort(df["ts"].unique())
    edges = pd.date_range(df["ts"].min(), df["ts"].max(), periods=N_BLOCKS + 1)
    test_start = pd.Timestamp(config.SPLIT_DATES[market]["test_start"])

    keep = ["symbol", "ts", "open", "high", "low", "close", "fedfunds", "volatility_regime",
            TARGET, "has_target"]
    rows, probas = [], []
    for k in range(1, N_BLOCKS):
        t0, t1 = edges[k], edges[k + 1]
        i0 = np.searchsorted(times, np.datetime64(t0))
        train_end = pd.Timestamp(times[max(0, i0 - hz)])          # embargo: last hz bars dropped
        tr = ((df["ts"] < train_end) & df["has_target"]).to_numpy()
        last = k == N_BLOCKS - 1
        te_all = ((df["ts"] >= t0) & ((df["ts"] <= t1) if last else (df["ts"] < t1))).to_numpy()
        idx_tr = np.flatnonzero(tr)
        fold = df.loc[te_all, keep].copy()
        fold["fold"] = k
        # a fold may inform choices only if its last bar AND its targets end before test
        cut = pd.Timestamp(times[max(0, np.searchsorted(times, np.datetime64(test_start)) - hz)])
        ends_before_test = bool(fold["ts"].max() < cut)
        for m in MODELS:
            fit_idx = idx_tr
            if m in ("lr", "dt") and len(idx_tr) > TUNING_SAMPLE[market]:
                fit_idx = np.sort(np.random.RandomState(SEED).choice(idx_tr, TUNING_SAMPLE[market],
                                                                     replace=False))
            model = tm._make(m).fit(X[fit_idx], y_all[fit_idx].astype("int8"))
            fold[f"proba_{m}"] = model.predict_proba(X[te_all])[:, 1].astype("float32")
            scored = fold[fold["has_target"]]
            prec, lift = _lift_top10(scored, f"proba_{m}")
            rows.append({"fold": k, "model": m, "train_end": train_end, "test_start": t0,
                         "test_end": t1, "ends_before_test": ends_before_test,
                         "train_rows": int(tr.sum()), "test_rows": int(len(scored)),
                         "base_rate": float(scored[TARGET].astype(float).mean()),
                         "auc": float(roc_auc_score(scored[TARGET].astype(int), scored[f"proba_{m}"])),
                         "precision_top10": prec, "lift_top10": lift})
        probas.append(fold)
        if verbose:
            r = [x for x in rows if x["fold"] == k]
            print(f"{market} fold {k} {t0.date()}..{t1.date()} (before test: {ends_before_test}): "
                  + " ".join(f"{x['model']} auc {x['auc']:.3f} lift {x['lift_top10']:+.3f}" for x in r))
    out = pd.DataFrame(rows)
    out.to_csv(models_csv, index=False)
    pd.concat(probas, ignore_index=True).to_parquet(probas_path, index=False, compression="zstd")
    if verbose:
        print(f"{market}: walk-forward models done in {time.time() - t_start:.0f}s")
    return out


def choose_score_model(market: str) -> tuple[str, pd.DataFrame]:
    """Score model for the strategies: highest mean walk-forward AUC over the folds that
    end before the test period starts (so the choice never uses test data)."""
    t = pd.read_csv(_paths(market)[1])
    t = t[t["ends_before_test"]]
    g = (t.groupby("model").agg(mean_auc=("auc", "mean"), mean_lift_top10=("lift_top10", "mean"),
                                folds=("fold", "nunique"), last_fold_end=("test_end", "max"))
         .reset_index().sort_values(["mean_auc", "model"], ascending=[False, True]))
    g["rule"] = "max mean walk-forward AUC, folds ending before test_start"
    return g.iloc[0]["model"], g


def run(market: str, verbose: bool = True) -> pd.DataFrame:
    """Part 2: frozen strategy (a) on each fold (needs part 1 and ``src.simulate``)."""
    t_start = time.time()
    res_dir, models_csv, probas_path = _paths(market)
    frozen = json.load(open(res_dir / "frozen_params.json"))
    pa = SimulationParams(**frozen["a_long_topk"])
    score_model = pa.score_col.replace("proba_", "")
    mt = pd.read_csv(models_csv, parse_dates=["train_end", "test_start", "test_end"])
    probas = pd.read_parquet(probas_path)
    bench_name = "buy_hold_btc" if market == "crypto" else "buy_hold_spy_total_return"
    rows = []
    for k, fold in probas.groupby("fold"):
        fold = fold.copy()
        fold[f"{pa.score_col}_rank_pct"] = fold.groupby("ts")[pa.score_col].rank(pct=True, method="first")
        fold["split"] = "wf"
        sim = Simulator(fold, market, "wf")
        r = sim.run(pa)
        bm = benchmarks(fold, market, sim, pa.initial_capital)
        ew = compute_metrics(bm["equal_weight_buy_hold"], market, rf_annual=sim.rf_annual)
        bb = compute_metrics(bm[bench_name], market, rf_annual=sim.rf_annual)
        m = mt[mt["fold"] == k]
        row = {"fold": k, **m.iloc[0][["train_end", "test_start", "test_end", "ends_before_test",
                                       "train_rows", "test_rows", "base_rate"]].to_dict()}
        for _, x in m.iterrows():
            row[f"{x['model']}_auc"] = x["auc"]
            row[f"{x['model']}_precision_top10"] = x["precision_top10"]
            row[f"{x['model']}_lift_top10"] = x["lift_top10"]
        row.update({"strategy_score_model": score_model,
                    "strategy_total_return": r["metrics"]["total_return"],
                    "strategy_cagr": r["metrics"]["cagr"], "strategy_sharpe": r["metrics"]["sharpe"],
                    "strategy_max_drawdown": r["metrics"]["max_drawdown"],
                    "strategy_trades": r["metrics"]["trades"],
                    "ew_total_return": ew["total_return"], "ew_cagr": ew["cagr"],
                    "ew_sharpe": ew["sharpe"], f"{bench_name}_total_return": bb["total_return"],
                    "strategy_minus_ew_cagr": r["metrics"]["cagr"] - ew["cagr"]})
        rows.append(row)
        if verbose:
            print(f"{market} fold {k}: strat {row['strategy_total_return']:+.2%} "
                  f"vs EW {row['ew_total_return']:+.2%}")
    out = pd.DataFrame(rows)
    out.to_csv(res_dir / "walk_forward.csv", index=False)
    plot(out, market, MODELS)
    if verbose:
        print(f"{market}: walk-forward strategy done in {time.time() - t_start:.0f}s")
    return out


def plot(t: pd.DataFrame, market: str, models: list[str]) -> None:
    """Two panels: precision lift per fold and model; strategy vs equal-weight CAGR per fold."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{r.test_start:%Y-%m}\n{r.test_end:%Y-%m}" for r in t.itertuples()]
    x = np.arange(len(t))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    w = 0.8 / len(models)
    for j, m in enumerate(models):
        axes[0].bar(x + j * w, t[f"{m}_lift_top10"], w, label=f"{m} (AUC {t[f'{m}_auc'].mean():.3f} avg)")
    axes[0].axhline(0, color="k", lw=1)
    axes[0].set_xticks(x + w * (len(models) - 1) / 2, labels, fontsize=8)
    axes[0].set_title("precision lift of per-bar top-10% picks over base rate")
    axes[0].legend(fontsize=8)
    axes[1].bar(x - 0.2, t["strategy_cagr"], 0.4, label="strategy (a), frozen params")
    axes[1].bar(x + 0.2, t["ew_cagr"], 0.4, label="equal-weight buy & hold")
    axes[1].axhline(0, color="k", lw=1)
    axes[1].set_xticks(x, labels, fontsize=8)
    axes[1].set_title("CAGR per fold")
    axes[1].legend(fontsize=8)
    fig.suptitle(f"walk-forward (expanding window), {market}")
    fig.tight_layout()
    out = config.REPORTS_DIR / market
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "walk_forward.png", dpi=90, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    import sys

    pd.set_option("display.width", 220)
    mkt = sys.argv[1] if len(sys.argv) > 1 else "us_stocks"
    part = sys.argv[2] if len(sys.argv) > 2 else "all"
    if part in ("models", "all"):
        fold_models(mkt)
        print(choose_score_model(mkt)[1].round(4).to_string())
    if part in ("strategy", "all"):
        print(run(mkt).round(4).to_string())
