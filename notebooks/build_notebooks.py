"""Build and execute the analysis notebooks for both markets.

Each notebook is written from one template with a ``MARKET`` parameter and then
executed with outputs, giving e.g. ``01_eda_crypto.ipynb`` and
``01_eda_us_stocks.ipynb``.

Run from the project root:
    python notebooks/build_notebooks.py            # all notebooks, both markets
    python notebooks/build_notebooks.py 03         # only notebooks starting with 03
    python notebooks/build_notebooks.py 00         # only the end-to-end workflow notebook
    python notebooks/build_notebooks.py 04         # only the Strategy v2 notebooks
"""

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parent
MARKETS = ["crypto", "us_stocks"]

SETUP = '''import sys, os, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt
import config
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.figsize": (10, 4), "figure.dpi": 90, "axes.grid": True,
                     "grid.alpha": 0.3})
FIG = config.REPORTS_DIR / MARKET; FIG.mkdir(parents=True, exist_ok=True)
RES = config.DATA_DIR / "results" / MARKET
def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=90, bbox_inches="tight")'''


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


# --------------------------------------------------------------------------- EDA
def eda_cells():
    return [
        md("# 01 · Exploratory data analysis — `{MARKET}`\n\nOne row per (symbol, bar). "
           "Targets look `horizon_bars` ahead; every other column only uses information "
           "available at the bar's close."),
        code(SETUP),
        code('''from src.transform import feature_spec
spec = feature_spec(MARKET); cfg = config.MARKETS[MARKET]
df = pd.read_parquet(cfg["features_path"])
print(f"{MARKET}: {len(df):,} rows x {df.shape[1]} columns  (> 1,000,000 rows: {len(df) > 1_000_000})")
print(f"symbols: {df.symbol.nunique()}   bar: {cfg['bar']}   horizon: {cfg['horizon_bars']} bars")
print("date range:", df.ts.min(), "->", df.ts.max())
print({k: len(v) for k, v in spec.items()})'''),
        code('''import duckdb
table = "klines" if MARKET == "crypto" else "stocks_daily"
with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
    n_raw = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
print(f"raw table {table}: {n_raw:,} rows (> 1,000,000: {n_raw > 1_000_000})")
per_symbol = df.groupby("symbol").ts.agg(["min", "max", "count"]).sort_values("count")
per_symbol.head(10)'''),
        md("## Target distribution"),
        code('''g = df["growth_future_h"].dropna()
fig, ax = plt.subplots()
ax.hist(np.clip(g, g.quantile(0.005), g.quantile(0.995)), bins=120, color="steelblue")
ax.axvline(1, color="k", lw=1)
ax.set_title(f"{MARKET}: growth over the next {cfg['horizon_bars']} bars (clipped 0.5%-99.5%)")
save(fig, "eda_target_hist"); plt.show()
print(g.describe().round(4))'''),
        md("Returns are centred close to 1 with fat tails; the median is slightly above or "
           "below 1 depending on the market (see the positive share below)."),
        code('''pos = df.dropna(subset=["is_positive_growth_future"])
by_year = pos.groupby(pos.ts.dt.year)["is_positive_growth_future"].mean()
by_sym = pos.groupby("symbol")["is_positive_growth_future"].mean().sort_values()
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
by_year.plot.bar(ax=axes[0], color="teal"); axes[0].axhline(0.5, color="k", lw=1)
axes[0].set_title("positive-target share by year")
pd.concat([by_sym.head(10), by_sym.tail(10)]).plot.barh(ax=axes[1], color="slateblue")
axes[1].axvline(0.5, color="k", lw=1); axes[1].set_title("lowest / highest 10 symbols")
save(fig, "eda_positive_share"); plt.show()
print("overall positive share:", round(pos["is_positive_growth_future"].mean(), 4))
print(by_year.round(3).to_dict())'''),
        md("The positive share moves with the market regime (bear years well below 50%), so "
           "a classifier's precision must be compared with the base rate of the same period."),
        md("## Correlation of numerical features and dummies with the targets\n\nComputed on "
           "a 500k-row sample (seed 42) of rows with a target."),
        code('''from src.train import TrainModel
tm = TrainModel(MARKET); tm.define_feature_sets(df.columns)
sample = pos.sample(min(500_000, len(pos)), random_state=42)
dummies = pd.get_dummies(sample[tm.CATEGORICAL].astype(str), prefix=tm.CATEGORICAL, dtype="int8")
X = pd.concat([sample[tm.NUMERICAL].replace([np.inf, -np.inf], np.nan), dummies], axis=1)
corr = {}
for t in tm.TO_PREDICT:
    corr[t] = X.corrwith(sample[t].astype(float))
corr = pd.DataFrame(corr)
for t in tm.TO_PREDICT:
    s = corr[t].dropna().sort_values()
    print(f"\\n=== {t}: top 15 ==="); print(s.tail(15)[::-1].round(4).to_string())
    print(f"=== {t}: bottom 15 ==="); print(s.head(15).round(4).to_string())'''),
        md("All absolute correlations are small (typically below 0.05): next-period returns "
           "are close to unpredictable from any single feature, which is expected for "
           "liquid markets. Mean-reversion features (recent growth, RSI, distance from highs) "
           "and macro / regime columns tend to appear at both ends."),
        code('''top = corr["growth_future_h"].abs().sort_values(ascending=False).head(20).index
fig, ax = plt.subplots(figsize=(8, 6))
corr.loc[top, "growth_future_h"].sort_values().plot.barh(ax=ax, color="darkorange")
ax.set_title("20 strongest correlations with growth_future_h"); save(fig, "eda_top_corr"); plt.show()'''),
        md("## A few market views"),
        code('''if MARKET == "crypto":
    idx = df.pivot(index="ts", columns="symbol", values="close")
    norm = (idx / idx.bfill().iloc[0]).median(axis=1)
    fig, ax = plt.subplots(); ax.plot(idx.index, idx["BTCUSDT"] / idx["BTCUSDT"].iloc[0], label="BTC")
    ax.plot(norm.index, norm, label="median coin"); ax.set_yscale("log"); ax.legend()
    ax.set_title("Normalised price (log): BTC vs median coin")
else:
    idx = df.pivot(index="ts", columns="symbol", values="close")
    eq = (idx.pct_change(fill_method=None).mean(axis=1).fillna(0) + 1).cumprod()
    fig, ax = plt.subplots(); ax.plot(eq.index, eq); ax.set_yscale("log")
    ax.set_title("Equal-weight daily-rebalanced index of the universe (log)")
save(fig, "eda_market_index"); plt.show()'''),
        md("The universe trends together; BTC (crypto) or the broad market (stocks) dominates "
           "single-name moves, which is why market-context and relative-strength features "
           "were added."),
        code('''if MARKET == "crypto":
    h = pos.groupby("hour")["growth_future_h"].mean() - 1
    fig, ax = plt.subplots(); h.plot.bar(ax=ax, color="gray"); ax.set_title("mean 24h forward return by UTC hour of entry")
    save(fig, "eda_by_hour"); plt.show()
    fg = pos.groupby("fear_greed_class")["growth_future_h"].agg(["mean", "count"])
    print(fg.assign(mean=lambda d: (d["mean"] - 1).round(4)))
else:
    w = pos.groupby("weekday")["growth_future_h"].mean() - 1
    fig, ax = plt.subplots(); w.plot.bar(ax=ax, color="gray"); ax.set_title("mean 5-day forward return by weekday")
    save(fig, "eda_by_weekday"); plt.show()
    v = pos.assign(vix_bin=pd.cut(pos.vix_close, [0, 15, 20, 30, 100]))
    print(v.groupby("vix_bin", observed=True)["growth_future_h"].agg(["mean", "count"]).assign(mean=lambda d: (d["mean"] - 1).round(4)))'''),
        md("Calendar and sentiment effects exist but are small relative to the noise; "
           "fear regimes (low Fear & Greed / high VIX) show higher average forward returns "
           "with much higher dispersion."),
        code('''vol = df.groupby(df.ts.dt.to_period("M"))["volatility"].median()
fig, ax = plt.subplots(); vol.plot(ax=ax); ax.set_title("median annualised volatility by month")
vt = json.load(open(cfg["vol_thresholds_path"])); th = vt["thresholds"]
for t in th: ax.axhline(t, color="r", ls="--", lw=1)
save(fig, "eda_volatility"); plt.show()
print(f"volatility-regime thresholds (fitted on train rows before {vt['cutoff']}):", np.round(th, 3))'''),
        md("Red lines are the tercile thresholds of the `volatility_regime` dummy, fitted only "
           "on TRAIN rows (before the validation start date in `config.SPLIT_DATES`)."),
    ]


# --------------------------------------------------------------------------- modeling
def modeling_cells():
    return [
        md("# 02 · Modelling — `{MARKET}`\n\nModels are trained by `src/train.py` "
           "(`python -m src.train {MARKET}`); this notebook loads the saved results. Target: "
           "`is_positive_growth_future`. Hyperparameters and thresholds are chosen on "
           "VALIDATION; TEST is only scored."),
        code(SETUP),
        code('''meta = json.load(open(config.DATA_DIR / "models" / MARKET / "meta.json"))
print("validation starts", meta["val_start"], "(embargo until", meta["val_embargo_end"], ")")
print("test starts      ", meta["test_start"], "(embargo until", meta["test_embargo_end"], ")")
print("tuning:", meta["tuning_info"]); print("timings (s):", meta["timings"])
print("chosen hyperparameters:", json.dumps(meta["chosen"], indent=1))
print("thresholds:", meta["thresholds"]); print("n features:", len(meta["features"]))'''),
        code('''pred = pd.read_parquet(config.DATA_DIR / f"predictions_{MARKET}.parquet")
summary = pred.groupby("split").agg(first=("ts", "min"), last=("ts", "max"), rows=("ts", "size"),
                                    with_target=("has_target", "sum"),
                                    positive_rate=("is_positive_growth_future", lambda s: s.astype(float).mean()))
summary.reindex(["train", "embargo", "validation", "test"])'''),
        md("## Tuning curves (fit on train, scored on validation)"),
        code('''dt = pd.read_csv(RES / "tuning_dt.csv"); rf = pd.read_csv(RES / "tuning_rf.csv")
lr = pd.read_csv(RES / "tuning_lr.csv"); xgb = pd.read_csv(RES / "tuning_xgb.csv")
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(dt.max_depth, dt.precision_top10pct, marker="o", label="precision@top10%")
axes[0].set_xlabel("max_depth"); axes[0].set_title("Decision tree"); ax2 = axes[0].twinx()
ax2.plot(dt.max_depth, dt.roc_auc, color="orange", marker="x", label="ROC AUC"); ax2.set_ylabel("AUC")
for d, g in rf.groupby("max_depth"):
    axes[1].plot(g.n_estimators, g.precision_top10pct, marker="o", label=f"depth {d}")
axes[1].legend(); axes[1].set_xlabel("n_estimators"); axes[1].set_title("Random forest precision@top10%")
save(fig, "tuning_dt_rf"); plt.show()
display(lr); display(xgb.sort_values("precision_top10pct", ascending=False))'''),
        md("Validation scores of all configurations lie close together: the signal is weak, so "
           "differences between configurations are small and partly noise."),
        md("### XGBoost: does the early stop mean underfitting?\n\nTrain and validation AUC per "
           "boosting round for the chosen configuration (diagnostic only; nothing is chosen "
           "from this curve)."),
        code('''lc = pd.read_csv(RES / "xgb_learning_curve.csv")
fig, ax = plt.subplots(); ax.plot(lc["round"], lc.train_auc, label="train AUC"); ax.plot(lc["round"], lc.validation_auc, label="validation AUC")
ax.axvline(meta["chosen"]["xgb"]["n_estimators"], color="k", ls=":", label="chosen n_estimators"); ax.legend(); ax.set_xlabel("boosting round")
save(fig, "xgb_learning_curve"); plt.show()
print(lc.iloc[[0, 4, 9, 19, 49, 99, 199, 299]].round(4).to_string(index=False))'''),
        md("## Thresholds (validation only)"),
        code('''thr = pd.read_csv(RES / "tuning_thresholds.csv"); rk = pd.read_csv(RES / "tuning_rank_rules.csv")
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for m, g in thr.groupby("model"):
    axes[0].plot(g.threshold, g.precision, label=f"{m} precision"); axes[0].plot(g.threshold, g.share_positive, ls="--", label=f"{m} share predicted")
axes[0].legend(); axes[0].set_title("absolute probability thresholds")
for m, g in rk.groupby("model"):
    axes[1].plot(g.rank_pct_above, g.precision, marker="o", label=m)
axes[1].legend(); axes[1].set_title("per-bar rank cut-off: precision")
save(fig, "thresholds"); plt.show()
thr[thr.share_positive >= 0.05].sort_values("precision", ascending=False).groupby("model").head(3)'''),
        md("Absolute thresholds are fragile: the level of predicted probabilities drifts with the "
           "market regime, so the same threshold can select a very different share of rows "
           "on test. Scoring test rows with the train-only model shows the same jump as the "
           "refit model (e.g. crypto RF, train-only model: 6.1% of validation rows vs 16.4% of "
           "test rows above 0.56; stocks RF: 9.5% vs 3.2% above 0.63), so this is mainly a "
           "regime shift in the "
           "inputs, not refit miscalibration. The per-bar rank rules (`pred12`/`pred13`) "
           "keep the selection rate fixed."),
        md("## Metrics on validation and test"),
        code('''m = pd.read_csv(RES / "model_metrics.csv")
cols = ["pred", "share_positive_pred", "precision", "base_rate", "precision_minus_base", "recall", "roc_auc"]
for split in ("validation", "test"):
    print(f"--- {split} ---"); display(m[m.split == split][cols].round(4))'''),
        code('''w = m.pivot(index="pred", columns="split", values="precision_minus_base")
fig, ax = plt.subplots(figsize=(9, 5)); w[["validation", "test"]].sort_values("validation").plot.barh(ax=ax)
ax.axvline(0, color="k", lw=1); ax.set_title("precision minus base rate"); save(fig, "precision_vs_base"); plt.show()'''),
        md("## Feature importances (train+validation models)"),
        code('''fi = pd.read_csv(RES / "feature_importances.csv")
fig, axes = plt.subplots(1, 3, figsize=(16, 6))
for ax, (mname, g) in zip(axes, fi.groupby("model")):
    g.head(15).iloc[::-1].plot.barh(x="feature", y="importance", ax=ax, legend=False); ax.set_title(mname)
plt.tight_layout(); save(fig, "feature_importances"); plt.show()'''),
        md("## Latest predictions (`make_inference`)"),
        code('''from src.train import TrainModel
tm = TrainModel(MARKET); tm.prepare_dataframe(); tm.load()
tm.make_inference(model="xgb", top=10)'''),
    ]


# --------------------------------------------------------------------------- simulation
def sim_cells():
    return [
        md("# 03 · Trading simulation — `{MARKET}`\n\nRun by `python -m src.simulate {MARKET}`; "
           "this notebook loads the results. Costs: see `config.COSTS`. Every strategy "
           "parameter was chosen on VALIDATION (train-only model probabilities) and then "
           "frozen before scoring TEST.\n\n**Changes made after test results had been "
           "seen** (stated for transparency): (1) per-bar rank rules `pred12/13` added; "
           "(2) stock models retrained after fixing missing pre-2019 index / macro data; "
           "(3) an optional absolute-probability filter added to the strategy sweep; "
           "(4) bug fixes: the long-short strategy now opens shorts only alongside an equal "
           "number of longs, and the concentrated variants use `top_k = k`. None of these "
           "used test results to pick parameters; for crypto, change (3) made the "
           "validation-selected strategy of that time worse on test (−40% to −75%).\n\n"
           "**Changes made after an independent review** (the test results had been seen "
           "before; details in `reports/review_findings.md`): volatility-regime thresholds "
           "are fitted on train rows only; the stock BTC features (constant 0 over the whole "
           "stock training period) were removed; split dates are frozen in "
           "`config.SPLIT_DATES`; shorts pay the entry fee and are force-covered when their "
           "collateral is lost; the strategy chosen on validation must make at least "
           "`config.MIN_TRADES` validation trades and is ranked by Sharpe (simpler "
           "configuration on ties). Models, strategies and every number below were "
           "regenerated after these changes; no parameter was picked using test results.\n\n"
           "**Second round of review changes** (decided on distribution / sample-size grounds, "
           "not on test results): price-level lecture columns (`sma*`, `macd*`, `apo`, `mom`, "
           "`atr`, `obv`, `ad`) are no longer model inputs and are replaced by scale-free "
           "versions (`*_to_close`, `*_zscore_*`), because their test values lay largely "
           "outside the training range; the XGBoost search is restricted to shallow, strongly "
           "regularised trees with a floor of 50 trees; and the **score model** used by the "
           "strategies is now the model with the highest mean walk-forward AUC over the folds "
           "that end before the test period starts (table below), so its choice never uses "
           "test data."),
        code(SETUP),
        code('''print("costs:", config.COSTS[MARKET])
frozen = json.load(open(RES / "frozen_params.json"))
print("score model:", frozen["score_model"], "| best strategy on validation:", frozen["best_on_validation"])
print("score model rule: highest mean walk-forward AUC over folds that end before the test period")
display(pd.read_csv(RES / "score_model_choice.csv").round(4))'''),
        md("## 1. Vector simulations (course style, approximate timing)\n\n`net_approx` enters "
           "at the signal bar's close (as in the course); `net_next_open` enters at the next "
           "bar's open, which is what the exact simulator does."),
        code('''vec = pd.read_csv(RES / "vector_sims.csv")
cols = ["pred", "sim", "trades", "avg_trades_per_day", "net_approx", "net_next_open", "net_per_trade", "capital_75pct", "cagr_approx"]
for split in ("validation", "test"):
    print(f"--- {split} ---"); display(vec[vec.split == split][cols].round(3))'''),
        code('''fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, split in zip(axes, ("validation", "test")):
    v = vec[(vec.split == split) & vec.cagr_approx.notna()]
    for sim, mk in (("sim1", "o"), ("sim2", "s")):
        g = v[v.sim == sim]
        ax.scatter(g.avg_trades_per_day, g.cagr_approx, s=np.clip(g.trades / g.trades.max() * 800, 20, 800), alpha=0.5, marker=mk, label=sim)
        for _, r in g.iterrows():
            ax.annotate(r.pred.split("_")[0], (r.avg_trades_per_day, r.cagr_approx), fontsize=7)
    ax.axhline(0, color="k", lw=1); ax.set_xscale("log"); ax.set_xlabel("avg trades per day"); ax.set_ylabel("approx CAGR"); ax.set_title(split); ax.legend()
save(fig, "vector_bubble"); plt.show()'''),
        md("## 2. Exact simulation: parameter sweeps (validation only)"),
        code('''sw = pd.read_csv(RES / "strategy_sweeps_validation.csv")
show = ["strategy", "threshold", "abs_threshold", "top_k", "rebalance_every_bars", "weighting", "stop_loss", "take_profit", "short_stop", "regime_filter", "cagr", "sharpe", "max_drawdown", "trades"]
display(sw[show].round(3))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("threshold", "abs_threshold", "top_k", "rebalance_every_bars", "weighting", "stop_loss", "take_profit", "short_stop", "max_positions", "side", "regime_filter")} for k, v in frozen.items() if isinstance(v, dict)}, indent=1))'''),
        md("## 3. Frozen strategies vs benchmarks"),
        code('''sm = pd.read_csv(RES / "strategy_metrics.csv")
cols = ["strategy", "kind", "total_return", "cagr", "ann_vol", "sharpe", "max_drawdown", "calmar", "win_rate", "trades", "avg_trades_per_day", "time_in_market", "best_on_validation"]
for split in ("validation", "test"):
    print(f"--- {split} ---"); display(sm[sm.split == split][cols].round(3))'''),
        code('''eq = pd.read_parquet(RES / "equity_curves.parquet")
fig, axes = plt.subplots(2, 1, figsize=(12, 9))
for ax, split in zip(axes, ("validation", "test")):
    for c in [c for c in eq.columns if c.startswith(split + "|")]:
        name = c.split("|")[1]; s = eq[c].dropna()
        bench = name in ("buy_hold_btc", "buy_hold_spy_total_return", "equal_weight_buy_hold", "cash")
        ax.plot(s.index, s, lw=2.2 if bench else 1.1, ls="--" if bench else "-", label=name)
    ax.set_title(f"equity curves, {split} (start 10,000)"); ax.legend(fontsize=7, ncol=3)
plt.tight_layout(); save(fig, "equity_curves"); plt.show()'''),
        code('''w1, w2 = (720, 2160) if MARKET == "crypto" else (63, 252)
best = frozen["best_on_validation"]
bench_name = "buy_hold_btc" if MARKET == "crypto" else "buy_hold_spy_total_return"
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, w in zip(axes, (w1, w2)):
    for name in (best, bench_name, "equal_weight_buy_hold"):
        s = eq[f"test|{name}"].dropna(); ax.plot(s.index, s / s.shift(w) - 1, label=name)
    ax.axhline(0, color="k", lw=1); ax.set_title(f"rolling {w}-bar return (test)"); ax.legend(fontsize=7)
save(fig, "rolling_returns"); plt.show()'''),
        md("## 3b. Walk-forward robustness (expanding window, `src/walk_forward.py`)\n\n"
           "Five folds over the whole history; hyperparameters and strategy (a) parameters "
           "stay frozen (chosen on validation) and the models are refit on all bars before "
           "each fold. One choice is made from it: the score model (highest mean AUC over the "
           "folds marked `ends_before_test`). Otherwise it is evidence about stability: folds "
           "that overlap validation are in-sample for the strategy parameters, and the last "
           "fold overlaps the test period."),
        code('''wf = pd.read_csv(RES / "walk_forward.csv", parse_dates=["test_start", "test_end"])
show = [c for c in wf.columns if c.endswith(("_auc", "_lift_top10")) or c in ("fold", "test_start", "test_end", "ends_before_test", "base_rate", "strategy_total_return", "strategy_cagr", "strategy_sharpe", "strategy_trades", "ew_total_return", "ew_cagr", "strategy_minus_ew_cagr")]
display(wf[show].round(4))
from IPython.display import Image
Image(str(FIG / "walk_forward.png"))'''),
        md("## 3c. Per-row vector simulation fields\n\n`sim1_gross_rev_predN`, `sim1_fees_predN`, "
           "`sim1_net_rev_predN` (and `sim2_*` for the top-k picks per bar) exist for every "
           "validation / test row and sum to the summary table of section 1."),
        code('''rows = pd.read_parquet(RES / "vector_sims_rows.parquet")
print(rows.shape)
display(rows[rows.filter(like="sim1_gross").ne(0).any(axis=1)].head(5))
tot = rows.groupby("split")[[c for c in rows.columns if "_net_rev_" in c]].sum().T
v = vec.assign(key=vec["sim"] + "_net_rev_" + vec["pred"].str.split("_").str[0]).pivot(index="key", columns="split", values="net_approx")
print("per-row sums equal the summary table:", np.allclose(tot.loc[v.index, v.columns], v, rtol=1e-4, atol=0.5))
display(tot.head(6).round(1))'''),
        md("## 4. Long-short: worst short trades"),
        code('''tr = pd.read_parquet(RES / "trades.parquet")
shorts = tr[(tr.side == "short") & (tr.split == "test")].sort_values("return")
print(f"test short trades: {len(shorts)}, win rate {(shorts.pnl > 0).mean():.3f}, mean return {shorts['return'].mean():.4f}")
shorts.head(10)[["symbol", "signal_ts", "entry_price", "exit_price", "return", "reason", "bars_held"]]'''),
        md("## 5. Where does the model's edge concentrate? (test, top-10% picks per bar of the score model)"),
        code('''model = frozen["score_model"]
from src.simulate import load_predictions
p = load_predictions(MARKET)
t = p[(p.split == "test") & p.has_target].copy()
t["rank"] = t.groupby("ts")[f"proba_{model}"].rank(pct=True, method="first")
picks = t[t["rank"] > 0.9]
base = t["is_positive_growth_future"].astype(float).mean()
print(f"test base rate {base:.4f} | precision of top-10% picks {picks.is_positive_growth_future.astype(float).mean():.4f} | picks {len(picks):,}")
def prec(by):
    g = picks.groupby(by, observed=True)["is_positive_growth_future"].agg(["mean", "count"])
    b = t.groupby(by, observed=True)["is_positive_growth_future"].mean().rename("base")
    return g.join(b).assign(edge=lambda d: d["mean"] - d["base"]).round(4)
dims = ["month", "weekday", "volatility_regime"] + (["hour", "fear_greed_class"] if MARKET == "crypto" else [])
for d in dims:
    print(f"\\n--- by {d} ---"); print(prec(d).to_string())'''),
        code('''bs = prec("symbol").sort_values("edge")
print("weakest symbols:"); print(bs.head(8).to_string()); print("strongest symbols:"); print(bs.tail(8).to_string())'''),
        md("### 20 worst false positives (highest-scored picks that lost the most)"),
        code('''ctx = [c for c in ["rsi", "volatility", "growth_24h", "growth_5d", "btc_growth_24h", "sp500_growth_5d", "fear_greed", "vix_close", "market_breadth_24h", "market_breadth_21d", "volatility_regime"] if c in t.columns]
fp = picks[picks.is_positive_growth_future == 0].sort_values("growth_future_h").head(20)
fp[["symbol", "ts", f"proba_{model}", "growth_future_h", "future_min_low"] + ctx].round(3)'''),
        md("## Findings, improvement ideas and limitations\n\n_(filled in after reviewing the outputs; see the next cell)_"),
    ]


# --------------------------------------------------------------------------- end-to-end workflow
WORKFLOW_SETUP = """import sys, os, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
warnings.filterwarnings("ignore")
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
import config
from src import pipeline"""


def workflow_cells():
    """Notebook 00: calls only functions from the .py modules, both markets."""
    return [
        code('FAST = True   # True: stored data / models only (snapshot). False: download + transform from the APIs\n'
             'RETRAIN = False   # only with FAST = False: retune and refit all models (~30 min)\n'
             'MARKETS = ["crypto", "us_stocks"]'),
        md("# 00 · End-to-end workflow (both markets)\n\n"
           "Every step calls a function from `src/pipeline.py` (the same functions `main.py` uses):\n\n"
           "1. incremental download (`pipeline.fetch`) → 2. transform (`pipeline.transform`) → "
           "3. (re)train or load models and predict (`pipeline.train`, `pipeline.refresh_predictions`, "
           "`pipeline.make_signals`) → 4. simulate (`pipeline.simulate`) → 5. latest new trades.\n\n"
           "With `FAST = True` steps 1–2 and the training are skipped: the stored features, models and "
           "predictions in `data/` (restored with `python scripts/download_snapshot.py`) are used. "
           "Educational project, not investment advice."),
        code(WORKFLOW_SETUP),
        md("## 1. Incremental download"),
        code('''if FAST:
    print("FAST mode: download skipped; data freshness:")
    for m in MARKETS: print(" ", m, pipeline.data_freshness(m))
else:
    for m in MARKETS: print(m, pipeline.fetch(m))'''),
        md("## 2. Transform (incremental features)"),
        code('''if FAST:
    print("FAST mode: transform skipped (stored feature tables are used)")
else:
    for m in MARKETS: print(m, pipeline.transform(m))'''),
        md("## 3. Load the models and predict the newest bar\n\nThe score model and decision rules "
           "are those of the strategy chosen on validation (`frozen_params.json`). The score model "
           "itself was chosen by mean walk-forward AUC over the folds that end before the test period."),
        code('''signals = {}
for m in MARKETS:
    if not FAST and RETRAIN:
        pipeline.train(m)
    if not FAST:
        pipeline.refresh_predictions(m)
    signals[m] = pipeline.make_signals(m)
    s = signals[m]
    print(f"{m}: bar {s.ts.iloc[0]}, strategy {s.strategy.iloc[0]}, BUY: {s[s.action == 'BUY'].symbol.tolist()}"
          + ("  (regime filter off: stay in cash)" if (s.action == "regime_off").any() else ""))
    display(s.head(8))'''),
        md("## 4. Simulate (vector + exact simulations, frozen validation-chosen parameters)"),
        code('''for m in MARKETS:
    met = pipeline.simulate(m)
    show = met[met.strategy.isin(met.loc[met.best_on_validation, "strategy"].unique()) | (met.kind == "benchmark")]
    print(f"--- {m}: strategy chosen on validation vs benchmarks ---")
    display(show[["strategy", "split", "kind", "total_return", "cagr", "sharpe", "max_drawdown", "trades"]].round(3))'''),
        md("## 5. Latest new trades\n\nSignals for the newest bar (to be entered at the next bar's "
           "open and held for `hold_bars`), and the last trades of the simulated strategy."),
        code('''for m in MARKETS:
    s = signals[m]
    print(f"--- {m}: new trades at the next open ---")
    display(s[s.action == "BUY"][["ts", "symbol", "close", "score", "rank", "strategy", "hold_bars"]])
    tr = pd.read_parquet(config.DATA_DIR / "results" / m / "trades.parquet")
    best = json.load(open(config.DATA_DIR / "results" / m / "frozen_params.json"))["best_on_validation"]
    last = tr[(tr.strategy == best) & (tr.split == "test")].sort_values("entry_ts").tail(5)
    print(f"--- {m}: last simulated trades of {best} ---")
    display(last[["symbol", "entry_ts", "exit_ts", "entry_price", "exit_price", "return", "reason"]].round(4))'''),
        md("## Run log"),
        code('''import duckdb
with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
    tables = con.execute("SELECT table_name FROM information_schema.tables").df().table_name.tolist()
    display(con.execute("SELECT * FROM run_log ORDER BY run_ts DESC LIMIT 10").df() if "run_log" in tables
            else "no runs logged yet (main.py writes them)")'''),
    ]


def build_workflow(execute: bool = True) -> None:
    """Write and execute notebooks/00_end_to_end_workflow.ipynb."""
    nb = nbf.v4.new_notebook()
    nb.cells = workflow_cells()
    path = NB_DIR / "00_end_to_end_workflow.ipynb"
    nbf.write(nb, path)
    if execute:
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                        "--execute", "--inplace", "--ExecutePreprocessor.timeout=3600",
                        str(path)], check=True)
        print("executed", path.name)


def v2_cells():
    return [
        md("# 04 · Strategy v2: regime-based core + satellite — `{MARKET}`\n\n"
           "An ADDITION to v1 (notebooks 00-03 and their results are unchanged). Rules, every "
           "candidate value and the protocol were pre-registered in `config_v2.yaml` before any v2 "
           "number was computed; the grid was evaluated on the **development period only** "
           "(before the test start), the chosen configuration was frozen with a timestamp, and the "
           "**test period was run exactly once**. This notebook only reads the saved result files "
           "(`data/results/{MARKET}/v2_*`); it never re-runs the test.\n\n"
           "**Caveats, stated up front.** (1) The design was made with general knowledge of how the "
           "test years went and after the v1 test results had been seen, so the test run is not "
           "fully clean evidence; only forward paper trading from the freeze date on is. (2) The "
           "universe is today's listed names (survivorship bias), which flatters any stock or coin "
           "selection over the past. (3) Cash earns 0%. Educational project, not investment advice."),
        code(SETUP),
        code('''import yaml
from src import regime as rg
cfg2 = yaml.safe_load(open(ROOT / "config_v2.yaml"))
fz = cfg2["frozen"][MARKET]; cm = cfg2["markets"][MARKET]
print("status:", cfg2["status"], "| pre-registered:", cfg2["preregistered_at"])
print("frozen at:", fz["frozen_at"], "| test run at:", fz.get("test_run_at"))
print("development:", cm["dev_start"], "->", cm["test_start"], "| test:", cm["test_start"], "->", fz["test_end"])
{k: fz[k] for k in ("signal", "ml_model", "version", "sma", "high_vol_q", "n", "grid_cells_tried",
                    "dev_sharpe", "dev_neighbourhood_sharpe", "dev_rank_by_own_sharpe")}'''),
        md("## Rules\n\n* **Regime** of the market proxy M (US: SPY total return; crypto: BTCUSDT daily "
           "bars at UTC 00:00) at each decision point (US: last trading day of the week; crypto: "
           "daily): R1 calm bull (above both SMAs, volatility not high), R2 volatile bull (above "
           "both, high volatility), R3 mixed (above one SMA), R4 bear (below both). High volatility "
           "= 20-day realised volatility at or above the chosen percentile of its trailing 3 years "
           "(crypto 2 years). A new regime is adopted only after 2 consecutive decision points.\n"
           "* **Allocation** core / satellite / cash per regime (version B = table, version A = core "
           "fixed at its R1 level and only the satellite gated). Decided at the close of t, traded "
           "at the open of t+1; quarterly drift check with a 5-point band; costs on every move.\n"
           "* **Core** = buy and hold M. **Satellite** = top N names by the ranking signal, kept "
           "while their rank stays within the exit band, inverse-volatility weights with a per-name "
           "cap, re-weighted at each rebalance only when off target by more than 5 points, and "
           "entered only when the expected excess return (score-decile map fitted on development "
           "data) exceeds 2 x the round-trip cost. No leverage."),
        code('''pd.DataFrame(cm["allocation"], index=["core %", "satellite %", "cash %"]).T'''),
        md("## Relative-target model (walk-forward on the development period)\n\n"
           "Target `is_outperform_future`: growth over the horizon above the cross-sectional median "
           "of the universe at the same bar. Expanding-window walk-forward, embargo = horizon, v1 "
           "hyperparameters; one final model on all pre-test rows scores the test period."),
        code('''folds = pd.read_csv(RES / "v2_ml_folds.csv")
summary = folds.groupby("model").agg(folds=("auc", "size"), mean_auc=("auc", "mean"),
    min_auc=("auc", "min"), max_auc=("auc", "max"), mean_lift_top10=("lift_top10", "mean"),
    share_folds_auc_above_half=("auc", lambda a: (a > 0.5).mean()))
display(summary.round(4))
fig, ax = plt.subplots()
for m, g in folds.groupby("model"):
    ax.plot(pd.to_datetime(g["fold_start"]), g["auc"], marker="o", label=m)
ax.axhline(0.5, color="k", lw=1); ax.set_title(f"{MARKET}: walk-forward AUC of the relative target per fold")
ax.legend(); save(fig, "v2_ml_auc_folds"); plt.show()'''),
        md("## Development grid (pre-registered values only)"),
        code('''grid = pd.read_csv(RES / "v2_grid_dev.csv")
print(f"cells tried: {len(grid)}")
cols = ["cell", "signal", "version", "sma", "high_vol_q", "n", "sharpe", "neighbourhood_sharpe",
        "cagr", "max_drawdown", "satellite_monthly_turnover"]
display(grid.sort_values("neighbourhood_sharpe", ascending=False)[cols].head(10).round(3))
display(grid.pivot_table(index=["signal", "version"], columns="n", values="sharpe", aggfunc="mean").round(3))'''),
        md("## Development period: frozen configuration vs comparators\n\n"
           "Comparators over identical windows and capital: (a) buy and hold M; (b) a static core + "
           "cash mix with the same average exposure as v2; (c) M with the long-SMA gate alone; "
           "(d) the v1 chosen strategy (its stored validation curve, which overlaps only part of "
           "the development period, and whose parameters were chosen on it). Rows with cost_mult 2 "
           "and extra_delay_bars 1 are the stress tests."),
        code('''cols = ["strategy", "cost_mult", "extra_delay_bars", "total_return", "cagr", "sharpe",
        "max_drawdown", "exposure_capital", "turnover", "costs_pct_gross_profit", "worst_month",
        "information_ratio", "satellite_monthly_turnover", "note"]
dev = pd.read_csv(RES / "v2_dev_metrics.csv")
display(dev[[c for c in cols if c in dev.columns]].round(3))
display(pd.read_csv(RES / "v2_dev_regime_breakdown.csv").round(3))'''),
        code('''def curves_plot(split):
    cv = pd.read_parquet(RES / f"v2_{split}_curves.parquet")
    cv = cv / cv.bfill().iloc[0] * 10_000
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for c in cv.columns:
        lw = 2.2 if c == f"v2_{fz['version']}" else 1.1
        a1.plot(cv.index, cv[c], lw=lw, label=c)
        a2.plot(cv.index, cv[c] / cv[c].cummax() - 1, lw=lw)
    a1.set_yscale("log"); a1.legend(fontsize=8); a1.set_title(f"{MARKET} {split}: equity (log) and drawdown")
    save(fig, f"v2_{split}_equity_drawdown"); plt.show()
curves_plot("dev")'''),
        md("## Regime timeline"),
        code('''reg = pd.read_parquet(RES / "v2_regimes.parquet")
M = rg.market_proxy(MARKET)["close"]
colors = {"R1": "tab:green", "R2": "tab:olive", "R3": "tab:orange", "R4": "tab:red"}
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(M.index, M, color="k", lw=0.8); ax.set_yscale("log")
lab = reg["regime"].reindex(M.index).ffill()
for r_, c in colors.items():
    ax.fill_between(M.index, M.min(), M.max(), where=(lab == r_), color=c, alpha=0.18, step="post",
                    label=f"{r_} {rg.REGIME_NAMES[r_]}")
ax.axvline(pd.Timestamp(cm["dev_start"]), color="b", ls="--", lw=1)
ax.axvline(pd.Timestamp(cm["test_start"]), color="m", ls="--", lw=1.5)
ax.legend(fontsize=8, loc="upper left"); ax.set_title(f"{MARKET}: regime of M (blue: development start, magenta: test start)")
save(fig, "v2_regime_timeline"); plt.show()
print(lab.dropna().value_counts(normalize=True).round(3))'''),
        md("## Test period: the single run of the frozen configuration"),
        code('''test = pd.read_csv(RES / "v2_test_metrics.csv")
display(test[[c for c in cols if c in test.columns]].round(3))
display(pd.read_csv(RES / "v2_test_regime_breakdown.csv").round(3))
curves_plot("test")'''),
        md("### Pass criteria (test period, after costs, vs buy and hold of M)"),
        code('''pf = pd.read_csv(RES / "v2_test_pass_fail.csv")
display(pf)
print(f"passed {int(pf['pass'].sum())} of {len(pf)} criteria")'''),
        md("## Dividend sleeve (US only)"),
        code('''p = RES / "v2_dividend_dev.csv"
if p.exists():
    display(pd.read_csv(p).round(4))
else:
    print("not applicable for this market (the dividend sleeve is US only)")'''),
        md("## Latest regime and target allocation"),
        code('''a = pd.read_csv(ROOT / "reports" / f"latest_allocation_{MARKET}.csv")
a'''),
    ]


TEMPLATES = {"01_eda": eda_cells, "02_modeling": modeling_cells, "03_simulation": sim_cells,
             "04_strategy_v2": v2_cells}


def build(prefix_filter: str = "", findings: dict | None = None) -> None:
    """Write and execute every notebook for every market."""
    for name, fn in TEMPLATES.items():
        if not name.startswith(prefix_filter):
            continue
        for market in MARKETS:
            nb = nbf.v4.new_notebook()
            cells = [code(f'MARKET = "{market}"  # parameter: "crypto" or "us_stocks"')] + fn()
            for c in cells:
                c.source = c.source.replace("{MARKET}", market)
            extra = NB_DIR / f"{name}_{market}_findings.md"
            if extra.exists():
                cells.append(md(extra.read_text()))
            nb.cells = cells
            path = NB_DIR / f"{name}_{market}.ipynb"
            nbf.write(nb, path)
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
                            "--execute", "--inplace", "--ExecutePreprocessor.timeout=1800",
                            str(path)], check=True)
            print("executed", path.name)


if __name__ == "__main__":
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    if prefix in ("", "00"):
        build_workflow()
    if prefix != "00":
        build(prefix)
