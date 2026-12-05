"""Monitoring dashboard: today's Strategy v2 allocation, v1 signals, results vs benchmarks.

Run:  streamlit run dashboard/app.py
Reads only result files written by the pipeline (data/results, reports/, data/market.duckdb);
nothing is trained or simulated here. Educational project, not investment advice.

Layout (top to bottom): "Today at a glance" (regime, v2 target allocation, plain-language
reading), "Model signals today" (v1 baseline BUY list), "How good is this?" (test results
vs benchmarks, equity curves, regime timeline), then tabs with the detailed tables.
"""

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402

st.set_page_config(page_title="Algo-trading capstone", layout="wide")


def _restore_results_if_missing() -> None:
    """On a fresh host (e.g. Streamlit Community Cloud) fetch the small results snapshot.

    Uses the RESULTS_SNAPSHOT_URL secret / environment variable (link to
    sma_capstone_results.zip from ``scripts/make_snapshot.py --results-only``).
    """
    import os
    import zipfile
    if (config.DATA_DIR / "results").exists():
        return
    url = os.environ.get("RESULTS_SNAPSHOT_URL")
    try:
        url = url or st.secrets.get("RESULTS_SNAPSHOT_URL")
    except Exception:  # noqa: BLE001 - no secrets file locally
        pass
    if not url:
        return
    sys.path.insert(0, str(ROOT / "scripts"))
    from download_snapshot import download
    dest = ROOT / "snapshot" / "sma_capstone_results.zip"
    with st.spinner("downloading results snapshot..."):
        download(url, dest)
        with zipfile.ZipFile(dest) as z:
            root = ROOT.resolve()
            for name in z.namelist():
                if root not in (root / name).resolve().parents:
                    raise RuntimeError(f"unsafe path in snapshot: {name}")
            z.extractall(ROOT)


_restore_results_if_missing()

# ============================================================================ helpers
PROXY = {"crypto": "BTC", "us_stocks": "SPY"}
MARKET_LABEL = {"crypto": "Crypto (hourly, 40 coins)", "us_stocks": "US stocks (daily, 189 names)"}
REGIME_TEXT = {
    "R1": "Uptrend, calm",
    "R2": "Uptrend, high volatility",
    "R3": "Mixed trend",
    "R4": "Downtrend",
}
REGIME_WHY = {
    "R1": "the price is above both of its moving averages and volatility is normal",
    "R2": "the price is above both moving averages but volatility is high",
    "R3": "the price is above only one of its two moving averages",
    "R4": "the price is below both of its moving averages",
}
REGIME_COLORS = {"R1": "#2e7d32", "R2": "#9ccc65", "R3": "#ffb300", "R4": "#c62828"}
COMPONENT_COLORS = {"core": "#1565c0", "satellite": "#7e57c2", "cash": "#9e9e9e"}


def read_csv(path: Path, **kw) -> pd.DataFrame | None:
    return pd.read_csv(path, **kw) if path.exists() else None


def read_parquet(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def pct(x: float) -> str:
    return f"{x:+.1%}"


def freshness(market: str) -> tuple[pd.Timestamp | None, float | None, pd.DataFrame | None]:
    """Latest stored bar, its age in hours and the recent run log (None when unavailable)."""
    try:
        import duckdb
        table, col = (("klines", "open_time") if market == "crypto" else ("stocks_daily", "date"))
        with duckdb.connect(str(config.DB_PATH), read_only=True) as con:
            last = pd.Timestamp(con.execute(f"SELECT max({col}) FROM {table}").fetchone()[0])
            has_log = con.execute("SELECT count(*) FROM information_schema.tables "
                                  "WHERE table_name = 'run_log'").fetchone()[0]
            runs = con.execute("SELECT * FROM run_log WHERE market = ? ORDER BY run_ts DESC LIMIT 20",
                               [market]).df() if has_log else None
        age = (pd.Timestamp.now(tz="UTC").tz_localize(None) - last).total_seconds() / 3600
        return last, age, runs
    except Exception:  # noqa: BLE001 - shown as a message below
        return None, None, None


# ============================================================================ header
market = st.sidebar.radio("Market", ["us_stocks", "crypto"],
                          format_func=lambda m: MARKET_LABEL[m])
st.sidebar.caption("All numbers come from the pipeline's stored result files. "
                   "Refresh them with `python main.py --market all --mode fast`.")
res = config.DATA_DIR / "results" / market
rep = config.PROJECT_DIR / "reports"
fig_dir = config.REPORTS_DIR / market

st.title("Algo-trading capstone")
st.warning("**Educational course project.** Everything below is a model output or a backtest "
           "on past data. It is not financial advice and not a recommendation to buy or sell.",
           icon="⚠️")

with st.expander("How to read this dashboard"):
    st.markdown(f"""
- **Today at a glance** shows what **Strategy v2** (the project's main strategy) would hold now.
  It first decides the *market regime* of {PROXY[market]} from two moving averages and recent
  volatility, then splits the portfolio into a **core** position in {PROXY[market]}, a small
  **satellite** of top-ranked names, and **cash**. In a downtrend it holds more cash.
- **Model signals today** lists the **v1** machine-learning BUY signals for the newest bar. v1 is
  kept as the baseline: on the test period it did **not** beat simply holding {PROXY[market]}.
- **How good is this?** compares both versions with buy-and-hold on the test period (data the
  strategies were not tuned on), after trading costs. Look at the *delta* under each number:
  green means better than buy-and-hold.
- The tabs at the bottom hold the detailed tables (pipeline health, model metrics, all
  strategies, walk-forward, v2 details).
""")

# ============================================================================ today at a glance
st.header("Today at a glance")
last, age, runs = freshness(market)
alloc = read_csv(rep / f"latest_allocation_{market}.csv")
regimes = read_parquet(res / "v2_regimes.parquet")

if alloc is None:
    st.info(f"No Strategy v2 allocation yet: run `python main.py --market {market} --mode fast`.")
else:
    a0 = alloc.iloc[0]
    reg = str(a0["regime"])
    high_vol = None
    if regimes is not None and "high_vol" in regimes:
        hv = regimes["high_vol"].dropna()
        high_vol = bool(hv.iloc[-1]) if len(hv) else None
    reg_text = REGIME_TEXT.get(reg, reg).split(",")[0]
    vol_text = None if high_vol is None else ("high volatility" if high_vol else "normal volatility")

    c1, c2, c3, c4, c5 = st.columns([1.3, 1.6, 1, 1, 1])
    c1.metric("Latest data", str(last.date()) if last is not None else str(a0["ts"]),
              help=(f"latest stored bar {last} UTC, {age:,.1f} hours old" if last is not None
                    else "database not available"))
    c2.metric("Market regime", reg_text, vol_text, delta_color="off", delta_arrow="off",
              help=f"{reg} ({a0['regime_name']}), decided on {a0['ts']}")
    c3.metric(f"Core ({PROXY[market]})", f"{a0['target_core']:.0%}")
    c4.metric("Satellite", f"{a0['target_satellite']:.0%}")
    c5.metric("Cash", f"{a0['target_cash']:.0%}")

    sat = alloc[(alloc["component"] == "satellite") & (alloc["weight_in_portfolio"] > 0)]
    sentence = (f"**Reading:** Strategy v2 targets {a0['target_core']:.0%} in {PROXY[market]}, "
                f"{a0['target_satellite']:.0%} in satellite names and {a0['target_cash']:.0%} in cash, "
                f"because {REGIME_WHY.get(reg, 'of the current regime')}.")
    if a0["target_satellite"] == 0:
        sentence += " In this regime the satellite is switched off, so no individual names are bought."
    else:
        sentence += " Satellite names: " + ", ".join(
            f"{r.symbol} {r.weight_in_portfolio:.0%}" for r in sat.itertuples()) + "."

    left, right = st.columns([1, 2])
    pie = pd.DataFrame({"component": ["core", "satellite", "cash"],
                        "weight": [a0["target_core"], a0["target_satellite"], a0["target_cash"]]})
    pie = pie[pie["weight"] > 0]
    left.altair_chart(
        alt.Chart(pie).mark_arc(innerRadius=55).encode(
            theta="weight:Q",
            color=alt.Color("component:N", legend=alt.Legend(orient="bottom"),
                            scale=alt.Scale(domain=list(COMPONENT_COLORS),
                                            range=list(COMPONENT_COLORS.values()))),
            tooltip=["component", alt.Tooltip("weight:Q", format=".0%")]).properties(height=230),
        width="stretch")
    right.markdown(sentence)
    right.caption("The regime is confirmed only after it shows on two decision points in a row, "
                  "and orders are placed at the next open. The candidate satellite names are in "
                  "the *Strategy v2 details* tab.")

# ============================================================================ v1 signals
st.header("Model signals today (v1 baseline)")
sig = read_csv(rep / f"latest_signals_{market}.csv")
fp = res / "frozen_params.json"
params = json.loads(fp.read_text()) if fp.exists() else {}
chosen = params.get("best_on_validation")
p = params.get(chosen, {}) if chosen else {}
if sig is None:
    st.info(f"No signals yet: run `python main.py --market {market} --mode fast`.")
else:
    buys = sig[sig["action"] == "BUY"]
    st.caption(
        f"A **BUY** means the {params.get('score_model', 'model').upper()} model's probability that "
        f"the price is higher after {int(sig['hold_bars'].iloc[0])} bars is above the threshold "
        f"({p.get('abs_threshold', '?')}) and in the top part of today's ranking (rank ≥ "
        f"{p.get('threshold', '?')}). Strategy `{chosen}` would hold each for "
        f"{int(sig['hold_bars'].iloc[0])} bars. This is the v1 baseline: on the test period it did "
        f"**not** beat buy-and-hold of {PROXY[market]} (see below).")
    if buys.empty:
        st.info(f"No BUY signals for the bar {sig['ts'].iloc[0]}.")
    else:
        show = buys.rename(columns={"symbol": "ticker", "score": "predicted probability",
                                    "rank": "rank percentile", "ts": "bar"})
        show["threshold"] = p.get("abs_threshold")
        st.dataframe(show[["bar", "ticker", "close", "predicted probability", "threshold",
                           "rank percentile"]].round(4), hide_index=True, width="stretch")

# ============================================================================ how good is this
st.header("How good is this? (test period, after costs)")
try:
    from src.compare import comparison_table
    rows = comparison_table(market)
except Exception as e:  # noqa: BLE001
    rows = None
    st.info(f"Comparison not available ({type(e).__name__}); restore the snapshot first.")

if rows is not None:
    v2 = rows[rows["role"] == "headline"].iloc[0]
    v1 = rows[rows["role"] == "baseline"].iloc[0]
    bm = rows[rows["strategy"].str.startswith("Buy and hold")].iloc[0]
    for label, r in (("Strategy v2 (headline)", v2), ("v1 baseline", v1)):
        st.subheader(f"{label} vs buy and hold {PROXY[market]}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total return", pct(r["total_return"]),
                  f"{(r['total_return'] - bm['total_return']) * 100:+.1f} pp vs {PROXY[market]}")
        k2.metric("CAGR", pct(r["cagr"]), f"{(r['cagr'] - bm['cagr']) * 100:+.1f} pp")
        k3.metric("Sharpe", f"{r['sharpe']:.2f}", f"{r['sharpe'] - bm['sharpe']:+.2f}")
        k4.metric("Max drawdown", pct(r["max_drawdown"]),
                  f"{(r['max_drawdown'] - bm['max_drawdown']) * 100:+.1f} pp",
                  help="smaller loss from peak is better, so a positive delta is good")
    table = rows.copy()
    for c in ("total_return", "cagr", "max_drawdown"):
        table[c] = table[c].map(pct)
    table["sharpe"] = table["sharpe"].map(lambda x: f"{x:.2f}")
    st.dataframe(table.rename(columns={"strategy": "Strategy", "role": "Role", "total_return": "Total return",
                                       "cagr": "CAGR", "sharpe": "Sharpe", "max_drawdown": "Max drawdown"}),
                 hide_index=True, width="stretch")
    note = ("Same table as README §1.1, read from the same files: every row except the equal-weight "
            "universe is evaluated on the same daily window and capital. ")
    sm_all = read_csv(res / "strategy_metrics.csv")
    if market == "crypto" and sm_all is not None:
        t = sm_all[sm_all["split"] == "test"].set_index("strategy")
        own = t.loc[t["best_on_validation"].astype(bool), "total_return"].iloc[0]
        btc = t.loc[t.index.str.startswith("buy_hold"), "total_return"].iloc[0]
        note += (f"v1's own hourly simulation (§8, and the console output) gives {pct(own)} against "
                 f"BTC {pct(btc)}; on this daily window it is {pct(v1['total_return'])} against BTC "
                 f"{pct(bm['total_return'])}.")
    else:
        note += ("The equal-weight universe is a hard benchmark: holding every name equally did better "
                 "than both versions in the US.")
    st.caption(note)

curves = read_parquet(res / "v2_test_curves.parquet")
if curves is not None and alloc is not None:
    version = str(alloc.iloc[0]["version"])
    keep = {f"v2_{version}": "Strategy v2", "v1_chosen": "v1 baseline", "M_buy_hold": f"Buy and hold {PROXY[market]}"}
    line_colors = {"Strategy v2": "#1565c0", "v1 baseline": "#e53935", f"Buy and hold {PROXY[market]}": "#757575"}
    cv = curves[[c for c in keep if c in curves]].dropna(how="all")
    cv = (cv / cv.iloc[0] * 10_000).rename(columns=keep)
    long = cv.reset_index(names="date").melt("date", var_name="series", value_name="value")
    st.altair_chart(
        alt.Chart(long).mark_line().encode(
            x=alt.X("date:T", title=None), y=alt.Y("value:Q", title="value of 10,000 invested"),
            color=alt.Color("series:N", legend=alt.Legend(orient="bottom"),
                            scale=alt.Scale(domain=list(line_colors), range=list(line_colors.values()))),
            tooltip=["date:T", "series:N", alt.Tooltip("value:Q", format=",.0f")]).properties(height=320),
        width="stretch")
    st.caption("Growth of 10,000 on the test period. Look at whether the Strategy v2 line ends above "
               f"buy and hold of {PROXY[market]}, and how deep its dips are compared with the others.")

if regimes is not None and "regime" in regimes:
    r = regimes["regime"].dropna()
    if curves is not None:
        r = r[r.index >= curves.index.min()]
    rd = r.rename("regime").rename_axis("date").reset_index()
    rd["meaning"] = rd["regime"].map(REGIME_TEXT)
    st.subheader("Market regime over the test period")
    st.altair_chart(
        alt.Chart(rd).mark_tick(thickness=3, size=26).encode(
            x=alt.X("date:T", title=None),
            color=alt.Color("regime:N", legend=None,
                            scale=alt.Scale(domain=list(REGIME_COLORS), range=list(REGIME_COLORS.values()))),
            tooltip=["date:T", "regime:N", "meaning:N"]).properties(height=40),
        width="stretch")
    st.caption("🟩 R1 uptrend, calm · 🟢 R2 uptrend, volatile · 🟧 R3 mixed · 🟥 R4 downtrend. "
               "Strategy v2 holds the most in green periods and the most cash in red ones.")

# ============================================================================ details
st.header("Details")
t_health, t_sig, t_models, t_strats, t_wf, t_v2 = st.tabs(
    ["Pipeline health", "All v1 signals", "Model metrics", "All v1 strategies", "Walk-forward",
     "Strategy v2 details"])

with t_health:
    if last is None:
        st.warning("Database not available: restore the snapshot or run the pipeline.")
    else:
        c1, c2 = st.columns(2)
        c1.metric("latest stored bar (UTC)", str(last))
        c2.metric("age (hours)", f"{age:,.1f}")
        st.caption("Fast mode does not download new data, so the age grows until a full run.")
        if runs is not None and len(runs):
            st.subheader("Recent pipeline runs")
            st.dataframe(runs, width="stretch")

with t_sig:
    if sig is None:
        st.info("No signals yet.")
    else:
        st.caption(f"Every symbol scored for the bar {sig['ts'].iloc[0]}, strategy `{sig['strategy'].iloc[0]}`.")
        st.dataframe(sig, hide_index=True, width="stretch")

with t_models:
    mm = read_csv(res / "model_metrics.csv")
    if mm is None:
        st.info("No model metrics yet.")
    else:
        split = st.radio("split", ["validation", "test"], horizontal=True)
        st.dataframe(mm[mm["split"] == split].drop(columns="split").round(4), width="stretch")
        st.caption("Precision above the base rate means the model's picks go up more often than average.")

with t_strats:
    sm = read_csv(res / "strategy_metrics.csv")
    if sm is not None:
        cols = ["strategy", "split", "kind", "total_return", "cagr", "sharpe", "max_drawdown", "trades",
                "best_on_validation"]
        st.dataframe(sm[[c for c in cols if c in sm.columns]].round(3), width="stretch")
    eq = read_parquet(res / "equity_curves.parquet")
    if eq is not None:
        split = st.radio("equity curves", ["test", "validation"], horizontal=True)
        sub = eq[[c for c in eq.columns if c.startswith(split + "|")]].dropna(how="all")
        sub.columns = [c.split("|")[1] for c in sub.columns]
        pick = st.multiselect("series", list(sub.columns), default=list(sub.columns)[:6])
        st.line_chart(sub[pick])
        st.caption("All v1 strategy variants from the exact simulator, with the benchmarks.")

with t_wf:
    wf = read_csv(res / "walk_forward.csv")
    if wf is not None:
        st.dataframe(wf.round(4), width="stretch")
    if (fig_dir / "walk_forward.png").exists():
        st.image(str(fig_dir / "walk_forward.png"))
    st.caption("Walk-forward repeats training and testing on 5 later windows to check that the edge is stable.")

with t_v2:
    st.caption("Frozen in config_v2.yaml before its single test run; the only clean evidence is "
               "forward paper trading from the freeze date on. Universe = today's listed names "
               "(survivorship bias).")
    if alloc is not None:
        st.subheader("Current target allocation")
        st.dataframe(alloc[["component", "symbol", "weight_in_portfolio", "weight_in_satellite",
                            "rank", "score"]].round(4), hide_index=True, width="stretch")
    v2_split = st.radio("v2 period", ["test", "dev"], horizontal=True,
                        help="dev = development period (design and selection); test = single frozen run")
    v2m = read_csv(res / f"v2_{v2_split}_metrics.csv")
    if v2m is not None:
        cols = ["strategy", "cost_mult", "extra_delay_bars", "total_return", "cagr", "sharpe",
                "max_drawdown", "exposure_capital", "turnover", "costs_pct_gross_profit", "worst_month",
                "information_ratio", "satellite_monthly_turnover"]
        st.dataframe(v2m[[c for c in cols if c in v2m.columns]].round(3), width="stretch")
    pf = read_csv(res / "v2_test_pass_fail.csv")
    if pf is not None and v2_split == "test":
        st.subheader("Pass criteria (test period, after costs)")
        st.dataframe(pf, width="stretch")
    cvd = read_parquet(res / f"v2_{v2_split}_curves.parquet")
    if cvd is not None:
        st.line_chart(cvd / cvd.iloc[0] * 10_000)
        st.caption("drawdown")
        st.line_chart(cvd / cvd.cummax() - 1)
