"""Feature engineering: turn raw tables into one modelling table per market.

``TransformData(repo)`` works for both markets defined in ``config.MARKETS``:

* ``crypto``    -> ``data/features_crypto.parquet``    (hourly bars, 24-bar horizon)
* ``us_stocks`` -> ``data/features_us_stocks.parquet`` (daily bars, 5-bar horizon)

Each file has exactly one row per (symbol, ts) for every stored price bar
(stocks: bars from ``STOCKS_FEATURES_START`` on; older bars are only warm-up).
All window lengths are expressed in bars of the market, and the same functions
compute the shared features, so a single training / simulation code path can
use either file. Column groups come from ``feature_spec(market)``:

* keys + raw bar columns
* lecture-style features (growth_*, SMA, volatility, TA-Lib indicators,
  candlestick patterns)
* NEW features (``NEW_FEATURES[market]``, described in
  ``FEATURE_DESCRIPTIONS[market]``)
* categorical columns for dummies (no symbol dummies; ``symbol`` stays a column)
* targets (``growth_future_h``, ``is_positive_growth_future``,
  ``is_strong_growth_future``) and simulation-only columns (``future_*``).
  These are the ONLY columns that look into the future.

Leakage rules
-------------
* Every per-symbol calculation runs on that symbol's rows sorted by time;
  rolling windows and shifts only look backwards, except targets / ``future_*``.
* Daily side data is joined with ``merge_asof(..., allow_exact_matches=False)``
  on the calendar date of the bar, so a bar dated D only sees values dated
  strictly before D. For crypto, D is the UTC date of the hour; for stocks it
  is the trading date, so same-day index closes are never used (previous
  trading day only).
* FRED daily yields (DGS2, DGS10) are published the next business day, so
  their availability date is shifted by one day before the strict join.
* Monthly series (FEDFUNDS, core CPI) are dated by reference month and
  published in the following month; month M is treated as known from the first
  day of month M+2 and forward-filled. ``cpi_core_yoy`` is computed on the
  monthly CPI level first (the level is forward-filled across the missing
  October 2025 release, never interpolated from later data).
* Crypto Fear & Greed: previous day's value.
* Stocks have no BTC features: BTC data starts in 2020, so they would be a
  constant (filled with 0) over the whole stock training period (2000-2018)
  and only become live in validation / test.
* Volatility-regime tercile thresholds are fitted only on TRAIN rows (before
  ``config.SPLIT_DATES[market]["val_start"]``) and saved per market, so
  incremental runs reuse the same thresholds.
* Relative strength / beta / correlation of stocks vs the S&P 500 use the
  same-day index close; both closes are final at the same moment (16:00 New
  York), so nothing unknown at the bar's close is used.

Incremental mode (crypto)
-------------------------
For each symbol, ``warmup_bars`` (1,100 hours) before the last stored feature
row are reloaded as context, features are recomputed on that window plus all
new bars, and only the new rows plus the trailing ``rewrite_bars`` (48 hours,
whose targets were still NaN) are written back. Cumulative indicators (OBV,
AD) depend on where the series starts, so recomputed values are shifted by the
constant offset that makes them match the stored value on an overlapping row;
this is exact because both are running sums. A symbol with no stored rows, or
a missing feature file, triggers a full recompute. US stocks are always
recomputed in full because adjusted history changes with every dividend.

Known approximation: shifts are row-based, so across rare exchange outages
(missing hours) or market holidays "N bars" can span slightly more time.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import talib
from numpy.lib.stride_tricks import sliding_window_view

import config
from src.data_repo import DataRepository

KEY_COLUMNS = ["symbol", "ts"]
RAW_COLUMNS = {
    "crypto": ["open", "high", "low", "close", "volume", "quote_volume", "n_trades",
               "taker_buy_base", "taker_buy_quote"],
    "us_stocks": ["open", "high", "low", "close", "volume", "dividends", "stock_splits"],
}
TARGET_COLUMNS = ["growth_future_h", "is_positive_growth_future", "is_strong_growth_future"]
SIM_COLUMNS = ["future_max_high", "future_min_low", "future_min_low_next_bar"]
CUMULATIVE_COLUMNS = ["ad", "obv"]

CANDLE_PATTERNS = {
    "cdldoji": talib.CDLDOJI, "cdlhammer": talib.CDLHAMMER,
    "cdlengulfing": talib.CDLENGULFING, "cdlmorningstar": talib.CDLMORNINGSTAR,
    "cdleveningstar": talib.CDLEVENINGSTAR, "cdlshootingstar": talib.CDLSHOOTINGSTAR,
    "cdlharami": talib.CDLHARAMI, "cdlmarubozu": talib.CDLMARUBOZU,
    "cdl3whitesoldiers": talib.CDL3WHITESOLDIERS, "cdl3blackcrows": talib.CDL3BLACKCROWS,
}
TALIB_FEATURES = [
    "adx", "adxr", "apo", "aroon_down", "aroon_up", "aroonosc", "bop", "cci", "cmo",
    "dx", "macd", "macdsignal", "macdhist", "mfi", "minus_di", "plus_di", "mom",
    "ppo", "roc", "rsi", "slowk", "slowd", "fastk", "fastd", "fastk_rsi",
    "fastd_rsi", "trix", "ultosc", "willr",
    "ad", "adosc", "obv", "atr", "natr", "ht_dcperiod", "ht_dcphase", "ht_trendmode",
]
INDEX_GROWTH_NAMES = [n for n in config.INDEX_TICKERS.values() if n != "vix"]
# Lecture columns measured in price (or cumulative volume) units. Their level depends
# on the coin's / stock's price, so later periods lie far outside the training range
# (stocks: about 36% of test rows outside the train 1st-99th percentile). They stay in
# the feature table for reference but are NOT model inputs; scale-free versions
# (``*_to_close``, ``*_zscore_*``) replace them. Decided on distribution grounds only.
LECTURE_RAW_PRICE_LEVEL = ["sma10", "sma20", "macd", "macdsignal", "macdhist", "apo", "mom",
                           "atr", "obv", "ad"]
# NEW columns with the same problem (kept in the table, not used by the models)
RAW_LEVEL_NEW = {"crypto": ["avg_trade_size"], "us_stocks": ["dollar_volume"]}


def _new_feature_descriptions(market: str) -> dict[str, str]:
    """Names and one-line descriptions of the NEW features for a market."""
    c = config.MARKETS[market]
    s, bench = c["suffix"], c["benchmark"]
    bench_txt = "BTC" if bench == "btc" else "the S&P 500"
    d: dict[str, str] = {}
    if market == "crypto":
        d.update({
            "taker_buy_ratio": "Share of volume bought by takers (taker_buy_base / volume)",
            "taker_buy_ratio_24h": "24h rolling mean of taker_buy_ratio (sustained buy pressure)",
            "avg_trade_size": "Average trade size in USDT (quote_volume / n_trades)",
            "n_trades_zscore_168h": "Z-score of trade count vs its trailing 168h mean/std",
            "quote_volume_share": "Coin's share of total universe USDT volume in that hour",
        })
    else:
        d.update({
            "dollar_volume": "Traded value close * volume",
            "dollar_volume_share": "Stock's share of total universe dollar volume that day",
            "gap": "Opening gap: open / previous close",
            "div_payout": "1 on an ex-dividend date (dividend > 0)",
            "stock_split": "1 on a split date",
            "days_since_dividend": "Trading days since the last ex-dividend date",
        })
    d[f"volume_zscore_{c['zscore_window']}{s}"] = \
        f"Z-score of volume vs its trailing {c['zscore_window']}-bar mean/std"
    for w in c["rs_windows"]:
        d[f"rs_{bench}_{w}{s}"] = f"Relative strength vs {bench_txt}: growth_{w}{s} / benchmark growth"
    w = c["beta_window"]
    d[f"beta_{bench}_{w}{s}"] = f"Rolling {w}-bar beta of returns to {bench_txt} returns"
    d[f"corr_{bench}_{w}{s}"] = f"Rolling {w}-bar correlation of returns with {bench_txt}"
    for w in c["rank_windows"]:
        d[f"growth_{w}{s}_rank_pct"] = f"Percentile rank of growth_{w}{s} across the universe that bar"
    w = c["breadth_growth_window"]
    d[f"market_breadth_{w}{s}"] = f"Share of the universe with growth_{w}{s} > 1 that bar"
    d[f"universe_median_growth_{w}{s}"] = f"Median growth_{w}{s} across the universe that bar"
    if market == "us_stocks":
        sw = c["breadth_sma_window"]
        d[f"breadth_above_sma{sw}"] = f"Share of the universe closing above its {sw}-day SMA"
    e = c["extreme_window"]
    d[f"dist_{e}{s}_high"] = f"close / rolling {e}-bar max(high) - 1 (drawdown from high)"
    d[f"dist_{e}{s}_low"] = f"close / rolling {e}-bar min(low) - 1 (rally from low)"
    d[f"bars_since_{e}{s}_high"] = f"Bars since the highest high of the trailing {e} bars"
    d["bb_pctb_20"] = "Bollinger %B (20, 2 std): position of close inside the bands"
    d["bb_width_20"] = "Bollinger band width (upper - lower) / middle"
    a, b = c["vol_ratio_windows"]
    d[f"vol_ratio_{a}{s}_{b}{s}"] = f"Realised vol of last {a} bars / realised vol of last {b} bars"
    rw = c["range_vol_window"]
    d[f"parkinson_vol_{rw}{s}"] = f"Parkinson high-low volatility per bar over {rw} bars"
    d[f"garman_klass_vol_{rw}{s}"] = f"Garman-Klass OHLC volatility per bar over {rw} bars"
    for k in ("sma10", "sma20", "macd", "macdsignal", "macdhist", "apo", "mom"):
        d[f"{k}_to_close"] = f"{k} / close (scale-free version of the lecture column {k})"
    for k in ("obv", "ad"):
        d[f"{k}_zscore_{c['zscore_window']}{s}"] = \
            f"Z-score of {k.upper()} vs its trailing {c['zscore_window']}-bar mean/std (scale-free {k})"
    if market == "crypto":
        d["avg_trade_size_ratio_720h"] = "avg_trade_size / its trailing 720h mean (scale-free)"
    d["upper_wick_ratio"] = "(high - max(open, close)) / (high - low)"
    d["lower_wick_ratio"] = "(min(open, close) - low) / (high - low)"
    d["consecutive_up_bars"] = "Number of consecutive bars with close > open up to now"
    if market == "crypto":
        d.update({
            "btc_growth_1h": "BTC 1h growth (market context)",
            "btc_growth_24h": "BTC 24h growth (market context)",
            "btc_growth_168h": "BTC 168h growth (market context)",
            "eth_growth_24h": "ETH 24h growth (market context)",
            "fear_greed": "Crypto Fear & Greed index of the previous (closed) day",
            "fear_greed_change_7d": "7-day change of Fear & Greed (previous-day basis)",
        })
    for n in INDEX_GROWTH_NAMES:
        for k in (1, 5, 20):
            d[f"{n}_growth_{k}d"] = f"{n.upper()} {k}-trading-day growth, previous closed day"
    d["vix_close"] = "VIX level, previous closed trading day"
    d["dgs10"] = "US 10y Treasury yield (publication-lagged)"
    d["dgs2"] = "US 2y Treasury yield (publication-lagged)"
    d["yield_spread_10y_2y"] = "DGS10 - DGS2 yield-curve slope"
    d["fedfunds"] = "Effective Fed funds rate, month M usable from M+2"
    d["cpi_core_yoy"] = "Core CPI year-over-year change, month M usable from M+2"
    return d


FEATURE_DESCRIPTIONS = {m: _new_feature_descriptions(m) for m in config.MARKETS}
NEW_FEATURES = {m: list(d) for m, d in FEATURE_DESCRIPTIONS.items()}
CATEGORICAL_COLUMNS = {
    "crypto": ["hour", "weekday", "month", "session", "is_weekend", "rsi_bin",
               "volatility_regime", "fear_greed_class", "volume_zscore_bin"],
    "us_stocks": ["weekday", "month", "month_wom", "rsi_bin", "volatility_regime",
                  "volume_zscore_bin"],
}


def feature_spec(market: str) -> dict[str, list[str]]:
    """Column groups of a market's feature table.

    Returns:
        dict with ``keys``, ``raw``, ``lecture``, ``new``, ``numeric``
        (lecture + new), ``categorical``, ``targets`` and ``simulation``.
    """
    c = config.MARKETS[market]
    s = c["suffix"]
    lecture = ([f"growth_{n}{s}" for n in c["growth_bars"]]
               + ["sma10", "sma20", "growing_moving_average", "high_minus_low_relative",
                  "volatility", "ln_volume"]
               + TALIB_FEATURES + list(CANDLE_PATTERNS))
    raw_level = LECTURE_RAW_PRICE_LEVEL + RAW_LEVEL_NEW[market]
    return {"keys": KEY_COLUMNS, "raw": RAW_COLUMNS[market], "lecture": lecture,
            "raw_price_level": raw_level,
            "new": NEW_FEATURES[market], "numeric": lecture + NEW_FEATURES[market],
            "categorical": CATEGORICAL_COLUMNS[market], "targets": TARGET_COLUMNS,
            "simulation": SIM_COLUMNS}


def _safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.asarray(a, dtype="float64") / np.asarray(b, dtype="float64")
    out[~np.isfinite(out)] = np.nan
    return out


def _growth_table(close: pd.Series, windows, prefix: str, suffix: str) -> pd.DataFrame:
    """Growth columns of a reference series on its own calendar (indexed by ts)."""
    return pd.DataFrame({f"{prefix}_growth_{w}{suffix}": close / close.shift(w) for w in windows},
                        index=close.index)


class TransformData:
    """Build the merged feature table of one market from a ``DataRepository``."""

    def __init__(self, repo: DataRepository, features_path=None):
        """Bind to a repository; data is (re)loaded from DuckDB inside ``transform()``.

        Args:
            repo: DataRepository of the market to transform (its ``market``
                selects the settings in ``config.MARKETS``).
            features_path: parquet file to read/write; defaults to the market's.
        """
        self.repo = repo
        self.market = repo.market
        self.cfg = config.MARKETS[self.market]
        self.spec = feature_spec(self.market)
        self.features_path = str(features_path or self.cfg["features_path"])
        self.features_df: pd.DataFrame | None = None
        self.mode_used: str | None = None
        self.stats: dict = {}
        self.vol_thresholds: list[float] | None = None

    # ================================================================ public
    def transform(self, mode: str = "incremental") -> pd.DataFrame:
        """Compute features + targets and keep them in ``self.features_df``.

        Args:
            mode: ``"incremental"`` (recompute a trailing window and upsert into
                the existing parquet) or ``"full"``. Incremental falls back to
                full when the market does not support it (US stocks), no parquet
                exists, or a symbol has no stored rows.

        Returns:
            The complete feature table (all symbols, all bars).
        """
        t0 = time.time()
        existing = None
        if (mode == "incremental" and self.cfg["incremental"]
                and os.path.exists(self.features_path)
                and os.path.exists(self.cfg["vol_thresholds_path"])):
            existing = pd.read_parquet(self.features_path)
            self.repo.load(since=pd.Timestamp.now(tz="UTC").tz_localize(None))  # side tables only
            db_symbols = set(self.repo.summary()["symbol"])
            if db_symbols - set(existing["symbol"].unique()):
                existing = None
        if existing is None:
            self.mode_used = "full"
            self.repo.load()
            self.features_df = self.build_features(self.repo.bars(), fit_thresholds=True)
        else:
            self.mode_used = "incremental"
            self.features_df = self._incremental(existing)
        self._validate(expected_rows=self.repo.count_bars(since=self.cfg["features_start"]))
        self.stats["sec_transform"] = round(time.time() - t0, 1)
        return self.features_df

    def persist(self) -> None:
        """Write ``self.features_df`` to the market's parquet file (atomic replace)."""
        os.makedirs(os.path.dirname(self.features_path), exist_ok=True)
        tmp = self.features_path + ".tmp"
        self.features_df.to_parquet(tmp, index=False, compression="zstd")
        os.replace(tmp, self.features_path)

    def load(self) -> pd.DataFrame:
        """Read the market's feature table from parquet into ``self.features_df``."""
        self.features_df = pd.read_parquet(self.features_path)
        return self.features_df

    # ============================================================ building
    def build_features(self, bars: pd.DataFrame, fit_thresholds: bool = False) -> pd.DataFrame:
        """Compute all features/targets for the given bars (any symbols / period).

        Args:
            bars: generic bars from ``DataRepository.bars()``.
            fit_thresholds: if True, fit volatility-regime thresholds on TRAIN
                rows (before the market's ``val_start``) and save them; otherwise
                the saved thresholds are used.
        """
        bars = bars.sort_values(KEY_COLUMNS).reset_index(drop=True)
        bench, context = self._reference_series(bars)

        parts = [self._symbol_features(g.reset_index(drop=True), bench, context)
                 for _, g in bars.groupby("symbol", sort=True)]
        df = pd.concat(parts, ignore_index=True)

        df = self._cross_sectional(df)
        if self.cfg["features_start"]:
            df = df[df["ts"] >= pd.Timestamp(self.cfg["features_start"])].reset_index(drop=True)
        df = self._join_external(df)
        df = self._categoricals(df, fit_thresholds)

        num = self.spec["numeric"]
        df[num] = df[num].replace([np.inf, -np.inf], np.nan).astype("float32")
        cols = (KEY_COLUMNS + self.spec["raw"] + num + self.spec["categorical"]
                + TARGET_COLUMNS + SIM_COLUMNS)
        return df[cols]

    def _reference_series(self, bars: pd.DataFrame):
        """Benchmark close (for RS / beta) and market-context growth, indexed by ts."""
        if self.market == "crypto":
            def close_of(sym):
                return bars.loc[bars["symbol"] == sym].set_index("ts")["close"]
            bench = close_of(config.BTC_SYMBOL)
            context = pd.concat([_growth_table(bench, [1, 24, 168], "btc", "h"),
                                 _growth_table(close_of(config.ETH_SYMBOL), [24], "eth", "h")],
                                axis=1)
            return bench, context
        idx = self.repo.indexes_df
        sp = idx.loc[idx["symbol"] == "^GSPC"].copy()
        sp["ts"] = pd.to_datetime(sp["date"])
        return sp.set_index("ts")["close"].sort_index(), None

    def _symbol_features(self, g: pd.DataFrame, bench: pd.Series, context) -> pd.DataFrame:
        """All time-series features of one symbol (rows sorted by time)."""
        c, s = self.cfg, self.cfg["suffix"]
        o, h, l, cl = (g[k].to_numpy("float64") for k in ("open", "high", "low", "close"))
        v = g["volume"].to_numpy("float64")
        close, hs, ls = g["close"], g["high"], g["low"]
        f: dict = {}

        # ---- lecture-style
        for n in c["growth_bars"]:
            f[f"growth_{n}{s}"] = close / close.shift(n)
        ret = close / close.shift(1) - 1
        f["sma10"] = close.rolling(10).mean()
        f["sma20"] = close.rolling(20).mean()
        f["growing_moving_average"] = (f["sma10"] > f["sma20"]).astype("float64").where(f["sma20"].notna())
        f["high_minus_low_relative"] = _safe_div(h - l, cl)
        f["volatility"] = ret.rolling(c["volatility_window"]).std() * np.sqrt(c["periods_per_year"])
        f["ln_volume"] = np.log(np.where(v > 0, v, np.nan))

        f["adx"] = talib.ADX(h, l, cl, 14)
        f["adxr"] = talib.ADXR(h, l, cl, 14)
        f["apo"] = talib.APO(cl, 12, 26, 0)
        f["aroon_down"], f["aroon_up"] = talib.AROON(h, l, 14)
        f["aroonosc"] = talib.AROONOSC(h, l, 14)
        f["bop"] = talib.BOP(o, h, l, cl)
        f["cci"] = talib.CCI(h, l, cl, 14)
        f["cmo"] = talib.CMO(cl, 14)
        f["dx"] = talib.DX(h, l, cl, 14)
        f["macd"], f["macdsignal"], f["macdhist"] = talib.MACD(cl, 12, 26, 9)
        f["mfi"] = talib.MFI(h, l, cl, v, 14)
        f["minus_di"] = talib.MINUS_DI(h, l, cl, 14)
        f["plus_di"] = talib.PLUS_DI(h, l, cl, 14)
        f["mom"] = talib.MOM(cl, 10)
        f["ppo"] = talib.PPO(cl, 12, 26, 0)
        f["roc"] = talib.ROC(cl, 10)
        f["rsi"] = talib.RSI(cl, 14)
        f["slowk"], f["slowd"] = talib.STOCH(h, l, cl, 5, 3, 0, 3, 0)
        f["fastk"], f["fastd"] = talib.STOCHF(h, l, cl, 5, 3, 0)
        f["fastk_rsi"], f["fastd_rsi"] = talib.STOCHRSI(cl, 14, 5, 3, 0)
        f["trix"] = talib.TRIX(cl, 30)
        f["ultosc"] = talib.ULTOSC(h, l, cl, 7, 14, 28)
        f["willr"] = talib.WILLR(h, l, cl, 14)
        f["ad"] = talib.AD(h, l, cl, v)
        f["adosc"] = talib.ADOSC(h, l, cl, v, 3, 10)
        f["obv"] = talib.OBV(cl, v)
        f["atr"] = talib.ATR(h, l, cl, 14)
        f["natr"] = talib.NATR(h, l, cl, 14)
        f["ht_dcperiod"] = talib.HT_DCPERIOD(cl)
        f["ht_dcphase"] = talib.HT_DCPHASE(cl)
        f["ht_trendmode"] = talib.HT_TRENDMODE(cl).astype("float64")
        for name, fn in CANDLE_PATTERNS.items():
            f[name] = fn(o, h, l, cl).astype("float64")

        # ---- NEW: market-specific activity features
        zw = c["zscore_window"]
        vol_s = g["volume"].astype("float64")
        f[f"volume_zscore_{zw}{s}"] = _safe_div(vol_s - vol_s.rolling(zw).mean(),
                                                 vol_s.rolling(zw).std())
        if self.market == "crypto":
            tbr = pd.Series(_safe_div(g["taker_buy_base"], v))
            f["taker_buy_ratio"] = tbr
            f["taker_buy_ratio_24h"] = tbr.rolling(24, min_periods=20).mean()
            f["avg_trade_size"] = _safe_div(g["quote_volume"], g["n_trades"])
            nt = g["n_trades"].astype("float64")
            f["n_trades_zscore_168h"] = _safe_div(nt - nt.rolling(168).mean(), nt.rolling(168).std())
            ctx = context.reindex(g["ts"])
            for col in context.columns:
                f[col] = ctx[col].to_numpy()
        else:
            f["dollar_volume"] = cl * v
            f["gap"] = _safe_div(o, close.shift(1))
            div = g["dividends"].fillna(0) > 0
            f["div_payout"] = div.astype("float64")
            f["stock_split"] = (g["stock_splits"].fillna(0) > 0).astype("float64")
            last_div = pd.Series(np.where(div, np.arange(len(g)), np.nan)).ffill()
            f["days_since_dividend"] = np.arange(len(g)) - last_div

        # ---- NEW: relative strength, beta / correlation vs benchmark
        bench_name = c["benchmark"]
        for w in c["rs_windows"]:
            if self.market == "crypto":
                b_growth = f[f"btc_growth_{w}h"]
            else:  # S&P growth on its own calendar, aligned to the stock's dates
                b_growth = (bench / bench.shift(w)).reindex(g["ts"]).to_numpy()
            f[f"rs_{bench_name}_{w}{s}"] = _safe_div(f[f"growth_{w}{s}"], b_growth)
        if self.market == "crypto":
            rb = pd.Series(f["btc_growth_1h"] - 1)
        else:
            rb = pd.Series((bench / bench.shift(1) - 1).reindex(g["ts"]).to_numpy())
        bw = c["beta_window"]
        minp = int(bw * 0.7)
        ra = ret.reset_index(drop=True)
        cov = ra.rolling(bw, min_periods=minp).cov(rb)
        var = rb.rolling(bw, min_periods=minp).var()
        f[f"beta_{bench_name}_{bw}{s}"] = _safe_div(cov, var)
        f[f"corr_{bench_name}_{bw}{s}"] = ra.rolling(bw, min_periods=minp).corr(rb)

        # ---- NEW: price structure
        e = c["extreme_window"]
        f[f"dist_{e}{s}_high"] = close / hs.rolling(e).max() - 1
        f[f"dist_{e}{s}_low"] = close / ls.rolling(e).min() - 1
        since_high = np.full(len(g), np.nan)
        if len(g) >= e:
            win = sliding_window_view(h, e)
            # most recent occurrence of the window max
            since_high[e - 1:] = np.argmax(win[:, ::-1], axis=1)
        f[f"bars_since_{e}{s}_high"] = since_high
        upper, middle, lower = talib.BBANDS(cl, 20, 2, 2, 0)
        f["bb_pctb_20"] = _safe_div(cl - lower, upper - lower)
        f["bb_width_20"] = _safe_div(upper - lower, middle)
        rng = h - l
        f["upper_wick_ratio"] = _safe_div(h - np.maximum(o, cl), rng)
        f["lower_wick_ratio"] = _safe_div(np.minimum(o, cl) - l, rng)
        up = pd.Series(cl > o)
        f["consecutive_up_bars"] = up.astype(int).groupby((~up).cumsum()).cumsum().astype("float64")

        # ---- NEW: scale-free versions of price-level lecture columns
        for k in ("sma10", "sma20", "macd", "macdsignal", "macdhist", "apo", "mom"):
            f[f"{k}_to_close"] = _safe_div(f[k], cl)
        for k in ("obv", "ad"):
            x = pd.Series(np.asarray(f[k], dtype="float64"))
            f[f"{k}_zscore_{zw}{s}"] = _safe_div(x - x.rolling(zw).mean(), x.rolling(zw).std())
        if self.market == "crypto":
            ats = pd.Series(np.asarray(f["avg_trade_size"], dtype="float64"))
            f["avg_trade_size_ratio_720h"] = _safe_div(ats, ats.rolling(720).mean())

        # ---- NEW: volatility
        a, b = c["vol_ratio_windows"]
        f[f"vol_ratio_{a}{s}_{b}{s}"] = _safe_div(ret.rolling(a).std(), ret.rolling(b).std())
        rw = c["range_vol_window"]
        with np.errstate(divide="ignore", invalid="ignore"):
            hl = np.log(h / l) ** 2
            co = np.log(cl / o) ** 2
        hl[~np.isfinite(hl)] = np.nan
        co[~np.isfinite(co)] = np.nan
        f[f"parkinson_vol_{rw}{s}"] = np.sqrt(pd.Series(hl / (4 * np.log(2))).rolling(rw).mean())
        gk = pd.Series(0.5 * hl - (2 * np.log(2) - 1) * co)
        f[f"garman_klass_vol_{rw}{s}"] = np.sqrt(gk.rolling(rw).mean().clip(lower=0))

        # ---- targets (the only future-looking columns)
        hz = c["horizon_bars"]
        fut = close.shift(-hz) / close
        f["growth_future_h"] = fut
        f["is_positive_growth_future"] = (fut > 1).astype("Int8").where(fut.notna())
        f["is_strong_growth_future"] = (fut > c["strong_threshold"]).astype("Int8").where(fut.notna())
        f["future_max_high"] = hs.rolling(hz).max().shift(-hz) / close
        f["future_min_low"] = ls.rolling(hz).min().shift(-hz) / close
        f["future_min_low_next_bar"] = ls.shift(-1) / close

        feats = pd.DataFrame({k: (x.to_numpy() if isinstance(x, pd.Series) else x)
                              for k, x in f.items()})
        return pd.concat([g[KEY_COLUMNS + self.spec["raw"]].reset_index(drop=True), feats], axis=1)

    def _cross_sectional(self, df: pd.DataFrame) -> pd.DataFrame:
        """Features comparing all symbols within the same bar."""
        c, s = self.cfg, self.cfg["suffix"]
        by_t = df.groupby("ts")
        for w in c["rank_windows"]:
            df[f"growth_{w}{s}_rank_pct"] = by_t[f"growth_{w}{s}"].rank(pct=True)
        w = c["breadth_growth_window"]
        g = df[f"growth_{w}{s}"]
        pos = (g > 1).astype("float64").where(g.notna())
        df[f"market_breadth_{w}{s}"] = pos.groupby(df["ts"]).transform("mean")
        df[f"universe_median_growth_{w}{s}"] = by_t[f"growth_{w}{s}"].transform("median")
        if self.market == "crypto":
            df["quote_volume_share"] = df["quote_volume"] / by_t["quote_volume"].transform("sum")
        else:
            df["dollar_volume_share"] = df["dollar_volume"] / by_t["dollar_volume"].transform("sum")
            sw = c["breadth_sma_window"]
            sma = df.groupby("symbol")["close"].transform(lambda x: x.rolling(sw).mean())
            above = (df["close"] > sma).astype("float64").where(sma.notna())
            df[f"breadth_above_sma{sw}"] = above.groupby(df["ts"]).transform("mean")
        return df

    # ======================================================= external data
    @staticmethod
    def _asof_join(df: pd.DataFrame, daily: pd.DataFrame, avail_col: str) -> pd.DataFrame:
        """Attach daily values whose availability date is strictly before the bar's date."""
        left = df[["ts"]].copy()
        left["row_date"] = left["ts"].dt.normalize()
        left["_i"] = np.arange(len(left))
        left = left.sort_values("row_date")
        right = daily.sort_values(avail_col).copy()
        right[avail_col] = pd.to_datetime(right[avail_col]).astype(left["row_date"].dtype)
        m = pd.merge_asof(left, right, left_on="row_date", right_on=avail_col,
                          direction="backward", allow_exact_matches=False)
        m = m.sort_values("_i")
        for col in daily.columns:
            if col != avail_col:
                df[col] = m[col].to_numpy()
        return df

    def _join_external(self, df: pd.DataFrame) -> pd.DataFrame:
        """Join sentiment (crypto), traditional indexes and FRED macro without look-ahead."""
        repo = self.repo
        if self.market == "crypto":
            fg = repo.fear_greed_df.copy()
            fg["date"] = pd.to_datetime(fg["date"])
            fg = fg.sort_values("date")
            val = fg.set_index("date")["value"].astype("float64")
            prev7 = val.reindex(val.index - pd.Timedelta(days=7)).to_numpy()
            df = self._asof_join(df, pd.DataFrame({
                "date": fg["date"].to_numpy(), "fear_greed": val.to_numpy(),
                "fear_greed_change_7d": val.to_numpy() - prev7,
                "fear_greed_class": fg["classification"].to_numpy()}), "date")

        # traditional indexes: growth on each daily series, then strict as-of join
        idx = repo.indexes_df.copy()
        idx["date"] = pd.to_datetime(idx["date"])
        wide = []
        for ticker, name in config.INDEX_TICKERS.items():
            sr = idx.loc[idx["symbol"] == ticker].sort_values("date").set_index("date")["close"]
            if name == "vix":
                wide.append(sr.rename("vix_close").to_frame())
            else:
                wide.append(_growth_table(sr, [1, 5, 20], name, "d"))
        idx_wide = pd.concat(wide, axis=1).sort_index().ffill().reset_index()
        df = self._asof_join(df, idx_wide, "date")

        # FRED daily yields (published next business day)
        mac = repo.macro_df.copy()
        mac["date"] = pd.to_datetime(mac["date"])
        daily = mac[mac["series"].isin(["DGS2", "DGS10"])].pivot(
            index="date", columns="series", values="value").sort_index().ffill()
        daily = daily.rename(columns={"DGS2": "dgs2", "DGS10": "dgs10"})
        daily["yield_spread_10y_2y"] = daily["dgs10"] - daily["dgs2"]
        daily = daily.reset_index()
        daily["date"] = daily["date"] + pd.Timedelta(days=1)
        df = self._asof_join(df, daily, "date")

        # FRED monthly (month M known from the first day of M+2)
        monthly = mac[mac["series"].isin(config.MONTHLY_SERIES)].pivot(
            index="date", columns="series", values="value").sort_index()
        monthly = monthly.asfreq("MS")                     # explicit gaps for missing releases
        cpi = monthly["CPILFESL"].ffill()                  # carry last published level forward
        monthly["cpi_core_yoy"] = cpi / cpi.shift(12) - 1
        monthly = monthly.rename(columns={"FEDFUNDS": "fedfunds"})[["fedfunds", "cpi_core_yoy"]]
        monthly = monthly.ffill().reset_index()
        monthly["date"] = monthly["date"] + pd.DateOffset(months=config.MONTHLY_AVAILABILITY_LAG_MONTHS)
        df = self._asof_join(df, monthly, "date")
        return df

    # ========================================================= categoricals
    def _categoricals(self, df: pd.DataFrame, fit_thresholds: bool) -> pd.DataFrame:
        """Calendar, session and binned categorical columns (no symbol dummies)."""
        t = df["ts"]
        df["weekday"] = t.dt.weekday.astype("int8")
        df["month"] = t.dt.month.astype("int8")
        if self.market == "crypto":
            df["hour"] = t.dt.hour.astype("int8")
            df["session"] = np.select([df["hour"] < 8, df["hour"] < 16], ["asia", "europe"], "us")
            df["is_weekend"] = (df["weekday"] >= 5).astype("int8")
            df["fear_greed_class"] = df["fear_greed_class"].fillna("unknown").astype(str)
        else:
            wom = (t.dt.day - 1) // 7 + 1
            df["month_wom"] = df["month"].astype(str) + "_w" + wom.astype(str)
        df["rsi_bin"] = np.select([df["rsi"] < 30, df["rsi"] > 70, df["rsi"].notna()],
                                  ["oversold", "overbought", "neutral"], "unknown")

        path = self.cfg["vol_thresholds_path"]
        if fit_thresholds:
            cutoff = config.SPLIT_DATES[self.market]["val_start"]   # train rows only
            pre = df.loc[df["ts"] < pd.Timestamp(cutoff), "volatility"].dropna()
            self.vol_thresholds = [float(pre.quantile(1 / 3)), float(pre.quantile(2 / 3))]
            with open(path, "w") as fh:
                json.dump({"cutoff": cutoff, "n_rows": int(len(pre)),
                           "thresholds": self.vol_thresholds}, fh, indent=1)
        else:
            with open(path) as fh:
                self.vol_thresholds = json.load(fh)["thresholds"]
        lo, hi = self.vol_thresholds
        vol = df["volatility"]
        df["volatility_regime"] = np.select([vol <= lo, vol <= hi, vol > hi],
                                            ["low", "mid", "high"], "unknown")
        z = df[f"volume_zscore_{self.cfg['zscore_window']}{self.cfg['suffix']}"]
        df["volume_zscore_bin"] = np.select([z < -1, z <= 1, z <= 2, z > 2],
                                            ["low", "normal", "high", "extreme"], "unknown")
        return df

    # ========================================================== incremental
    def _incremental(self, existing: pd.DataFrame) -> pd.DataFrame:
        prev_max = existing.groupby("symbol")["ts"].max()
        since = prev_max.min() - pd.Timedelta(hours=self.cfg["warmup_bars"])
        self.repo.load(since=since)
        new = self.build_features(self.repo.bars(), fit_thresholds=False)

        rewrite_td = pd.Timedelta(hours=self.cfg["rewrite_bars"])
        keep_new = new[new["ts"] > new["symbol"].map(prev_max) - rewrite_td].copy()

        # align cumulative indicators on the last overlapping row before the rewrite zone
        ref = existing[KEY_COLUMNS + CUMULATIVE_COLUMNS].merge(
            new[KEY_COLUMNS + CUMULATIVE_COLUMNS], on=KEY_COLUMNS, suffixes=("_old", "_new"))
        ref = ref[ref["ts"] <= ref["symbol"].map(prev_max) - rewrite_td]
        ref = ref.sort_values("ts").groupby("symbol").tail(1).set_index("symbol")
        for col in CUMULATIVE_COLUMNS:
            offset = ref[f"{col}_old"].astype("float64") - ref[f"{col}_new"].astype("float64")
            keep_new[col] = (keep_new[col].astype("float64")
                             + keep_new["symbol"].map(offset).fillna(0)).astype("float32")

        key_new = pd.MultiIndex.from_frame(keep_new[KEY_COLUMNS])
        key_old = pd.MultiIndex.from_frame(existing[KEY_COLUMNS])
        out = pd.concat([existing[~key_old.isin(key_new)], keep_new], ignore_index=True)
        out = out.sort_values(KEY_COLUMNS).reset_index(drop=True)
        self.stats["rows_rewritten"] = int(len(keep_new))
        self.stats["rows_added"] = int(len(out) - len(existing))
        return out

    # ============================================================ checks
    def _validate(self, expected_rows: int) -> None:
        df = self.features_df
        assert len(df) == expected_rows, f"row count {len(df)} != price bars {expected_rows}"
        assert not df.duplicated(KEY_COLUMNS).any(), "duplicate (symbol, ts) rows"
        leaks = [c for c in self.spec["numeric"] if "future" in c]
        assert not leaks, f"future-looking names among features: {leaks}"
