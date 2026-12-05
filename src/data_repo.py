"""Data repository: download market data and keep it in a local DuckDB file.

Mirrors the course's ``DataRepository`` (``fetch`` / ``persist`` / ``load``),
but stores everything in ``data/market.duckdb`` and loads price bars
INCREMENTALLY. One class serves two markets, selected by ``market``:

* ``"crypto"``: hourly Binance spot klines + Crypto Fear & Greed
* ``"us_stocks"``: daily yfinance bars for the course's 190 largest US stocks

Both markets share the daily index (yfinance) and macro (FRED) tables.

Tables
------
klines(symbol, open_time, open, high, low, close, volume, quote_volume,
       n_trades, taker_buy_base, taker_buy_quote)   PK (symbol, open_time)
fear_greed(date, value, classification)              PK (date)
indexes_daily(symbol, date, open, high, low, close, volume)  PK (symbol, date)
macro(series, date, value)                           PK (series, date)
stocks_daily(symbol, date, open, high, low, close, volume, dividends,
             stock_splits)                           PK (symbol, date)

All timestamps are UTC, stored as tz-naive DuckDB ``TIMESTAMP`` values.

Incremental logic for ``klines``
--------------------------------
For every symbol we read ``max(open_time)`` already in the table and request
candles starting at ``max(open_time) + 1h`` (or ``KLINES_START`` if the symbol
has no rows yet). We page forward 1,000 candles per request until we reach the
present. A candle is only kept when it has fully closed, that is
``open_time + 1h <= now (UTC)``, so the still-open current candle is never
stored and never needs correcting later. Rows are upserted on the primary key
(``INSERT OR REPLACE``), so re-running is idempotent. On a second run a symbol
that is up to date costs one request that returns at most the closed candles
since the last run.

Source route: the public market-data host ``data-api.binance.vision`` (no API
key). If that host is unreachable, ``fetch`` falls back to the monthly zip
archives on ``data.binance.vision`` (timestamps in 2025+ archive files are in
microseconds and are normalised). Requests sleep briefly between calls and
retry with exponential backoff on HTTP 418/429/5xx and network errors.

Incremental logic for ``stocks_daily``
--------------------------------------
yfinance ``Ticker(x).history(interval='1d')`` returns split- and
dividend-adjusted prices. The first load of a ticker uses ``period='max'``;
later loads request ``start = max(date) + 1 day``. If the new rows contain a
dividend or a split, the whole adjusted history of that ticker has changed, so
the ticker is re-downloaded in full and its rows replaced. Today's bar is only
stored once the US session has closed (after 16:30 New York time). A new
ticker whose history is shorter than ``STOCKS_MIN_BARS`` or ends more than
``STOCKS_MAX_STALENESS_DAYS`` ago (delisted / renamed) is rejected. Tickers
are fetched with a ~1 s pause and retried with backoff; tickers that still
fail are skipped and reported.

The daily / monthly sources (Fear & Greed, yfinance indexes, FRED) are small,
so each run does a full refresh of them (replace per symbol / series).
"""

from __future__ import annotations

import io
import time
import zipfile
from datetime import datetime, timedelta, timezone

import duckdb
import numpy as np
import pandas as pd
import requests

import config

KLINE_COLUMNS = [
    "symbol", "open_time", "open", "high", "low", "close", "volume",
    "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote",
]
HOUR_MS = 3_600_000

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS klines (
    symbol VARCHAR NOT NULL,
    open_time TIMESTAMP NOT NULL,
    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE,
    quote_volume DOUBLE, n_trades BIGINT, taker_buy_base DOUBLE, taker_buy_quote DOUBLE,
    PRIMARY KEY (symbol, open_time)
);
CREATE TABLE IF NOT EXISTS fear_greed (
    date DATE PRIMARY KEY, value INTEGER, classification VARCHAR
);
CREATE TABLE IF NOT EXISTS indexes_daily (
    symbol VARCHAR NOT NULL, date DATE NOT NULL,
    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE,
    PRIMARY KEY (symbol, date)
);
CREATE TABLE IF NOT EXISTS stocks_daily (
    symbol VARCHAR NOT NULL, date DATE NOT NULL,
    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE,
    dividends DOUBLE, stock_splits DOUBLE,
    PRIMARY KEY (symbol, date)
);
CREATE TABLE IF NOT EXISTS macro (
    series VARCHAR NOT NULL, date DATE NOT NULL, value DOUBLE,
    PRIMARY KEY (series, date)
);
"""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _to_ms(ts: pd.Timestamp | datetime) -> int:
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.timestamp() * 1000)


class DataRepository:
    """Download, store (DuckDB) and load all raw data for the project."""

    def __init__(self, market: str = "crypto", db_path=config.DB_PATH,
                 symbols: list[str] | None = None):
        """Create a repository for one market, bound to a DuckDB file.

        Args:
            market: key of ``config.MARKETS`` (``"crypto"`` or ``"us_stocks"``).
            db_path: path of the DuckDB database file (created if missing).
            symbols: candidate symbols; defaults to the market's universe.
        """
        if market not in config.MARKETS:
            raise ValueError(f"unknown market {market!r}")
        self.market = market
        self.cfg = config.MARKETS[market]
        self.db_path = str(db_path)
        self.candidate_symbols = list(symbols or self.cfg["universe"])
        self.symbols: list[str] = []          # validated symbols
        self.dropped_symbols: dict[str, str] = {}
        self.route: str | None = None          # "api" or "archive"
        self.stats: dict = {}

        # dataframes filled by fetch() (pending writes) and by load()
        self.klines_df: pd.DataFrame | None = None
        self.fear_greed_df: pd.DataFrame | None = None
        self.indexes_df: pd.DataFrame | None = None
        self.macro_df: pd.DataFrame | None = None
        self.stocks_df: pd.DataFrame | None = None
        self.btc_daily_df: pd.DataFrame | None = None
        self.failed_symbols: dict[str, str] = {}

        self._session = requests.Session()
        self._session.headers["User-Agent"] = "zoomcamp-crypto-pipeline/1.0"
        self._n_requests = 0
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute(SCHEMA_SQL)

    # ------------------------------------------------------------------ utils
    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect(self.db_path)
        con.execute("SET TimeZone='UTC'")
        return con

    def _get(self, url: str, params: dict | None = None, timeout: int = 30) -> requests.Response:
        """GET with politeness sleep and exponential backoff on 418/429/5xx."""
        delay = 1.0
        for attempt in range(config.MAX_RETRIES):
            time.sleep(config.REQUEST_SLEEP_SEC)
            try:
                self._n_requests += 1
                resp = self._session.get(url, params=params, timeout=timeout)
            except requests.RequestException:
                if attempt == config.MAX_RETRIES - 1:
                    raise
                time.sleep(delay)
                delay *= 2
                continue
            if resp.status_code in (418, 429) or resp.status_code >= 500:
                wait = float(resp.headers.get("Retry-After", delay))
                time.sleep(max(wait, delay))
                delay *= 2
                continue
            return resp
        resp.raise_for_status()
        return resp

    # ------------------------------------------------------------- validation
    def validate_symbols(self) -> list[str]:
        """Check every candidate symbol against Binance and keep the live ones.

        A symbol is dropped if the API rejects it or if its most recent hourly
        candle is older than ``config.MAX_STALENESS_DAYS`` (delisted / renamed).
        Also decides the download route: ``"api"`` if ``data-api.binance.vision``
        answers, otherwise ``"archive"`` (monthly zip files).

        Returns:
            The validated symbol list (also stored in ``self.symbols``).
        """
        self.symbols, self.dropped_symbols = [], {}
        try:
            self._get(config.BINANCE_API_URL,
                      {"symbol": "BTCUSDT", "interval": "1h", "limit": 1}, timeout=15)
            self.route = "api"
        except requests.RequestException:
            self.route = "archive"

        cutoff = _utc_now() - timedelta(days=config.MAX_STALENESS_DAYS)
        for sym in self.candidate_symbols:
            last_open = self._latest_open_time(sym)
            if last_open is None:
                self.dropped_symbols[sym] = "no data returned / invalid symbol"
            elif last_open < cutoff:
                self.dropped_symbols[sym] = f"stopped trading (last candle {last_open:%Y-%m-%d})"
            else:
                self.symbols.append(sym)
        if not self.symbols:
            raise RuntimeError(
                f"no Binance symbol validated via route {self.route!r}: both the market-data "
                "API and the archive look blocked from this machine (not switching exchange)")
        return self.symbols

    def _latest_open_time(self, symbol: str) -> datetime | None:
        if self.route == "api":
            resp = self._get(config.BINANCE_API_URL,
                             {"symbol": symbol, "interval": "1h", "limit": 1})
            if resp.status_code != 200 or not resp.json():
                return None
            return datetime.fromtimestamp(resp.json()[-1][0] / 1000, tz=timezone.utc)
        # archive route: last month's file must exist
        month = (_utc_now().replace(day=1) - timedelta(days=1)).strftime("%Y-%m")
        resp = self._get(config.BINANCE_ARCHIVE_URL.format(symbol=symbol, ym=month))
        return _utc_now() if resp.status_code == 200 else None

    # ---------------------------------------------------------------- klines
    def _stored_max_open_time(self) -> dict[str, pd.Timestamp]:
        with self._connect() as con:
            rows = con.execute(
                "SELECT symbol, max(open_time) FROM klines GROUP BY symbol").fetchall()
        return {s: pd.Timestamp(t) for s, t in rows}

    @staticmethod
    def _rows_to_df(symbol: str, rows: list, now_ms: int) -> pd.DataFrame:
        """Convert raw Binance kline arrays into the klines schema (closed candles only)."""
        if not rows:
            return pd.DataFrame(columns=KLINE_COLUMNS)
        arr = pd.DataFrame(rows).iloc[:, :11]
        arr.columns = ["open_time", "open", "high", "low", "close", "volume", "close_time",
                       "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote"]
        ot = arr["open_time"].astype("int64")
        ot = np.where(ot > 10**14, ot // 1000, ot)  # archive files 2025+: microseconds
        arr["open_time"] = ot
        arr = arr[arr["open_time"] + HOUR_MS <= now_ms]  # never keep the open candle
        df = pd.DataFrame({
            "symbol": symbol,
            "open_time": pd.to_datetime(arr["open_time"], unit="ms"),  # tz-naive UTC
            **{c: arr[c].astype("float64") for c in
               ["open", "high", "low", "close", "volume", "quote_volume",
                "taker_buy_base", "taker_buy_quote"]},
            "n_trades": arr["n_trades"].astype("int64"),
        })
        return df[KLINE_COLUMNS]

    def _fetch_symbol_api(self, symbol: str, start_ms: int, now_ms: int) -> pd.DataFrame:
        frames, cursor = [], start_ms
        while cursor + HOUR_MS <= now_ms:
            resp = self._get(config.BINANCE_API_URL, {
                "symbol": symbol, "interval": config.KLINES_INTERVAL,
                "startTime": cursor, "limit": config.BINANCE_LIMIT})
            resp.raise_for_status()
            rows = resp.json()
            if not rows:
                break
            frames.append(self._rows_to_df(symbol, rows, now_ms))
            cursor = int(rows[-1][0]) + HOUR_MS
            if len(rows) < config.BINANCE_LIMIT:
                break
        return pd.concat(frames, ignore_index=True) if frames else self._rows_to_df(symbol, [], now_ms)

    def _fetch_symbol_archive(self, symbol: str, start_ms: int, now_ms: int) -> pd.DataFrame:
        """Fallback: monthly zip archives (current month is not published yet)."""
        frames = []
        month = pd.Timestamp(start_ms, unit="ms").to_period("M")
        last = pd.Timestamp(now_ms, unit="ms").to_period("M")
        while month <= last:
            resp = self._get(config.BINANCE_ARCHIVE_URL.format(symbol=symbol, ym=str(month)))
            if resp.status_code == 200:
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    raw = pd.read_csv(zf.open(zf.namelist()[0]), header=None)
                if not str(raw.iloc[0, 0]).isdigit():  # some files have a header row
                    raw = raw.iloc[1:]
                frames.append(self._rows_to_df(symbol, raw.values.tolist(), now_ms))
            month += 1
        if not frames:
            return self._rows_to_df(symbol, [], now_ms)
        df = pd.concat(frames, ignore_index=True)
        return df[df["open_time"] >= pd.Timestamp(start_ms, unit="ms")]

    def fetch_klines(self) -> dict[str, int]:
        """Incrementally download hourly klines for all validated symbols.

        Starts each symbol at ``max(open_time)+1h`` already stored (or
        ``config.KLINES_START``), stops at the last fully closed candle and
        upserts each symbol into DuckDB as soon as it is downloaded, so an
        interrupted run keeps its progress.

        Returns:
            Mapping symbol -> number of new rows written.
        """
        if not self.symbols:
            self.validate_symbols()
        stored = self._stored_max_open_time()
        now_ms = _to_ms(_utc_now())
        new_rows = {}
        for sym in self.symbols:
            if sym in stored:
                start_ms = _to_ms(stored[sym]) + HOUR_MS
            else:
                start_ms = _to_ms(pd.Timestamp(config.KLINES_START))
            fetcher = self._fetch_symbol_api if self.route == "api" else self._fetch_symbol_archive
            df = fetcher(sym, start_ms, now_ms)
            self._upsert_klines(df)
            new_rows[sym] = len(df)
        return new_rows

    def _upsert_klines(self, df: pd.DataFrame) -> None:
        if df is None or df.empty:
            return
        df = df.drop_duplicates(["symbol", "open_time"], keep="last")
        with self._connect() as con:
            con.register("new_klines", df)
            con.execute(f"INSERT OR REPLACE INTO klines SELECT {', '.join(KLINE_COLUMNS)} FROM new_klines")
            con.unregister("new_klines")

    # ------------------------------------------------------ daily / monthly
    def fetch_fear_greed(self) -> pd.DataFrame:
        """Download the full daily Crypto Fear & Greed history (alternative.me).

        Returns:
            DataFrame ``date, value, classification`` (also kept in ``self.fear_greed_df``).
        """
        resp = self._get(config.FEAR_GREED_URL)
        resp.raise_for_status()
        data = pd.DataFrame(resp.json()["data"])
        df = pd.DataFrame({
            "date": pd.to_datetime(data["timestamp"].astype("int64"), unit="s").dt.date,
            "value": data["value"].astype(int),
            "classification": data["value_classification"],
        }).drop_duplicates("date").sort_values("date").reset_index(drop=True)
        self.fear_greed_df = df
        return df

    def fetch_indexes(self) -> pd.DataFrame:
        """Download daily OHLCV for the stock / commodity / FX indexes via yfinance.

        Uses ``yf.Ticker(x).history()`` as in the course. Also downloads the
        simulation benchmarks (``config.BENCHMARK_TICKERS``, adjusted prices). Dates are the
        exchange-local trading dates (timezone dropped).

        Returns:
            Long DataFrame ``symbol, date, open, high, low, close, volume``.
        """
        import yfinance as yf

        frames = []
        for ticker in list(config.INDEX_TICKERS) + list(config.BENCHMARK_TICKERS):
            # benchmarks (SPY) are dividend-adjusted so they measure total return
            adjust = ticker in config.BENCHMARK_TICKERS
            hist = yf.Ticker(ticker).history(start=config.DAILY_START, interval="1d",
                                             auto_adjust=adjust)
            if hist.empty:
                print(f"  yfinance returned no data for {ticker}")
                continue
            frames.append(pd.DataFrame({
                "symbol": ticker,
                "date": hist.index.tz_localize(None).normalize().date,
                "open": hist["Open"].values, "high": hist["High"].values,
                "low": hist["Low"].values, "close": hist["Close"].values,
                "volume": hist["Volume"].astype(float).values,
            }))
        df = pd.concat(frames, ignore_index=True).drop_duplicates(["symbol", "date"], keep="last")
        self.indexes_df = df
        return df

    def fetch_macro(self) -> pd.DataFrame:
        """Download FRED series (DGS2, DGS10, FEDFUNDS, CPILFESL).

        Tries ``pandas_datareader.get_data_fred`` first and falls back to the
        public ``fredgraph.csv`` endpoint. Missing values (".") become NaN and
        are dropped.

        Returns:
            Long DataFrame ``series, date, value``.
        """
        try:
            import pandas_datareader as pdr
            wide = pdr.get_data_fred(config.FRED_SERIES, start=config.DAILY_START)
            wide.index.name = "date"
            long = wide.reset_index().melt(id_vars="date", var_name="series", value_name="value")
        except Exception as exc:  # pragma: no cover - fallback path
            print(f"  pandas_datareader failed ({exc}); using fredgraph.csv")
            parts = []
            for s in config.FRED_SERIES:
                resp = self._get(config.FRED_CSV_URL.format(series=s))
                resp.raise_for_status()
                csv = pd.read_csv(io.StringIO(resp.text), na_values=".")
                date_col = csv.columns[0]
                parts.append(pd.DataFrame({"date": pd.to_datetime(csv[date_col]),
                                           "series": s, "value": csv[s]}))
            long = pd.concat(parts, ignore_index=True)
            long = long[long["date"] >= config.DAILY_START]
        long["value"] = pd.to_numeric(long["value"], errors="coerce")
        long = long.dropna(subset=["value"])
        long["date"] = pd.to_datetime(long["date"]).dt.date
        df = long[["series", "date", "value"]].reset_index(drop=True)
        self.macro_df = df
        return df

    # --------------------------------------------------------- US stocks
    @staticmethod
    def _last_closed_us_date() -> datetime.date:
        """Latest US trading date whose daily bar is final (session closed)."""
        ny = pd.Timestamp.now(tz="America/New_York")
        cutoff = ny.normalize() + pd.Timedelta(hours=16, minutes=30)
        return (ny.date() if ny >= cutoff else (ny - pd.Timedelta(days=1)).date())

    def _yf_history(self, ticker: str, start=None) -> pd.DataFrame:
        """yfinance daily history with retries; returns the schema of stocks_daily."""
        import yfinance as yf

        delay = 5.0
        for attempt in range(config.STOCKS_MAX_RETRIES):
            try:
                tk = yf.Ticker(ticker)
                hist = (tk.history(period="max", interval="1d") if start is None
                        else tk.history(start=str(start), interval="1d"))
                break
            except Exception as exc:  # rate limits / transient network errors
                if attempt == config.STOCKS_MAX_RETRIES - 1:
                    raise
                print(f"  {ticker}: {type(exc).__name__}, retry in {delay:.0f}s")
                time.sleep(delay)
                delay *= 2
        if hist is None or hist.empty:
            return pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close",
                                         "volume", "dividends", "stock_splits"])
        df = pd.DataFrame({
            "symbol": ticker,
            "date": hist.index.tz_localize(None).normalize().date,
            "open": hist["Open"].to_numpy("float64"), "high": hist["High"].to_numpy("float64"),
            "low": hist["Low"].to_numpy("float64"), "close": hist["Close"].to_numpy("float64"),
            "volume": hist["Volume"].to_numpy("float64"),
            "dividends": hist.get("Dividends", pd.Series(0.0, index=hist.index)).to_numpy("float64"),
            "stock_splits": hist.get("Stock Splits", pd.Series(0.0, index=hist.index)).to_numpy("float64"),
        })
        df = df[df["date"] <= self._last_closed_us_date()]
        return df.dropna(subset=["close"]).drop_duplicates("date", keep="last")

    def fetch_stocks(self) -> dict[str, int]:
        """Incrementally download daily bars for the US stock universe.

        New tickers get their full history; known tickers get bars after their
        last stored date. A dividend or split among the new bars triggers a full
        re-download of that ticker (adjusted prices change). Each ticker is
        written to DuckDB immediately. Failures are recorded in
        ``self.failed_symbols`` and skipped.

        Returns:
            Mapping ticker -> number of rows written (full reloads count all rows).
        """
        with self._connect() as con:
            stored = dict(con.execute(
                "SELECT symbol, max(date) FROM stocks_daily GROUP BY symbol").fetchall())
        self.failed_symbols, written, self.full_reloads = {}, {}, []
        last_closed = self._last_closed_us_date()
        for ticker in self.candidate_symbols:
            try:
                if ticker in stored:
                    start = stored[ticker] + timedelta(days=1)
                    if start > last_closed:
                        written[ticker] = 0
                        continue
                    df = self._yf_history(ticker, start=start)
                    if ((df["dividends"] > 0) | (df["stock_splits"] > 0)).any():
                        df = self._yf_history(ticker)          # adjusted history changed
                        self.full_reloads.append(ticker)
                        self._replace_stock(ticker, df)
                    else:
                        self._replace_stock(ticker, df, delete_first=False)
                else:
                    df = self._yf_history(ticker)
                    if df.empty:
                        raise ValueError("no data returned")
                    if len(df) < config.STOCKS_MIN_BARS:
                        raise ValueError(f"only {len(df)} bars (delisted or renamed?)")
                    if (last_closed - df["date"].max()).days > config.STOCKS_MAX_STALENESS_DAYS:
                        raise ValueError(f"last bar {df['date'].max()} is stale (delisted?)")
                    self._replace_stock(ticker, df)
                written[ticker] = len(df)
            except Exception as exc:
                self.failed_symbols[ticker] = f"{type(exc).__name__}: {str(exc)[:120]}"
            time.sleep(config.STOCKS_SLEEP_SEC)
        # rejected / failed tickers are never written; stored history of a ticker
        # that fails transiently on a later run is kept untouched
        self.symbols = [t for t in self.candidate_symbols if t not in self.failed_symbols]
        return written

    def _replace_stock(self, ticker: str, df: pd.DataFrame, delete_first: bool = True) -> None:
        if df.empty:
            return
        with self._connect() as con:
            con.execute("BEGIN")
            if delete_first:
                con.execute("DELETE FROM stocks_daily WHERE symbol = ?", [ticker])
            con.register("new_stock", df)
            con.execute("""INSERT OR REPLACE INTO stocks_daily SELECT symbol, date, open, high,
                           low, close, volume, dividends, stock_splits FROM new_stock""")
            con.unregister("new_stock")
            con.execute("COMMIT")

    # --------------------------------------------------------- public API
    def fetch(self) -> dict:
        """Fetch all sources of this market.

        crypto: klines incrementally (+ Fear & Greed); us_stocks: daily bars
        incrementally. Both: yfinance indexes and FRED macro in full. Price bars
        are written to DuckDB per symbol during the download; the small daily
        tables are held in memory until ``persist()`` is called.

        Returns:
            Stats dict (symbols, dropped/failed symbols, new rows, HTTP requests
            for crypto, elapsed seconds per step).
        """
        if self.market == "us_stocks":
            return self._fetch_us_stocks()
        t0 = time.time()
        self._n_requests = 0
        self.validate_symbols()
        t1 = time.time()
        new_rows = self.fetch_klines()
        t2 = time.time()
        n_kline_requests = self._n_requests
        self.fetch_fear_greed()
        self.fetch_indexes()
        self.fetch_macro()
        t3 = time.time()
        self.stats = {
            "route": self.route,
            "symbols": self.symbols,
            "dropped": self.dropped_symbols,
            "new_kline_rows": int(sum(new_rows.values())),
            "new_rows_per_symbol": new_rows,
            "http_requests_validation_and_klines": n_kline_requests,
            "sec_validate": round(t1 - t0, 1),
            "sec_klines": round(t2 - t1, 1),
            "sec_daily_sources": round(t3 - t2, 1),
        }
        return self.stats

    def _fetch_us_stocks(self) -> dict:
        t0 = time.time()
        written = self.fetch_stocks()
        t1 = time.time()
        self.fetch_indexes()
        self.fetch_macro()
        t2 = time.time()
        self.stats = {
            "symbols_loaded": len(self.symbols),
            "failed": self.failed_symbols,
            "full_reloads_after_dividend_or_split": len(self.full_reloads),
            "rows_written": int(sum(written.values())),
            "sec_stocks": round(t1 - t0, 1),
            "sec_daily_sources": round(t2 - t1, 1),
        }
        return self.stats

    def persist(self) -> None:
        """Write the fetched daily/monthly tables into DuckDB (full refresh).

        Klines were already upserted during ``fetch()``. For the small tables,
        rows of each fetched symbol / series are replaced in one transaction.
        """
        with self._connect() as con:
            con.execute("BEGIN")
            if self.fear_greed_df is not None and not self.fear_greed_df.empty:
                con.register("fg", self.fear_greed_df)
                con.execute("DELETE FROM fear_greed")
                con.execute("INSERT INTO fear_greed SELECT date, value, classification FROM fg")
            if self.indexes_df is not None and not self.indexes_df.empty:
                con.register("idx", self.indexes_df)
                con.execute("DELETE FROM indexes_daily WHERE symbol IN (SELECT DISTINCT symbol FROM idx)")
                con.execute("INSERT INTO indexes_daily SELECT symbol, date, open, high, low, close, volume FROM idx")
            if self.macro_df is not None and not self.macro_df.empty:
                con.register("mac", self.macro_df)
                con.execute("DELETE FROM macro WHERE series IN (SELECT DISTINCT series FROM mac)")
                con.execute("INSERT INTO macro SELECT series, date, value FROM mac")
            con.execute("COMMIT")

    def load(self, since: str | pd.Timestamp | None = None) -> None:
        """Load this market's tables from DuckDB into dataframes.

        crypto: ``klines_df``, ``fear_greed_df``; us_stocks: ``stocks_df`` and
        ``btc_daily_df`` (BTC close of each completed UTC day, from klines).
        Both: ``indexes_df``, ``macro_df``.

        Args:
            since: optional timestamp; when given only price bars at or after it
                are loaded (used by incremental transforms). Daily/monthly side
                tables are always loaded in full (they are small).
        """
        params = [] if since is None else [pd.Timestamp(since).to_pydatetime()]
        with self._connect() as con:
            if self.market == "crypto":
                q = "SELECT * FROM klines" + ("" if since is None else " WHERE open_time >= ?")
                self.klines_df = con.execute(q + " ORDER BY symbol, open_time", params).df()
                self.fear_greed_df = con.execute("SELECT * FROM fear_greed ORDER BY date").df()
                bars = self.klines_df
            else:
                q = "SELECT * FROM stocks_daily" + ("" if since is None else " WHERE date >= ?")
                self.stocks_df = con.execute(q + " ORDER BY symbol, date", params).df()
                # BTC daily close = close of the 23:00 UTC candle (day fully closed)
                self.btc_daily_df = con.execute("""
                    SELECT CAST(open_time AS DATE) AS date, arg_max(close, open_time) AS close
                    FROM klines WHERE symbol = ? GROUP BY 1
                    HAVING max(hour(open_time)) = 23 ORDER BY 1""", [config.BTC_SYMBOL]).df()
                bars = self.stocks_df
            self.indexes_df = con.execute("SELECT * FROM indexes_daily ORDER BY symbol, date").df()
            self.macro_df = con.execute("SELECT * FROM macro ORDER BY series, date").df()
        self.symbols = sorted(bars["symbol"].unique().tolist())

    def bars(self) -> pd.DataFrame:
        """Loaded price bars in the generic layout used by TransformData.

        Columns: ``symbol``, ``ts`` (bar open time for crypto, trading date for
        stocks, tz-naive UTC / calendar date) and the market's raw columns.
        """
        if self.market == "crypto":
            return self.klines_df.rename(columns={"open_time": "ts"})
        df = self.stocks_df.rename(columns={"date": "ts"})
        df["ts"] = pd.to_datetime(df["ts"])
        return df

    def count_bars(self, since: str | None = None) -> int:
        """Row count of this market's price table (optionally from a start date)."""
        table, col = (("klines", "open_time") if self.market == "crypto"
                      else ("stocks_daily", "date"))
        q, params = f"SELECT count(*) FROM {table}", []
        if since is not None:
            q += f" WHERE {col} >= ?"
            params = [pd.Timestamp(since).to_pydatetime()]
        with self._connect() as con:
            return con.execute(q, params).fetchone()[0]

    def summary(self) -> pd.DataFrame:
        """Per-symbol row counts and first/last bar time of this market's price table."""
        table, col = (("klines", "open_time") if self.market == "crypto"
                      else ("stocks_daily", "date"))
        with self._connect() as con:
            return con.execute(f"""
                SELECT symbol, count(*) AS n_rows, min({col}) AS first_bar,
                       max({col}) AS last_bar
                FROM {table} GROUP BY symbol ORDER BY symbol""").df()
