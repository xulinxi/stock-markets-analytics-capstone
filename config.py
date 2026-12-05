"""Project-wide configuration: paths, universe, data sources and feature settings."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DB_PATH = DATA_DIR / "market.duckdb"

# ---------------------------------------------------------------------------
# Crypto universe (Binance spot, quoted in USDT)
# ---------------------------------------------------------------------------
# Candidate list: liquid pairs with long history, no stablecoins / wrapped tokens.
# DataRepository.validate_symbols() checks each one against the API at run time
# and drops symbols that return no data or have stopped trading (no candle in
# the last MAX_STALENESS_DAYS). As of Dec 2026 that drops EOSUSDT (delisted
# May 2025), MKRUSDT (delisted Sep 2025) and MATICUSDT (renamed to POL in
# Sep 2024). POLUSDT is deliberately not added: it only has data from Sep 2024,
# and stitching two tickers would mix two different instruments' histories.
CANDIDATE_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT",
    "AVAXUSDT", "DOTUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "TRXUSDT", "ATOMUSDT",
    "UNIUSDT", "ETCUSDT", "XLMUSDT", "NEARUSDT", "FILUSDT", "ALGOUSDT", "VETUSDT",
    "ICPUSDT", "AAVEUSDT", "HBARUSDT", "SANDUSDT", "MANAUSDT", "AXSUSDT",
    "THETAUSDT", "EOSUSDT", "XTZUSDT", "GRTUSDT", "EGLDUSDT", "CHZUSDT", "ENJUSDT",
    "ZECUSDT", "DASHUSDT", "COMPUSDT", "MKRUSDT", "SNXUSDT", "CRVUSDT",
    "SUSHIUSDT", "1INCHUSDT", "MATICUSDT",
]
MAX_STALENESS_DAYS = 3
# US stocks: the 190 largest US companies used in the course (module 05 data_repo.py).
US_STOCKS = [
    "NVDA", "AAPL", "MSFT", "GOOG", "AMZN", "AVGO", "META", "TSLA", "LLY", "BRK-B",
    "MU", "WMT", "AMD", "JPM", "V", "XOM", "JNJ", "MA", "ABBV", "INTC",
    "PLTR", "CVX", "COST", "CSCO", "ORCL", "KO", "PG", "UNH", "MRK", "BAC",
    "AMAT", "HD", "PM", "GE", "LRCX", "PANW", "DELL", "CAT", "MS", "TXN",
    "GS", "RTX", "CRWD", "TMO", "NFLX", "WFC", "AMGN", "IBM", "GEV", "ANET",
    "KLAC", "AXP", "ADI", "C", "GILD", "APH", "QCOM", "MRVL", "SNDK", "DIS",
    "BLK", "CRM", "PEP", "ABT", "MCD", "VZ", "COP", "UNP", "DE", "NEE",
    "WELL", "PFE", "DHR", "SCCO", "ISRG", "TMUS", "TJX", "SCHW", "LMT", "WDC",
    "BX", "T", "IBKR", "BA", "VRTX", "UBER", "SPGI", "PGR", "MO", "COF",
    "MPC", "BMY", "PLD", "SBUX", "SYK", "PH", "BKNG", "SNOW", "LOW", "NEM",
    "CVS", "MCK", "NOW", "ADP", "GLW", "NET", "VLO", "SO", "PSX", "CME",
    "HCA", "MAR", "EQIX", "FTNT", "BNY", "GD", "ABNB", "DUK", "CSX", "ADBE",
    "EMR", "PWR", "DDOG", "FCX", "VRT", "USB", "CDNS", "SNPS", "CEG", "MRSH",
    "PNC", "WM", "WMB", "ICE", "ELV", "MMM", "UPS", "MNST", "MRNA", "INTU",
    "KKR", "CTAS", "EOG", "AMT", "APP", "ECL", "EPD", "REGN", "MCO", "LITE",
    "RCL", "HOOD", "HWM", "SPG", "TRV", "MSI", "MDLZ", "ITW", "NOC", "SHW",
    "SLB", "HLT", "CMCSA", "CI", "HPE", "WBD", "DASH", "NSC", "CVNA", "KMI",
    "CL", "URI", "ROST", "FDX", "GM", "RSG", "ET", "CMI", "ORLY", "AEP",
    "HON", "APO", "APD", "DLR", "TGT", "AJG", "TRGP", "LNG", "TDG", "BE",
]
STOCKS_FEATURES_START = "2000-01-01"   # features/targets kept from this date (older bars = warm-up)
STOCKS_SLEEP_SEC = 1.0
STOCKS_MAX_RETRIES = 4
STOCKS_MIN_BARS = 60                  # reject tickers with less history than this
STOCKS_MAX_STALENESS_DAYS = 10        # reject tickers whose last bar is older than this

BTC_SYMBOL = "BTCUSDT"
ETH_SYMBOL = "ETHUSDT"

# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------
KLINES_START = "2020-01-01"          # first open_time to download (UTC)
KLINES_INTERVAL = "1h"
BINANCE_API_URL = "https://data-api.binance.vision/api/v3/klines"
BINANCE_ARCHIVE_URL = (
    "https://data.binance.vision/data/spot/monthly/klines/{symbol}/1h/{symbol}-1h-{ym}.zip"
)
BINANCE_LIMIT = 1000                  # candles per request (API max)
REQUEST_SLEEP_SEC = 0.15              # politeness delay between requests
MAX_RETRIES = 6

FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=0&format=json"

DAILY_START = "1998-01-01"            # daily / monthly sources: covers stock features from 2000 + warm-up
# yfinance symbol -> short name used in feature columns
INDEX_TICKERS = {
    "^GSPC": "sp500",
    "^IXIC": "nasdaq",
    "^VIX": "vix",
    "GC=F": "gold",
    "CL=F": "oil",
    "DX-Y.NYB": "dxy",
}
# Benchmarks stored in indexes_daily with dividend-adjusted prices (total return);
# used only by the simulation, never as features.
BENCHMARK_TICKERS = {"SPY": "spy"}
FRED_SERIES = ["DGS2", "DGS10", "FEDFUNDS", "CPILFESL"]
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
# Monthly series dated by reference month (first day). FEDFUNDS for month M is
# released early in M+1 and core CPI mid-M+1, so a value is only treated as
# known from the first day of month M + MONTHLY_AVAILABILITY_LAG_MONTHS.
MONTHLY_SERIES = ["FEDFUNDS", "CPILFESL"]
MONTHLY_AVAILABILITY_LAG_MONTHS = 2

# ---------------------------------------------------------------------------
# Feature settings
# ---------------------------------------------------------------------------
# Split boundaries are frozen (they were first derived as 70% / 15% / 15% of each
# market's date range). Deriving them from the latest bar instead would move the
# boundaries on every data update and slide test rows into validation. New bars
# simply extend TEST. The first `horizon_bars` bars after each boundary are an
# embargo. Anything fitted on data (volatility-regime thresholds, scalers,
# models) uses only rows before `val_start`.
SPLIT_DATES = {
    "crypto": {"val_start": "2024-11-06", "test_start": "2025-11-20"},
    "us_stocks": {"val_start": "2018-11-05", "test_start": "2022-11-19"},
}

# One entry per market. DataRepository / TransformData take the market name and
# read all bar-dependent settings from here, so both markets share one code path.
# Window lengths are expressed in bars of that market.
MARKETS = {
    "crypto": {
        "bar": "1h",
        "suffix": "h",                       # used in feature names: growth_24h
        "horizon_bars": 24,                  # target: growth over the next 24 hours
        "strong_threshold": 1.02,
        "periods_per_year": 24 * 365,
        "universe": CANDIDATE_SYMBOLS,
        "features_start": None,
        "features_path": DATA_DIR / "features_crypto.parquet",
        "vol_thresholds_path": DATA_DIR / "volatility_regime_thresholds_crypto.json",
        "incremental": True,
        "warmup_bars": 1100,                 # history recomputed per symbol in incremental mode
        "rewrite_bars": 48,                  # trailing rows re-written (their targets were NaN)
        "growth_bars": [1, 4, 12, 24, 72, 168, 720],
        "volatility_window": 24 * 30,
        "benchmark": "btc",
        "rs_windows": [24, 168],
        "beta_window": 168,
        "rank_windows": [24, 168],
        "breadth_growth_window": 24,
        "extreme_window": 720,               # rolling high / low (30 days)
        "zscore_window": 168,
        "vol_ratio_windows": (24, 720),
        "range_vol_window": 24,              # Parkinson / Garman-Klass
    },
    "us_stocks": {
        "bar": "1d",
        "suffix": "d",
        "horizon_bars": 5,                   # target: growth over the next 5 trading days
        "strong_threshold": 1.01,
        "periods_per_year": 252,
        "universe": US_STOCKS,
        "features_start": STOCKS_FEATURES_START,
        "features_path": DATA_DIR / "features_us_stocks.parquet",
        "vol_thresholds_path": DATA_DIR / "volatility_regime_thresholds_us_stocks.json",
        # Adjusted daily history is rewritten whenever a stock pays a dividend or
        # splits (most of the universe does so every quarter), so the stock table
        # is always recomputed in full (about a minute).
        "incremental": False,
        "warmup_bars": 300,
        "rewrite_bars": 10,
        "growth_bars": [1, 3, 5, 21, 63, 126, 252],
        "volatility_window": 30,
        "benchmark": "sp500",
        "rs_windows": [21, 63],
        "beta_window": 126,
        "rank_windows": [5, 21, 126],
        "breadth_growth_window": 21,
        "breadth_sma_window": 50,
        "extreme_window": 252,
        "zscore_window": 63,
        "vol_ratio_windows": (5, 63),
        "range_vol_window": 21,
    },
}

# ---------------------------------------------------------------------------
# Simulation costs (per side) and short financing
# ---------------------------------------------------------------------------
COSTS = {
    "crypto": {"fee": 0.001, "slippage": 0.0005,
               "borrow_per_bar": 0.0001 / 8},          # 0.01% per 8h held, hourly bars
    "us_stocks": {"fee": 0.0005, "slippage": 0.0005,
                  "borrow_per_bar": 0.03 / 252},       # 3% per year, daily bars
}
# Strategy selection on validation: a configuration needs at least this many
# trades on the validation split to be eligible (fewer trades = too small a
# sample to trust its Sharpe ratio).
MIN_TRADES = {"crypto": 300, "us_stocks": 200}

REPORTS_DIR = PROJECT_DIR / "reports" / "figures"

# ---------------------------------------------------------------------------
# Data snapshot ("run from a file on drive"): link to sma_capstone_snapshot.zip
# built by scripts/make_snapshot.py. The SNAPSHOT_URL environment variable
# overrides this value. A shared Google Drive folder link also works (the zip is
# found by name). Shared folder: https://drive.google.com/drive/folders/1a1xAE1LZES1xpLERdFC1ON5jd9v-lYvY?usp=sharing
# ---------------------------------------------------------------------------
SNAPSHOT_URL = "https://drive.google.com/file/d/1EBUb3Bk3HrJjyrOnI4SzF5_8egFihgm5/view?usp=sharing"
