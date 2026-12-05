"""Integrity checks for the feature tables.

Run:  python -m src.checks            (both markets)

1. Truncation (look-ahead) test: features computed on bars up to a cut-off T
   must equal features computed on the full history for every row <= T. Any
   non-target column that changes when future bars are added leaks the future.
2. Incremental vs full (crypto): drop the last N hours from the full feature
   table, run the incremental update, and compare the rewritten rows with the
   full recompute.
3. Row integrity: one row per (symbol, ts) and row count == stored price bars.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_repo import DataRepository
from src.transform import KEY_COLUMNS, TransformData

NON_FEATURE = {"growth_future_h", "is_positive_growth_future", "is_strong_growth_future",
               "future_max_high", "future_min_low", "future_min_low_next_bar"}


def _compare(a: pd.DataFrame, b: pd.DataFrame, cols: list[str], rtol: float = 1e-5) -> dict[str, float]:
    """Share of mismatching values per column (NaN == NaN counts as equal)."""
    m = a.merge(b, on=KEY_COLUMNS, suffixes=("_a", "_b"))
    out = {}
    for c in cols:
        x, y = m[f"{c}_a"], m[f"{c}_b"]
        if x.dtype.kind in "fiu" or str(x.dtype) in ("Int8", "Float32"):
            xv, yv = x.astype("float64").to_numpy(), y.astype("float64").to_numpy()
            same = np.isclose(xv, yv, rtol=rtol, atol=1e-8, equal_nan=True)
        else:
            same = (x.astype(str) == y.astype(str)).to_numpy()
        bad = float(1 - same.mean())
        if bad > 0:
            out[c] = bad
    return out


def truncation_test(market: str, symbols: list[str], cutoff: str) -> dict[str, float]:
    """Compare features built on bars <= cutoff with features built on all bars.

    Returns:
        Columns with mismatches on rows <= cutoff (empty dict = no look-ahead).
    """
    repo = DataRepository(market=market)
    repo.load()
    bars = repo.bars()
    if market == "crypto":  # keep BTC/ETH for the context features
        symbols = sorted(set(symbols) | {"BTCUSDT", "ETHUSDT"})
    bars = bars[bars["symbol"].isin(symbols)]
    t = TransformData(repo)
    full = t.build_features(bars, fit_thresholds=False)
    cut = t.build_features(bars[bars["ts"] <= pd.Timestamp(cutoff)], fit_thresholds=False)
    full = full[full["ts"] <= pd.Timestamp(cutoff)]
    cols = [c for c in full.columns if c not in KEY_COLUMNS and c not in NON_FEATURE]
    return _compare(full, cut, cols, rtol=0)


def incremental_vs_full(drop_hours: int = 100) -> dict:
    """Simulate an incremental crypto run and compare it with the full table."""
    repo = DataRepository(market="crypto")
    t = TransformData(repo)
    full = t.load()
    last = full.groupby("symbol")["ts"].transform("max")
    existing = full[full["ts"] <= last - pd.Timedelta(hours=drop_hours)].reset_index(drop=True)
    inc = t._incremental(existing)
    assert len(inc) == len(full), (len(inc), len(full))
    recent = inc[inc["ts"] > last.max() - pd.Timedelta(hours=drop_hours + 48)]
    cols = [c for c in full.columns if c not in KEY_COLUMNS]
    return {"rows_compared": int(len(recent)),
            "mismatch_share": _compare(full, recent, cols, rtol=1e-4)}


def row_integrity(market: str) -> dict:
    """Row-count and uniqueness checks of a stored feature table."""
    repo = DataRepository(market=market)
    t = TransformData(repo)
    df = t.load()
    expected = repo.count_bars(since=t.cfg["features_start"])
    return {"rows": len(df), "expected": expected, "equal": len(df) == expected,
            "duplicates": int(df.duplicated(KEY_COLUMNS).sum())}


if __name__ == "__main__":
    print("crypto rows:", row_integrity("crypto"))
    print("crypto truncation:", truncation_test("crypto", ["SOLUSDT", "DOGEUSDT"], "2024-06-15 12:00"))
    print("crypto incremental vs full:", incremental_vs_full())
    print("stocks rows:", row_integrity("us_stocks"))
    print("stocks truncation:", truncation_test("us_stocks", ["AAPL", "KO", "JPM"], "2015-06-15"))
