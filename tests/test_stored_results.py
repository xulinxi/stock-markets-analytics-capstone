"""Regression: the exact simulator must reproduce the stored strategy metrics.

Re-runs every frozen strategy of ``data/results/<market>/frozen_params.json``
(the validation-chosen one included) on validation and test, with the same data
preparation as ``src.simulate.run_all``, and compares every stored metric
column of ``strategy_metrics.csv`` exactly (bit for bit, up to the float text
round trip of the CSV). New metrics the simulator may add are ignored here.

Skipped when ``data/`` (predictions / results) is not present, e.g. in CI.
"""

import json

import numpy as np
import pandas as pd
import pytest

import config

MARKETS = ["crypto", "us_stocks"]


def _paths(market):
    res = config.DATA_DIR / "results" / market
    return (config.DATA_DIR / f"predictions_{market}.parquet", res / "frozen_params.json",
            res / "strategy_metrics.csv")


def _have(market) -> bool:
    return all(p.exists() for p in _paths(market))


@pytest.fixture(scope="module")
def prepared():
    """Prediction tables prepared exactly as in run_all (loaded once per module)."""
    from src import simulate as S
    cache = {}

    def get(market):
        if market not in cache:
            df = S.load_predictions(market)
            for m in ("dt", "lr"):
                df[f"proba_{m}_rank_pct"] = df.groupby("ts")[f"proba_{m}"].rank(pct=True, method="first")
            cache[market] = (df, {s: S.Simulator(df, market, s) for s in ("validation", "test")})
        return cache[market]
    return get


def _strategies(market):
    if not _have(market):
        return []
    fp = json.load(open(_paths(market)[1]))
    names = [k for k, v in fp.items() if isinstance(v, dict) and "score_col" in v]
    best = fp["best_on_validation"]
    return [best] + [n for n in names if n != best]       # validation-chosen first


CASES = [(m, s) for m in MARKETS for s in (_strategies(m) or ["<no data>"])]


@pytest.mark.parametrize("market,strategy", CASES)
def test_stored_strategy_metrics_reproduce(prepared, market, strategy):
    if not _have(market):
        pytest.skip(f"data/ for {market} not present (predictions_{market}.parquet, "
                    f"results/{market}/frozen_params.json, strategy_metrics.csv): "
                    "stored-result regression skipped")
    if strategy == "d_regime" and market == "us_stocks" and not config.DB_PATH.exists():
        pytest.skip("market.duckdb not present (needed for the S&P 500 regime filter)")
    from src.simulate import SimulationParams
    fp = json.load(open(_paths(market)[1]))
    p = SimulationParams(**fp[strategy])                  # defaults for any new field
    stored = pd.read_csv(_paths(market)[2])
    _, sims = prepared(market)
    for split, sim in sims.items():
        got = sim.run(p)["metrics"]
        row = stored[(stored["strategy"] == strategy) & (stored["split"] == split)]
        assert len(row) == 1, (strategy, split)
        row = row.iloc[0]
        cols = [c for c in stored.columns
                if c not in ("strategy", "split", "kind", "eligible_on_validation", "best_on_validation")]
        for c in cols:
            a, b = float(got[c]), float(row[c])
            if np.isnan(b):
                assert np.isnan(a), (market, strategy, split, c, a, b)
            else:
                assert a == b, (market, strategy, split, c, a, b)
