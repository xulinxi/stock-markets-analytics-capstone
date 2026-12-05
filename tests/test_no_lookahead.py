"""Look-ahead / leakage checks on the real data (skipped when data or models are absent).

1. No future-looking column is a model feature; stocks have no BTC features.
2. Truncation test (src/checks.py): features computed on bars up to T equal
   features computed on the full history for every row <= T.
3. Everything fitted on data uses TRAIN only: volatility-regime thresholds,
   the train-only models (their stored validation probabilities are reproduced
   from the saved train-only model), the logistic regression's scaler.
4. Embargo: no training target window reaches a validation bar, and no
   validation target window reaches a test bar (row-based, so data gaps count).
5. Strategy choices are logged on validation only.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

import config
from src import checks
from src.train import TARGET, TrainModel

MARKETS = ["crypto", "us_stocks"]
HAVE_DATA = config.DB_PATH.exists() and all(config.MARKETS[m]["features_path"].exists() for m in MARKETS)
HAVE_MODELS = all((config.DATA_DIR / "models" / m / "meta.json").exists()
                  and (config.DATA_DIR / f"predictions_{m}.parquet").exists() for m in MARKETS)
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="feature tables / DuckDB not built")
needs_models = pytest.mark.skipif(not (HAVE_DATA and HAVE_MODELS), reason="models not trained")


@pytest.fixture(scope="module", params=MARKETS)
def prepared(request):
    if not (HAVE_DATA and HAVE_MODELS):
        pytest.skip("data / models not available")
    tm = TrainModel(request.param)
    tm.prepare_dataframe()
    return tm


@needs_data
@pytest.mark.parametrize("market", MARKETS)
def test_feature_lists_exclude_future_columns(market):
    cols = pd.read_parquet(config.MARKETS[market]["features_path"]).columns
    tm = TrainModel(market)
    tm.define_feature_sets(cols)
    feats = tm.NUMERICAL + tm.CATEGORICAL
    bad = [c for c in feats if "future" in c or c in checks.NON_FEATURE]
    assert not bad
    if market == "us_stocks":
        assert not [c for c in feats if c.startswith("btc_")]


@needs_data
@pytest.mark.parametrize("market,symbols,cutoff", [
    ("crypto", ["SOLUSDT", "DOGEUSDT"], "2024-06-15 12:00"),
    ("us_stocks", ["AAPL", "KO", "JPM"], "2015-06-15"),
])
def test_truncation_no_lookahead(market, symbols, cutoff):
    assert checks.truncation_test(market, symbols, cutoff) == {}


@needs_data
@pytest.mark.parametrize("market", MARKETS)
def test_volatility_thresholds_fitted_on_train_only(market):
    vt = json.load(open(config.MARKETS[market]["vol_thresholds_path"]))
    assert pd.Timestamp(vt["cutoff"]) == pd.Timestamp(config.SPLIT_DATES[market]["val_start"])
    feats = pd.read_parquet(config.MARKETS[market]["features_path"], columns=["ts", "volatility"])
    pre = feats.loc[feats["ts"] < pd.Timestamp(vt["cutoff"]), "volatility"].dropna()
    assert len(pre) == vt["n_rows"]
    assert vt["thresholds"] == pytest.approx([pre.quantile(1 / 3), pre.quantile(2 / 3)])


@needs_models
def test_embargo_targets_do_not_cross_boundaries(prepared):
    df = prepared.df_full.sort_values(["symbol", "ts"])
    hz = prepared.cfg["horizon_bars"]
    exit_ts = df.groupby("symbol")["ts"].shift(-hz)                 # bar whose close sets the target
    first_val = df.loc[df["split"] == "validation", "ts"].min()
    first_test = df.loc[df["split"] == "test", "ts"].min()
    tr = (df["split"] == "train") & df["has_target"]
    va = (df["split"] == "validation") & df["has_target"]
    assert exit_ts[tr].max() < first_val
    assert exit_ts[va].max() < first_test


@needs_models
def test_validation_probabilities_come_from_train_only_model(prepared):
    tm = prepared
    pred = pd.read_parquet(config.DATA_DIR / f"predictions_{tm.market}.parquet",
                           columns=["symbol", "ts", "split", "proba_lr", "proba_xgb"])
    val = (tm.df_full["split"] == "validation").to_numpy()
    X = tm._matrix()[val]
    keys = tm.df_full.loc[val, ["symbol", "ts"]].reset_index(drop=True)
    stored = keys.merge(pred, on=["symbol", "ts"], how="left")
    for m in ("lr", "xgb"):
        model = joblib.load(tm.models_dir / f"{m}_train.joblib")
        p = model.predict_proba(X)[:, 1]
        np.testing.assert_allclose(stored[f"proba_{m}"].to_numpy(), p, rtol=1e-4, atol=1e-5)
    # the train-only scaler saw only training rows
    meta = json.load(open(tm.models_dir / "meta.json"))
    lr = joblib.load(tm.models_dir / "lr_train.joblib")
    n_train = int(((tm.df_full["split"] == "train") & tm.df_full["has_target"]).sum())
    assert meta["tuning_info"]["train_rows"] == n_train
    assert lr[0].n_samples_seen_ == n_train            # fitted on all train rows, nothing else


@needs_models
@pytest.mark.parametrize("market", MARKETS)
def test_strategy_choices_use_validation_only(market):
    res = config.DATA_DIR / "results" / market
    sweeps = pd.read_csv(res / "strategy_sweeps_validation.csv")
    assert set(sweeps["split"]) == {"validation"}
    for name in ("tuning_thresholds", "tuning_rank_rules"):
        assert (res / f"{name}.csv").exists()
    frozen = json.load(open(res / "frozen_params.json"))
    sm = pd.read_csv(res / "strategy_metrics.csv")
    best = sm[(sm["split"] == "validation") & sm["best_on_validation"]]
    assert list(best["strategy"]) == [frozen["best_on_validation"]]
    assert bool(best["eligible_on_validation"].iloc[0])
    assert best["trades"].iloc[0] >= config.MIN_TRADES[market]
