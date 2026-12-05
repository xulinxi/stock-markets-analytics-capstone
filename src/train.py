"""Modelling: feature sets, temporal split, baselines, tuned classifiers, predictions.

Mirrors the course's ``TrainModel`` (``prepare_dataframe`` / train / ``persist``
/ ``load`` / ``make_inference``) for both markets of ``config.MARKETS``.

Protocol (all choices on validation)
------------------------------------
* Temporal split with frozen boundaries ``config.SPLIT_DATES`` (first set as
  70% / 15% / 15% of the date range; new bars extend test). The first
  ``horizon_bars`` bars of validation and of test are an embargo (split =
  "embargo") so that no target window straddles a boundary. Rows whose target is NaN (last bars) are kept for inference but are
  excluded from fitting and metrics.
* Hyperparameters are tuned by fitting on TRAIN and scoring on VALIDATION
  (precision of the top 10% probabilities, ROC AUC). Every tuning table is
  saved to ``data/results/<market>/tuning_*.csv``.
* The chosen configuration is then refit on TRAIN + VALIDATION and used for
  TEST predictions. The train-only model's probabilities are kept for
  VALIDATION rows, so thresholds and strategy parameters are chosen without
  touching TEST.
* Column ``proba_<model>`` therefore holds: train rows = refit model
  (IN-SAMPLE, flagged by ``in_sample = 1``, never use for decisions);
  validation rows = train-only model; test rows = refit model.
* Decision thresholds for RF / XGB are chosen on validation only:
  ``pred10/pred11`` use an absolute probability threshold (course style);
  ``pred12/pred13`` use a per-bar cross-sectional rank cut-off, which keeps
  the selection rate stable when the probability level drifts between
  periods (the absolute thresholds fire on a very different share of test
  rows, mainly because the feature regime changes).
"""

from __future__ import annotations

import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import config
from src.transform import CANDLE_PATTERNS, TALIB_FEATURES, feature_spec

SEED = 42
TARGET = "is_positive_growth_future"
TOP_SHARE = 0.10            # tuning metric: precision of the top 10% probabilities
XGB_MIN_TREES = 50          # floor on the early-stopped number of boosting rounds

# market-specific column names used by baselines / context
MARKET_COLS = {
    "crypto": {"momentum": "growth_24h", "market": "btc_growth_24h",
               "rank": "growth_24h_rank_pct", "fear": ("fear_greed", "<=", 25)},
    "us_stocks": {"momentum": "growth_5d", "market": "sp500_growth_5d",
                  "rank": "growth_5d_rank_pct", "fear": ("vix_close", ">", 30)},
}
CONTEXT_COLS = {
    "crypto": ["hour", "weekday", "month", "session", "volatility_regime", "fear_greed_class",
               "fear_greed", "rsi", "volatility", "btc_growth_24h", "market_breadth_24h",
               "growth_24h", "growth_24h_rank_pct", "volume_zscore_168h"],
    "us_stocks": ["weekday", "month", "volatility_regime", "vix_close", "rsi", "volatility",
                  "sp500_growth_5d", "market_breadth_21d", "breadth_above_sma50", "growth_5d",
                  "growth_5d_rank_pct", "volume_zscore_63d", "fedfunds"],
}
MACRO_PREFIXES = ("sp500_", "nasdaq_", "gold_", "oil_", "dxy_")
MACRO_EXACT = {"vix_close", "dgs10", "dgs2", "yield_spread_10y_2y", "fedfunds", "cpi_core_yoy"}


def precision_at_top(y: np.ndarray, proba: np.ndarray, share: float = TOP_SHARE) -> float:
    """Precision among the ``share`` highest probabilities (stable sort, no random ties)."""
    n = max(1, int(len(proba) * share))
    idx = np.argsort(-proba, kind="stable")[:n]
    return float(y[idx].mean())


def future_looking(columns) -> list[str]:
    """Columns that look into the future (targets / simulation helpers): never features."""
    return [c for c in columns
            if c.startswith("future_") or "growth_future" in c or "outperform_future" in c]


def add_relative_target(df: pd.DataFrame, horizons, price_col: str = "close") -> pd.DataFrame:
    """Relative (cross-sectional) targets, one pair of columns per horizon in bars.

    ``growth_future_{h}b`` = close(t + h) / close(t) of the same symbol, and
    ``is_outperform_future_{h}b`` = 1.0 when that growth is above the median growth
    of all symbols with a defined value at the same bar ``ts``, 0.0 otherwise,
    NaN when the future close (or the bar's median) is missing.

    These are TARGETS (they use future prices): their names are caught by
    ``future_looking`` so they can never enter the feature list, and the input
    columns are not modified (a new frame is returned). Not written to the stored
    feature files. Note: a horizon longer than ``config.MARKETS[m]["horizon_bars"]``
    needs a longer embargo than the current split uses.

    Args:
        df: long frame with ``symbol``, ``ts`` and ``price_col``.
        horizons: iterable of positive ints (bars).
    """
    out = df.copy()
    order = out.sort_values(["symbol", "ts"]).index
    px = out.loc[order, price_col]
    sym = out.loc[order, "symbol"]
    for h in horizons:
        h = int(h)
        if h <= 0:
            raise ValueError("horizons must be positive")
        g = (px.groupby(sym).shift(-h) / px).reindex(out.index)
        med = g.groupby(out["ts"]).transform("median")
        y = (g > med).astype(float).where(g.notna() & med.notna())
        out[f"growth_future_{h}b"] = g
        out[f"is_outperform_future_{h}b"] = y
    return out


class TrainModel:
    """Train and evaluate classifiers for one market's feature table."""

    def __init__(self, market: str, tuning_sample: int | None = None):
        """Create a trainer.

        Args:
            market: key of ``config.MARKETS``.
            tuning_sample: rows of TRAIN sampled (seed 42) for DT / RF / LR tuning
                fits; ``None`` uses all train rows. XGBoost always uses all rows.
        """
        self.market = market
        self.cfg = config.MARKETS[market]
        self.tuning_sample = tuning_sample
        self.results_dir = config.DATA_DIR / "results" / market
        self.models_dir = config.DATA_DIR / "models" / market
        self.pred_path = config.DATA_DIR / f"predictions_{market}.parquet"
        self.df_full: pd.DataFrame | None = None
        self.models: dict = {}
        self.chosen: dict = {}
        self.thresholds: dict = {}
        self.timings: dict = {}

    # ============================================================ features
    def define_feature_sets(self, columns) -> None:
        """Named feature lists as in the course (GROWTH, TECHNICAL_*, ..., DUMMIES)."""
        spec = feature_spec(self.market)
        self.GROWTH = [c for c in spec["lecture"] if c.startswith("growth_")]
        self.TECHNICAL_INDICATORS = list(TALIB_FEATURES)
        self.TECHNICAL_PATTERNS = list(CANDLE_PATTERNS)
        self.CUSTOM_NUMERICAL = ["sma10", "sma20", "growing_moving_average",
                                 "high_minus_low_relative", "volatility", "ln_volume"]
        self.MACRO = [c for c in spec["new"] if c.startswith(MACRO_PREFIXES) or c in MACRO_EXACT]
        self.NEW_FEATURES = [c for c in spec["new"] if c not in self.MACRO]
        # price-level columns stay in the table but are not model inputs (see
        # src.transform.LECTURE_RAW_PRICE_LEVEL); their *_to_close / *_zscore versions are
        self.RAW_PRICE_LEVEL = list(spec["raw_price_level"])
        self.NUMERICAL = [c for c in (self.GROWTH + self.TECHNICAL_INDICATORS + self.TECHNICAL_PATTERNS
                                      + self.CUSTOM_NUMERICAL + self.NEW_FEATURES + self.MACRO)
                          if c not in self.RAW_PRICE_LEVEL]
        self.CATEGORICAL = list(spec["categorical"])
        self.TO_PREDICT = list(spec["targets"])
        self.TO_DROP = (spec["keys"] + spec["raw"] + spec["simulation"] + self.TO_PREDICT
                        + self.CATEGORICAL)
        assert len(set(self.NUMERICAL)) == len(self.NUMERICAL)
        missing = [c for c in self.NUMERICAL + self.CATEGORICAL if c not in columns]
        assert not missing, missing

    def prepare_dataframe(self) -> pd.DataFrame:
        """Load features, build dummies, clean, and assign the temporal split.

        Returns:
            ``self.df_full`` with ``split`` in {train, validation, test, embargo}.
        """
        t0 = time.time()
        df = pd.read_parquet(self.cfg["features_path"])
        self.define_feature_sets(df.columns)
        dummies = pd.get_dummies(df[self.CATEGORICAL].astype(str), prefix=self.CATEGORICAL,
                                 dtype="int8")
        self.DUMMIES = list(dummies.columns)
        df = pd.concat([df, dummies], axis=1)
        self.FEATURES = self.NUMERICAL + self.DUMMIES
        bad = future_looking(self.FEATURES)
        assert not bad, f"future-looking columns among features: {bad}"

        # cleaning as in the course: +-inf -> NaN -> 0
        df[self.NUMERICAL] = (df[self.NUMERICAL].replace([np.inf, -np.inf], np.nan)
                              .fillna(0).astype("float32"))
        with open(self.cfg["vol_thresholds_path"]) as fh:   # binning fitted on train only
            vt = json.load(fh)
        assert pd.Timestamp(vt["cutoff"]) <= pd.Timestamp(config.SPLIT_DATES[self.market]["val_start"]), vt

        df = df.copy()   # de-fragment after the dummy concat
        # temporal split with embargo (frozen boundaries, see config.SPLIT_DATES)
        self.val_start = pd.Timestamp(config.SPLIT_DATES[self.market]["val_start"])
        self.test_start = pd.Timestamp(config.SPLIT_DATES[self.market]["test_start"])
        times = np.sort(df["ts"].unique())
        hz = self.cfg["horizon_bars"]

        def after(t0_, n):  # timestamp n bars after the first bar >= t0_
            i = np.searchsorted(times, np.datetime64(t0_))
            return pd.Timestamp(times[min(i + n, len(times) - 1)])

        self.val_embargo_end = after(self.val_start, hz)
        self.test_embargo_end = after(self.test_start, hz)
        ts = df["ts"]
        split = np.full(len(df), "train", dtype=object)
        split[(ts >= self.val_start) & (ts < self.val_embargo_end)] = "embargo"
        split[(ts >= self.val_embargo_end) & (ts < self.test_start)] = "validation"
        split[(ts >= self.test_start) & (ts < self.test_embargo_end)] = "embargo"
        split[ts >= self.test_embargo_end] = "test"
        df["split"] = split
        df["has_target"] = df[TARGET].notna()
        self.df_full = df
        self.timings["prepare_sec"] = round(time.time() - t0, 1)
        return df

    def split_summary(self) -> pd.DataFrame:
        """Dates and row counts of each split (rows with a target and all rows)."""
        df = self.df_full
        g = df.groupby("split").agg(first_ts=("ts", "min"), last_ts=("ts", "max"),
                                    rows=("ts", "size"), rows_with_target=("has_target", "sum"),
                                    positive_rate=(TARGET, lambda s: s.astype(float).mean()))
        return g.reindex(["train", "embargo", "validation", "test"])

    def _matrix(self) -> np.ndarray:
        """All feature rows as one float32 matrix (cached)."""
        if getattr(self, "_X", None) is None:
            self._X = self.df_full[self.FEATURES].to_numpy(np.float32)
        return self._X

    def _xy(self, split: str | list[str], sample: int | None = None):
        splits = [split] if isinstance(split, str) else split
        m = self.df_full["split"].isin(splits) & self.df_full["has_target"]
        idx = np.flatnonzero(m.to_numpy())
        if sample and len(idx) > sample:
            idx = np.sort(np.random.RandomState(SEED).choice(idx, sample, replace=False))
        X = self._matrix()[idx]
        y = self.df_full[TARGET].to_numpy()[idx].astype("int8")
        return X, y

    # ============================================================ baselines
    def add_manual_predictions(self) -> list[str]:
        """Hand-rule baselines pred0..pred4 (0/1 columns)."""
        df, mc = self.df_full, MARKET_COLS[self.market]
        col, op, level = mc["fear"]
        rules = {
            "pred0_manual_rsi_oversold": df["rsi"] < 30,
            "pred1_manual_momentum": df[mc["momentum"]] > 1,
            "pred2_manual_momentum_and_market": (df[mc["momentum"]] > 1) & (df[mc["market"]] > 1),
            f"pred3_manual_{'fear_greed_le_25' if self.market == 'crypto' else 'vix_gt_30'}":
                (df[col] <= level) if op == "<=" else (df[col] > level),
            "pred4_manual_top20pct_rank": df[mc["rank"]] >= 0.8,
        }
        for name, rule in rules.items():
            df[name] = rule.astype("int8")
        self.manual_cols = list(rules)
        return self.manual_cols

    # ============================================================ tuning
    def _score(self, y, proba) -> dict:
        return {"precision_top10pct": precision_at_top(y, proba),
                "roc_auc": float(roc_auc_score(y, proba))}

    def _save_table(self, rows: list[dict], name: str) -> pd.DataFrame:
        os.makedirs(self.results_dir, exist_ok=True)
        t = pd.DataFrame(rows)
        t.to_csv(self.results_dir / f"tuning_{name}.csv", index=False)
        return t

    def tune_and_fit(self, rf_grid=None, xgb_trials: int = 15) -> dict:
        """Tune DT, RF, LR and XGB on train -> validation, then refit on train+val.

        Args:
            rf_grid: list of (max_depth, n_estimators) to try for random forest.
            xgb_trials: number of random XGBoost configurations (seed 42).

        Returns:
            Dict of chosen hyperparameters per model.
        """
        Xtr, ytr = self._xy("train")
        Xs, ys = self._xy("train", sample=self.tuning_sample)
        Xva, yva = self._xy("validation")
        rf_samples = min(200_000, len(Xtr))
        self.tuning_info = {"train_rows": len(Xtr), "tuning_sample_rows": len(Xs),
                            "rf_max_samples": rf_samples, "validation_rows": len(Xva)}
        candidates = {}

        # ---- Decision tree: max_depth 1..20
        t0 = time.time()
        rows = []
        for d in range(1, 21):
            m = DecisionTreeClassifier(max_depth=d, random_state=SEED).fit(Xs, ys)
            rows.append({"max_depth": d, **self._score(yva, m.predict_proba(Xva)[:, 1])})
        t = self._save_table(rows, "dt")
        best = t.sort_values(["precision_top10pct", "roc_auc"], ascending=False).iloc[0]
        candidates["dt"] = {"max_depth": int(best["max_depth"])}
        self.timings["tune_dt_sec"] = round(time.time() - t0, 1)

        # ---- Random forest: max_depth x n_estimators, max_samples per tree
        t0 = time.time()
        rows = []
        for d, n in (rf_grid or [(d, n) for d in (5, 10, 15, 20) for n in (50, 100, 200)]):
            m = RandomForestClassifier(max_depth=d, n_estimators=n, max_samples=rf_samples,
                                       min_samples_leaf=50, n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
            rows.append({"max_depth": d, "n_estimators": n, **self._score(yva, m.predict_proba(Xva)[:, 1])})
        t = self._save_table(rows, "rf")
        best = t.sort_values(["precision_top10pct", "roc_auc"], ascending=False).iloc[0]
        candidates["rf"] = {"max_depth": int(best["max_depth"]), "n_estimators": int(best["n_estimators"])}
        self.timings["tune_rf_sec"] = round(time.time() - t0, 1)

        # ---- Logistic regression: StandardScaler + C
        t0 = time.time()
        rows = []
        for C in (0.001, 0.01, 0.1, 1.0):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=500)).fit(Xs, ys)
            rows.append({"C": C, **self._score(yva, m.predict_proba(Xva)[:, 1])})
        t = self._save_table(rows, "lr")
        best = t.sort_values(["precision_top10pct", "roc_auc"], ascending=False).iloc[0]
        candidates["lr"] = {"C": float(best["C"])}
        self.timings["tune_lr_sec"] = round(time.time() - t0, 1)

        # ---- XGBoost: random search over strongly regularised, shallow configurations;
        # early stopping on validation AUC (patience 50) with a floor of XGB_MIN_TREES
        # trees, so a one- or two-tree "model" (a noise pick) cannot be chosen.
        t0 = time.time()
        rng = np.random.RandomState(SEED)
        rows = []
        for i in range(xgb_trials):
            p = {"max_depth": int(rng.choice([2, 3, 4])),
                 "learning_rate": float(rng.choice([0.02, 0.03, 0.05])),
                 "subsample": float(rng.choice([0.5, 0.65, 0.8])),
                 "colsample_bytree": float(rng.choice([0.5, 0.65, 0.8])),
                 "min_child_weight": int(rng.choice([50, 100, 200, 500])),
                 "reg_lambda": float(rng.choice([1.0, 3.0, 10.0]))}
            m = XGBClassifier(n_estimators=1000, tree_method="hist", eval_metric="auc",
                              early_stopping_rounds=50, random_state=SEED, n_jobs=-1, **p)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            p["n_estimators"] = max(int(m.best_iteration) + 1, XGB_MIN_TREES)
            proba = m.predict_proba(Xva, iteration_range=(0, p["n_estimators"]))[:, 1]
            rows.append({"trial": i, **p, **self._score(yva, proba)})
        t = self._save_table(rows, "xgb")
        best = t.sort_values(["precision_top10pct", "roc_auc"], ascending=False).iloc[0]
        candidates["xgb"] = {k: (int(best[k]) if k in ("max_depth", "min_child_weight", "n_estimators")
                                 else float(best[k]))
                             for k in ("max_depth", "learning_rate", "subsample", "colsample_bytree",
                                       "min_child_weight", "reg_lambda", "n_estimators")}
        self.timings["tune_xgb_sec"] = round(time.time() - t0, 1)
        self.chosen = candidates

        # ---- final fits: train-only (for validation) and train+validation (for test)
        t0 = time.time()
        Xtv, ytv = self._xy(["train", "validation"])
        for name in ("dt", "rf", "lr", "xgb"):
            for tag, (X, y) in (("train", (Xtr, ytr)), ("trainval", (Xtv, ytv))):
                self.models[(name, tag)] = self._make(name).fit(X, y)
        self.timings["final_fit_sec"] = round(time.time() - t0, 1)
        return candidates

    def xgb_learning_curve(self, rounds: int = 300) -> pd.DataFrame:
        """Train / validation AUC per boosting round for the chosen XGB configuration.

        Diagnostic only (nothing is chosen from it): shows whether the early stop
        reflects a genuine validation peak (train AUC keeps rising while
        validation AUC is flat or falling) or a setup problem.
        """
        Xtr, ytr = self._xy("train")
        Xva, yva = self._xy("validation")
        p = {k: v for k, v in self.chosen["xgb"].items() if k != "n_estimators"}
        m = XGBClassifier(n_estimators=rounds, tree_method="hist", eval_metric="auc",
                          random_state=SEED, n_jobs=-1, **p)
        m.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xva, yva)], verbose=False)
        ev = m.evals_result()
        t = pd.DataFrame({"round": np.arange(1, rounds + 1),
                          "train_auc": ev["validation_0"]["auc"],
                          "validation_auc": ev["validation_1"]["auc"]})
        t.to_csv(self.results_dir / "xgb_learning_curve.csv", index=False)
        return t

    def _make(self, name: str):
        p = self.chosen[name]
        if name == "dt":
            return DecisionTreeClassifier(random_state=SEED, **p)
        if name == "rf":
            return RandomForestClassifier(max_samples=self.tuning_info["rf_max_samples"],
                                          min_samples_leaf=50, n_jobs=-1, random_state=SEED, **p)
        if name == "lr":
            return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, **p))
        return XGBClassifier(tree_method="hist", random_state=SEED, n_jobs=-1, **p)

    # ============================================================ predictions
    def predict_all(self) -> None:
        """Write proba_* and pred* columns following the split rules in the module docstring."""
        df = self.df_full
        X = self._matrix()
        is_val = (df["split"] == "validation").to_numpy()
        for name in ("dt", "rf", "lr", "xgb"):
            p = self.models[(name, "trainval")].predict_proba(X)[:, 1]
            p_val = self.models[(name, "train")].predict_proba(X[is_val])[:, 1]
            p[is_val] = p_val
            df[f"proba_{name}"] = p.astype("float32")
        df["in_sample"] = (df["split"] == "train").astype("int8")

        df["pred5_clf_dt_best"] = (df["proba_dt"] > 0.5).astype("int8")
        df["pred6_clf_rf_best"] = (df["proba_rf"] > 0.5).astype("int8")
        df["pred7_clf_lr_best"] = (df["proba_lr"] > 0.5).astype("int8")
        df["pred8_clf_xgb_best"] = (df["proba_xgb"] > 0.5).astype("int8")

        # thresholds chosen on validation: highest precision with >= 5% of rows predicted positive
        val = df[(df["split"] == "validation") & df["has_target"]]
        yv = val[TARGET].astype(int).to_numpy()
        rows = []
        for name in ("rf", "xgb"):
            pv = val[f"proba_{name}"].to_numpy()
            for thr in np.round(np.arange(0.40, 0.81, 0.01), 2):
                pred = pv >= thr
                rows.append({"model": name, "threshold": thr, "share_positive": pred.mean(),
                             "precision": yv[pred].mean() if pred.any() else np.nan,
                             "recall": pred[yv == 1].mean(),
                             "tpr": pred[yv == 1].mean(), "fpr": pred[yv == 0].mean()})
        thr_table = self._save_table(rows, "thresholds")
        self.rule_cols = []
        for i, name in ((10, "rf"), (11, "xgb")):
            t = thr_table[(thr_table["model"] == name) & (thr_table["share_positive"] >= 0.05)]
            best = t.sort_values(["precision", "threshold"], ascending=[False, True]).iloc[0]
            thr = float(best["threshold"])
            self.thresholds[name] = thr
            col = f"pred{i}_{name}_best_rule_{int(round(thr * 100))}"
            df[col] = (df[f"proba_{name}"] >= thr).astype("int8")
            self.rule_cols.append(col)

        # Rank rules (scale-free): the level of predicted probabilities drifts between
        # periods (regime changes), so an absolute threshold chosen on validation can
        # select a very different share of rows later. A per-bar cross-sectional
        # percentile rank keeps the selection rate stable. Cut-off chosen on validation.
        rows = []
        for name in ("rf", "xgb"):
            df[f"proba_{name}_rank_pct"] = (df.groupby("ts")[f"proba_{name}"]
                                            .rank(pct=True, method="first").astype("float32"))
            rv = val.index
            rp = df.loc[rv, f"proba_{name}_rank_pct"].to_numpy()
            for q in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
                pred = rp > q
                rows.append({"model": name, "rank_pct_above": q, "share_positive": pred.mean(),
                             "precision": yv[pred].mean() if pred.any() else np.nan,
                             "recall": pred[yv == 1].mean()})
        rank_table = self._save_table(rows, "rank_rules")
        for i, name in ((12, "rf"), (13, "xgb")):
            t = rank_table[(rank_table["model"] == name) & (rank_table["share_positive"] >= 0.04)]
            q = float(t.sort_values(["precision", "rank_pct_above"], ascending=[False, True])
                      .iloc[0]["rank_pct_above"])
            self.thresholds[f"{name}_rank_pct"] = q
            col = f"pred{i}_{name}_rank_top{int(round((1 - q) * 100))}pct"
            df[col] = (df[f"proba_{name}_rank_pct"] > q).astype("int8")
            self.rule_cols.append(col)
        self.pred_cols = (self.manual_cols + ["pred5_clf_dt_best", "pred6_clf_rf_best",
                                              "pred7_clf_lr_best", "pred8_clf_xgb_best"]
                          + self.rule_cols)

    def metrics_table(self) -> pd.DataFrame:
        """Precision / recall / share positive / ROC AUC per pred column on validation and test."""
        rows = []
        proba_of = {"pred5": "proba_dt", "pred6": "proba_rf", "pred7": "proba_lr",
                    "pred8": "proba_xgb", "pred10": "proba_rf", "pred11": "proba_xgb",
                    "pred12": "proba_rf", "pred13": "proba_xgb"}
        for split in ("validation", "test"):
            d = self.df_full[(self.df_full["split"] == split) & self.df_full["has_target"]]
            y = d[TARGET].astype(int).to_numpy()
            base = y.mean()
            for col in self.pred_cols:
                pred = d[col].to_numpy().astype(bool)
                score = d[proba_of.get(col.split("_")[0], col)].to_numpy()
                rows.append({"split": split, "pred": col, "rows": len(y),
                             "share_positive_pred": pred.mean(),
                             "precision": y[pred].mean() if pred.any() else np.nan,
                             "recall": pred[y == 1].mean(), "base_rate": base,
                             "precision_minus_base": (y[pred].mean() - base) if pred.any() else np.nan,
                             "roc_auc": roc_auc_score(y, score),
                             # a rule that fires on (almost) every row or none is not a predictor
                             "degenerate": bool(pred.mean() > 0.99 or pred.mean() < 0.01)})
        t = pd.DataFrame(rows)
        os.makedirs(self.results_dir, exist_ok=True)
        t.to_csv(self.results_dir / "model_metrics.csv", index=False)
        self.metrics = t
        return t

    def feature_importances(self, top: int = 30) -> pd.DataFrame:
        """Top feature importances of the train+validation DT, RF and XGB models."""
        out = []
        for name in ("dt", "rf", "xgb"):
            imp = self.models[(name, "trainval")].feature_importances_
            s = pd.Series(imp, index=self.FEATURES).sort_values(ascending=False).head(top)
            out.append(pd.DataFrame({"model": name, "feature": s.index, "importance": s.values}))
        t = pd.concat(out, ignore_index=True)
        t.to_csv(self.results_dir / "feature_importances.csv", index=False)
        return t

    # ============================================================ io
    def persist(self) -> None:
        """Save models (joblib), chosen params / thresholds (json) and the predictions parquet."""
        os.makedirs(self.models_dir, exist_ok=True)
        for (name, tag), m in self.models.items():
            joblib.dump(m, self.models_dir / f"{name}_{tag}.joblib", compress=3)
        meta = {"chosen": self.chosen, "thresholds": self.thresholds,
                "tuning_info": self.tuning_info, "timings": self.timings,
                "val_start": str(self.val_start), "val_embargo_end": str(self.val_embargo_end),
                "test_start": str(self.test_start), "test_embargo_end": str(self.test_embargo_end),
                "features": self.FEATURES, "pred_cols": self.pred_cols}
        with open(self.models_dir / "meta.json", "w") as fh:
            json.dump(meta, fh, indent=1, default=str)
        spec = feature_spec(self.market)
        keep = (["symbol", "ts", "split", "has_target", "in_sample"] + spec["raw"]
                + self.TO_PREDICT + spec["simulation"] + CONTEXT_COLS[self.market]
                + [c for c in self.df_full.columns if c.startswith("proba_")] + self.pred_cols)
        keep = list(dict.fromkeys(keep))
        self.df_full[keep].to_parquet(self.pred_path, index=False, compression="zstd")

    def load(self) -> None:
        """Load models and metadata saved by ``persist()`` (requires ``prepare_dataframe()``)."""
        with open(self.models_dir / "meta.json") as fh:
            meta = json.load(fh)
        self.chosen, self.thresholds = meta["chosen"], meta["thresholds"]
        for name in ("dt", "rf", "lr", "xgb"):
            for tag in ("train", "trainval"):
                self.models[(name, tag)] = joblib.load(self.models_dir / f"{name}_{tag}.joblib")

    def make_inference(self, model: str = "xgb", top: int = 10) -> pd.DataFrame:
        """Rank symbols on the latest bar by the train+validation model's probability."""
        df = self.df_full
        last = df[df["ts"] == df["ts"].max()].copy()
        last[f"proba_{model}"] = self.models[(model, "trainval")].predict_proba(
            last[self.FEATURES].to_numpy(np.float32))[:, 1]
        last["rank"] = last[f"proba_{model}"].rank(ascending=False, method="first").astype(int)
        thr = self.thresholds.get(model)
        if thr is not None:
            last["signal"] = (last[f"proba_{model}"] >= thr).astype(int)
        return last.sort_values("rank")[["ts", "symbol", "close", f"proba_{model}", "rank"]
                                        + (["signal"] if thr is not None else [])].head(top)

    def run(self, retune: bool = True) -> None:
        """Full training workflow for this market.

        Args:
            retune: if False, reuse the saved models / hyperparameters and only
                recompute predictions, rules and metrics.
        """
        t0 = time.time()
        self.prepare_dataframe()
        self.add_manual_predictions()
        if retune:
            self.tune_and_fit()
            t1 = time.time()
            self.xgb_learning_curve()
            self.timings["xgb_curve_sec"] = round(time.time() - t1, 1)
        else:
            self.load()
            with open(self.models_dir / "meta.json") as fh:
                meta = json.load(fh)
            self.tuning_info, self.timings = meta["tuning_info"], meta["timings"]
        self.predict_all()
        self.metrics_table()
        self.feature_importances()
        self.persist()
        self.timings["total_sec"] = round(time.time() - t0, 1)
        with open(self.models_dir / "meta.json") as fh:
            meta = json.load(fh)
        meta["timings"] = self.timings
        with open(self.models_dir / "meta.json", "w") as fh:
            json.dump(meta, fh, indent=1, default=str)


if __name__ == "__main__":
    import sys

    market = sys.argv[1] if len(sys.argv) > 1 else "us_stocks"
    sample = 400_000 if market == "crypto" else 300_000
    tm = TrainModel(market, tuning_sample=sample)
    tm.run(retune="--reuse" not in sys.argv)
    print(tm.split_summary())
    print(json.dumps(tm.chosen), tm.thresholds, tm.timings)
    print(tm.metrics.to_string())
