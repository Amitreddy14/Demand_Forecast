"""Global LightGBM forecaster: one model for every product-store and every horizon 1..12.

How a fold is trained (no look-ahead):
- Training rows come from forecast origins every `origin_step` weeks within `train_window_weeks`
  before the fold. Each origin contributes one row per (product-store, horizon) whose target week
  is <= the fold origin, so no scored week is ever seen in training.
- The most recent `holdout_origins` training origins are held back for early stopping (a
  time-based split: the model is stopped on the weeks closest to the ones it will forecast).
- Training, holdout and fold rows are built in one call so categorical codes are identical.

Loss: Tweedie (weekly units are zero-heavy counts whose variance grows ~ mean^1.6, docs/07).
Early stopping watches mean absolute error, the quantity WMAPE sums.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import lightgbm as lgb
import numpy as np
import pandas as pd

from northfield.evaluation.folds import Fold
from northfield.features.build import HORIZONS, Wide, build_features, feature_columns


@dataclass(frozen=True)
class ModelConfig:
    name: str = "lgbm_tweedie_v1"
    train_window_weeks: int = 104          # origins from the last 2 years before the fold
    origin_step: int = 4
    min_history_weeks: int = 52            # first usable origin (52-week features)
    holdout_origins: int = 1               # most recent training origins used for early stopping
    num_boost_round: int = 3000
    early_stopping_rounds: int | None = 100  # None = fixed number of trees, chosen on the validation folds
    drop_features: tuple = ()               # feature-name prefixes left out (ablation tests)
    relative_target: bool = False           # predict units / the product's own recent level (scale-free)
    # Lost sales: weeks whose recorded end-of-week stock is zero are "censored" (true demand >= sales).
    # "none" = train on sales as recorded; "drop" = leave censored weeks out of training;
    # "impute" = two passes: learn from uncensored weeks, set each censored label to max(sold, predicted).
    censored: str = "none"
    # settings of the first (fill-in) pass when censored="impute"; None = same as the main model.
    # The fill-in pass has its own job (estimate demand in stock-out weeks), so it is fixed separately:
    # tuning (scripts/run_tuning.py) changed the main model only, with the fill-in pass kept at v3's.
    impute_params: dict | None = None
    impute_rounds: int | None = None
    # extra LightGBM quantile models trained on the same rows/labels (for prediction intervals)
    quantiles: tuple = ()
    quantile_params: dict | None = None     # None = main params with 127 leaves / min_data 200
    quantile_rounds: int | None = None      # None = num_boost_round
    params: dict = field(default_factory=lambda: {
        "objective": "tweedie", "tweedie_variance_power": 1.5, "metric": "l1",
        "learning_rate": 0.1, "num_leaves": 255, "min_data_in_leaf": 100,
        "feature_fraction": 0.8, "bagging_fraction": 0.7, "bagging_freq": 1,
        "lambda_l2": 1.0, "max_bin": 255, "num_threads": 2, "verbose": -1, "seed": 20261223,
    })


def fold_origins(fold: Fold, cfg: ModelConfig) -> tuple[list[int], list[int]]:
    """(training origins, early-stopping origins); every target week of both is <= fold.origin."""
    last = fold.origin - fold.horizon
    first = max(cfg.min_history_weeks - 1, last - cfg.train_window_weeks)
    origins = list(range(last, first - 1, -cfg.origin_step))[::-1]
    return origins[: -cfg.holdout_origins], origins[-cfg.holdout_origins:]


# level features measured in units: divided by the series' own scale in relative mode
LEVEL_FEATURES = ["y_last", "std_13", "item_mean_13", "store_dept_mean_13", "y_same_week_last_year", "on_hand_last"] + \
    [f"mean_{k}" for k in (4, 8, 13, 26, 52)] + [f"mean_instock_{k}" for k in (4, 8, 13, 26, 52)]
MIN_SCALE = 0.5


def series_scale(d: pd.DataFrame) -> np.ndarray:
    """Each row's own recent level (units/week) at the origin: in-stock 13-week mean, else 52-week
    mean, else the product's chain-wide 13-week mean, floored at MIN_SCALE."""
    sc = d["mean_instock_13"].to_numpy(np.float64, copy=True)
    for alt in ("mean_52", "item_mean_13"):
        bad = ~np.isfinite(sc) | (sc <= 0)
        sc[bad] = d[alt].to_numpy(np.float64)[bad]
    sc[~np.isfinite(sc)] = MIN_SCALE
    return np.maximum(sc, MIN_SCALE).astype(np.float32)


def feature_matrix(w: Wide, hist: dict, origins: list[int], drop: tuple = (), relative: bool = False) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, list[str], list[str]]:
    """Features for many origins as one float32 matrix, built one origin at a time.

    A pandas frame of 8M rows x 45 columns, plus the float64 copy LightGBM makes from it, does not
    fit in 8-16 GB. Filling one preallocated float32 array keeps the peak near its own size
    (8M x 45 x 4 bytes = 1.4 GB). Categorical columns are stored as their (fixed) integer codes.
    Returns X, y, keys (series_idx, origin_week, target_week, horizon), feature names, categorical names.
    """
    n = sum(int(w.listed[:, o + h].sum()) for o in origins for h in HORIZONS if o + h < w.y.shape[1])
    X = y = keys = feats = cats = None
    pos = 0
    for o in origins:
        d = build_features(w, hist, [o])
        sc = series_scale(d)
        if relative:
            for c in LEVEL_FEATURES:
                if c in d:
                    d[c] = d[c] / sc
            d["log_scale"] = np.log(sc)
        if feats is None:
            feats = [c for c in feature_columns(d) if not any(c.startswith(p) for p in drop)]
            cats = [c for c in feats if isinstance(d[c].dtype, pd.CategoricalDtype)]
            X = np.empty((n, len(feats)), np.float32)
            y = np.empty(n, np.float32)
            keys = {k: np.empty(n, np.int64) for k in ("series_idx", "origin_week", "target_week", "horizon")}
            scale = np.empty(n, np.float32)
            censored = np.empty(n, bool)
        m = len(d)
        for j, c in enumerate(feats):
            col = d[c]
            if c in cats:
                v = col.cat.codes.to_numpy().astype(np.float32)
                v[v < 0] = np.nan
            else:
                v = col.to_numpy(dtype=np.float32, na_value=np.nan)
            X[pos:pos + m, j] = v
        y[pos:pos + m] = d["target"].to_numpy(np.float32)
        scale[pos:pos + m] = sc
        t_idx = np.searchsorted(w.weeks, d["target_week"].to_numpy())
        censored[pos:pos + m] = w.on_hand[d["series_idx"].to_numpy(), t_idx] == 0
        for k in keys:
            keys[k][pos:pos + m] = d[k].to_numpy()
        pos += m
        del d
    assert pos == n, (pos, n)
    keys = pd.DataFrame(keys)
    keys["scale"] = scale
    keys["censored"] = censored               # recorded zero stock at the end of the target week
    return X, y, keys, feats, cats


def train_fold(w: Wide, hist: dict, fold: Fold, cfg: ModelConfig, log=print, keep: dict | None = None):
    """Train on history before the fold; return (booster, fold rows with `pred`, info dict).

    `keep`, when given, receives the quantile boosters ("q05", "q10", ...) and the feature lists, so a
    caller can save every model the forecast needs (scripts/export_model.py). Training is unchanged.
    """
    tr_o, es_o = fold_origins(fold, cfg)
    t0 = time.time()
    rel = cfg.relative_target
    Xtr, ytr, ktr, feats, cats = feature_matrix(w, hist, tr_o, cfg.drop_features, rel)
    cens = ktr["censored"].to_numpy()
    info_extra = {"censored_share": round(float(cens.mean()), 4)}
    if cfg.censored == "drop":
        keep = ~cens
        Xtr, ytr, ktr = Xtr[keep], ytr[keep], ktr[keep].reset_index(drop=True)
    elif cfg.censored == "impute":
        ytr, extra = impute_censored(Xtr, ytr, ktr, feats, cats, cfg)
        info_extra.update(extra)
        log(f"[{fold.name}] censored weeks {cens.mean():.1%} of training rows; "
            f"{extra['censored_raised_share']:.0%} raised; +{extra['units_added_share']:.1%} units")
    lab, wt = _target(ytr, ktr, rel)
    dtr = lgb.Dataset(Xtr, label=lab, weight=wt, feature_name=feats, categorical_feature=cats,
                      free_raw_data=True, params=cfg.params)   # bin with the same settings as training
    dtr.construct()                      # bins the data, then the raw float matrix can go
    n_tr = len(ytr)
    del Xtr, ytr, ktr, lab, wt
    Xes, yes, kes, _, _ = feature_matrix(w, hist, es_o, cfg.drop_features, rel)
    lab, wt = _target(yes, kes, rel)
    des = lgb.Dataset(Xes, label=lab, weight=wt, reference=dtr, feature_name=feats, categorical_feature=cats)
    Xf, yf, kf, _, _ = feature_matrix(w, hist, [fold.origin], cfg.drop_features, rel)
    log(f"[{fold.name}] rows train {n_tr:,} | early-stop {len(yes):,} | fold {len(yf):,} | "
        f"features {len(feats)} ({len(cats)} categorical) | built in {time.time() - t0:.0f}s")
    t1 = time.time()
    cbs = [lgb.log_evaluation(200)]
    if cfg.early_stopping_rounds:
        cbs.append(lgb.early_stopping(cfg.early_stopping_rounds, verbose=False))
    booster = lgb.train(cfg.params, dtr, num_boost_round=cfg.num_boost_round, valid_sets=[des],
                        valid_names=["holdout"], callbacks=cbs)
    if not cfg.early_stopping_rounds:
        booster.best_iteration = cfg.num_boost_round
    log(f"[{fold.name}] best iteration {booster.best_iteration} | trained in {time.time() - t1:.0f}s")
    out = kf.copy()
    mult = kf["scale"].to_numpy() if rel else 1.0
    raw = booster.predict(Xf, num_iteration=booster.best_iteration)
    out["pred"] = np.clip(raw * mult, 0, None)
    if cfg.quantiles:
        # Quantile loss re-estimates a weighted percentile in every leaf after every tree, so it is
        # ~5x slower per row than Tweedie. Interval edges need far fewer rows than the mean, and the
        # conformal step recalibrates them anyway: train on a fixed random 25% of the training rows.
        sub = np.sort(np.random.default_rng(cfg.params["seed"]).choice(n_tr, n_tr // 4, replace=False))
        dq = dtr.subset(sub)
    for q in cfg.quantiles:
        # pinball loss is scale-homogeneous: on (units / level) weighted by level it equals pinball on units
        qp = {**quantile_params(cfg), "alpha": q}
        tq = time.time()
        bq = lgb.train(qp, dq, num_boost_round=cfg.quantile_rounds or cfg.num_boost_round)
        out[f"q{int(round(q * 100)):02d}"] = np.clip(bq.predict(Xf) * mult, 0, None)
        if keep is not None:
            keep[f"q{int(round(q * 100)):02d}"] = bq
        log(f"[{fold.name}] quantile {q:.2f} trained in {time.time() - tq:.0f}s")
    if keep is not None:
        keep.update({"features": feats, "categorical": cats, "train_origins": [int(o) for o in tr_o]})
    info = {"fold": fold.name, "train_origins": len(tr_o), "train_rows": n_tr, "early_stop_rows": len(yes),
            "best_iteration": booster.best_iteration, "train_seconds": round(time.time() - t1, 1),
            "holdout_l1": float(booster.best_score["holdout"]["l1"]) if booster.best_score else None,
            **info_extra}
    return booster, out, info


def impute_censored(X: np.ndarray, y: np.ndarray, keys: pd.DataFrame, feats, cats, cfg: ModelConfig):
    """Lost-sales fill-in: train on uncensored rows, raise each censored label to max(sold, predicted)."""
    rel = cfg.relative_target
    cens = keys["censored"].to_numpy()
    p1_params = {**(cfg.impute_params or cfg.params), "num_threads": cfg.params["num_threads"]}
    lab1, wt1 = _target(y[~cens], keys[~cens], rel)
    d1 = lgb.Dataset(X[~cens], label=lab1, weight=wt1, feature_name=feats, categorical_feature=cats,
                     params=p1_params)
    b1 = lgb.train(p1_params, d1, num_boost_round=cfg.impute_rounds or cfg.num_boost_round)
    del d1, lab1, wt1
    p1 = b1.predict(X[cens]) * (keys.loc[cens, "scale"].to_numpy() if rel else 1.0)
    raised = p1 > y[cens]
    extra = {"censored_raised_share": round(float(raised.mean()), 4),
             "units_added_share": round(float(np.maximum(p1 - y[cens], 0).sum() / y.sum()), 4)}
    y = y.copy()
    y[cens] = np.maximum(y[cens], p1).astype(np.float32)
    return y, extra


def _target(y: np.ndarray, keys: pd.DataFrame, relative: bool):
    """(label, weight) for LightGBM: raw units, or units / scale weighted by scale so that the
    loss still counts errors in units (a fast seller's miss weighs more than a slow seller's)."""
    if not relative:
        return y, None
    sc = keys["scale"].to_numpy(np.float32)
    return y / sc, sc


def quantile_params(cfg: ModelConfig) -> dict:
    """LightGBM settings for the interval (quantile) models; alpha is added per quantile."""
    base = cfg.quantile_params or {**cfg.params, "num_leaves": 127, "min_data_in_leaf": 200}
    return {**base, "objective": "quantile", "metric": "quantile", "num_threads": cfg.params["num_threads"]}


def with_threads(cfg: ModelConfig, n: int) -> ModelConfig:
    """Same model on n CPU threads (only speed changes; results can differ in the last decimals)."""
    return replace(cfg, params={**cfg.params, "num_threads": n})


def importance(booster, kind: str = "gain") -> pd.Series:
    s = pd.Series(booster.feature_importance(kind), index=booster.feature_name(), dtype=float)
    return (s / s.sum()).sort_values(ascending=False)


# Named settings, so every reported result can be reproduced exactly.
_V1_PARAMS = {**ModelConfig().params, "learning_rate": 0.1}
CONFIGS = {
    # first model: raw units, Tweedie 1.5, early stopping on the most recent training origin
    "v1": ModelConfig(name="lgbm_tweedie_v1", num_boost_round=3000, params=_V1_PARAMS),
    # v2 (23 Dec): units relative to the product's own level, Tweedie 1.1 (keeps totals in balance),
    # 150 trees chosen on the validation learning curves (early stopping on one holdout week over-trained)
    "v2": ModelConfig(name="lgbm_v2_relative", num_boost_round=150, early_stopping_rounds=None,
                      relative_target=True, params={**_V1_PARAMS, "tweedie_variance_power": 1.1}),
    # v3 (23 Dec): v2 + lost-sales handling. Weeks with recorded zero end-of-week stock are censored;
    # a first pass learns from uncensored weeks and each censored label becomes max(sold, predicted).
    "v3": ModelConfig(name="lgbm_v3_censored", num_boost_round=150, early_stopping_rounds=None,
                      relative_target=True, censored="impute",
                      params={**_V1_PARAMS, "tweedie_variance_power": 1.1}),
}
# v3 plus the quantile models used for the 80% and 90% prediction intervals
CONFIGS["v3q"] = replace(CONFIGS["v3"], quantiles=(0.05, 0.10, 0.90, 0.95))

# v4 (24 Dec), the final model: v3 with the main model's settings from the tuning sweep
# (reports/model/tuning, docs/07 section 8). Trial t19 was picked by the rule fixed before the sweep:
# lowest mean validation WMAPE with |bias| <= 5% overall and in promotion weeks. Full data, 3 folds:
# WMAPE 0.3731 vs v3 0.3759, better in every fold. Slower, more regularised trees: lr 0.03 x 800 trees,
# 511 leaves with >= 200 rows each, 80% of features and 60% of rows per tree, L2 10, Tweedie 1.2.
_V3_PARAMS = CONFIGS["v3"].params
_V4_PARAMS = {**_V3_PARAMS, "learning_rate": 0.03, "num_leaves": 511, "min_data_in_leaf": 200,
              "feature_fraction": 0.8, "bagging_fraction": 0.6, "lambda_l2": 10.0,
              "tweedie_variance_power": 1.2, "feature_pre_filter": False}
CONFIGS["v4"] = replace(CONFIGS["v3"], name="lgbm_v4_final", num_boost_round=800, params=_V4_PARAMS,
                        impute_params=_V3_PARAMS, impute_rounds=150)   # fill-in pass exactly as in the sweep
_INTERVALS = (0.05, 0.10, 0.90, 0.95)
# v4 + quantile models with v3q's validated settings (the sweep tuned the mean forecast, not the quantiles)
CONFIGS["v4q"] = replace(CONFIGS["v4"], quantiles=_INTERVALS,
                         quantile_params={**_V3_PARAMS, "num_leaves": 127, "min_data_in_leaf": 200},
                         quantile_rounds=150)
# experiment: quantile models with the tuned settings too. Calibration fixes coverage either way, so the
# only question is which gives NARROWER calibrated bands (scripts/run_intervals.py --model ...)
CONFIGS["v4qt"] = replace(CONFIGS["v4"], name="lgbm_v4_qtuned", quantiles=_INTERVALS,
                          quantile_params={**_V4_PARAMS, "num_leaves": 127, "min_data_in_leaf": 200},
                          quantile_rounds=800)
FINAL = "v4q"           # the setting every downstream script (intervals, cost, charts, API) uses by default
