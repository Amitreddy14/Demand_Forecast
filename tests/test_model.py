"""Tests for the LightGBM pipeline: no look-ahead, consistent features, relative-target round trip."""
import numpy as np
import pandas as pd

from northfield.evaluation.folds import make_folds
from northfield.features.build import build_features, feature_columns, history_matrices, to_wide
from northfield.models.lgbm import (CONFIGS, MIN_SCALE, ModelConfig, feature_matrix, fold_origins, series_scale,
                                    train_fold)
from test_features import _toy_panel


def test_training_targets_never_reach_the_scored_weeks():
    for fold in make_folds(277):
        tr, es = fold_origins(fold, CONFIGS["v2"])
        assert tr and es
        assert max(tr + es) + fold.horizon <= fold.origin       # every training target week <= origin
        assert min(tr) >= CONFIGS["v2"].min_history_weeks - 1


def test_feature_matrix_matches_feature_frame_and_codes_are_stable():
    w = to_wide(_toy_panel(W=80))
    h = history_matrices(w)
    X, y, keys, feats, cats = feature_matrix(w, h, [55, 59])
    d = build_features(w, h, [55, 59])
    assert feats == feature_columns(d) and len(X) == len(d)
    for j, c in enumerate(feats):
        ref = d[c].cat.codes.to_numpy().astype(float) if c in cats else d[c].to_numpy(dtype=float, na_value=np.nan)
        ref[ref < 0] = np.nan if c in cats else ref[ref < 0]
        assert np.allclose(X[:, j], ref, equal_nan=True), c
    # categorical codes are the same when origins are built in separate calls
    X1, *_ = feature_matrix(w, h, [55])
    assert np.array_equal(X1, X[: len(X1)], equal_nan=True)


def test_series_scale_falls_back_and_is_floored():
    d = pd.DataFrame({"mean_instock_13": [10.0, np.nan, 0.0, np.nan],
                      "mean_52": [5.0, 4.0, np.nan, np.nan], "item_mean_13": [1.0, 1.0, 0.2, np.nan]})
    assert np.allclose(series_scale(d), [10.0, 4.0, MIN_SCALE, MIN_SCALE])


def test_train_fold_predicts_every_scored_row_in_units():
    w = to_wide(_toy_panel(S=8, W=80))
    h = history_matrices(w)
    fold = make_folds(80, horizon=12, n_validation=0)[0]
    cfg = ModelConfig(num_boost_round=5, early_stopping_rounds=None, relative_target=True, min_history_weeks=40,
                      params={**CONFIGS["v2"].params, "num_threads": 1, "min_data_in_leaf": 5})
    _, pred, info = train_fold(w, h, fold, cfg, log=lambda *_: None)
    expected = sum(int(w.listed[:, fold.origin + k].sum()) for k in range(1, 13))
    assert len(pred) == expected and (pred["pred"] >= 0).all() and np.isfinite(pred["pred"]).all()
    assert info["best_iteration"] == 5


def test_v3_settings_unchanged_so_earlier_results_reproduce():
    from northfield.models.lgbm import quantile_params
    v3q = CONFIGS["v3q"]
    assert v3q.impute_params is None and v3q.quantile_params is None and v3q.num_boost_round == 150
    qp = quantile_params(v3q)
    assert qp["num_leaves"] == 127 and qp["min_data_in_leaf"] == 200 and qp["learning_rate"] == 0.1
    assert qp["objective"] == "quantile"


def test_fill_in_pass_and_quantiles_use_their_own_settings(monkeypatch):
    import lightgbm as lgb
    from dataclasses import replace
    calls = []
    real = lgb.train

    def spy(params, ds, num_boost_round=100, **kw):
        calls.append((params.get("objective"), params.get("learning_rate"), num_boost_round))
        return real(params, ds, num_boost_round=num_boost_round, **kw)
    monkeypatch.setattr(lgb, "train", spy)
    w = to_wide(_toy_panel(S=8, W=80))
    h = history_matrices(w)
    fold = make_folds(80, horizon=12, n_validation=0)[0]
    small = {"num_threads": 1, "min_data_in_leaf": 5}
    cfg = replace(CONFIGS["v4q"], num_boost_round=4, impute_rounds=2, quantile_rounds=3, min_history_weeks=40,
                  params={**CONFIGS["v4q"].params, **small},
                  impute_params={**CONFIGS["v4q"].impute_params, **small},
                  quantile_params={**CONFIGS["v4q"].quantile_params, **small})
    _, pred, _ = train_fold(w, h, fold, cfg, log=lambda *_: None)
    assert calls[0] == ("tweedie", 0.1, 2)          # fill-in pass: v3 settings
    assert calls[1] == ("tweedie", 0.03, 4)         # main model: tuned settings
    assert all(c == ("quantile", 0.1, 3) for c in calls[2:]) and len(calls) == 6
    assert {"q05", "q10", "q90", "q95"} <= set(pred.columns)


def test_v4_matches_the_tuning_winner():
    import pytest
    from pathlib import Path
    f = Path(__file__).resolve().parents[1] / "reports/model/tuning/ranking_stage2.csv"
    if not f.exists():
        pytest.skip("tuning results not present")
    top = pd.read_csv(f).query("eligible").sort_values("wmape").iloc[0]
    cfg = CONFIGS["v4"]
    assert top["trial"] != "v3" and cfg.num_boost_round == int(top["trees"])
    for k in ("num_leaves", "min_data_in_leaf", "learning_rate", "feature_fraction", "bagging_fraction",
              "lambda_l2", "tweedie_variance_power"):
        assert cfg.params[k] == pytest.approx(float(top[k])), k
    assert cfg.impute_params == CONFIGS["v3"].params and cfg.impute_rounds == CONFIGS["v3"].num_boost_round
