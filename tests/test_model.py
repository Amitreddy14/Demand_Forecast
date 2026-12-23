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
