"""Tests for the backtest: folds never overlap, metrics are right, baselines see no future data."""
import numpy as np
import pandas as pd

from northfield.evaluation.baselines import BASELINES, baseline_frame
from northfield.evaluation.folds import make_folds, training_origins
from northfield.evaluation.metrics import bias, mase, wmape
from northfield.features.build import history_matrices, to_wide
from test_features import _toy_panel


def test_folds_are_back_to_back_and_end_on_last_week():
    folds = make_folds(277, horizon=12, n_validation=3)
    assert [f.name for f in folds] == ["val_1", "val_2", "val_3", "test"]
    assert folds[-1].last_target == 276
    for a, b in zip(folds, folds[1:]):
        assert a.last_target == b.origin          # next fold starts right after the previous one ends


def test_training_origins_never_reach_scored_weeks():
    for f in make_folds(277):
        origins = training_origins(f, step=4)
        assert origins and max(origins) + f.horizon <= f.origin


def test_metrics_on_known_values():
    y, f = np.array([10, 0, 5.0]), np.array([8, 1, 5.0])
    assert np.isclose(wmape(y, f), 3 / 15)
    assert np.isclose(bias(y, f), -1 / 15)
    assert np.isclose(mase(y, f, scale=[2, 2, 1], series=[0, 0, 1]), ((2 + 1) / 2 / 2 + 0) / 2)


def _frame(panel, fold):
    w = to_wide(panel)
    truth = np.nan_to_num(w.y)
    return baseline_frame(w, history_matrices(w), fold, truth, np.zeros(w.y.shape, bool))


def test_baselines_ignore_data_after_origin():
    panel = _toy_panel(W=80)
    fold = make_folds(80, horizon=12, n_validation=0)[0]
    base = _frame(panel, fold)
    noisy = panel.copy()
    future = noisy["week_id"] > 11101 + fold.origin
    noisy.loc[future, "units_sold_observed"] = np.random.default_rng(1).integers(0, 999, future.sum())
    noisy.loc[future, "on_hand_units"] = 0.0
    changed = _frame(noisy, fold)
    pd.testing.assert_frame_equal(base[BASELINES], changed[BASELINES])
    assert not np.allclose(base["y"], changed["y"])         # only the actuals moved
