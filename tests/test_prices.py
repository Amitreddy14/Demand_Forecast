"""Unit tests for the promotion rules on hand-made price series."""
import numpy as np

from northfield.data.prices import discount_depth, promo_flags, regular_price

NAN = np.nan


def _flags(prices, threshold=0.10, window=8, max_weeks=8, bounce=0.5):
    P = np.array([prices], dtype=np.float32)
    R = regular_price(P, window)
    D = discount_depth(P, R)
    flags, runs = promo_flags(P, D, threshold, max_weeks, bounce)
    return flags[0].tolist(), runs


def test_regular_price_is_trailing_max_and_ignores_missing_weeks():
    P = np.array([[5.0, NAN, 4.0, 4.0, 6.0, 5.0]], dtype=np.float32)
    R = regular_price(P, window=3)
    assert R[0].tolist()[2:] == [5.0, 4.0, 6.0, 6.0]


def test_temporary_drop_that_bounces_back_is_a_promotion():
    f, _ = _flags([5, 5, 5, 4, 4, 5, 5])
    assert f == [False, False, False, True, True, False, False]


def test_permanent_price_cut_is_not_a_promotion():
    f, runs = _flags([5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4])
    assert not any(f)
    assert runs.attrs["rejected"]["accepted"] == 0


def test_shallow_drop_below_threshold_is_ignored():
    f, _ = _flags([5, 5, 4.8, 5, 5], threshold=0.10)
    assert not any(f)


def test_drop_longer_than_max_weeks_is_rejected():
    f, runs = _flags([5] * 3 + [4] * 6 + [5] * 3, max_weeks=4, window=12)
    assert not any(f)
    assert runs.attrs["rejected"]["too_long"] == 1


def test_run_reaching_end_of_price_data_is_kept_unconfirmed():
    f, runs = _flags([5, 5, 5, 4, 4])
    assert f[-2:] == [True, True]
    assert not runs["confirmed_by_bounce"].iloc[0]
