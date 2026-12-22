"""Unit tests for the zero-run stock-out detector on hand-made daily series."""
import numpy as np

from northfield.config import StockoutRules
from northfield.data.stockouts import detect_stockouts

RULES = StockoutRules(rate_window_days=28, min_history_days=14, p_threshold=0.001, max_stockout_run_days=20)
NO_FORWARD = StockoutRules(rate_window_days=28, min_history_days=14, p_threshold=0.001, max_stockout_run_days=20,
                           forward_history_fallback=False)


def _run(series, listed=None, open_=None, rules=RULES):
    sales = np.array([series], dtype=np.int32)
    T = sales.shape[1]
    listed = np.ones((1, T), bool) if listed is None else np.array([listed], bool)
    open_ = np.ones((1, T), bool) if open_ is None else np.array([open_], bool)
    w = np.ones((1, T), np.float32)
    return detect_stockouts(sales, listed, open_, w, rules)


def test_fast_seller_zero_run_is_flagged():
    res = _run([5] * 30 + [0] * 3 + [5] * 5)
    assert res.stockout[0, 30:33].all()
    assert not res.stockout[0, :30].any()


def test_slow_seller_zero_run_is_normal():
    pattern = [0, 0, 1, 0, 0, 0, 1, 0, 0, 1] * 3
    res = _run(pattern + [0] * 4 + [1])
    assert not res.stockout.any()


def test_run_without_enough_history_is_not_flagged():
    res = _run([5] * 5 + [0] * 5, rules=NO_FORWARD)
    assert not res.stockout.any()


def test_run_at_start_of_data_is_tested_against_the_weeks_after_it():
    res = _run([5] * 5 + [0] * 5 + [5] * 30)          # only 5 days before the run, 30 after
    assert res.stockout[0, 5:10].all()
    assert res.n_runs_forward_history >= 1


def test_run_with_no_history_on_either_side_is_left_alone():
    res = _run([5] * 3 + [0] * 5 + [5] * 3)
    assert not res.stockout.any()
    assert res.n_runs_no_history >= 1


def test_closed_day_is_transparent_and_never_flagged():
    sales = [5] * 30 + [0, 0, 0, 0] + [5] * 3
    open_ = [True] * 31 + [False] + [True] * 5
    res = _run(sales, open_=open_)
    assert not res.stockout[0, 31]                 # closed day itself not a stock-out
    assert res.stockout[0, [30, 32, 33]].all()     # run continues across the closure


def test_unlisted_days_break_runs_and_are_never_flagged():
    sales = [5] * 30 + [0] * 10
    listed = [True] * 30 + [False] * 10
    res = _run(sales, listed=listed)
    assert not res.stockout.any()


def test_long_improbable_run_is_inactive_not_stockout():
    res = _run([5] * 30 + [0] * 25)
    assert not res.stockout.any()
    assert res.inactive[0, 30:].all()
