"""Stock-out detection from daily sales (M5 has no stock data).

Idea: estimate how often the item normally has a zero-sale day (p0) from the
weeks before a run of zeros. The chance of L zero days in a row by pure luck is
then about p0 ** L. When that chance is below `p_threshold`, the run is flagged
as a likely stock-out.

Two ways to estimate p0 (config `method`):
- "empirical" (default): share of zero days in the window, Laplace-smoothed
  (zeros + 1) / (days + 2). It makes no assumption about the demand distribution,
  so bursty, intermittent items are handled correctly.
- "poisson": p0 = exp(-rate). Real retail demand is more variable than Poisson
  (overdispersed), so this version over-flags; it is kept for comparison.

Details that keep the rule honest:
- Only *listed* days count (the SKU has a price that week). Unlisted days break runs.
- Store-closed days (e.g. Christmas) neither break a run nor count towards it.
- p0 comes from the `rate_window_days` before the run, using listed open days only.
  (The Poisson variant spreads its rate over the run with category weekday weights.)
- A run with fewer than `min_history_days` of history before it (mostly the first weeks
  of the data) is tested against the window *after* the run instead
  (`forward_history_fallback`). Without this, runs at the start of the data were never
  tested, so a fast seller that stopped selling in its first weeks stayed "in stock".
- Improbable runs longer than `max_stockout_run_days` are labelled "inactive"
  (delisting or seasonal gap), not stock-outs. Long runs that are *probable*
  (very slow sellers) stay unflagged: that is normal intermittent demand.

Nothing here changes a sales number. The output is a set of flags.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from northfield.config import StockoutRules


@dataclass
class StockoutResult:
    stockout: np.ndarray          # (n_series, n_days) bool — likely stock-out day
    inactive: np.ndarray          # (n_series, n_days) bool — inside a very long zero run
    p_run: np.ndarray             # p-value of each detected run (flagged runs only)
    run_len: np.ndarray           # open-day length of each flagged run
    n_zero_runs: int
    n_runs_no_history: int        # runs that could not be tested (no history before or after)
    n_runs_forward_history: int = 0   # runs tested against the window after them


def store_closed_days(sales: np.ndarray, store_idx: np.ndarray, n_stores: int, share: float) -> np.ndarray:
    """(n_stores, n_days) bool. A store-day is closed if the store sold < share x its median daily total."""
    totals = np.zeros((n_stores, sales.shape[1]), dtype=np.int64)
    np.add.at(totals, store_idx, sales)
    med = np.median(totals, axis=1, keepdims=True)
    return totals < share * med


def detect_stockouts(sales: np.ndarray, listed: np.ndarray, open_: np.ndarray,
                     day_weight: np.ndarray, rules: StockoutRules) -> StockoutResult:
    """
    sales      (S, T) int   daily units
    listed     (S, T) bool  SKU has a price in that store that week
    open_      (S, T) bool  store open that day
    day_weight (S, T) float weekday weight for the series' category (mean ~1)
    """
    S, T = sales.shape
    elig = listed & open_

    # zero-run membership: listed days with no sales; closed days are transparent (kept inside runs)
    z = listed & (sales == 0)

    # Trailing rate: cumulative sums over eligible days only
    cs = np.zeros((S, T + 1), dtype=np.float32)   # float32 is exact for integer counts < 16.7M
    cn = np.zeros((S, T + 1), dtype=np.float32)
    np.cumsum(sales * elig, axis=1, out=cs[:, 1:])
    np.cumsum(elig, axis=1, out=cn[:, 1:])
    cz = np.zeros((S, T + 1), dtype=np.float32)
    np.cumsum(elig & (sales == 0), axis=1, out=cz[:, 1:])
    w = np.where(open_, day_weight, np.float32(0.0)).astype(np.float32)
    cw = np.zeros((S, T + 1), dtype=np.float32)
    np.cumsum(w, axis=1, out=cw[:, 1:])
    del w
    co = np.zeros((S, T + 1), dtype=np.int32)
    np.cumsum(elig, axis=1, out=co[:, 1:])

    # Runs of z per row
    padded = np.zeros((S, T + 2), dtype=np.int8)
    padded[:, 1:-1] = z
    d = np.diff(padded, axis=1)
    rows, starts = np.nonzero(d == 1)
    _, ends_excl = np.nonzero(d == -1)          # first index after the run
    del padded, d, z

    win = rules.rate_window_days
    lo = np.maximum(starts - win, 0)
    hist_units = cs[rows, starts] - cs[rows, lo]
    hist_days = cn[rows, starts] - cn[rows, lo]
    hist_zeros = cz[rows, starts] - cz[rows, lo]
    open_len = co[rows, ends_excl] - co[rows, starts]
    n_forward = 0
    if rules.forward_history_fallback:
        # too little history before the run: use the same window after it
        fwd = hist_days < rules.min_history_days
        hi = np.minimum(ends_excl[fwd] + win, T)
        e = ends_excl[fwd]
        r = rows[fwd]
        hist_units[fwd] = cs[r, hi] - cs[r, e]
        hist_days[fwd] = cn[r, hi] - cn[r, e]
        hist_zeros[fwd] = cz[r, hi] - cz[r, e]
        n_forward = int(fwd.sum())
    if rules.method == "poisson":
        with np.errstate(invalid="ignore", divide="ignore"):
            lam = np.where(hist_days > 0, hist_units / hist_days, 0.0)
        p = np.exp(-lam * (cw[rows, ends_excl].astype(np.float64) - cw[rows, starts]))
    elif rules.method == "empirical":
        p0 = (hist_zeros + 1.0) / (hist_days + 2.0)
        p = np.power(p0.astype(np.float64), open_len)
    else:
        raise ValueError(f"unknown stock-out method {rules.method!r}")
    del cs, cn, cw, co, cz

    has_hist = hist_days >= rules.min_history_days
    long_run = open_len > rules.max_stockout_run_days
    flagged = has_hist & ~long_run & (p < rules.p_threshold) & (open_len > 0)
    inactive_run = long_run & has_hist & (p < rules.p_threshold)

    stockout = _paint(S, T, rows[flagged], starts[flagged], ends_excl[flagged]) & open_
    inactive = _paint(S, T, rows[inactive_run], starts[inactive_run], ends_excl[inactive_run]) & open_
    return StockoutResult(stockout=stockout, inactive=inactive, p_run=p[flagged], run_len=open_len[flagged],
                          n_zero_runs=int(len(rows)), n_runs_no_history=int((~has_hist).sum()),
                          n_runs_forward_history=n_forward)


def _paint(S: int, T: int, rows, starts, ends_excl) -> np.ndarray:
    """Mark [start, end) spans as True using a difference array (fast for millions of runs)."""
    acc = np.zeros((S, T + 1), dtype=np.int32)
    np.add.at(acc, (rows, starts), 1)
    np.add.at(acc, (rows, ends_excl), -1)
    np.cumsum(acc, axis=1, out=acc)
    return acc[:, :T] > 0
