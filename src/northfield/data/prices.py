"""Price-derived fields: regular price, discount depth, promotion flags and promotion events.

M5 has no promotion table. A promotion is reconstructed as a *temporary* drop
in the shelf price below the item's regular price in that store:

1. regular price  = highest shelf price over the trailing N weeks (current week included)
2. discount depth = 1 - sell_price / regular_price
3. a run of consecutive weeks with depth >= threshold is a promotion when
   (a) it lasts at most `max_promo_weeks`, and
   (b) the price rises back afterwards (it was temporary, not a permanent cut),
       or the run reaches the last week with price data (cannot be confirmed either way).

All work is done on a (series x week) matrix so the rules run in seconds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def price_matrix(prices: pd.DataFrame, series: pd.DataFrame, weeks: np.ndarray) -> np.ndarray:
    """(n_series, n_weeks) float32 matrix of sell prices; NaN = SKU not listed in that store that week."""
    key = series["item_id"] + "|" + series["store_id"]
    row = pd.Series(np.arange(len(series)), index=key.values)
    col = pd.Series(np.arange(len(weeks)), index=weeks)
    r = row.loc[(prices["item_id"] + "|" + prices["store_id"]).values].to_numpy()
    c = col.loc[prices["wm_yr_wk"].values].to_numpy()
    P = np.full((len(series), len(weeks)), np.nan, dtype=np.float32)
    P[r, c] = prices["sell_price"].to_numpy(np.float32)
    return P


def regular_price(P: np.ndarray, window: int) -> np.ndarray:
    """Trailing max over `window` weeks, ignoring missing weeks (np.fmax skips NaN)."""
    R = P.copy()
    for k in range(1, window):
        shifted = np.full_like(P, np.nan)
        shifted[:, k:] = P[:, :-k]
        R = np.fmax(R, shifted)
    return R


def discount_depth(P: np.ndarray, R: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        D = 1.0 - P / R
    D[np.isnan(P)] = np.nan
    return np.clip(D, 0.0, 1.0, where=~np.isnan(D), out=D)


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row, start column and end column (inclusive) of every run of True values in each row."""
    n_rows, n_cols = mask.shape
    padded = np.zeros((n_rows, n_cols + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    d = np.diff(padded, axis=1)
    sr, sc = np.nonzero(d == 1)
    er, ec = np.nonzero(d == -1)
    # np.nonzero returns row-major order, so starts and ends pair up one-to-one
    return sr, sc, ec - 1


def promo_flags(P: np.ndarray, D: np.ndarray, threshold: float, max_weeks: int,
                bounce_share: float) -> tuple[np.ndarray, pd.DataFrame]:
    """Boolean promotion matrix for one threshold, plus a table of qualifying promotion runs."""
    n_rows, n_cols = P.shape
    discounted = np.nan_to_num(D, nan=0.0) >= threshold - EPS
    rows, starts, ends = _runs(discounted)
    length = ends - starts + 1

    # lowest price inside each run
    min_price = _segment_min(P, rows, starts, ends)
    max_depth = _segment_max(np.nan_to_num(D, nan=0.0), rows, starts, ends)

    nxt_col = ends + 1
    has_next_col = nxt_col < n_cols
    next_price = np.full(len(rows), np.nan, dtype=np.float32)
    next_price[has_next_col] = P[rows[has_next_col], nxt_col[has_next_col]]
    last_price_col = np.where(~np.isnan(P), np.arange(n_cols), -1).max(axis=1)
    reaches_end = ends == last_price_col[rows]

    bounced = next_price >= min_price * (1 + threshold * bounce_share) - EPS
    valid = (length <= max_weeks) & (bounced | reaches_end)

    flags = np.zeros_like(discounted)
    for r, s, e in zip(rows[valid], starts[valid], ends[valid]):
        flags[r, s:e + 1] = True
    runs = pd.DataFrame({
        "row": rows[valid], "start_col": starts[valid], "end_col": ends[valid],
        "n_weeks": length[valid], "max_depth": max_depth[valid], "confirmed_by_bounce": bounced[valid],
    })
    rejected = pd.Series({
        "too_long": int(((length > max_weeks)).sum()),
        "no_bounce_back": int(((length <= max_weeks) & ~bounced & ~reaches_end).sum()),
        "accepted": int(valid.sum()),
    })
    runs.attrs["rejected"] = rejected.to_dict()
    return flags, runs


def _segment_min(M: np.ndarray, rows, starts, ends) -> np.ndarray:
    """Minimum of M[row, start:end+1] for many segments at once (np.minimum.reduceat)."""
    flat = np.append(M.reshape(-1), np.inf).astype(np.float64)
    n_cols = M.shape[1]
    idx = np.empty(2 * len(rows), dtype=np.int64)
    idx[0::2] = rows * n_cols + starts
    idx[1::2] = rows * n_cols + ends + 1
    return np.minimum.reduceat(flat, idx)[0::2]


def _segment_max(M: np.ndarray, rows, starts, ends) -> np.ndarray:
    return -_segment_min(-M, rows, starts, ends)


def build_promotion_tables(runs: pd.DataFrame, series: pd.DataFrame, weeks: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group SKU-store promotion runs into promotion events.

    Rule: runs in the same department with the same start and end week form one promotion.
    This is how one promotion covers many SKUs and stores (1 promotion : N SKUs).
    """
    r = runs.copy()
    r["sku_id"] = series["item_id"].to_numpy()[r["row"]]
    r["store_id"] = series["store_id"].to_numpy()[r["row"]]
    r["dept_id"] = series["dept_id"].to_numpy()[r["row"]]
    r["start_week_id"] = weeks[r["start_col"]]
    r["end_week_id"] = weeks[r["end_col"]]
    r["promo_id"] = "P_" + r["dept_id"] + "_" + r["start_week_id"].astype(str) + "_" + r["end_week_id"].astype(str)
    promotion = (r.groupby("promo_id")
                 .agg(dept_id=("dept_id", "first"), start_week_id=("start_week_id", "first"),
                      end_week_id=("end_week_id", "first"), n_weeks=("n_weeks", "first"),
                      n_skus=("sku_id", "nunique"), n_stores=("store_id", "nunique"),
                      n_sku_stores=("sku_id", "size"), median_depth=("max_depth", "median"))
                 .reset_index())
    promotion["promo_type"] = "TPR"          # temporary price reduction: the only type visible in prices
    promotion["promo_source"] = "derived"
    item = r[["promo_id", "sku_id", "store_id", "max_depth", "confirmed_by_bounce"]].rename(
        columns={"max_depth": "discount_depth"})
    return promotion, item.reset_index(drop=True)
