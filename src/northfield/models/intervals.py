"""Prediction intervals: conformalized quantile regression (CQR).

Raw quantile models (5th/10th/90th/95th percentile) are usually mis-calibrated: their 80% band may
hold 70% or 88% of outcomes. CQR fixes that with one number per group, learned on earlier folds:

    score  = max(lower - actual, actual - upper) / scale     (how far outside the band, in "levels")
    Q      = the ceil((n+1)*level)/n quantile of the scores    (finite-sample conformal quantile)
    band   = [lower - Q*scale, upper + Q*scale]                (widen if Q > 0, narrow if Q < 0)

`scale` is the product's own recent level, so the adjustment is proportional to the product's size
(a fast seller's band moves by more units than a slow seller's). Q is fitted per calibration group:
horizon band x product size (from the level known at the forecast origin) x promo / non-promo week.
One overall Q gave 80% coverage on average but only 69% for the fastest sellers and 76% in
promotion weeks; per-group Q makes the stated level hold for each kind of product-week.

Calibration uses recorded sales only (what a retailer can observe). Coverage is reported against
recorded sales and, for evaluation, against true demand.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LEVELS = {0.80: ("q10", "q90"), 0.90: ("q05", "q95")}
SIZE_BINS = [-np.inf, 2, 10, 50, np.inf]
SIZE_LABELS = ["<2/wk", "2-10/wk", "10-50/wk", "50+/wk"]
GROUP = "cal_group"


def add_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Calibration group from information known at the forecast origin only."""
    size = pd.cut(df["model_scale"], SIZE_BINS, labels=SIZE_LABELS).astype(str)
    promo = np.where(df["promo_recorded"], "promo", "non-promo")
    df[GROUP] = df["horizon_band"].astype(str) + "|" + size + "|" + promo
    df["size_band"] = size
    return df


def _bounds(df: pd.DataFrame, level: float) -> tuple[np.ndarray, np.ndarray]:
    lo_c, hi_c = LEVELS[level]
    lo, hi = df[lo_c].to_numpy(float), df[hi_c].to_numpy(float)
    return np.minimum(lo, hi), np.maximum(lo, hi)            # guard against quantile crossing


def scores(df: pd.DataFrame, level: float, actual: str = "y", scale: str = "model_scale") -> np.ndarray:
    lo, hi = _bounds(df, level)
    y = df[actual].to_numpy(float)
    return np.maximum(lo - y, y - hi) / df[scale].to_numpy(float)


def conformal_quantile(s: np.ndarray, level: float) -> float:
    n = len(s)
    k = min(np.ceil((n + 1) * level) / n, 1.0)
    return float(np.quantile(s, k, method="higher"))


def fit(cal: pd.DataFrame, level: float, group: str = GROUP) -> dict:
    """Q per group (and an overall fallback), fitted on calibration rows."""
    s = scores(cal, level)
    out = {"_all": conformal_quantile(s, level)}
    for g, idx in cal.groupby(group, observed=True).indices.items():
        out[str(g)] = conformal_quantile(s[idx], level)
    return out


def apply(df: pd.DataFrame, level: float, q: dict, group: str = GROUP) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = _bounds(df, level)
    adj = df[group].astype(str).map(q).fillna(q["_all"]).to_numpy(float) * df["model_scale"].to_numpy(float)
    return np.clip(lo - adj, 0, None), hi + adj


def interval_stats(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict:
    inside = (y >= lo) & (y <= hi)
    return {"coverage": float(inside.mean()), "below": float((y < lo).mean()), "above": float((y > hi).mean()),
            "mean_width_units": float((hi - lo).mean()), "width_vs_actual": float((hi - lo).sum() / y.sum())}


def pinball(y: np.ndarray, q_pred: np.ndarray, alpha: float) -> float:
    d = y - q_pred
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))
