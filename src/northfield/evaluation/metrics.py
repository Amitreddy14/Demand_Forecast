"""Forecast error metrics. All take actuals `y` and forecasts `f` as arrays.

- WMAPE: total absolute error / total actual units. Scale-free and volume-weighted, so it
  reflects business impact (a miss on a fast seller counts more than on a slow one).
- Bias: (total forecast - total actual) / total actual. Positive = over-forecast (excess stock),
  negative = under-forecast (lost sales). WMAPE alone cannot show direction.
- MASE: mean absolute error / the series' own in-sample one-week naive error. Below 1 = better
  than "same as last week" on that series. Averaged over series, so every series counts equally
  (complements WMAPE, which is dominated by fast sellers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def wmape(y, f) -> float:
    y, f = np.asarray(y, float), np.asarray(f, float)
    d = np.abs(y).sum()
    return float(np.abs(y - f).sum() / d) if d > 0 else np.nan


def bias(y, f) -> float:
    y, f = np.asarray(y, float), np.asarray(f, float)
    d = y.sum()
    return float((f - y).sum() / d) if d > 0 else np.nan


def mase(y, f, scale, series) -> float:
    """Mean over series of (mean abs error / scale); series with scale 0 or NaN are skipped."""
    df = pd.DataFrame({"e": np.abs(np.asarray(y, float) - np.asarray(f, float)), "s": scale, "k": series})
    df = df[(df["s"] > 0) & df["s"].notna()]
    per = df.groupby("k", sort=False).agg(e=("e", "mean"), s=("s", "first"))
    return float((per["e"] / per["s"]).mean())


def summarise(df: pd.DataFrame, actual: str, forecasts: list[str], by: list[str] | None = None) -> pd.DataFrame:
    """One row per (group, forecast) with WMAPE, bias, MASE, units and row count."""
    groups = df.groupby(by, observed=True, sort=True) if by else [((), df)]
    rows = []
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        for fc in forecasts:
            rows.append({**dict(zip(by or [], key)), "forecast": fc, "wmape": wmape(g[actual], g[fc]),
                         "bias": bias(g[actual], g[fc]), "mase": mase(g[actual], g[fc], g["scale"], g["series_idx"]),
                         "units": float(g[actual].sum()), "rows": len(g)})
    return pd.DataFrame(rows)
