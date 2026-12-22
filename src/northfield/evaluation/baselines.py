"""Baseline forecasts: the simple methods any model must beat to justify itself.

All use only data up to the fold origin; every target week gets one value per method.
- naive:            last week's sales
- mean_4 / mean_13: average of the last 4 / 13 weeks with sales data
- instock_13:       average of the last 13 in-stock weeks (not dragged down by empty shelves)
- seasonal_naive:   sales in the same week last year (falls back to mean_13 when missing)
- promo_rule:       instock_13 x the average lift of the recorded mechanic in that category,
                    learned from history up to the origin -- a planner's spreadsheet rule
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from northfield.evaluation.folds import Fold
from northfield.features.build import MECHANICS, Wide

BASELINES = ["naive", "mean_4", "mean_13", "instock_13", "seasonal_naive", "promo_rule"]


def promo_lifts(w: Wide, hist: dict, origin: int) -> pd.DataFrame:
    """Average lift by category x mechanic: sales in a promoted week / in-stock 13-week mean before it."""
    base = hist["mean_instock_13"][:, : origin]            # level ending the week before each target
    y = w.y[:, 1: origin + 1]
    code = w.promo_code[:, 1: origin + 1]
    ok = (code >= 0) & np.isfinite(base) & (base > 0) & np.isfinite(y)
    s, t = np.nonzero(ok)
    df = pd.DataFrame({"category_id": w.series["category_id"].to_numpy()[s], "mech": code[s, t],
                       "y": y[s, t], "base": base[s, t]})
    lift = df.groupby(["category_id", "mech"]).agg(y=("y", "sum"), base=("base", "sum"), n=("y", "size"))
    lift["lift"] = lift["y"] / lift["base"]
    return lift.reset_index()


def mase_scale(w: Wide, origin: int) -> np.ndarray:
    """Per series: mean |y_t - y_{t-1}| over weeks up to the origin where both weeks are listed."""
    y = w.y[:, : origin + 1].astype(np.float64)
    ok = w.listed[:, 1: origin + 1] & w.listed[:, : origin] & np.isfinite(y[:, 1:]) & np.isfinite(y[:, :-1])
    d = np.where(ok, np.abs(np.diff(y, axis=1)), 0.0)
    n = ok.sum(1)
    return np.where(n > 0, d.sum(1) / np.maximum(n, 1), np.nan)


def baseline_frame(w: Wide, hist: dict, fold: Fold, demand_true: np.ndarray, true_promo: np.ndarray) -> pd.DataFrame:
    """Rows = (series, target week) listed in the fold; actuals, segment labels and every baseline."""
    o = fold.origin
    lifts = promo_lifts(w, hist, o)
    cat_codes = pd.Categorical(w.series["category_id"])
    lift_mat = np.ones((len(cat_codes.categories), len(MECHANICS)))
    for r in lifts.itertuples():
        lift_mat[cat_codes.categories.get_loc(r.category_id), r.mech] = r.lift
    scale = mase_scale(w, o)
    frames = []
    for h in range(1, fold.horizon + 1):
        t = o + h
        s = np.flatnonzero(w.listed[:, t])
        m13 = hist["mean_13"][s, o]
        ly = w.y[s, t - 52] if t - 52 >= 0 else np.full(len(s), np.nan)
        code = w.promo_code[s, t]
        inst = np.where(np.isfinite(hist["mean_instock_13"][s, o]), hist["mean_instock_13"][s, o], m13)
        lift = np.where(code >= 0, lift_mat[cat_codes.codes[s], np.maximum(code, 0)], 1.0)
        frames.append(pd.DataFrame({
            "fold": fold.name, "series_idx": s, "horizon": h, "target_week": w.weeks[t],
            "category_id": w.series["category_id"].to_numpy()[s],
            "store_id": w.series["store_id"].to_numpy()[s],
            "y": w.y[s, t], "y_true": demand_true[s, t], "scale": scale[s],
            "promo_recorded": code >= 0, "promo_true": true_promo[s, t],
            "naive": hist["y_last"][s, o], "mean_4": hist["mean_4"][s, o], "mean_13": m13,
            "instock_13": inst, "seasonal_naive": np.where(np.isfinite(ly), ly, m13),
            "promo_rule": inst * lift,
        }))
    df = pd.concat(frames, ignore_index=True)
    # A product with no history at the origin (launched later) gets 0 from every baseline
    df[BASELINES] = df[BASELINES].fillna(0.0).clip(lower=0)
    df["horizon_band"] = pd.cut(df["horizon"], [0, 4, 8, 12], labels=["1-4", "5-8", "9-12"])
    return df
