"""Horizon-safe feature builder for direct multi-horizon forecasting.

Setting: at a forecast *origin* week o (the last week with known sales), predict each
target week t = o + h for h = 1..12 with ONE global model; h is itself a feature.

Every feature falls in one of two groups, and that is what keeps it leak-free:
- HISTORY features use data up to and including week o only (sales, stock, prices so far).
- PLANNED features describe the target week t but are known in advance by a retailer:
  calendar and events, SNAP days, the planned shelf price, and the recorded promotion
  calendar (what the planner has scheduled). Never the realised sales or stock of week t.

Lost-sales handling: history averages are computed twice — over all weeks, and over
"in-stock" weeks only (weeks whose recorded end-of-week stock was not zero). The in-stock
version is not dragged down by weeks when the shelf was empty.

Only FEATURE_SAFE columns (data/columns.py) are read, plus the target column for history.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from northfield.data.columns import TARGET_OBSERVED

HORIZONS = tuple(range(1, 13))
WINDOWS = (4, 8, 13, 26, 52)
MECHANICS = ["TPR", "display", "feature", "feature_display", "multibuy"]
MAX_DEPTH = 0.5          # data-quality R16: cap implausible discounts


@dataclass
class Wide:
    """The panel reshaped to (series x week) matrices; NaN where the product is not listed."""
    series: pd.DataFrame          # one row per series: sku_id, store_id, dept_id, category_id, region_id
    weeks: np.ndarray             # week ids, consecutive
    week_meta: pd.DataFrame       # one row per week: calendar descriptors
    y: np.ndarray                 # target history (units_sold_observed)
    listed: np.ndarray
    on_hand: np.ndarray
    price: np.ndarray
    regular_price: np.ndarray
    promo_code: np.ndarray        # recorded mechanic index, -1 = none
    promo_depth: np.ndarray
    snap: np.ndarray
    weeks_since_launch: np.ndarray


def to_wide(panel: pd.DataFrame) -> Wide:
    p = panel[~panel["is_partial_week"]] if "is_partial_week" in panel else panel
    series = (p[["sku_id", "store_id", "dept_id", "category_id", "region_id"]].drop_duplicates(["sku_id", "store_id"])
              .astype(str).sort_values(["store_id", "sku_id"]).reset_index(drop=True))
    weeks = np.sort(p["week_id"].unique())
    r = pd.MultiIndex.from_frame(series[["sku_id", "store_id"]]).get_indexer(
        pd.MultiIndex.from_arrays([p["sku_id"].astype(str), p["store_id"].astype(str)]))
    c = np.searchsorted(weeks, p["week_id"].to_numpy())
    S, W = len(series), len(weeks)

    def mat(col, fill=np.nan, dtype=np.float32):
        m = np.full((S, W), fill, dtype=dtype)
        m[r, c] = p[col].to_numpy(dtype=dtype, na_value=fill) if hasattr(p[col], "to_numpy") else p[col]
        return m

    promo_code = np.full((S, W), -1, dtype=np.int8)
    mech = pd.Categorical(p["promo_mechanic"].astype("object"), categories=MECHANICS).codes
    promo_code[r, c] = np.where(p["is_promo"].to_numpy(), mech, -1)
    listed = np.zeros((S, W), dtype=bool)
    on_sale = p["listed_days"].to_numpy() > 0
    if "is_ranged" in p:                       # weeks in a long no-sales gap are not ranged: never targets
        on_sale &= p["is_ranged"].to_numpy(bool)
    listed[r, c] = on_sale
    meta_cols = ["week_id", "week_start", "fiscal_week", "n_events", "event_names", "has_sporting_event",
                 "has_cultural_event", "has_national_event", "has_religious_event", "chain_closed_days"]
    week_meta = p[meta_cols].drop_duplicates("week_id").set_index("week_id").reindex(weeks)
    return Wide(series=series, weeks=weeks, week_meta=week_meta, y=mat(TARGET_OBSERVED), listed=listed,
                on_hand=mat("on_hand_units"), price=mat("sell_price"), regular_price=mat("regular_price"),
                promo_code=promo_code, promo_depth=mat("promo_depth"), snap=mat("snap_days", 0),
                weeks_since_launch=mat("weeks_since_launch"))


def _rolling(values: np.ndarray, valid: np.ndarray, k: int) -> np.ndarray:
    """Mean of `values` over the last k weeks ending at each column, counting only valid weeks."""
    v = np.where(valid, values, 0.0).astype(np.float64)
    n = valid.astype(np.float64)
    cv = np.concatenate([np.zeros((v.shape[0], 1)), np.cumsum(v, 1)], 1)
    cn = np.concatenate([np.zeros((v.shape[0], 1)), np.cumsum(n, 1)], 1)
    hi = np.arange(1, v.shape[1] + 1)
    lo = np.maximum(hi - k, 0)
    cnt = cn[:, hi] - cn[:, lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, (cv[:, hi] - cv[:, lo]) / cnt, np.nan).astype(np.float32)


def history_matrices(w: Wide) -> dict[str, np.ndarray]:
    """Features known at the end of each week (column = origin). All use columns <= origin only."""
    y = np.where(w.listed, w.y, np.nan)
    sold = w.listed & ~np.isnan(w.y)
    in_stock = sold & ~(w.on_hand == 0)          # recorded zero stock at week end = likely censored
    f = {"y_last": y}
    for k in WINDOWS:
        f[f"mean_{k}"] = _rolling(w.y, sold, k)
        f[f"mean_instock_{k}"] = _rolling(w.y, in_stock, k)
    sq = _rolling(np.nan_to_num(w.y) ** 2, sold, 13)
    f["std_13"] = np.sqrt(np.maximum(sq - f["mean_13"] ** 2, 0))
    f["zero_share_13"] = _rolling((np.nan_to_num(w.y) == 0).astype(np.float32), sold, 13)
    f["stockout_share_13"] = _rolling((w.on_hand == 0).astype(np.float32), sold, 13)
    f["trend_4_26"] = f["mean_4"] / (f["mean_26"] + 0.1)
    # weeks since the last week with a sale
    last = np.where(np.nan_to_num(w.y) > 0, np.arange(w.y.shape[1])[None, :], -1)
    last = np.maximum.accumulate(last, axis=1)
    f["weeks_since_sale"] = np.where(last >= 0, np.arange(w.y.shape[1])[None, :] - last, 999).astype(np.float32)
    f["on_hand_last"] = w.on_hand
    f["weeks_of_cover"] = w.on_hand / (f["mean_instock_4"] + 0.1)
    f["price_mean_13"] = _rolling(np.nan_to_num(w.price), w.listed, 13)
    # hierarchy pooling: the same product across all stores, and the store-department level
    for name, key in (("item", "sku_id"), ("store_dept", ["store_id", "dept_id"])):
        groups = w.series.groupby(key, sort=False).ngroup().to_numpy()
        tot = np.zeros((groups.max() + 1, w.y.shape[1]))
        cnt = np.zeros_like(tot)
        np.add.at(tot, groups, np.nan_to_num(f["mean_instock_13"]))
        np.add.at(cnt, groups, ~np.isnan(f["mean_instock_13"]))
        f[f"{name}_mean_13"] = (tot / np.maximum(cnt, 1))[groups].astype(np.float32)
    return f


def build_features(w: Wide, hist: dict[str, np.ndarray], origins: list[int], horizons=HORIZONS,
                   only_listed_targets: bool = True) -> pd.DataFrame:
    """Rows for each (series, origin, horizon). `origins` are column indices into w.weeks."""
    S, W = w.y.shape
    frames = []
    cats = {c: pd.Categorical(w.series[c]) for c in ["store_id", "dept_id", "category_id", "region_id"]}
    meta = w.week_meta
    for o in origins:
        for h in horizons:
            t = o + h
            if t >= W:
                continue
            keep = w.listed[:, t] if only_listed_targets else np.ones(S, bool)
            s = np.flatnonzero(keep)
            if len(s) == 0:
                continue
            d = {
                "series_idx": s, "origin_week": w.weeks[o], "target_week": w.weeks[t], "horizon": h,
                **{c: cats[c][s] for c in cats},
            }
            for name, m in hist.items():
                d[name] = m[s, o]
            # same week last year (target week - 52): known at origin whenever h <= 52
            ly = t - 52
            d["y_same_week_last_year"] = w.y[s, ly] if ly >= 0 else np.full(len(s), np.nan, np.float32)
            # ---- planned: target-week calendar ----
            d["fiscal_week"] = meta["fiscal_week"].iloc[t]
            d["n_events"] = meta["n_events"].iloc[t]
            for e in ["sporting", "cultural", "national", "religious"]:
                d[f"has_{e}_event"] = bool(meta[f"has_{e}_event"].iloc[t])
            d["event_names"] = str(meta["event_names"].iloc[t])
            d["chain_closed_days"] = meta["chain_closed_days"].iloc[t]
            d["snap_days"] = w.snap[s, t]
            d["weeks_since_launch"] = w.weeks_since_launch[s, t]
            # ---- planned: price and the recorded promotion calendar ----
            d["price"] = w.price[s, t]
            d["price_vs_regular"] = w.price[s, t] / w.regular_price[s, t]
            d["price_vs_hist_13"] = w.price[s, t] / hist["price_mean_13"][s, o]
            code = w.promo_code[s, t]
            d["promo_mechanic"] = pd.Categorical.from_codes(code, categories=MECHANICS)
            d["is_promo"] = code >= 0
            d["promo_depth"] = np.minimum(w.promo_depth[s, t], MAX_DEPTH)
            d["promo_prev_week"] = w.promo_code[s, t - 1] >= 0
            d["promo_next_week"] = (w.promo_code[s, t + 1] >= 0) if t + 1 < W else False
            # ---- target ----
            d["target"] = w.y[s, t]
            frames.append(pd.DataFrame(d))
    out = pd.concat(frames, ignore_index=True)
    # fixed categories (every week's event label), so codes are identical across separate calls
    out["event_names"] = pd.Categorical(out["event_names"], categories=event_categories(w))
    return out


def event_categories(w: Wide) -> list[str]:
    return sorted(set(w.week_meta["event_names"].astype(str)))


ID_COLUMNS = ["series_idx", "origin_week", "target_week", "target"]


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Every column of build_features output except identifiers and the target."""
    return [c for c in df.columns if c not in ID_COLUMNS]
