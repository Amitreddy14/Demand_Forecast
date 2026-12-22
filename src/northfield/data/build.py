"""Build the review dataset: schema tables + derived fields, written as Parquet.

What this step does:   reshape, join, and add *data-level* derived fields
                       (regular price, discount depth, promotion flags/events,
                       launch week, store closures, stock-out flags, calendar descriptors).
What it does NOT do:   modelling preprocessing — no lags, rolling features, encodings,
                       scaling, train/test splits, imputation or row removal.
                       Every recorded sales number is kept exactly as M5 reports it.
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from northfield.config import BuildConfig
from northfield.data import calendar as cal_mod
from northfield.data.hierarchy import build_location_tables, build_product_tables
from northfield.data.io import load_raw
from northfield.data.prices import (build_promotion_tables, discount_depth, price_matrix, promo_flags,
                                    regular_price)
from northfield.data.stockouts import detect_stockouts, store_closed_days

log = logging.getLogger(__name__)
WEEKDAYS = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def thr_tag(t: float) -> str:
    return f"t{int(round(t * 100)):02d}"


def build(cfg: BuildConfig | None = None) -> dict:
    cfg = cfg or BuildConfig()
    out_dir = cfg.paths.processed
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.paths.reports.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    raw = load_raw(cfg.paths.raw)
    series, sales, cal = raw.series, raw.sales, raw.calendar
    S, T = sales.shape
    log.info("loaded %d series x %d days (%.0fs)", S, T, time.time() - t0)

    # ---------- dimensions ----------
    category, department, product = build_product_tables(series, raw.prices)
    region, store = build_location_tables(series)

    weeks = np.sort(cal["wm_yr_wk"].unique())                       # all calendar weeks (incl. future)
    week_col = pd.Series(np.arange(len(weeks)), index=weeks)
    day_week = cal.set_index("date").loc[raw.day_index, "wm_yr_wk"].to_numpy()
    day_wcol = week_col.loc[day_week].to_numpy()                    # week column of each sales day
    day_wd = pd.Series(cal.set_index("date").loc[raw.day_index, "weekday"].to_numpy())

    store_ids = store["store_id"].to_numpy()
    store_idx = pd.Series(np.arange(len(store_ids)), index=store_ids).loc[series["store_id"]].to_numpy()
    closed_store_day = store_closed_days(sales, store_idx, len(store_ids), cfg.stockout.closure_share_of_median)
    chain_closed = pd.Series(closed_store_day.all(axis=0), index=raw.day_index)

    events = cal_mod.build_calendar_event(cal)
    benefits = cal_mod.build_benefit_day(cal)
    cal_day = cal_mod.build_calendar_day(cal, raw.day_index, chain_closed)
    cal_week = cal_mod.build_calendar_week(cal_day, events, benefits)
    snap_week = cal_mod.build_snap_week(cal_day, benefits)

    # ---------- prices and promotions ----------
    P = price_matrix(raw.prices, series, weeks)
    R = regular_price(P, cfg.promo.regular_price_window_weeks)
    D = discount_depth(P, R)
    promo = {}
    promo_runs = {}
    for t in cfg.promo.thresholds:
        promo[t], promo_runs[t] = promo_flags(P, D, t, cfg.promo.max_promo_weeks,
                                              cfg.promo.bounce_back_share)
    promotion, promotion_item = build_promotion_tables(promo_runs[cfg.promo.primary_threshold], series, weeks)
    log.info("prices and promotions done (%.0fs)", time.time() - t0)

    # ---------- stock-outs (daily) ----------
    listed = ~np.isnan(P)[:, day_wcol]                               # (S, T)
    open_ = ~closed_store_day[store_idx]                             # (S, T)
    wd_w = cal_mod.weekday_weights(sales, series["cat_id"].to_numpy(), day_wd.to_numpy())
    cats = sorted(wd_w)
    W = np.array([[wd_w[c][d] for d in day_wd] for c in cats], dtype=np.float32)   # (n_cat, T)
    cat_idx = pd.Series(range(len(cats)), index=cats).loc[series["cat_id"]].to_numpy()
    so = detect_stockouts(sales, listed, open_, W[cat_idx], cfg.stockout)
    del W
    log.info("stock-out detection done (%.0fs)", time.time() - t0)

    # ---------- weekly roll-up ----------
    sales_weeks = np.unique(day_week)                                 # weeks that have sales days
    wstart = np.searchsorted(day_week, sales_weeks)                   # days are in date order
    def wsum(a):
        return np.add.reduceat(a.astype(np.int32), wstart, axis=1)
    units_w = wsum(sales)
    listed_w = wsum(listed)
    open_listed_w = wsum(listed & open_)
    stockout_w = wsum(so.stockout)
    inactive_w = wsum(so.inactive)
    ndays_w = np.diff(np.append(wstart, T))

    del listed, open_
    s_i, w_i = np.nonzero(listed_w > 0)                               # keep SKU-store-weeks that were listed
    wk_ids = sales_weeks[w_i]
    pcol = week_col.loc[wk_ids].to_numpy()

    # Columns are filled by array indexing (no DataFrame merges) to keep memory low on 7M rows.
    def cat_col(values: np.ndarray, idx: np.ndarray) -> pd.Categorical:
        cats, codes = np.unique(values, return_inverse=True)
        return pd.Categorical.from_codes(codes[idx], categories=cats)

    panel = pd.DataFrame({
        "sku_id": cat_col(series["item_id"].to_numpy(), s_i),
        "store_id": cat_col(series["store_id"].to_numpy(), s_i),
        "dept_id": cat_col(series["dept_id"].to_numpy(), s_i),
        "category_id": cat_col(series["cat_id"].to_numpy(), s_i),
        "region_id": cat_col(series["state_id"].to_numpy(), s_i),
        "week_id": wk_ids.astype(np.int32),
        "units_sold": units_w[s_i, w_i],
        "days_in_week_data": ndays_w[w_i].astype(np.int8),
        "listed_days": listed_w[s_i, w_i].astype(np.int8),
        "open_listed_days": open_listed_w[s_i, w_i].astype(np.int8),
        "stockout_days": stockout_w[s_i, w_i].astype(np.int8),
        "inactive_days": inactive_w[s_i, w_i].astype(np.int8),
        "sell_price": P[s_i, pcol],
        "regular_price": R[s_i, pcol],
        "discount_depth": D[s_i, pcol],
    })
    del units_w, listed_w, open_listed_w, stockout_w, inactive_w
    for t in cfg.promo.thresholds:
        panel[f"is_promo_{thr_tag(t)}"] = promo[t][s_i, pcol]
    mo = cfg.stockout.mostly_out_days
    status = np.select(
        [panel["inactive_days"].to_numpy() >= mo, panel["stockout_days"].to_numpy() >= mo,
         panel["stockout_days"].to_numpy() > 0],
        [1, 2, 3], default=0)
    panel["stock_status_week"] = pd.Categorical.from_codes(
        status, categories=["in_stock", "inactive", "mostly_out", "partial_stockout"])
    panel["is_censored"] = status != 0
    # Demand treatment for censored weeks is pending mentor approval -> values left untouched.
    panel["demand_units"] = panel["units_sold"].astype(np.float32)
    panel["demand_source"] = pd.Categorical.from_codes(
        (status != 0).astype(np.int8), categories=["observed", "censored_untreated"])

    # pair-level launch (first listed week of this SKU in this store) and weeks since launch
    first_col = np.argmax(~np.isnan(P), axis=1)
    panel["pair_launch_week_id"] = weeks[first_col[s_i]].astype(np.int32)
    panel["weeks_since_launch"] = (pcol - first_col[s_i]).astype(np.int16)

    # calendar descriptors by week index, SNAP days by (region, week)
    cw = cal_week.set_index("week_id").loc[wk_ids]
    for c in ["week_start", "fiscal_year", "fiscal_week", "is_partial_week", "chain_closed_days", "n_events",
              "has_sporting_event", "has_cultural_event", "has_national_event", "has_religious_event"]:
        panel[c] = cw[c].to_numpy()
    panel["event_names"] = pd.Categorical(cw["event_names"].to_numpy())
    snap = snap_week.pivot(index="week_id", columns="region_id", values="snap_days")
    reg = series["state_id"].to_numpy()[s_i]
    snap_arr = snap.loc[wk_ids].to_numpy()
    reg_col = pd.Series(range(snap.shape[1]), index=snap.columns).loc[reg].to_numpy()
    panel["snap_days"] = snap_arr[np.arange(len(wk_ids)), reg_col].astype(np.int8)
    del cw, snap_arr, reg, reg_col
    # already in (series row, week) order: series rows are sorted by store then item in M5

    # ---------- long tables ----------
    pr_r, pr_c = np.nonzero(~np.isnan(P))
    price = pd.DataFrame({
        "sku_id": series["item_id"].to_numpy()[pr_r], "store_id": series["store_id"].to_numpy()[pr_r],
        "week_id": weeks[pr_c].astype(np.int32), "sell_price": P[pr_r, pr_c],
        "regular_price": R[pr_r, pr_c], "discount_depth": D[pr_r, pr_c],
    })
    for t in cfg.promo.thresholds:
        price[f"is_promo_{thr_tag(t)}"] = promo[t][pr_r, pr_c]

    so_r, so_c = np.nonzero(so.stockout | so.inactive)
    stock_status = pd.DataFrame({
        "sku_id": series["item_id"].to_numpy()[so_r], "store_id": series["store_id"].to_numpy()[so_r],
        "date": raw.day_index[so_c],
        "status": np.where(so.stockout[so_r, so_c], "likely_stockout", "inactive"),
        "stock_source": "inferred",
    })
    weekly_sales_cols = ["sku_id", "store_id", "week_id", "units_sold", "listed_days", "open_listed_days",
                         "stockout_days", "inactive_days", "stock_status_week", "is_censored",
                         "demand_units", "demand_source"]

    tables = {
        "category": category, "department": department, "product": product,
        "region": region, "store": store,
        "calendar_day": cal_day, "calendar_week": cal_week, "calendar_event": events,
        "benefit_day": benefits, "price": price, "promotion": promotion, "promotion_item": promotion_item,
        "stock_status": stock_status, "weekly_sales": panel[weekly_sales_cols],
        "weekly_panel": panel,
    }
    for name, df in tables.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    log.info("tables written (%.0fs)", time.time() - t0)

    summary = summarise(cfg, panel, price, promotion, promo_runs, so, stock_status, tables, S, T, wd_w)
    (cfg.paths.reports / "dataset_summary.json").write_text(json.dumps(summary, indent=2, default=_json))
    sample = panel[(panel["store_id"] == "CA_1") & (panel["dept_id"] == "FOODS_3")]
    sample = sample[sample["sku_id"].isin(sample["sku_id"].drop_duplicates().head(5))]
    sample.to_csv(cfg.paths.reports / "weekly_panel_sample_CA1_FOODS3.csv", index=False)
    log.info("done in %.0fs", time.time() - t0)
    return summary


def summarise(cfg, panel, price, promotion, promo_runs, so, stock_status, tables, S, T, wd_w) -> dict:
    p = panel[~panel["is_partial_week"]]
    in_stock = p["stock_status_week"] == "in_stock"
    out = {
        "config": cfg.as_dict(),
        "row_counts": {k: int(len(v)) for k, v in tables.items()},
        "panel": {
            "series": int(p[["sku_id", "store_id"]].drop_duplicates().shape[0]),
            "weeks": int(p["week_id"].nunique()),
            "first_week": int(p["week_id"].min()), "last_full_week": int(p["week_id"].max()),
            "rows_full_weeks": int(len(p)),
            "zero_sales_week_share": float((p["units_sold"] == 0).mean()),
            "columns": list(panel.columns),
        },
        "stock_status_week_share": p["stock_status_week"].value_counts(normalize=True).round(4).to_dict(),
        "stockout": {
            "zero_runs_examined": so.n_zero_runs,
            "zero_runs_without_enough_history": so.n_runs_no_history,
            "zero_runs_tested_on_following_weeks": so.n_runs_forward_history,
            "flagged_runs": int(len(so.run_len)),
            "flagged_run_length_days_quantiles": np.quantile(so.run_len, [.1, .5, .9]).tolist() if len(so.run_len) else [],
            "likely_stockout_days": int((stock_status["status"] == "likely_stockout").sum()),
            "inactive_days": int((stock_status["status"] == "inactive").sum()),
            "censored_week_share_by_category": p.groupby("category_id")["is_censored"].mean().round(4).to_dict(),
        },
        "promotion": {},
        "weekday_weights": wd_w,
    }
    for t, runs in promo_runs.items():
        col = f"is_promo_{thr_tag(t)}"
        promo_rows = p[col]
        out["promotion"][thr_tag(t)] = {
            "promo_week_share": float(promo_rows.mean()),
            "promo_weeks": int(promo_rows.sum()),
            "sku_stores_with_any_promo": int(p.loc[promo_rows, ["sku_id", "store_id"]].drop_duplicates().shape[0]),
            "runs": runs.attrs.get("rejected", {}),
            "median_depth_in_promo_weeks": float(p.loc[promo_rows, "discount_depth"].median()) if promo_rows.any() else None,
            "uplift": _uplift(p[in_stock], col),
            "promo_week_share_by_category": p.groupby("category_id")[col].mean().round(4).to_dict(),
        }
    out["promotion"]["lift_vs_trailing_4wk_baseline"] = promo_lift_diagnostics(p, f"is_promo_{thr_tag(cfg.promo.primary_threshold)}")
    out["promotion"]["events_at_primary_threshold"] = {
        "threshold": cfg.promo.primary_threshold,
        "n_promotions": int(len(promotion)),
        "median_sku_stores_per_promotion": float(promotion["n_sku_stores"].median()),
        "share_promotions_covering_multiple_skus": float((promotion["n_skus"] > 1).mean()),
        "share_promotions_covering_multiple_stores": float((promotion["n_stores"] > 1).mean()),
    }
    return out


def promo_lift_diagnostics(p: pd.DataFrame, col: str) -> dict:
    """Pooled sales lift of flagged weeks against each series' own trailing 4-week mean.

    lift = sum(units in group) / sum(trailing 4-week mean units for the same rows).
    Reported for promotion weeks, the weeks just before and after, and all other weeks
    (control). A real promotion shows lift clearly above the control in promo weeks.
    Diagnostic only, not a causal estimate.
    """
    p = p.sort_values(["store_id", "sku_id", "week_id"])
    units = p["units_sold"].to_numpy(np.float64)
    key = (p["store_id"].astype(str) + "|" + p["sku_id"].astype(str)).to_numpy()
    new_series = np.r_[True, key[1:] != key[:-1]]
    pos = np.arange(len(p)) - np.maximum.accumulate(np.where(new_series, np.arange(len(p)), 0))
    c = np.r_[0.0, np.cumsum(units)]
    i = np.arange(len(p))
    n_prev = np.minimum(pos, 4)
    base = np.where(n_prev >= 2, (c[i] - c[i - n_prev]) / np.maximum(n_prev, 1), np.nan)
    flag = p[col].to_numpy()
    same_prev = ~new_series
    same_next = np.r_[~new_series[1:], False]
    before = np.r_[flag[1:], False] & same_next & ~flag      # week before a promo week
    after = np.r_[False, flag[:-1]] & same_prev & ~flag      # week after a promo week
    ok = base > 0
    def lift(m):
        m = m & ok
        return {"rows": int(m.sum()), "lift": float(units[m].sum() / base[m].sum()) if m.any() else None}
    return {"promo_weeks": lift(flag), "week_before": lift(before), "week_after": lift(after),
            "control_non_promo": lift(~flag & ~before & ~after)}


def _uplift(p: pd.DataFrame, col: str) -> dict:
    """Sanity check only (not a causal estimate): promo-week vs non-promo-week mean units within the same SKU-store."""
    g = p.groupby(["sku_id", "store_id", col])["units_sold"].mean().unstack(col)
    if True not in g.columns or False not in g.columns:
        return {}
    g = g.dropna()
    g = g[g[False] > 0]
    ratio = g[True] / g[False]
    return {"sku_stores_compared": int(len(ratio)), "median_ratio": float(ratio.median()),
            "share_with_lift": float((ratio > 1).mean())}


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
