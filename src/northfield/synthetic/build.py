"""Add the synthetic promotion and stock layers to the whole chain (all stores).

Output columns are split into two groups:
- *Recorded* columns: what a planner or model would see in a real retailer's systems
  (promotion calendar, stock snapshots, observed sales). They contain realistic errors.
- `demand_true` and *true_* columns: the ground truth behind the simulation, kept only to
  evaluate and audit (e.g. to measure how many lost sales are recovered). Never model inputs.

Promotions are planned once for the chain; stock is simulated store by store
(keeps memory low and gives every store its own random stream).
"""
from __future__ import annotations

import json
import logging
import time
import zlib
from dataclasses import replace

import numpy as np
import pandas as pd

from northfield.config import BuildConfig
from northfield.data.calendar import weekday_weights
from northfield.data.io import load_raw
from northfield.data.prices import price_matrix
from northfield.synthetic.config import SyntheticConfig
from northfield.synthetic.promotions import (MECHANICS, PRICE_MECHANICS, apply_to_daily, expand_to_stores,
                                             plan_events, recorded_calendar, true_multiplier)
from northfield.synthetic.stock import simulate_stock

log = logging.getLogger(__name__)


def build_chain(cfg: SyntheticConfig | None = None, bcfg: BuildConfig | None = None) -> dict:
    cfg = cfg or SyntheticConfig()
    bcfg = bcfg or BuildConfig()
    t0 = time.time()
    raw = load_raw(bcfg.paths.raw)
    series = raw.series
    S, T = raw.sales.shape
    cal = raw.calendar.set_index("date")
    day_week = cal.loc[raw.day_index, "wm_yr_wk"].to_numpy()
    weeks = np.sort(raw.calendar["wm_yr_wk"].unique())
    sales_weeks = np.unique(day_week)
    W = len(sales_weeks)
    week_of_day = np.searchsorted(sales_weeks, day_week)
    wd = cal.loc[raw.day_index, "weekday"].to_numpy()

    P = price_matrix(raw.prices, series, weeks)
    listed_w = ~np.isnan(P[:, np.searchsorted(weeks, sales_weeks)])           # (S, W)
    del P
    cat = series["cat_id"].to_numpy()
    dept = series["dept_id"].to_numpy()
    store = series["store_id"].to_numpy()
    region = series["state_id"].to_numpy()
    items, series_item = np.unique(series["item_id"].to_numpy(), return_inverse=True)
    I = len(items)

    real_w = np.zeros((S, W), dtype=np.float64)
    np.add.at(real_w.T, week_of_day, (raw.sales * listed_w[:, week_of_day]).T)
    avg_units = real_w.sum(1) / np.maximum(listed_w.sum(1), 1)

    # ---------- promotions (chain level) ----------
    rng = np.random.default_rng(cfg.promo.seed)
    item_listed = np.zeros((I, W), dtype=bool)
    stores_listing = np.zeros((I, W), dtype=np.int32)
    np.logical_or.at(item_listed, series_item, listed_w)
    np.add.at(stores_listing, series_item, listed_w.astype(np.int32))
    item_avg = np.bincount(series_item, avg_units, I) / np.bincount(series_item, minlength=I)
    item_dept = pd.Series(dept).groupby(series_item).first().to_numpy()
    ev, ev_items = plan_events(item_listed, stores_listing, item_avg, item_dept,
                               sorted(set(region)), sorted(set(store)), cfg.promo, rng)
    rows = expand_to_stores(ev, ev_items, series_item, store, region, listed_w, cfg.promo, rng)
    M, true_event = true_multiplier(ev, rows, series_item, cat, store, dept, listed_w, cfg.promo, rng)
    rec_event = recorded_calendar(ev, rows, listed_w)
    log.info("promotions: %d events, %d product-store rows (%.0fs)", len(ev), len(rows), time.time() - t0)

    # planner's adjustment for recorded promotions (only part of the true uplift)
    e = ev.set_index("event_idx")
    pm = np.ones((S, W))
    s_r, w_r = np.nonzero(rec_event >= 0)
    eid = rec_event[s_r, w_r]
    depth = e.loc[eid, "rec_depth"].fillna(0.20).to_numpy()
    is_price = e.loc[eid, "mechanic"].isin(PRICE_MECHANICS).to_numpy()
    dfac = np.where(is_price, (np.maximum(depth, 0.05) / 0.20) ** cfg.promo.depth_elasticity_power, 1.0)
    cat_scale = np.array([cfg.promo.category_scale[c] for c in cat])
    pm[s_r, w_r] = 1 + cfg.stock.planner_promo_uplift_share * e.loc[eid, "mechanic"].map(cfg.promo.mechanic_lift).to_numpy() \
        * cat_scale[s_r] * dfac

    # ---------- demand and stock, store by store ----------
    wdw = weekday_weights(raw.sales, cat, wd)
    out = {k: np.zeros((S, W), dtype=np.float32) for k in
           ["demand", "sold", "stockout_days", "on_hand_end", "on_hand_rec", "delivered", "ordered"]}
    for st in sorted(set(store)):
        idx = np.flatnonzero(store == st)
        seed = cfg.stock.seed + zlib.crc32(st.encode())
        listed = listed_w[idx][:, week_of_day]
        real = raw.sales[idx] * listed
        n = len(idx)
        cs = np.c_[np.zeros(n), np.cumsum(real, 1)]
        cn = np.c_[np.zeros(n), np.cumsum(listed, 1)]
        tt = np.arange(T)
        lo = np.maximum(tt - 28, 0)
        hist = cn[:, tt] - cn[:, lo]
        rate = np.where(hist >= 7, (cs[:, tt] - cs[:, lo]) / np.maximum(hist, 1), avg_units[idx, None] / 7)
        wd_mat = np.array([[wdw[c][d] for d in wd] for c in cat[idx]], dtype=np.float32)
        demand = apply_to_daily(real, listed, M[idx][:, week_of_day], rate * wd_mat, seed + 1)

        stock = simulate_stock(demand, listed, listed_w[idx], week_of_day, pm[idx], replace(cfg.stock, seed=seed))
        for name, arr in [("demand", demand), ("sold", stock.sales_observed), ("stockout_days", stock.stockout_day)]:
            w_arr = np.zeros((n, W), dtype=np.float32)
            np.add.at(w_arr.T, week_of_day, arr.T)
            out[name][idx] = w_arr
        out["on_hand_end"][idx] = stock.on_hand_end_w
        out["on_hand_rec"][idx] = stock.on_hand_rec_w
        out["delivered"][idx] = stock.delivered_w
        out["ordered"][idx] = stock.ordered_w
        log.info("store %s done (%.0fs)", st, time.time() - t0)

    # ---------- join to the weekly panel ----------
    panel = pd.read_parquet(bcfg.paths.processed / "weekly_panel.parquet")
    key = pd.MultiIndex.from_arrays([series["item_id"], series["store_id"]])
    s_i = key.get_indexer(pd.MultiIndex.from_arrays([panel["sku_id"].astype(str), panel["store_id"].astype(str)]))
    w_i = np.searchsorted(sales_weeks, panel["week_id"].to_numpy())
    if (s_i < 0).any():
        raise ValueError("panel rows without a matching series")
    te, re_ = true_event[s_i, w_i], rec_event[s_i, w_i]
    mech = pd.Categorical(ev["mechanic"], categories=MECHANICS)

    def at(event_idx, values, fill=np.nan):
        res = np.full(len(event_idx), fill, dtype=float)
        m = event_idx >= 0
        res[m] = np.asarray(values)[event_idx[m]]
        return res

    def cat_at(event_idx):
        codes = np.where(event_idx >= 0, mech.codes[np.maximum(event_idx, 0)], -1)
        return pd.Categorical.from_codes(codes, categories=MECHANICS)

    panel["promo_id"] = pd.Categorical(np.where(re_ >= 0, "SP" + pd.Series(re_).astype(str).str.zfill(5), None))
    panel["promo_mechanic"] = cat_at(re_)
    panel["promo_depth"] = at(re_, ev["rec_depth"])
    panel["is_promo"] = re_ >= 0
    panel["promo_price"] = np.where(panel["is_promo"], panel["sell_price"] * (1 - panel["promo_depth"]), np.nan)
    panel["units_sold_observed"] = out["sold"][s_i, w_i].astype(np.int32)
    panel["on_hand_units"] = out["on_hand_rec"][s_i, w_i]
    panel["units_ordered"] = out["ordered"][s_i, w_i].astype(np.int32)
    panel["units_delivered"] = out["delivered"][s_i, w_i].astype(np.int32)
    panel["promo_source"] = pd.Categorical(["synthetic"] * len(panel))
    panel["stock_source"] = panel["promo_source"]
    panel["demand_true"] = out["demand"][s_i, w_i].astype(np.int32)
    panel["true_is_promo"] = te >= 0
    panel["true_promo_mechanic"] = cat_at(te)
    panel["true_promo_depth"] = at(te, ev["depth"])
    panel["true_promo_scope"] = pd.Categorical.from_codes(
        np.where(te >= 0, pd.Categorical(ev["scope"], categories=["chain", "region", "store"]).codes[np.maximum(te, 0)], -1),
        categories=["chain", "region", "store"])
    panel["true_demand_multiplier"] = M[s_i, w_i]          # full precision: tiny effects stay visible
    panel["true_lost_units"] = (out["demand"] - out["sold"])[s_i, w_i].astype(np.int32)
    panel["true_stockout_days"] = out["stockout_days"][s_i, w_i].astype(np.int8)
    panel["true_on_hand_end"] = out["on_hand_end"][s_i, w_i]

    # promotion tables in the schema's shape (recorded view + truth flags)
    promotion = ev.assign(
        promo_id="SP" + ev["event_idx"].astype(str).str.zfill(5),
        start_week_id=sales_weeks[ev["start_col"]], end_week_id=sales_weeks[ev["start_col"] + ev["n_weeks"] - 1],
        rec_start_week_id=sales_weeks[ev["rec_start_col"]], promo_source="synthetic",
    )[["promo_id", "dept_id", "mechanic", "depth", "rec_depth", "scope", "scope_value", "start_week_id",
       "end_week_id", "n_weeks", "rec_start_week_id", "timing_error_weeks", "executed", "recorded", "promo_source"]]
    promotion_item = rows.assign(
        promo_id="SP" + rows["event_idx"].astype(str).str.zfill(5),
        sku_id=items[rows["item_idx"]], store_id=rows["store_id"],
    )[["promo_id", "sku_id", "store_id", "store_executed"]]

    report = realism_report(panel, ev, rows, cfg)
    d = bcfg.paths.processed
    panel.to_parquet(d / "weekly_panel_final.parquet", index=False)
    promotion.to_parquet(d / "synthetic_promotion.parquet", index=False)
    promotion_item.to_parquet(d / "synthetic_promotion_item.parquet", index=False)
    (bcfg.paths.reports / "synthetic_realism.json").write_text(json.dumps(report, indent=2, default=float))
    log.info("done (%.0fs)", time.time() - t0)
    return report


def realism_report(p: pd.DataFrame, ev: pd.DataFrame, rows: pd.DataFrame, cfg: SyntheticConfig) -> dict:
    full = p[~p["is_partial_week"]]
    tp = full["true_is_promo"].to_numpy()
    base = full["units_sold"].to_numpy(float)
    dem = full["demand_true"].to_numpy(float)

    def pooled(mask):
        b = base[mask].sum()
        return float(dem[mask].sum() / b) if b > 0 else None
    mech = full["true_promo_mechanic"].astype(str).to_numpy()
    prev_promo = full.groupby(["store_id", "sku_id"], observed=True)["true_is_promo"].shift(1)
    after = (~tp) & prev_promo.fillna(False).astype(bool).to_numpy()
    sd = full["true_stockout_days"].to_numpy()
    by_store = full.groupby("store_id", observed=True).apply(
        lambda g: pd.Series({"fill_rate": g["units_sold_observed"].sum() / g["demand_true"].sum(),
                             "stockout_day_share": g["true_stockout_days"].sum() / g["listed_days"].sum(),
                             "promo_week_share": g["true_is_promo"].mean()}), include_groups=False).round(4)
    return {
        "rows": int(len(full)),
        "promotions": {
            "events": int(len(ev)), "events_executed": int(ev["executed"].sum()),
            "scope_share_of_events": ev["scope"].value_counts(normalize=True).round(3).to_dict(),
            "product_store_rows": int(len(rows)), "store_noncompliance_rows": int((rows["executed"] & ~rows["store_executed"]).sum()),
            "true_promo_week_share": float(tp.mean()), "recorded_promo_week_share": float(full["is_promo"].mean()),
            "mechanic_share_of_events": ev["mechanic"].value_counts(normalize=True).round(3).to_dict(),
            "median_depth_price_mechanics": float(ev.loc[ev["mechanic"].isin(PRICE_MECHANICS), "depth"].median()),
            "pooled_lift_vs_real_baseline_by_mechanic": {m: pooled(mech == m) for m in MECHANICS},
            "anchor_lifts_real_data": {m: 1 + v for m, v in cfg.promo.mechanic_lift.items()},
            "post_promo_week_ratio": pooled(after),
            "recording_errors": {
                "events_cancelled": int((~ev["executed"]).sum()),
                "events_executed_not_recorded": int((ev["executed"] & ~ev["recorded"]).sum()),
                "events_timing_shifted": int((ev["timing_error_weeks"] != 0).sum()),
                "events_depth_missing": int(ev["rec_depth"].isna().sum()),
            },
            "recorded_vs_true_week_agreement": float((full["is_promo"].to_numpy() == tp).mean()),
        },
        "stock": {
            "stockout_day_share_of_listed_days": float(sd.sum() / full["listed_days"].sum()),
            "weeks_with_any_stockout": float((sd > 0).mean()),
            "stockout_week_share_in_promo_weeks": float((sd[tp] > 0).mean()),
            "stockout_week_share_in_other_weeks": float((sd[~tp] > 0).mean()),
            "fill_rate_units": float(full["units_sold_observed"].sum() / dem.sum()),
            "lost_units_share": float(full["true_lost_units"].sum() / dem.sum()),
            "snapshot_missing_share": float(full["on_hand_units"].isna().mean()),
            "snapshot_differs_from_true_share": float((full["on_hand_units"].notna()
                                                       & (full["on_hand_units"] != full["true_on_hand_end"])).mean()),
        },
        "by_store": by_store.to_dict(orient="index"),
    }
