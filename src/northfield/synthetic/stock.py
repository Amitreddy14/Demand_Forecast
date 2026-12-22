"""Synthetic stock layer: a daily replenishment simulation for one store.

How it works (one SKU, every day):
1. Deliveries that are due arrive on the shelf.
2. On the first day of each retail week the store reviews stock and places an order:
   order-up-to level = forecast x (lead time + 1 week) + safety stock,
   where the forecast is the trailing 4-week mean of *observed* sales (what a real
   replenishment system sees), raised for recorded promotions by only part of the
   true uplift (planners under-react). Orders are rounded up to case packs.
3. Customers buy: observed sales = min(true demand, stock on the shelf).
   Unmet demand is lost (a lost sale), exactly the censoring the project must handle.
4. Shrinkage (theft, damage) removes a little stock.

Realistic errors: random lead times, late deliveries, short shipments, shrinkage,
and weekly stock snapshots with count errors, phantom stock and missing records.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from northfield.synthetic.config import StockSimConfig


@dataclass
class StockLayer:
    sales_observed: np.ndarray    # (S, T) units actually sold (<= true demand)
    stockout_day: np.ndarray      # (S, T) shelf empty or demand unmet that day
    on_hand_end_w: np.ndarray     # (S, W) true stock at the end of each week
    on_hand_rec_w: np.ndarray     # (S, W) recorded stock snapshot (with errors, NaN = missing)
    delivered_w: np.ndarray       # (S, W) units received
    ordered_w: np.ndarray         # (S, W) units ordered
    lead_time_weeks: np.ndarray   # (S,)
    safety_z: np.ndarray          # (S,)
    case_pack: np.ndarray         # (S,)


def simulate_stock(demand: np.ndarray, listed: np.ndarray, listed_w: np.ndarray, week_of_day: np.ndarray,
                   planner_mult: np.ndarray, cfg: StockSimConfig) -> StockLayer:
    """demand, listed (S, T); listed_w (S, W); week_of_day (T,) 0..W-1;
    planner_mult (S, W) the planner's promotion adjustment to the replenishment forecast."""
    rng = np.random.default_rng(cfg.seed)
    S, T = demand.shape
    W = int(week_of_day.max()) + 1
    L = rng.choice([1, 2, 3], size=S, p=cfg.lead_time_weeks_probs)
    z = rng.uniform(*cfg.safety_z_range, S)
    wk_dem = np.zeros((S, W))
    np.add.at(wk_dem.T, week_of_day, demand.T)
    mean_wk = wk_dem.sum(1) / np.maximum(listed_w.sum(1), 1)
    # planner multiplier averaged over the weeks an order must cover (this week .. this week + lead time)
    pm_cover = np.ones((S, W))
    for lt in (1, 2, 3):
        c = np.cumsum(np.c_[np.zeros(S), planner_mult, np.ones((S, lt + 1))], axis=1)
        avg = (c[:, lt + 1:lt + 1 + W] - c[:, :W]) / (lt + 1)
        pm_cover[L == lt] = avg[L == lt]
    pack = np.select([mean_wk < 5, mean_wk < 30, mean_wk < 120], [1, 6, 12], default=24)
    pack = np.where(rng.random(S) < 0.2, rng.choice(cfg.case_pack_options, S), pack)

    on_hand = np.zeros(S)
    initialised = np.zeros(S, dtype=bool)
    on_order = np.zeros(S)
    horizon = T + 7 * 5
    arrive_qty = np.zeros((S, horizon))
    arrive_ord = np.zeros((S, horizon))
    obs_w = np.zeros((S, W))
    so_days_w = np.zeros((S, W))
    sales = np.zeros((S, T), dtype=np.int32)
    stockout = np.zeros((S, T), dtype=bool)
    on_hand_end_w = np.zeros((S, W))
    delivered_w = np.zeros((S, W))
    ordered_w = np.zeros((S, W))
    first_day = np.r_[True, week_of_day[1:] != week_of_day[:-1]]
    last_day = np.r_[week_of_day[1:] != week_of_day[:-1], True]
    # Ranged segments: a product can leave the range (a long gap in the real data) and come back.
    # At the start of every segment (launch or return) the store places an opening order sized on
    # the next 4 weeks of demand (the planner's range plan), and the replenishment forecast only
    # uses weeks since that start, so the gap's empty weeks do not starve the shelf afterwards.
    seg_start = np.where(listed_w & ~np.c_[np.zeros((S, 1), bool), listed_w[:, :-1]], np.arange(W)[None, :], -1)
    seg_start = np.maximum.accumulate(seg_start, axis=1)                       # (S, W), -1 before the first launch
    cd = np.c_[np.zeros(S), np.cumsum(wk_dem * listed_w, 1)]
    cl = np.c_[np.zeros(S), np.cumsum(listed_w, 1)]
    hi4 = np.minimum(np.arange(W) + 4, W)
    fwd4 = (cd[:, hi4] - cd[:, :W]) / np.maximum(cl[:, hi4] - cl[:, :W], 1)   # planned weekly demand at a segment start

    rows_s = np.arange(S)
    for t in range(T):
        w = week_of_day[t]
        lst = listed[:, t]
        # first day of a ranged segment (launch or return): top the shelf up to an opening stock
        if first_day[t]:
            starting = listed_w[:, w] & (seg_start[:, w] == w)
            opening = np.ceil(fwd4[:, w] * (L + 1))
            on_hand[starting] = np.maximum(on_hand[starting], opening[starting])
            initialised |= starting
        new = lst & ~initialised                       # listed mid-week before its first full week
        on_hand[new] = np.ceil(fwd4[new, w] * (L[new] + 1))
        initialised |= new
        # deliveries arrive
        got = arrive_qty[:, t]
        on_hand += got
        on_order -= arrive_ord[:, t]
        delivered_w[:, w] += got
        # weekly review and order
        if first_day[t]:
            hist_all = obs_w[:, :w]
            if cfg.unconstrain_history and w > 0:
                instock = np.maximum(7 - so_days_w[:, :w], 3.5)
                hist_all = hist_all * np.minimum(7 / instock, 2.0)
            # forecast = mean of the last k weeks *since the segment started*; none yet -> the opening plan
            seg = np.maximum(seg_start[:, w], 0)
            lo = np.maximum(seg, w - cfg.forecast_window_weeks)
            ch = np.c_[np.zeros(S), np.cumsum(hist_all, 1)] if w > 0 else np.zeros((S, 1))
            ch2 = np.c_[np.zeros(S), np.cumsum(hist_all ** 2, 1)] if w > 0 else np.zeros((S, 1))
            nk = w - lo
            mu = np.where(nk > 0, (ch[rows_s, w] - ch[rows_s, lo]) / np.maximum(nk, 1), fwd4[:, w])
            lo8 = np.maximum(seg, w - 8)
            n8 = w - lo8
            m8 = (ch[rows_s, w] - ch[rows_s, lo8]) / np.maximum(n8, 1)
            var8 = (ch2[rows_s, w] - ch2[rows_s, lo8]) / np.maximum(n8, 1) - m8 ** 2
            sd = np.where(n8 > 1, np.sqrt(np.maximum(var8, 0)), np.sqrt(mu + 1))
            sd = np.maximum(sd, np.sqrt(mu + 1) * 0.5)
            pm = pm_cover[:, w]
            target = mu * pm * (L + 1) + z * sd * np.sqrt(L + 1)
            need = np.maximum(0, target - on_hand - on_order)
            qty = np.ceil(need / pack) * pack * lst
            late = rng.random(S) < cfg.late_delivery_share
            partial = rng.random(S) < cfg.partial_delivery_share
            fill = np.where(partial, rng.uniform(*cfg.partial_fill_range, S), 1.0)
            due = np.minimum(t + 7 * L + 7 * late, horizon - 1)
            arrive_qty[np.arange(S), due] += np.floor(qty * fill)
            arrive_ord[np.arange(S), due] += qty
            on_order += qty
            ordered_w[:, w] += qty
        # customers buy
        start = on_hand.copy()
        d = demand[:, t]
        sold = np.minimum(d, on_hand) * lst
        on_hand -= sold
        sales[:, t] = sold
        stockout[:, t] = lst & ((start <= 0) | (d > sold))
        so_days_w[:, w] += stockout[:, t]
        # shrinkage
        on_hand -= rng.binomial(on_hand.astype(np.int64), cfg.daily_shrink_rate)
        obs_w[:, w] += sold
        if last_day[t]:
            on_hand_end_w[:, w] = on_hand

    # recorded weekly snapshots: count errors, phantom stock, missing records
    rec = on_hand_end_w.copy()
    err = rng.random((S, W)) < cfg.count_error_share
    rec[err] = np.maximum(0, np.round(rec[err] * (1 + rng.normal(0, cfg.count_error_sd, err.sum()))))
    phantom = (on_hand_end_w == 0) & (rng.random((S, W)) < cfg.phantom_stock_share)
    rec[phantom] = rng.integers(1, 6, phantom.sum())
    rec[rng.random((S, W)) < cfg.missing_snapshot_share] = np.nan
    return StockLayer(sales_observed=sales, stockout_day=stockout, on_hand_end_w=on_hand_end_w,
                      on_hand_rec_w=rec, delivered_w=delivered_w, ordered_w=ordered_w,
                      lead_time_weeks=L, safety_z=z, case_pack=pack)
