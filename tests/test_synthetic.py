"""Tests for the synthetic layers on a small hand-made chain."""
import numpy as np
import pandas as pd

from northfield.synthetic.config import PromoSimConfig, StockSimConfig
from northfield.synthetic.promotions import (apply_to_daily, expand_to_stores, plan_events, recorded_calendar,
                                             true_multiplier)
from northfield.synthetic.stock import simulate_stock


def _toy_chain(n_items=40, stores=("CA_1", "CA_2", "TX_1"), W=40, seed=0):
    rng = np.random.default_rng(seed)
    S = n_items * len(stores)
    series_item = np.tile(np.arange(n_items), len(stores))
    store = np.repeat(stores, n_items)
    region = np.array([s.split("_")[0] for s in store])
    item_dept = np.array(["FOODS_1"] * (n_items // 2) + ["HOUSEHOLD_1"] * (n_items - n_items // 2))
    dept = item_dept[series_item]
    cat = np.array([d.split("_")[0] for d in dept])
    listed_w = np.ones((S, W), bool)
    item_avg = rng.uniform(1, 40, n_items)
    return series_item, store, region, item_dept, dept, cat, listed_w, item_avg


def _layer(cfg=PromoSimConfig()):
    series_item, store, region, item_dept, dept, cat, listed_w, item_avg = _toy_chain()
    rng = np.random.default_rng(1)
    n_items, W = len(item_avg), listed_w.shape[1]
    stores_listing = np.full((n_items, W), len(set(store)))
    ev, items = plan_events(np.ones((n_items, W), bool), stores_listing, item_avg, item_dept,
                            sorted(set(region)), sorted(set(store)), cfg, rng)
    rows = expand_to_stores(ev, items, series_item, store, region, listed_w, cfg, rng)
    M, true_event = true_multiplier(ev, rows, series_item, cat, store, dept, listed_w, cfg, rng)
    rec = recorded_calendar(ev, rows, listed_w)
    return ev, rows, M, true_event, rec, store, region


def test_promotions_hit_target_share_and_respect_scope():
    ev, rows, M, true_event, rec, store, region = _layer()
    share = (true_event >= 0).mean()
    assert 0.05 <= share <= 0.11
    assert (M[true_event >= 0] > 1).mean() > 0.9                    # promoted weeks are lifted
    r = rows.merge(ev[["event_idx", "scope", "scope_value"]], on="event_idx", suffixes=("", "_e"))
    reg = r[r["scope"] == "region"]
    assert (reg["region_id"] == reg["scope_value"]).all()            # region events stay in their region
    st = r[r["scope"] == "store"]
    assert (st["store_id"] == st["scope_value"]).all()


def test_recorded_calendar_differs_from_truth_but_mostly_agrees():
    ev, rows, M, true_event, rec, *_ = _layer()
    agree = ((rec >= 0) == (true_event >= 0)).mean()
    assert 0.95 < agree < 1.0


def test_daily_application_never_creates_negative_or_unlisted_demand():
    S, T = 5, 14
    real = np.full((S, T), 3, np.int32)
    listed = np.ones((S, T), bool)
    listed[0, :7] = False
    Md = np.ones((S, T))
    Md[1] = 3.0
    Md[2] = 0.5
    out = apply_to_daily(real, listed, Md, np.full((S, T), 3.0), seed=1)
    assert (out >= 0).all()
    assert (out[0, :7] == 0).all()
    assert out[1].sum() > real[1].sum()
    assert out[2].sum() <= real[2].sum()


def test_stock_sales_never_exceed_demand_and_stockouts_happen():
    S, T = 20, 7 * 30
    rng = np.random.default_rng(3)
    demand = rng.poisson(6, (S, T)).astype(np.int32)
    demand[:, 100:105] *= 6
    week = np.arange(T) // 7
    res = simulate_stock(demand, np.ones((S, T), bool), np.ones((S, 30), bool), week, np.ones((S, 30)),
                         StockSimConfig())
    assert (res.sales_observed <= demand).all()
    assert res.stockout_day.any()
    assert np.isnan(res.on_hand_rec_w).any() or (res.on_hand_rec_w != res.on_hand_end_w).any()


def test_lifts_are_capped():
    cfg = PromoSimConfig(product_effect_sd=1.5, lift_noise_cap=2.0, max_multiplier=6.0)   # force a wild tail
    ev, rows, M, true_event, *_ = _layer(cfg)
    assert M.max() <= 6.0 + 1e-9
    lifted = M[true_event >= 0] - 1
    # the random part never exceeds 2x the largest possible expected lift (feature_display, deepest cut)
    assert lifted.max() <= 2.0 * cfg.mechanic_lift["feature_display"] * (0.40 / 0.20) ** cfg.depth_elasticity_power + 1e-9


def test_no_promotions_outside_ranged_weeks():
    series_item, store, region, item_dept, dept, cat, listed_w, item_avg = _toy_chain()
    listed_w[:, 10:20] = False                       # a gap where nothing is on sale
    rng = np.random.default_rng(1)
    n_items, W = len(item_avg), listed_w.shape[1]
    item_listed = np.ones((n_items, W), bool)
    item_listed[:, 10:20] = False
    ev, items = plan_events(item_listed, np.where(item_listed, 3, 0), item_avg, item_dept,
                            sorted(set(region)), sorted(set(store)), PromoSimConfig(), rng)
    rows = expand_to_stores(ev, items, series_item, store, region, listed_w, PromoSimConfig(), rng)
    M, true_event = true_multiplier(ev, rows, series_item, cat, store, dept, listed_w, PromoSimConfig(), rng)
    assert (true_event[:, 10:20] < 0).all()
    assert (recorded_calendar(ev, rows, listed_w)[:, 10:20] < 0).all()


def test_imputation_fills_only_real_stockout_days():
    from northfield.synthetic.build import impute_base_demand
    from northfield.synthetic.config import AvailabilityConfig
    T = 120
    real = np.full((2, T), 10, np.int32)
    real[0, 60:65] = 0                               # real stock-out: hidden demand
    ranged = np.ones((2, T), bool)
    ranged[1, 90:] = False                           # second product stops being ranged
    impute = np.zeros((2, T), bool)
    impute[0, 60:65] = True
    base = impute_base_demand(real, ranged, impute, np.array([10.0, 10.0]), np.ones((2, T), np.float32),
                              AvailabilityConfig(), seed=1)
    assert (base[0, ~impute[0]] == 10).all()         # clean days keep the real sales
    assert base[0, 60:65].mean() > 5                 # stock-out days get demand near the selling rate
    assert (base[1, 90:] == 0).all()                 # nothing outside ranged days


def test_shelf_is_restocked_when_a_product_returns_after_a_gap():
    S, Wk = 30, 40
    T = 7 * Wk
    week = np.arange(T) // 7
    listed_w = np.ones((S, Wk), bool)
    listed_w[:, 10:20] = False                           # out of range for 10 weeks
    listed = listed_w[:, week]
    demand = (np.random.default_rng(5).poisson(20, (S, T)) * listed).astype(np.int32)
    res = simulate_stock(demand, listed, listed_w, week, np.ones((S, Wk)), StockSimConfig())
    back = slice(20 * 7, 24 * 7)                          # first 4 weeks after the return
    fill_back = res.sales_observed[:, back].sum() / demand[:, back].sum()
    assert fill_back > 0.85
