"""Synthetic promotion layer, planned at chain level like a real retailer.

Three steps:
1. plan_events      — the merchandising team plans promotion events: a department,
                      a set of products, weeks, a mechanic, a depth, and a scope
                      (whole chain, one region, or one store).
2. expand_to_stores — each event rolls out to the stores in its scope. Stores do not
                      always execute it (store-level non-compliance).
3. true_multiplier  — the true weekly demand multiplier per product-store: lift during
                      the event, a dip the week after, cannibalisation of neighbours.

`listed_w` arguments are the weeks a product is *ranged* in a store (listed, and not in one
of M5's long no-sales gaps), so promotions are only planned where the product is on sale.

The recorded promotion calendar (what the model sees) is derived from the plan with
deliberate errors: cancelled events still on the calendar, executed events missing
from it, one-week timing errors and missing depths. The true history is kept only
for evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from northfield.synthetic.config import PromoSimConfig

MECHANICS = ["TPR", "display", "feature", "feature_display", "multibuy"]
PRICE_MECHANICS = {"TPR", "feature", "feature_display", "multibuy"}
SCOPES = ["chain", "region", "store"]


@dataclass
class PromoLayer:
    multiplier: np.ndarray        # (S, W) true demand multiplier (1.0 = no effect)
    true_event: np.ndarray        # (S, W) event index that really ran, -1 = none
    rec_event: np.ndarray         # (S, W) event index on the recorded calendar, -1 = none
    events: pd.DataFrame          # one row per event (plan, truth and recorded attributes)
    rows: pd.DataFrame            # one row per (event, product-store) in scope


def plan_events(item_listed_w: np.ndarray, stores_listing_w: np.ndarray, item_avg: np.ndarray,
                item_dept: np.ndarray, regions: list[str], stores: list[str], cfg: PromoSimConfig,
                rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """item_listed_w (I, W): item listed in at least one store; stores_listing_w (I, W): how many stores list it."""
    I, W = item_listed_w.shape
    occupied = np.zeros((I, W), dtype=bool)
    target = cfg.target_promo_week_share * stores_listing_w.sum()
    n_stores = len(stores)
    depts = np.unique(item_dept)
    dept_rows = {d: np.flatnonzero(item_dept == d) for d in depts}
    dept_p = np.array([len(dept_rows[d]) for d in depts], float)
    dept_p /= dept_p.sum()
    mech_p = np.array([cfg.mechanic_mix[m] for m in MECHANICS])
    scope_p = np.array([cfg.scope_mix[s] for s in SCOPES])
    select_w = np.sqrt(item_avg + 0.1)
    # Start weeks follow how many product-stores are on sale that week, so the share of
    # promoted weeks stays stable as the assortment grows (found in EDA: uniform starts made
    # early years twice as promotional as later ones).
    week_weight = stores_listing_w.sum(0).astype(float)

    events, items = [], []
    filled = 0.0
    while filled < target:
        d = depts[rng.choice(len(depts), p=dept_p)]
        dur = int(rng.choice(4, p=cfg.duration_probs)) + 1
        ww = week_weight[: W - dur]
        start = int(rng.choice(W - dur, p=ww / ww.sum()))
        weeks = np.arange(start, start + dur)
        guard = np.r_[weeks, min(start + dur, W - 1)]               # keep the week after free for the dip
        rows = dept_rows[d]
        ok = item_listed_w[rows][:, weeks].all(1) & ~occupied[rows][:, guard].any(1)
        cand = rows[ok]
        if len(cand) < cfg.skus_per_event[0]:
            continue
        n = int(min(len(cand), rng.integers(cfg.skus_per_event[0], cfg.skus_per_event[1] + 1)))
        chosen = rng.choice(cand, size=n, replace=False, p=select_w[cand] / select_w[cand].sum())
        mech = MECHANICS[rng.choice(len(MECHANICS), p=mech_p)]
        if mech in PRICE_MECHANICS:
            lo, hi = cfg.depth_range
            depth = float(np.round(lo + (hi - lo) * rng.beta(2, 3), 2))
            dfac = (depth / 0.20) ** cfg.depth_elasticity_power
        else:
            depth = 0.0 if rng.random() < 0.7 else float(np.round(rng.uniform(0.05, 0.10), 2))
            dfac = 1.0
        scope = SCOPES[rng.choice(3, p=scope_p)]
        scope_value = {"chain": "ALL", "region": regions[rng.integers(len(regions))],
                       "store": stores[rng.integers(n_stores)]}[scope]
        share = {"chain": 1.0, "region": 1 / len(regions), "store": 1 / n_stores}[scope]
        eid = len(events)
        executed = rng.random() >= cfg.not_executed_share
        events.append({"event_idx": eid, "dept_id": d, "start_col": start, "n_weeks": dur, "mechanic": mech,
                       "depth": depth, "depth_factor": dfac, "scope": scope, "scope_value": scope_value,
                       "executed": executed, "event_effect": rng.normal(0, cfg.event_effect_sd)})
        occupied[np.ix_(chosen, guard)] = True
        if executed:
            filled += stores_listing_w[chosen][:, weeks].sum() * share
        items += [{"event_idx": eid, "item_idx": int(i)} for i in chosen]

    ev = pd.DataFrame(events)
    # recorded calendar errors (event level)
    ev["recorded"] = ~(ev["executed"] & (rng.random(len(ev)) < cfg.unrecorded_share))
    shift = np.where(rng.random(len(ev)) < cfg.timing_error_share, rng.choice([-1, 1], len(ev)), 0)
    ev["rec_start_col"] = np.clip(ev["start_col"] + shift, 0, W - ev["n_weeks"])
    ev["timing_error_weeks"] = ev["rec_start_col"] - ev["start_col"]
    ev["rec_depth"] = np.where(rng.random(len(ev)) < cfg.missing_depth_share, np.nan, ev["depth"])
    return ev, pd.DataFrame(items)


def expand_to_stores(ev: pd.DataFrame, items: pd.DataFrame, series_item: np.ndarray, series_store: np.ndarray,
                     series_region: np.ndarray, listed_w: np.ndarray, cfg: PromoSimConfig,
                     rng: np.random.Generator) -> pd.DataFrame:
    """One row per (event, product-store) in the event's scope where the product is listed for the whole event."""
    by_item = pd.DataFrame({"row": np.arange(len(series_item)), "item_idx": series_item,
                            "store_id": series_store, "region_id": series_region})
    r = items.merge(ev[["event_idx", "scope", "scope_value", "start_col", "n_weeks", "executed"]], on="event_idx") \
             .merge(by_item, on="item_idx")
    in_scope = (r["scope"] == "chain") | ((r["scope"] == "region") & (r["region_id"] == r["scope_value"])) \
        | ((r["scope"] == "store") & (r["store_id"] == r["scope_value"]))
    r = r[in_scope].reset_index(drop=True)
    listed_all = np.array([listed_w[s, a:a + n].all() for s, a, n in zip(r["row"], r["start_col"], r["n_weeks"])])
    r = r[listed_all].reset_index(drop=True)
    r["store_executed"] = r["executed"] & (rng.random(len(r)) >= cfg.store_noncompliance_share)
    return r


def true_multiplier(ev: pd.DataFrame, rows: pd.DataFrame, series_item: np.ndarray, series_cat: np.ndarray,
                    series_store: np.ndarray, series_dept: np.ndarray, listed_w: np.ndarray, cfg: PromoSimConfig,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    S, W = listed_w.shape
    n_items = int(series_item.max()) + 1
    prod_effect = rng.normal(0, cfg.product_effect_sd, n_items)                     # same product, every store
    responder = np.where(rng.random(n_items) < cfg.non_responder_share, 0.1, 1.0)
    store_effect = rng.normal(0, cfg.store_effect_sd, S)
    cat_scale = np.array([cfg.category_scale[c] for c in series_cat])
    mech_lift = ev.set_index("event_idx")["mechanic"].map(cfg.mechanic_lift)
    e = ev.set_index("event_idx")

    run = rows[rows["store_executed"]].reset_index(drop=True)
    s = run["row"].to_numpy()
    eid = run["event_idx"].to_numpy()
    base = mech_lift.loc[eid].to_numpy() * cat_scale[s] * e.loc[eid, "depth_factor"].to_numpy() \
        * responder[series_item[s]]
    shared = prod_effect[series_item[s]] + store_effect[s] + e.loc[eid, "event_effect"].to_numpy()

    M = np.ones((S, W))
    true_event = np.full((S, W), -1, dtype=np.int32)
    lift_sum = np.zeros(len(run))
    n_weeks = run["n_weeks"].to_numpy()
    start = run["start_col"].to_numpy()
    for k in range(4):
        m = n_weeks > k
        noise = np.minimum(np.exp(shared[m] + rng.normal(0, cfg.weekly_noise_sd, m.sum())), cfg.lift_noise_cap)
        lift = base[m] * noise * cfg.week_decay[k]
        M[s[m], start[m] + k] = np.minimum(1.0 + lift, cfg.max_multiplier)
        true_event[s[m], start[m] + k] = eid[m]
        lift_sum[m] += lift
    # post-promotion dip: customers stocked up
    after = start + n_weeks
    ok = after < W
    ok[ok] = true_event[s[ok], after[ok]] < 0
    dip_share = rng.uniform(*cfg.post_promo_dip, len(run)) * np.where(series_cat[s] == "HOBBIES", 0.5, 1.0)
    factor = np.maximum(0.6, 1.0 - dip_share * lift_sum / n_weeks)
    M[s[ok], after[ok]] *= factor[ok]
    # cannibalisation: non-promoted products lose a little when many neighbours in the store-dept are promoted
    promoted = true_event >= 0
    key = pd.Series(series_store).astype(str) + "|" + pd.Series(series_dept).astype(str)
    for _, idx in key.groupby(key).indices.items():
        frac = promoted[idx].sum(0) / np.maximum(listed_w[idx].sum(0), 1)
        loss = np.minimum(cfg.cannibal_max, 0.3 * frac)
        f = 1.0 - loss[None, :] * rng.uniform(0.5, 1.5, (len(idx), W))
        M[idx] = np.where(promoted[idx], M[idx], M[idx] * f)
    return M, true_event


def recorded_calendar(ev: pd.DataFrame, rows: pd.DataFrame, listed_w: np.ndarray) -> np.ndarray:
    """(S, W) event index as the planner's calendar shows it (cancelled events included, unrecorded ones missing)."""
    S, W = listed_w.shape
    rec = np.full((S, W), -1, dtype=np.int32)
    e = ev.set_index("event_idx")
    r = rows[e.loc[rows["event_idx"], "recorded"].to_numpy()]
    s = r["row"].to_numpy()
    eid = r["event_idx"].to_numpy()
    st = e.loc[eid, "rec_start_col"].to_numpy()
    nw = e.loc[eid, "n_weeks"].to_numpy()
    for k in range(4):
        m = nw > k
        cols = st[m] + k
        keep = listed_w[s[m], cols]
        rec[s[m][keep], cols[keep]] = eid[m][keep]
    return rec


def apply_to_daily(real_daily: np.ndarray, listed: np.ndarray, M_daily: np.ndarray, rate_daily: np.ndarray,
                   seed: int) -> np.ndarray:
    """True daily demand = real M5 sales adjusted by the weekly multiplier.

    - multiplier > 1: add Poisson extra units on top of the real sales, sized by the
      product's recent selling rate, so even slow sellers respond to a promotion;
    - multiplier < 1 (post-promo dip, cannibalisation): remove units by binomial thinning.
    Both keep integer, noisy, realistic counts.
    """
    rng = np.random.default_rng(seed)
    up = np.clip(M_daily - 1.0, 0, None)
    extra = rng.poisson(up * rate_daily)
    thinned = rng.binomial(real_daily, np.clip(M_daily, 0, 1))
    out = np.where(M_daily >= 1.0, real_daily + extra, thinned)
    return (out * listed).astype(np.int32)
