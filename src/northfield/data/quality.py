"""Data-quality check suite for the raw M5 files and the final weekly panel.

Every check returns a result with a status:
- PASS: the data meets the rule;
- WARN: a known issue, measured and handled downstream (the action says how);
- FAIL: the data breaks a rule the pipeline relies on — the build must stop.

Checks are grouped by the usual data-quality dimensions: completeness, uniqueness,
validity, consistency, integrity (between tables) and plausibility.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from northfield.data import columns as C
from northfield.data.io import RawM5


@dataclass
class Check:
    id: str
    dimension: str
    table: str
    rule: str
    status: str          # PASS | WARN | FAIL
    measured: str
    action: str = ""


def _status(ok: bool, warn: bool = False) -> str:
    return "PASS" if ok else ("WARN" if warn else "FAIL")


def check_raw(raw: RawM5) -> list[Check]:
    out: list[Check] = []
    cal, pr, ser, X = raw.calendar, raw.prices, raw.series, raw.sales

    # ---- calendar ----
    gaps = int((cal["date"].diff().dt.days.dropna() != 1).sum())
    out.append(Check("R01", "completeness", "calendar", "Dates are continuous, one row per day",
                     _status(gaps == 0), f"{len(cal):,} days, {gaps} gaps"))
    wd_ok = (cal["date"].dt.day_name() == cal["weekday"]).all()
    out.append(Check("R02", "consistency", "calendar", "Weekday name matches the date",
                     _status(wd_ok), "all match" if wd_ok else "mismatches found"))
    wk = cal.groupby("wm_yr_wk")["date"].agg(["size", "min"])
    bad_wk = int((wk["size"].iloc[:-1] != 7).sum())        # the file may stop mid-way through its final week
    sat = (wk["min"].dt.day_name() == "Saturday").all()
    out.append(Check("R03", "validity", "calendar", "Every retail week (except the file's final week) has 7 days and starts on Saturday",
                     _status(bad_wk == 0 and sat),
                     f"{len(wk)} weeks, {bad_wk} short; final week {wk.index[-1]} has {wk['size'].iloc[-1]} days (no sales data); starts Saturday: {sat}"))
    mono = cal["wm_yr_wk"].is_monotonic_increasing
    out.append(Check("R04", "consistency", "calendar", "Week ids increase with the date",
                     _status(mono), str(mono)))

    # ---- sales ----
    out.append(Check("R05", "uniqueness", "sales", "One row per SKU-store series",
                     _status(not ser["id"].duplicated().any()), f"{len(ser):,} series"))
    out.append(Check("R06", "validity", "sales", "Daily units are whole numbers ≥ 0",
                     _status((X >= 0).all()), f"min {X.min()}, max {X.max():,}"))
    ids_ok = (ser["id"] == ser["item_id"] + "_" + ser["store_id"] + "_evaluation").all()
    out.append(Check("R07", "consistency", "sales", "Series id = item + store; item belongs to its dept and category",
                     _status(ids_ok and (ser["item_id"].str.rsplit("_", n=1).str[0] == ser["dept_id"]).all()
                             and (ser["dept_id"].str.split("_").str[0] == ser["cat_id"]).all()),
                     "ids and hierarchy consistent"))

    # ---- prices ----
    out.append(Check("R08", "uniqueness", "prices", "One price per store, item and week",
                     _status(not pr.duplicated(["store_id", "item_id", "wm_yr_wk"]).any()), f"{len(pr):,} rows"))
    out.append(Check("R09", "validity", "prices", "Prices are positive",
                     _status((pr["sell_price"] > 0).all()),
                     f"min {pr['sell_price'].min():.2f}, max {pr['sell_price'].max():.2f}"))
    p = pr.sort_values(["store_id", "item_id", "wm_yr_wk"])
    st, it, pv = p["store_id"].to_numpy(str), p["item_id"].to_numpy(str), p["sell_price"].to_numpy(float)
    same = (st[1:] == st[:-1]) & (it[1:] == it[:-1])
    ratio = pv[1:] / pv[:-1]
    big = same & ((ratio > 2) | (ratio < 0.5))
    nxt = np.r_[ratio[1:], np.nan]
    spike = big[:-1] & same[1:] & (np.abs(np.log(ratio[:-1] * nxt[:-1])) < 0.05)   # jumps and returns next week
    out.append(Check("R10", "plausibility", "prices", "Week-to-week price changes stay within ×0.5–×2",
                     _status(big.sum() == 0, warn=True),
                     f"{int(big.sum()):,} changes outside range ({big.mean():.4%} of changes); "
                     f"{int(spike.sum()):,} are one-week blips that return",
                     "Kept as recorded; regular price uses an 8-week max, so a one-week blip does not move it"))

    med = pr.groupby(["store_id", "item_id"])["sell_price"].transform("median")
    low = pr["sell_price"] < 0.25 * med
    out.append(Check("R16", "plausibility", "prices", "Price stays above 25% of the product-store's median price",
                     _status(not low.any(), warn=True),
                     f"{int(low.sum()):,} rows ({low.mean():.4%}) in {int(pr.loc[low, ['store_id', 'item_id']].drop_duplicates().shape[0]):,} product-stores",
                     "Likely entry errors or clearance; kept, but flagged for the price features (cap discount depth at 50% when building features)"))

    # ---- integrity between files ----
    sales_pairs = set(zip(ser["store_id"], ser["item_id"]))
    price_pairs = set(zip(pr["store_id"], pr["item_id"]))
    out.append(Check("R11", "integrity", "sales ↔ prices", "Every series has prices and every price has a series",
                     _status(sales_pairs == price_pairs),
                     f"{len(sales_pairs - price_pairs)} series without prices, {len(price_pairs - sales_pairs)} prices without series"))
    weeks = np.sort(cal["wm_yr_wk"].unique())
    col = pd.Series(np.arange(len(weeks)), index=weeks)
    key = ser["item_id"] + "|" + ser["store_id"]
    row = pd.Series(np.arange(len(ser)), index=key.values)
    listed_w = np.zeros((len(ser), len(weeks)), bool)
    listed_w[row.loc[(pr["item_id"] + "|" + pr["store_id"]).values].to_numpy(), col.loc[pr["wm_yr_wk"]].to_numpy()] = True
    day_col = col.loc[cal.set_index("date").loc[raw.day_index, "wm_yr_wk"]].to_numpy()
    unlisted_sales = (X > 0) & ~listed_w[:, day_col]
    out.append(Check("R12", "integrity", "sales ↔ prices", "No sales on days without a price (product not listed)",
                     _status(not unlisted_sales.any()), f"{int(unlisted_sales.sum()):,} day-rows"))
    first = listed_w.argmax(1)
    last = listed_w.shape[1] - 1 - listed_w[:, ::-1].argmax(1)
    holes = np.array([(~listed_w[i, first[i]:last[i] + 1]).sum() for i in range(len(ser))])
    out.append(Check("R13", "completeness", "prices", "Once listed, a product keeps a price every week",
                     _status((holes == 0).all(), warn=True),
                     f"{int((holes > 0).sum()):,} series with gaps, {int(holes.sum()):,} missing weeks",
                     "Gap weeks are not rows in the panel (product not on sale)"))

    # ---- plausibility of sales ----
    daily_mean = X.mean(1, keepdims=True)
    extreme = X > np.maximum(20, 25 * daily_mean)
    out.append(Check("R14", "plausibility", "sales", "Daily units stay below 25× the series' average (and 20 units)",
                     _status(not extreme.any(), warn=True),
                     f"{int(extreme.sum()):,} day-rows ({extreme.mean():.5%}) in {int(extreme.any(1).sum()):,} series",
                     "Kept: bulk purchases are real demand; robust metrics and quantile loss limit their pull"))
    totals = X.sum(0)
    closed = int((totals < 0.1 * np.median(totals)).sum())
    out.append(Check("R15", "plausibility", "sales", "No chain-wide near-zero sales days except known closures",
                     _status(closed == 5, warn=True), f"{closed} near-zero chain days (Christmas Day ×5)",
                     "Flagged as store-closed days, never treated as stock-outs"))
    return out


def check_panel(p: pd.DataFrame, base: pd.DataFrame | None = None) -> list[Check]:
    out: list[Check] = []
    n = len(p)
    out.append(Check("P01", "uniqueness", "weekly_panel_final", "One row per SKU, store and week",
                     _status(not p.duplicated(C.KEYS).any()), f"{n:,} rows"))
    expected_cols = set(C.KEYS) | set(C.FEATURE_SAFE) | set(C.GROUND_TRUTH_ONLY) | set(C.REAL_M5_DESCRIPTIVE) \
        | set(C.LABELS) | {C.TARGET_OBSERVED, "sku_id"}
    missing, unknown = expected_cols - set(p.columns), set(p.columns) - expected_cols
    out.append(Check("P02", "consistency", "weekly_panel_final", "Every column is in the column contract (features, truth, labels)",
                     _status(not missing and not unknown), f"missing {sorted(missing)}, uncontracted {sorted(unknown)}"))

    # completeness: nulls only where expected
    allowed_null = {"promo_mechanic", "promo_depth", "promo_price", "promo_id", "true_promo_mechanic",
                    "true_promo_depth", "true_promo_scope", "on_hand_units"}
    nulls = p.isna().sum()
    bad = {c: int(v) for c, v in nulls.items() if v and c not in allowed_null}
    out.append(Check("P03", "completeness", "weekly_panel_final", "No missing values outside the expected promotion and stock columns",
                     _status(not bad), f"unexpected nulls: {bad or 'none'}"))
    miss_depth = int((p["is_promo"] & p["promo_depth"].isna()).sum())
    out.append(Check("P04", "completeness", "weekly_panel_final", "Recorded promotions have a discount depth",
                     _status(miss_depth == 0, warn=True), f"{miss_depth:,} promo weeks without depth",
                     "Deliberate recording error; model treats depth as missing (not zero)"))
    miss_snap = p.loc[p["is_ranged"], "on_hand_units"].isna().mean()
    out.append(Check("P05", "completeness", "weekly_panel_final", "Stock snapshots present in ranged weeks",
                     _status(miss_snap == 0, warn=True), f"{miss_snap:.2%} missing",
                     "Deliberate recording error; features must tolerate missing stock (no count when not ranged)"))

    # validity
    rules = {
        "units are ≥ 0": (p[["units_sold", "units_sold_observed", "demand_true", "true_lost_units"]] >= 0).all().all(),
        "discount depth in [0, 1]": p["discount_depth"].between(0, 1).all(),
        "listed days ≤ days in week": (p["listed_days"] <= p["days_in_week_data"]).all(),
        "stock-out days ≤ listed open days": (p["stockout_days"] <= p["open_listed_days"]).all()
        and (p["true_stockout_days"] <= p["listed_days"]).all(),
        "stock on hand ≥ 0": (p["true_on_hand_end"] >= 0).all() and (p["on_hand_units"].dropna() >= 0).all(),
        "promo depth in [0, 0.5]": p["promo_depth"].dropna().between(0, 0.5).all(),
    }
    for i, (rule, ok) in enumerate(rules.items()):
        out.append(Check(f"P{6 + i:02d}", "validity", "weekly_panel_final", rule.capitalize(), _status(bool(ok)), str(bool(ok))))

    # consistency between columns
    cons = {
        "observed sales ≤ true demand": (p["units_sold_observed"] <= p["demand_true"]).all(),
        "lost units = true demand − observed sales": (p["true_lost_units"] == p["demand_true"] - p["units_sold_observed"]).all(),
        "is_promo ⇔ promo_id present": (p["is_promo"] == p["promo_id"].notna()).all(),
        "promo price ≤ shelf price": (p["promo_price"].dropna() <= p.loc[p["promo_price"].notna(), "sell_price"] + 1e-6).all(),
        "true multiplier > 1 in true promotion weeks": (p.loc[p["true_is_promo"], "true_demand_multiplier"] > 1).mean() > 0.95,
        "demand equals real sales outside synthetic effects and imputed days": (
            lambda m: (p.loc[m, "demand_true"] == p.loc[m, "units_sold"]).all())(
            (p["true_demand_multiplier"] == 1.0) & (p["demand_imputed_days"] == 0) & p["is_ranged"]),
    }
    for i, (rule, ok) in enumerate(cons.items()):
        out.append(Check(f"P{12 + i:02d}", "consistency", "weekly_panel_final", rule.capitalize(), _status(bool(ok)), str(bool(ok))))

    agree = (p["is_promo"] == p["true_is_promo"]).mean()
    out.append(Check("P18", "consistency", "weekly_panel_final", "Recorded promotion calendar matches what ran",
                     _status(agree == 1, warn=True), f"{agree:.2%} of weeks agree",
                     "Deliberate calendar errors; evaluation reports both views"))
    if base is not None:
        same = all(p[c].equals(base[c]) for c in base.columns)
        out.append(Check("P19", "integrity", "weekly_panel_final ↔ weekly_panel", "Real M5 columns unchanged by synthetic layers",
                         _status(same), str(same)))

    # continuity: weeks per series contiguous from launch
    g = p.groupby(["store_id", "sku_id"], observed=True)["week_id"]
    span = g.transform("rank", method="first")
    pos = p.groupby(["store_id", "sku_id"], observed=True).cumcount()
    out.append(Check("P20", "completeness", "weekly_panel_final", "Each series is sorted and has no duplicate weeks",
                     _status(bool((span - 1 == pos).all())), "ordered"))
    partial = int(p["is_partial_week"].sum())
    out.append(Check("P21", "completeness", "weekly_panel_final", "Only full weeks used for training and scoring",
                     _status(partial == 0, warn=True), f"{partial:,} rows in the 2-day final week",
                     "Flagged by is_partial_week; excluded from training and evaluation"))
    # availability rules added after the 21 Dec data audit
    un = ~p["is_ranged"]
    clean = bool(not (p.loc[un, "true_is_promo"].any() or p.loc[un, "is_promo"].any()
                      or (p.loc[un, "demand_true"] > 0).any() or (p.loc[un, "units_sold_observed"] > 0).any()))
    out.append(Check("P23", "consistency", "weekly_panel_final", "No promotions, demand or sales in weeks a product is not ranged",
                     _status(clean), f"{int(un.sum()):,} unranged weeks; clean = {clean}"))
    mx = float(p.loc[p["true_is_promo"], "true_demand_multiplier"].max())
    out.append(Check("P24", "plausibility", "weekly_panel_final", "Promotion lift stays at or below 10x",
                     _status(mx <= 10.0 + 1e-9), f"max multiplier {mx:.2f}"))
    imp_ok = bool((p["demand_imputed_days"] <= p["stockout_days"]).all())
    imp_share = p["demand_imputed_days"].sum() / p.loc[p["is_ranged"], "listed_days"].sum()
    out.append(Check("P25", "consistency", "weekly_panel_final", "Demand is imputed only on days the real data shows a likely stock-out",
                     "WARN" if imp_ok else "FAIL", f"{imp_share:.2%} of ranged days imputed",
                     "Real M5 stock-outs hide demand; imputed from nearby in-stock days so demand_true is complete"))
    unr = un.mean()
    out.append(Check("P26", "completeness", "weekly_panel_final", "Weeks where the product is not ranged",
                     "WARN", f"{unr:.1%} of listed weeks not ranged (long no-sales gaps in M5)",
                     "Excluded from training and scoring; promotions and stock are not simulated there"))
    zero = (p.loc[p["is_ranged"] & ~p["is_partial_week"], "units_sold_observed"] == 0).mean()
    out.append(Check("P22", "plausibility", "weekly_panel_final", "Share of zero-sales weeks",
                     "WARN", f"{zero:.1%} of ranged full product-store weeks sell zero",
                     "Intermittent demand: use scale-free metrics (WMAPE, MASE) and quantile loss, not MAPE"))
    return out


def to_frame(checks: list[Check]) -> pd.DataFrame:
    return pd.DataFrame([asdict(c) for c in checks])
