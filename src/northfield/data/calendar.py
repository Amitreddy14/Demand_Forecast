"""Calendar tables: calendar_day, calendar_week, calendar_event, benefit_day.

Retail weeks run Saturday to Friday and are identified by M5's `wm_yr_wk`
(e.g. 11101 = fiscal 2011, week 01).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EVENT_TYPES = ["Sporting", "Cultural", "National", "Religious"]
SNAP_STATES = ["CA", "TX", "WI"]


def build_calendar_event(cal: pd.DataFrame) -> pd.DataFrame:
    """Long table: one row per (date, event). M5 stores up to two events per day in wide columns."""
    parts = []
    for i in (1, 2):
        p = cal[["date", f"event_name_{i}", f"event_type_{i}"]].dropna()
        p.columns = ["date", "event_name", "event_type"]
        parts.append(p)
    return pd.concat(parts, ignore_index=True).sort_values(["date", "event_name"]).reset_index(drop=True)


def build_benefit_day(cal: pd.DataFrame) -> pd.DataFrame:
    """One row per (region, date) on which SNAP food-benefit purchases were allowed."""
    rows = []
    for st in SNAP_STATES:
        d = cal.loc[cal[f"snap_{st}"] == 1, ["date"]].copy()
        d["region_id"] = st
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    out["benefit_type"] = "SNAP"
    return out[["region_id", "date", "benefit_type"]].sort_values(["region_id", "date"]).reset_index(drop=True)


def build_calendar_day(cal: pd.DataFrame, sales_dates: pd.DatetimeIndex, chain_closed: pd.Series) -> pd.DataFrame:
    """One row per date. `chain_closed` marks dates on which every store was closed."""
    out = cal[["date", "wm_yr_wk", "weekday", "month", "year"]].rename(columns={"wm_yr_wk": "week_id"}).copy()
    out["has_sales_data"] = out["date"].isin(sales_dates)
    out["is_chain_closed"] = out["date"].map(chain_closed).fillna(False).astype(bool)
    return out


def build_calendar_week(cal_day: pd.DataFrame, events: pd.DataFrame, benefits: pd.DataFrame) -> pd.DataFrame:
    """One row per retail week with data-level calendar descriptors (no lags, no encodings)."""
    g = cal_day.groupby("week_id")
    wk = pd.DataFrame({
        "week_start": g["date"].min(),
        "n_calendar_days": g["date"].size(),
        "n_sales_days": g["has_sales_data"].sum(),
        "chain_closed_days": g["is_chain_closed"].sum(),
    })
    # wm_yr_wk = 1 | yy | ww  (e.g. 11101 -> fiscal 2011, week 01)
    wk["fiscal_year"] = 2000 + (wk.index // 100) % 100
    wk["fiscal_week"] = wk.index % 100
    wk["is_partial_week"] = (wk["n_sales_days"] > 0) & (wk["n_sales_days"] < 7)
    wk["is_future_week"] = wk["n_sales_days"] == 0  # prices exist, sales do not yet

    ev = events.merge(cal_day[["date", "week_id"]], on="date")
    wk["n_events"] = ev.groupby("week_id").size().reindex(wk.index).fillna(0).astype(int)
    wk["event_names"] = ev.groupby("week_id")["event_name"].agg("|".join).reindex(wk.index).fillna("")
    for t in EVENT_TYPES:
        wk[f"has_{t.lower()}_event"] = ev.loc[ev["event_type"] == t].groupby("week_id").size().reindex(wk.index).fillna(0).gt(0)
    wk = wk.reset_index()
    return wk


def build_snap_week(cal_day: pd.DataFrame, benefits: pd.DataFrame) -> pd.DataFrame:
    """SNAP days per (region, week) — used to join the benefit effect onto store-weeks."""
    b = benefits.merge(cal_day[["date", "week_id"]], on="date")
    out = b.groupby(["region_id", "week_id"]).size().rename("snap_days").reset_index()
    full = pd.MultiIndex.from_product([SNAP_STATES, cal_day["week_id"].unique()], names=["region_id", "week_id"])
    return out.set_index(["region_id", "week_id"]).reindex(full, fill_value=0).reset_index()


def weekday_weights(sales: np.ndarray, series_cat: np.ndarray, weekdays: np.ndarray) -> dict[str, dict[str, float]]:
    """Category-level weekday index (1.0 = average day). Used to weight expected sales across a zero run."""
    out = {}
    for cat in np.unique(series_cat):
        daily = sales[series_cat == cat].sum(0).astype(float)
        s = pd.Series(daily).groupby(weekdays).mean()
        out[cat] = (s / s.mean()).to_dict()
    return out
