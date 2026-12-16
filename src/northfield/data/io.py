"""Load the raw M5 files with explicit dtypes and basic contract checks.

The checks fail loudly if a file does not look like what the rest of the
pipeline assumes (wrong columns, duplicated keys, days missing from the calendar).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


@dataclass
class RawM5:
    calendar: pd.DataFrame          # one row per date
    prices: pd.DataFrame            # store_id, item_id, wm_yr_wk, sell_price
    series: pd.DataFrame            # one row per SKU-store with hierarchy ids
    sales: np.ndarray               # (n_series, n_days) int32 daily units
    day_index: pd.DatetimeIndex     # date of each sales column


def load_raw(raw_dir: Path) -> RawM5:
    cal = pd.read_csv(raw_dir / "calendar.csv", parse_dates=["date"])
    _expect_columns(cal, ["date", "wm_yr_wk", "weekday", "d", "event_name_1", "snap_CA"], "calendar.csv")
    if cal["date"].duplicated().any():
        raise ValueError("calendar.csv has duplicated dates")

    prices = pd.read_csv(
        raw_dir / "sell_prices.csv",
        dtype={"store_id": "string", "item_id": "string", "wm_yr_wk": "int32", "sell_price": "float32"},
    )
    if prices.duplicated(["store_id", "item_id", "wm_yr_wk"]).any():
        raise ValueError("sell_prices.csv has duplicated (store, item, week) keys")
    if (prices["sell_price"] <= 0).any():
        raise ValueError("sell_prices.csv has non-positive prices")

    wide = pd.read_csv(raw_dir / "sales_train_evaluation.csv")
    _expect_columns(wide, ID_COLS, "sales_train_evaluation.csv")
    day_cols = [c for c in wide.columns if c.startswith("d_")]
    missing = set(day_cols) - set(cal["d"])
    if missing:
        raise ValueError(f"{len(missing)} sales days are not in calendar.csv")
    sales = wide[day_cols].to_numpy(dtype=np.int32)
    if (sales < 0).any():
        raise ValueError("negative unit sales found")
    series = wide[ID_COLS].copy()
    day_index = pd.DatetimeIndex(cal.set_index("d").loc[day_cols, "date"].values)
    return RawM5(calendar=cal, prices=prices, series=series, sales=sales, day_index=day_index)


def _expect_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns {missing}")
