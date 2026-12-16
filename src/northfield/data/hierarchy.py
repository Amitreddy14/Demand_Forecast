"""Product and location dimension tables."""
from __future__ import annotations

import pandas as pd


def build_product_tables(series: pd.DataFrame, prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """category, department and product. `launch_week_id` = first week the SKU has a price in any store."""
    items = series.drop_duplicates("item_id")
    category = items[["cat_id"]].drop_duplicates().rename(columns={"cat_id": "category_id"}).sort_values("category_id")
    department = (items[["dept_id", "cat_id"]].drop_duplicates()
                  .rename(columns={"cat_id": "category_id"}).sort_values("dept_id"))
    launch = prices.groupby("item_id")["wm_yr_wk"].min().rename("launch_week_id")
    product = (items[["item_id", "dept_id"]].rename(columns={"item_id": "sku_id"})
               .merge(launch, left_on="sku_id", right_index=True, how="left")
               .sort_values("sku_id"))
    if product["launch_week_id"].isna().any():
        raise ValueError("some SKUs never have a price")
    return category.reset_index(drop=True), department.reset_index(drop=True), product.reset_index(drop=True)


def build_location_tables(series: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """region and store. M5 has physical stores only, so channel is constant."""
    stores = series[["store_id", "state_id"]].drop_duplicates().rename(columns={"state_id": "region_id"})
    region = stores[["region_id"]].drop_duplicates().sort_values("region_id").reset_index(drop=True)
    store = stores.sort_values("store_id").reset_index(drop=True)
    store["channel"] = "store"
    return region, store
