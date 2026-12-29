"""In-memory access to the latest batch forecast table (about 350,000 rows, ~25 MB in memory).

Loaded lean so the API fits a 512 MB free-tier host: only the columns the API serves, ids as
categoricals (each distinct id stored once), measures as float32, and the loader's temporary
buffers handed back to the operating system before serving starts.
"""
from __future__ import annotations

import ctypes
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd


class NotFound(LookupError):
    """The requested store, product or week has no forecast."""


COLUMNS = ["sku_id", "store_id", "dept_id", "category_id", "origin_week", "target_week", "week_start", "horizon",
           "promo_mechanic", "promo_depth", "forecast", "lo80", "hi80", "lo90", "hi90", "recommended_order",
           "current_rule", "actual_units"]
IDS = ("sku_id", "store_id", "dept_id", "category_id", "promo_mechanic")
MEASURES = ("promo_depth", "forecast", "lo80", "hi80", "lo90", "hi90", "current_rule", "actual_units")


def _release_memory() -> None:
    gc.collect()
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    try:                                      # glibc: return freed heap pages to the OS (Linux only)
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def records(df: pd.DataFrame, cols: list[str], digits: int = 2) -> list[dict]:
    """Rows as JSON-ready dicts: categoricals as str, missing values as None, floats rounded."""
    out = df[cols].astype({c: object for c in cols if isinstance(df[c].dtype, pd.CategoricalDtype)})
    out = out.astype(object).where(out.notna(), None)
    rows = out.to_dict(orient="records")
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (float, np.floating)):
                r[k] = round(float(v), digits)
            elif isinstance(v, np.integer):
                r[k] = int(v)
    return rows


class ForecastStore:
    def __init__(self, df: pd.DataFrame, run: dict):
        df = df[[c for c in COLUMNS if c in df.columns]]
        df = df.assign(**{c: df[c].astype(str).astype("category") for c in IDS if c != "promo_mechanic"},
                       promo_mechanic=df["promo_mechanic"].astype("category"),
                       promo_depth=df["promo_depth"].fillna(0.0),               # no promotion = no discount
                       week_start=pd.to_datetime(df["week_start"]).dt.strftime("%Y-%m-%d").astype("category"),
                       **{c: df[c].astype("int32") for c in ("origin_week", "target_week", "horizon", "recommended_order")})
        df = df.astype({c: "float32" for c in MEASURES})
        self.df = df.sort_values(["store_id", "sku_id", "target_week"]).reset_index(drop=True)
        del df
        self.run = run
        self.stores = sorted(str(x) for x in self.df["store_id"].unique())
        self.weeks = sorted(int(x) for x in self.df["target_week"].unique())
        self._by_series = self.df.groupby(["store_id", "sku_id"], observed=True).indices
        self.categories = sorted(str(x) for x in self.df["category_id"].unique())
        self.departments = sorted(str(x) for x in self.df["dept_id"].unique())
        _release_memory()

    @classmethod
    def latest(cls, folder: Path) -> "ForecastStore":
        runs = sorted(folder.glob("run_*.json"))
        if not runs:
            raise FileNotFoundError(f"no forecast run in {folder}; run scripts/forecast_batch.py first")
        run = json.loads(runs[-1].read_text())
        return cls(pd.read_parquet(folder / run["file"], columns=COLUMNS), run)

    def series(self, store_id: str, sku_id: str) -> pd.DataFrame:
        idx = self._by_series.get((store_id, sku_id))
        if idx is None:
            raise NotFound(f"no forecast for {sku_id} at {store_id}")
        return self.df.iloc[idx]

    def filter(self, store_id=None, week=None, category_id=None, dept_id=None, sku_contains=None) -> pd.DataFrame:
        m = np.ones(len(self.df), bool)
        if store_id:
            if store_id not in self.stores:
                raise NotFound(f"unknown store {store_id}; stores are {', '.join(self.stores)}")
            m &= (self.df["store_id"] == store_id).to_numpy()
        if week is not None:
            if week not in self.weeks:
                raise NotFound(f"week {week} is not forecast; weeks are {self.weeks[0]}..{self.weeks[-1]}")
            m &= (self.df["target_week"] == week).to_numpy()
        if category_id:
            m &= (self.df["category_id"] == category_id).to_numpy()
        if dept_id:
            m &= (self.df["dept_id"] == dept_id).to_numpy()
        if sku_contains:
            cats = self.df["sku_id"].cat.categories
            hit = cats[cats.str.contains(sku_contains.upper(), regex=False)]
            m &= self.df["sku_id"].isin(hit).to_numpy()
        return self.df[m]

    def aggregate(self, df: pd.DataFrame) -> list[dict]:
        """Weekly totals. Ranges are NOT summed: quantiles do not add up, so only point values are."""
        g = df.groupby("target_week", observed=True).agg(week_start=("week_start", "first"), forecast=("forecast", "sum"),
                                          current_rule=("current_rule", "sum"),
                                          recommended_order=("recommended_order", "sum"),
                                          actual_units=("actual_units", lambda x: x.sum(min_count=len(x))),
                                          promo_rows=("promo_mechanic", lambda x: int(x.notna().sum())),
                                          rows=("forecast", "size")).reset_index()
        g["week_start"] = g["week_start"].astype(str)
        return json.loads(g.astype({c: "float64" for c in ("forecast", "current_rule", "actual_units")}).round(1).to_json(orient="records"))

    def kpis(self, df: pd.DataFrame, max_horizon: int) -> dict:
        """Forecast-quality KPIs on rows whose actual sales are known (KPI doc #1, 2, 3, 5, 7)."""
        d = df[(df["horizon"] <= max_horizon) & df["actual_units"].notna()]
        if d.empty:
            return {"rows_scored": 0, "note": "no actual sales known yet for these weeks"}
        y, f, r = (d[c].to_numpy(float) for c in ("actual_units", "forecast", "current_rule"))
        promo = d["promo_mechanic"].notna().to_numpy()

        def bias(a, b):
            return None if b.sum() == 0 else round(float((a.sum() - b.sum()) / b.sum()), 4)

        err, err_rule = np.abs(y - f).sum(), np.abs(y - r).sum()
        return {
            "rows_scored": int(len(d)), "max_horizon_weeks": max_horizon,
            "forecast_accuracy": round(float(1 - err / y.sum()), 4),
            "current_rule_accuracy": round(float(1 - err_rule / y.sum()), 4),
            "improvement_over_current_rule": round(float(1 - err / err_rule), 4) if err_rule else None,
            "bias": bias(f, y), "bias_promo_weeks": bias(f[promo], y[promo]) if promo.any() else None,
            "coverage_80": round(float(((y >= d["lo80"]) & (y <= d["hi80"])).mean()), 4),
            "coverage_90": round(float(((y >= d["lo90"]) & (y <= d["hi90"])).mean()), 4),
        }
