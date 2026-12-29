"""Load everything a backtest needs from the final dataset, once.

Returns the wide matrices the features and baselines use, plus two evaluation-only matrices
(true demand and true promotion weeks) that never reach a model.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from northfield.features.build import Wide, history_matrices, to_wide

PANEL_COLUMNS = [
    "sku_id", "store_id", "dept_id", "category_id", "region_id", "week_id", "week_start", "is_partial_week",
    "listed_days", "units_sold_observed", "on_hand_units", "sell_price", "regular_price", "promo_mechanic",
    "is_promo", "promo_depth", "snap_days", "weeks_since_launch", "fiscal_week", "n_events", "event_names",
    "has_sporting_event", "has_cultural_event", "has_national_event", "has_religious_event",
    "chain_closed_days", "demand_true", "true_is_promo", "is_ranged"]


@dataclass
class BacktestInputs:
    w: Wide
    hist: dict
    demand_true: np.ndarray      # evaluation only
    true_promo: np.ndarray       # evaluation only
    panel: pd.DataFrame | None = None


def load_inputs(path: Path, keep_panel: bool = False) -> BacktestInputs:
    p = pd.read_parquet(path, columns=PANEL_COLUMNS)
    p = p[~p["is_partial_week"]].reset_index(drop=True)
    w = to_wide(p)
    key = pd.MultiIndex.from_frame(w.series[["sku_id", "store_id"]])
    r = key.get_indexer(pd.MultiIndex.from_arrays([p["sku_id"].astype(str), p["store_id"].astype(str)]))
    c = np.searchsorted(w.weeks, p["week_id"].to_numpy())
    demand_true = np.full(w.y.shape, np.nan, np.float32)
    demand_true[r, c] = p["demand_true"].to_numpy(np.float32)
    true_promo = np.zeros(w.y.shape, bool)
    true_promo[r, c] = p["true_is_promo"].to_numpy(bool)
    return BacktestInputs(w, history_matrices(w), demand_true, true_promo, p if keep_panel else None)


def subset_series(w: Wide, hist: dict, idx: np.ndarray) -> tuple[Wide, dict]:
    """The same wide data restricted to the series in `idx` (for fast experiments on a sample)."""
    S = w.y.shape[0]
    kw = {}
    for f in dataclasses.fields(w):
        v = getattr(w, f.name)
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == S:
            v = v[idx]
        elif f.name == "series":
            v = v.iloc[idx].reset_index(drop=True)
        kw[f.name] = v
    return type(w)(**kw), {k: m[idx] for k, m in hist.items()}


def sample_series(n_series: int, fraction: float, seed: int = 7) -> np.ndarray:
    """Fixed random sample of series indices (same seed = same sample in every experiment)."""
    if fraction >= 1:
        return np.arange(n_series)
    return np.sort(np.random.default_rng(seed).choice(n_series, int(n_series * fraction), replace=False))
