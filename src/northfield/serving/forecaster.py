"""Forecasts from a model bundle: the weekly batch table and live what-if promotion scenarios.

The same code path serves both, and it is the training code path: features come from
`feature_matrix` (the function the model was trained on), predictions are multiplied back by each
product's own level (relative target), and ranges are widened or narrowed by the conformal factors
fitted on the validation folds. A forecast row therefore means exactly what the test scored.

Columns of a forecast row
    forecast            expected units (the mean model)
    q10 ... q95         raw quantile models (kept for audit)
    lo80, hi80          calibrated 80% range;  lo90, hi90 the 90% range
    recommended_order   top of the 80% range (90th percentile), rounded up to whole units: the order
                        level that the cost study found 22% cheaper than the best-buffered baseline
    current_rule        the planner's rule the model is compared with (13-week in-stock mean x lift)
    actual_units        recorded sales, when the week is already in the data (for forecast vs actual)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from northfield.evaluation.baselines import baseline_frame
from northfield.evaluation.folds import Fold
from northfield.evaluation.inputs import subset_series
from northfield.features.build import MAX_DEPTH, MECHANICS, Wide
from northfield.models import intervals as iv
from northfield.models.lgbm import feature_matrix
from northfield.serving.bundle import QUANTILES, ModelBundle

HORIZON = 12
PRICE_MECHANICS = {"TPR", "feature", "feature_display", "multibuy"}


class ForecastError(ValueError):
    """A request that cannot be forecast (unknown product, week outside the horizon, ...)."""


def _predict(bundle: ModelBundle, w: Wide, hist: dict, origin: int) -> pd.DataFrame:
    m = bundle.manifest
    X, _, keys, feats, _ = feature_matrix(w, hist, [origin], relative=m["relative_target"])
    if feats != m["features"]:
        raise ForecastError("feature code and model bundle disagree; rebuild the bundle")
    mult = keys["scale"].to_numpy() if m["relative_target"] else 1.0
    out = keys[["series_idx", "target_week", "horizon", "scale"]].rename(columns={"scale": "model_scale"})
    out["forecast"] = np.clip(bundle.mean.predict(X, num_iteration=m["num_boost_round"]) * mult, 0, None)
    for q in QUANTILES:
        out[q] = np.clip(bundle.quantiles[q].predict(X) * mult, 0, None)
    code = X[:, feats.index("promo_mechanic")]
    out["promo_mechanic"] = pd.Categorical.from_codes(np.where(np.isnan(code), -1, code).astype(int),
                                                      categories=MECHANICS)
    out["promo_depth"] = X[:, feats.index("promo_depth")]
    out["promo_recorded"] = X[:, feats.index("is_promo")] > 0
    return out


def _intervals(df: pd.DataFrame, calibration: dict) -> pd.DataFrame:
    df["horizon_band"] = pd.cut(df["horizon"], [0, 4, 8, 12], labels=["1-4", "5-8", "9-12"])
    df = iv.add_groups(df)
    for level, tag in ((0.8, "80"), (0.9, "90")):
        lo, hi = iv.apply(df, level, calibration[str(level)])
        df[f"lo{tag}"], df[f"hi{tag}"] = lo, hi
    # The two levels are calibrated separately, so on rare rows the 90% range can fall inside the
    # 80% one at an edge. A wider-confidence range must contain the narrower one: widen it to do so
    # and keep a count, which the batch run reports.
    crossed = (df["lo90"] > df["lo80"]) | (df["hi90"] < df["hi80"])
    df.attrs["nesting_fixed_rows"] = int(crossed.sum())
    df["lo90"] = np.minimum(df["lo90"], df["lo80"])
    df["hi90"] = np.maximum(df["hi90"], df["hi80"])
    df["recommended_order"] = np.ceil(df["hi80"] - 1e-9).astype(int)
    return df


def _label(df: pd.DataFrame, w: Wide, origin: int) -> pd.DataFrame:
    s = w.series.iloc[df["series_idx"].to_numpy()].reset_index(drop=True)
    for c in ("sku_id", "store_id", "dept_id", "category_id"):
        df[c] = s[c].to_numpy()
    df["origin_week"] = int(w.weeks[origin])
    starts = pd.to_datetime(w.week_meta["week_start"])
    df["week_start"] = starts.reindex(df["target_week"].to_numpy()).to_numpy()
    t = np.searchsorted(w.weeks, df["target_week"].to_numpy())
    df["actual_units"] = w.y[df["series_idx"].to_numpy(), t]
    return df


ORDER = ["sku_id", "store_id", "dept_id", "category_id", "origin_week", "target_week", "week_start", "horizon",
         "promo_mechanic", "promo_depth", "forecast", "lo80", "hi80", "lo90", "hi90", "recommended_order",
         "current_rule", "actual_units", "q05", "q10", "q90", "q95", "model_scale", "size_band", "series_idx"]


def forecast_all(bundle: ModelBundle, w: Wide, hist: dict, origin: int, demand_true=None, true_promo=None) -> pd.DataFrame:
    """The weekly batch: every listed product-store x the next 12 weeks after `origin`."""
    if origin + 1 >= len(w.weeks):
        raise ForecastError("no week after the origin is in the data (the forecast calendar ends there)")
    df = _intervals(_predict(bundle, w, hist, origin), bundle.calibration)
    fixed = df.attrs.get("nesting_fixed_rows", 0)
    shape = w.y.shape
    base = baseline_frame(w, hist, Fold("serve", origin, HORIZON),
                          demand_true if demand_true is not None else np.full(shape, np.nan, np.float32),
                          true_promo if true_promo is not None else np.zeros(shape, bool))
    df = df.merge(base[["series_idx", "target_week", "promo_rule"]].rename(columns={"promo_rule": "current_rule"}),
                  on=["series_idx", "target_week"], how="left", validate="one_to_one")
    out = _label(df, w, origin)[ORDER]
    out.attrs["nesting_fixed_rows"] = fixed
    return out


@dataclass
class Scenario:
    sku_id: str
    store_id: str
    target_week: int
    mechanic: str | None          # None = no promotion that week
    depth: float = 0.0


class ScenarioEngine:
    """Re-scores one product-store with a changed promotion plan. Holds the panel in memory."""

    def __init__(self, bundle: ModelBundle, w: Wide, hist: dict, origin: int):
        # Pin each categorical column to the full chain's categories. build_features codes stores,
        # departments, categories and regions from the series it is given; for a one-series subset
        # that would renumber e.g. CA_3 as code 0. A pandas categorical keeps its categories when
        # sliced, so a subset gets exactly the codes the model was trained with.
        series = w.series.copy()
        for c in ("store_id", "dept_id", "category_id", "region_id"):
            series[c] = series[c].astype(pd.CategoricalDtype(sorted(series[c].astype(str).unique())))
        w = Wide(**{**w.__dict__, "series": series})
        self.bundle, self.w, self.hist, self.origin = bundle, w, hist, origin
        key = pd.MultiIndex.from_frame(w.series[["sku_id", "store_id"]].astype(str))
        self._index = pd.Series(np.arange(len(key)), index=key)

    def series_index(self, sku_id: str, store_id: str) -> int:
        try:
            return int(self._index.loc[(sku_id, store_id)])
        except KeyError:
            raise ForecastError(f"unknown product-store {sku_id} at {store_id}") from None

    def _one(self, ws: Wide, hs: dict) -> pd.DataFrame:
        df = _intervals(_predict(self.bundle, ws, hs, self.origin), self.bundle.calibration)
        return df.set_index("target_week")

    def run(self, sc: Scenario) -> dict:
        if sc.mechanic is not None and sc.mechanic not in MECHANICS:
            raise ForecastError(f"mechanic must be one of {MECHANICS} or none")
        if not 0.0 <= sc.depth <= MAX_DEPTH:
            raise ForecastError(f"depth must be between 0 and {MAX_DEPTH}")
        if sc.mechanic in PRICE_MECHANICS and sc.depth == 0:
            raise ForecastError(f"{sc.mechanic} is a price promotion: give a depth such as 0.2 (20% off)")
        s = self.series_index(sc.sku_id, sc.store_id)
        weeks = list(self.w.weeks)
        if sc.target_week not in weeks:
            raise ForecastError(f"week {sc.target_week} is not in the forecast calendar")
        t = weeks.index(sc.target_week)
        if not self.origin < t <= self.origin + HORIZON:
            raise ForecastError(f"week {sc.target_week} is outside the {HORIZON} weeks after the forecast origin")
        if not self.w.listed[s, t]:
            raise ForecastError(f"{sc.sku_id} is not ranged at {sc.store_id} in week {sc.target_week}")

        ws, hs = subset_series(self.w, self.hist, np.array([s]))
        planned = self._one(ws, hs)
        ws.promo_code = ws.promo_code.copy()
        ws.promo_depth = ws.promo_depth.copy()
        ws.promo_code[0, t] = -1 if sc.mechanic is None else MECHANICS.index(sc.mechanic)
        ws.promo_depth[0, t] = sc.depth if sc.mechanic else 0.0
        changed = self._one(ws, hs)

        def row(df, week):
            if week not in df.index:
                return None
            r = df.loc[week]
            return {"target_week": int(week), "promo_mechanic": None if pd.isna(r["promo_mechanic"]) else str(r["promo_mechanic"]),
                    "promo_depth": 0.0 if pd.isna(r["promo_depth"]) else round(float(r["promo_depth"]), 2), "forecast": round(float(r["forecast"]), 2),
                    "lo80": round(float(r["lo80"]), 2), "hi80": round(float(r["hi80"]), 2),
                    "recommended_order": int(r["recommended_order"])}

        out = {"sku_id": sc.sku_id, "store_id": sc.store_id, "origin_week": int(self.w.weeks[self.origin]),
               "model_version": self.bundle.version, "weeks": []}
        for week in [sc.target_week] + ([int(self.w.weeks[t + 1])] if t + 1 <= min(self.origin + HORIZON, len(weeks) - 1) else []):
            a, b = row(planned, week), row(changed, week)
            if a is None or b is None:
                continue
            uplift = (b["forecast"] / a["forecast"] - 1) if a["forecast"] > 0 else None
            out["weeks"].append({"target_week": week, "role": "scenario week" if week == sc.target_week else "week after",
                                 "as_planned": a, "with_scenario": b,
                                 "change_units": round(b["forecast"] - a["forecast"], 2),
                                 "change_pct": None if uplift is None else round(100 * uplift, 1),
                                 "order_change_units": b["recommended_order"] - a["recommended_order"]})
        return out
