"""The agent's tools: read-only views of the forecast table and the what-if engine.

Each tool takes plain arguments an LLM can fill reliably (store ids, product ids, "weeks ahead"
instead of internal week ids), validates them, and returns a small JSON-ready dict. Tools never
change anything: the agent can recommend an order, never place one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from northfield import kpi
from northfield.api.store import ForecastStore, NotFound, records

MECH = {"TPR": "price cut", "display": "in-store display", "feature": "flyer", "feature_display": "flyer + display",
        "multibuy": "multi-buy"}
ALIASES = {"price cut": "TPR", "tpr": "TPR", "discount": "TPR", "display": "display", "in-store display": "display",
           "flyer": "feature", "feature": "feature", "flyer + display": "feature_display", "flyer and display": "feature_display",
           "feature_display": "feature_display", "multi-buy": "multibuy", "multibuy": "multibuy", "none": None, "no promotion": None}


class ToolError(ValueError):
    """Bad arguments from the model; the message goes back to it so it can correct itself."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., dict]

    def schema(self) -> dict:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


def _store(store: ForecastStore, store_id: Any) -> str:
    s = str(store_id or "").strip().upper()
    if s not in store.stores:
        raise ToolError(f"unknown store '{store_id}'; stores are {', '.join(store.stores)}")
    return s


def _sku(sku_id: Any) -> str:
    s = str(sku_id or "").strip().upper()
    if not s:
        raise ToolError("give a product id such as FOODS_3_090 (use find_products to search)")
    return s


def _ahead(store: ForecastStore, weeks_ahead: Any) -> int:
    try:
        h = int(weeks_ahead)
    except (TypeError, ValueError):
        raise ToolError("weeks_ahead must be a whole number from 1 (next week) to 12") from None
    if not 1 <= h <= len(store.weeks):
        raise ToolError(f"weeks_ahead must be between 1 and {len(store.weeks)}")
    return h


def build_tools(store: ForecastStore, scenarios=None) -> dict[str, Tool]:
    weeks = store.weeks

    def find_products(store_id, query="", category_id=None, limit=8):
        s = _store(store, store_id)
        d = store.filter(store_id=s, category_id=(category_id or None), sku_contains=(str(query).strip() or None))
        if d.empty:
            return {"store_id": s, "matches": 0, "products": []}
        g = (d.groupby(["sku_id", "dept_id"], observed=True, as_index=False)
             .agg(next_12_weeks_units=("forecast", "sum")).sort_values("next_12_weeks_units", ascending=False))
        return {"store_id": s, "matches": int(len(g)),
                "products": records(g.head(max(1, min(int(limit), 20))), ["sku_id", "dept_id", "next_12_weeks_units"], 1)}

    def get_forecast(store_id, sku_id):
        s, k = _store(store, store_id), _sku(sku_id)
        try:
            d = store.series(s, k)
        except NotFound:
            raise ToolError(f"no forecast for {k} at {s}; check the id with find_products") from None
        rows = records(d, ["horizon", "week_start", "promo_mechanic", "promo_depth", "forecast", "lo80", "hi80",
                           "recommended_order", "actual_units"], 1)
        for r in rows:
            r["weeks_ahead"] = r.pop("horizon")
            r["promotion"] = MECH.get(r.pop("promo_mechanic") or "", None)
            if not r["promotion"]:
                r.pop("promo_depth")
        return {"store_id": s, "sku_id": k, "dept_id": str(d["dept_id"].iloc[0]), "weeks": rows,
                "note": "forecast = expected units; lo80-hi80 = 80% range; recommended_order = top of the 80% range"}

    def get_orders(store_id, weeks_ahead=1, category_id=None, top_n=10):
        s, h = _store(store, store_id), _ahead(store, weeks_ahead)
        d = store.filter(store_id=s, week=weeks[h - 1], category_id=(category_id or None))
        d = d.sort_values("recommended_order", ascending=False)
        n = max(1, min(int(top_n), 25))
        return {"store_id": s, "weeks_ahead": h, "week_start": str(d["week_start"].iloc[0]) if len(d) else None,
                "products": int(len(d)), "total_recommended_units": int(d["recommended_order"].sum()),
                "top": records(d.head(n), ["sku_id", "dept_id", "promo_mechanic", "forecast", "lo80", "hi80", "recommended_order"], 1)}

    def get_accuracy(store_id=None, category_id=None):
        s = _store(store, store_id) if store_id else None
        d = store.filter(store_id=s, category_id=(category_id or None))
        k = store.kpis(d, max_horizon=4)
        status = {"forecast_accuracy_status": kpi.accuracy(k.get("forecast_accuracy")),
                  "bias_status": kpi.bias(k.get("bias")),
                  "bias_promo_weeks_status": kpi.bias(k.get("bias_promo_weeks")),
                  "coverage_80_status": kpi.coverage80(k.get("coverage_80")),
                  "improvement_status": kpi.improvement(k.get("improvement_over_current_rule"))}
        pct = {f"{key}_pct": round(100 * v, 1) for key, v in k.items()
               if key not in ("rows_scored", "max_horizon_weeks") and isinstance(v, float)}
        return {"store_id": s or "all stores", "category_id": category_id or "all categories",
                "scored_on": "forecasts made 1-4 weeks ahead, weeks with known sales", "rows_scored": k.get("rows_scored"),
                **pct, **{key: v for key, v in status.items() if v}}

    def run_promotion_scenario(store_id, sku_id, weeks_ahead, promotion, discount_pct=0):
        if scenarios is None or getattr(scenarios, "state", None) != "ready":
            raise ToolError("the what-if engine is not available on this server right now")
        s, k, h = _store(store, store_id), _sku(sku_id), _ahead(store, weeks_ahead)
        key = str(promotion or "none").strip().lower()
        if key not in ALIASES and promotion not in MECH:
            raise ToolError(f"promotion must be one of: {', '.join(MECH.values())}, or none")
        mech = ALIASES.get(key, promotion)
        depth = float(discount_pct or 0) / 100.0
        if mech in ("TPR", "feature", "feature_display", "multibuy") and depth == 0:
            depth = 0.2
        if mech in (None, "display"):
            depth = 0.0
        from northfield.serving.forecaster import ForecastError, Scenario
        try:
            r = scenarios.engine.run(Scenario(k, s, weeks[h - 1], mech, depth))
        except ForecastError as e:
            raise ToolError(str(e)) from None
        out = {"store_id": s, "sku_id": k, "weeks_ahead": h, "tested": f"{MECH.get(mech, 'no promotion')}"
               + (f" {round(depth * 100)}% off" if depth else ""), "results": []}
        for w in r["weeks"]:
            out["results"].append({"week": w["role"], "as_planned_units": round(w["as_planned"]["forecast"], 1),
                                   "as_planned_promotion": MECH.get(w["as_planned"]["promo_mechanic"] or "", "none"),
                                   "with_scenario_units": round(w["with_scenario"]["forecast"], 1),
                                   "change_pct": w["change_pct"],
                                   "order_as_planned": w["as_planned"]["recommended_order"],
                                   "order_with_scenario": w["with_scenario"]["recommended_order"]})
        return out

    s_store = {"type": "string", "description": f"store id, one of {', '.join(store.stores)}"}
    s_sku = {"type": "string", "description": "product id, e.g. FOODS_3_090"}
    s_ahead = {"type": "integer", "minimum": 1, "maximum": len(weeks), "description": "1 = next week ... 12"}
    s_cat = {"type": "string", "description": "optional category: FOODS, HOBBIES or HOUSEHOLD"}
    tools = [
        Tool("find_products", "Search products at a store by part of the id or by category; returns the biggest sellers first.",
             {"type": "object", "properties": {"store_id": s_store, "query": {"type": "string", "description": "part of a product id, e.g. FOODS_3_09"},
                                               "category_id": s_cat, "limit": {"type": "integer"}}, "required": ["store_id"]}, find_products),
        Tool("get_forecast", "12-week demand forecast for one product at one store, with 80% ranges, planned promotions and recommended orders.",
             {"type": "object", "properties": {"store_id": s_store, "sku_id": s_sku}, "required": ["store_id", "sku_id"]}, get_forecast),
        Tool("get_orders", "Recommended order quantities at a store for one week: total units and the largest orders.",
             {"type": "object", "properties": {"store_id": s_store, "weeks_ahead": s_ahead, "category_id": s_cat,
                                               "top_n": {"type": "integer"}}, "required": ["store_id"]}, get_orders),
        Tool("get_accuracy", "How accurate the forecast has been (accuracy, bias, range coverage, gain over the planner rule) for all stores, one store and/or one category.",
             {"type": "object", "properties": {"store_id": s_store, "category_id": s_cat}}, get_accuracy),
        Tool("run_promotion_scenario", "What-if: re-score one product at one store with a different promotion in one week, including the effect on the week after.",
             {"type": "object", "properties": {"store_id": s_store, "sku_id": s_sku, "weeks_ahead": s_ahead,
                                               "promotion": {"type": "string", "enum": list(MECH.values()) + ["none"]},
                                               "discount_pct": {"type": "number", "description": "discount in percent for price promotions, default 20"}},
              "required": ["store_id", "sku_id", "weeks_ahead", "promotion"]}, run_promotion_scenario),
    ]
    return {t.name: t for t in tools}


def numbers_in(obj: Any) -> list[float]:
    """Every number inside a tool result (for the grounding check)."""
    out: list[float] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out += numbers_in(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out += numbers_in(v)
    elif isinstance(obj, (int, float, np.integer, np.floating)) and not isinstance(obj, bool):
        out.append(float(obj))
    elif isinstance(obj, str):
        import re
        out += [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", obj) if x.replace(",", "").replace("-", "").replace(".", "")]
    return out
