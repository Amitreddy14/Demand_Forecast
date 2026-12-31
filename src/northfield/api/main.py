"""Northfield forecast API.

Run locally:   uvicorn northfield.api.main:app --port 8000      (interactive docs at /docs)

Design
- Forecasts are read from the weekly batch table, loaded once at start-up: answers in milliseconds,
  and the API, the agent and Power BI all show the same numbers.
- What-if scenarios re-score one product live with the same model bundle. They need the weekly panel
  in memory, which takes a while to load, so the engine loads in a background thread; /health says
  when it is ready, and /v1/scenarios answers 503 until then.
- Every /v1 route needs the X-API-Key header when NORTHFIELD_API_KEY is set. /health is open, for the
  container's health check.
- Each response carries an X-Request-ID; every request is logged as one JSON line.
"""
from __future__ import annotations

import hmac
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, Query, Request, Security
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import APIKeyHeader

from northfield.api.schemas import AgentRequest, ErrorResponse, OrdersPage, ScenarioRequest, SeriesForecast
from northfield.api.settings import Settings
from northfield.api.store import ForecastStore, NotFound, records

log = logging.getLogger("northfield.api")



class NoCacheStatic(StaticFiles):
    """The web app's files, served so a browser always checks for a newer version.

    Without a Cache-Control header browsers guess how long to keep a file, so after a deploy one
    browser can mix the new page with an old stylesheet and script. "no-cache" means "ask every time":
    an unchanged file costs a 304 with no body, so it stays fast."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response

class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


class ScenarioLoader:
    """Loads the panel and the scenario engine once, off the request path."""

    def __init__(self, settings: Settings, origin_week: int):
        self.settings, self.origin_week = settings, origin_week
        self.engine, self.error, self.state = None, None, "disabled"

    def start(self):
        if not self.settings.enable_scenarios:
            return
        self.state = "loading"
        threading.Thread(target=self._load, name="scenario-loader", daemon=True).start()

    def _load(self):
        try:
            from northfield.evaluation.inputs import load_inputs
            from northfield.serving.bundle import ModelBundle
            from northfield.serving.forecaster import ScenarioEngine
            t0 = time.time()
            bundle = ModelBundle.load(self.settings.bundle_dir)
            data = load_inputs(self.settings.panel_path)
            origin = int(np.searchsorted(data.w.weeks, self.origin_week))
            self.engine = ScenarioEngine(bundle, data.w, data.hist, origin)
            self.state = "ready"
            log.info(json.dumps({"event": "scenario_engine_ready", "seconds": round(time.time() - t0, 1)}))
        except Exception as e:                       # reported on /health, never crashes the API
            self.state, self.error = "failed", f"{type(e).__name__}: {e}"
            log.exception("scenario engine failed to load")


def build_agent(settings: Settings, store: ForecastStore, scenarios: ScenarioLoader, client=None):
    """The planner assistant, or None when no LLM is configured (e.g. the lite Render host)."""
    if not settings.llm_url:
        return None
    from northfield.agent.loop import PlannerAgent
    from northfield.agent.tools import build_tools
    starts = [str(store.df.loc[store.df["target_week"] == w, "week_start"].iloc[0]) for w in store.weeks]
    return PlannerAgent(build_tools(store, scenarios), settings.llm_url, settings.llm_model, store.stores, starts,
                        client=client, reasoning_effort=settings.llm_reasoning)


def create_app(settings: Settings | None = None, store: ForecastStore | None = None,
               scenarios: ScenarioLoader | None = None, llm_client=None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = store or ForecastStore.latest(settings.forecasts_dir)
        app.state.scenarios = scenarios or ScenarioLoader(settings, app.state.store.run["origin_week"])
        if scenarios is None:
            app.state.scenarios.start()
        app.state.agent = build_agent(settings, app.state.store, app.state.scenarios, llm_client)
        if app.state.agent is not None and llm_client is None:      # load the model before the first question
            threading.Thread(target=app.state.agent.warm_up, name="llm-warm-up", daemon=True).start()
        log.info(json.dumps({"event": "api_started", "rows": len(app.state.store.df),
                             "model_version": app.state.store.run["model_version"],
                             "auth": settings.api_key is not None}))
        yield

    app = FastAPI(title="Northfield demand forecast API", version="1.0.0", lifespan=lifespan,
                  description="Promotion-aware weekly demand forecasts, order recommendations and what-if "
                              "promotion scenarios for Northfield Retail (10 stores, ~30,000 product-stores).")

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = rid
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        log.info(json.dumps({"event": "request", "id": rid, "method": request.method, "path": request.url.path,
                             "status": response.status_code, "ms": round(1000 * (time.perf_counter() - t0), 1)}))
        return response

    @app.exception_handler(ApiError)
    async def api_error(request: Request, e: ApiError):
        return JSONResponse(status_code=e.status, content={"error": {
            "code": e.code, "message": e.message, "request_id": getattr(request.state, "request_id", None)}})

    # A declared security scheme: /docs shows an Authorize button and sends the key on every call
    key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="the key in NORTHFIELD_API_KEY")

    def require_key(x_api_key: str | None = Security(key_header)):
        if settings.api_key and not (x_api_key and hmac.compare_digest(x_api_key, settings.api_key)):
            raise ApiError(401, "unauthorized", "missing or wrong X-API-Key header")

    def get_store(request: Request) -> ForecastStore:
        return request.app.state.store

    def not_found(fn, *a, **k):
        try:
            return fn(*a, **k)
        except NotFound as e:
            raise ApiError(404, "not_found", str(e)) from None

    @app.get("/", include_in_schema=False)
    def home():
        return RedirectResponse("/app/")

    @app.get("/health", tags=["ops"])
    def health(request: Request):
        st, sc = request.app.state.store, request.app.state.scenarios
        return {"status": "ok", "model_version": st.run["model_version"], "origin_week": st.run["origin_week"],
                "forecast_rows": len(st.df), "scenarios": sc.state,
                "assistant": f"configured ({settings.llm_model})" if request.app.state.agent else "disabled", **({"scenario_error": sc.error} if sc.error else {})}

    v1 = [Depends(require_key)]
    E401 = {401: {"model": ErrorResponse, "description": "missing or wrong X-API-Key"}}
    E404 = {404: {"model": ErrorResponse, "description": "unknown store, product or week"}}
    E422 = {422: {"model": ErrorResponse, "description": "the scenario cannot be scored (week outside the horizon, product not ranged, ...)"}}
    E503 = {503: {"model": ErrorResponse, "description": "the what-if engine is still loading"}}

    @app.get("/v1/model", tags=["model"], dependencies=v1, responses=E401)
    def model(store: ForecastStore = Depends(get_store)):
        """Which model produced the forecasts, on which data, and the batch run's own checks."""
        r = store.run
        return {"model": r["model"], "batch_run": {"created_utc": r["created_utc"], "origin_week": r["origin_week"],
                                                   "seconds": r["seconds"], "checks": r["checks"]}}

    @app.get("/v1/stores", tags=["lookup"], dependencies=v1, responses=E401)
    def stores(store: ForecastStore = Depends(get_store)):
        return {"stores": store.stores, "weeks": store.weeks, "categories": store.categories,
                "departments": store.departments}

    @app.get("/v1/products", tags=["lookup"], dependencies=v1, responses=E401 | E404)
    def products(store_id: str, q: str = Query(default="", max_length=40, description="part of the product id"),
                 category_id: str | None = None, dept_id: str | None = None,
                 limit: int = Query(default=20, ge=1, le=1000),
                 store: ForecastStore = Depends(get_store)):
        """Find products at a store, for example q=FOODS_3_09, or list a department (dept_id=FOODS_3) by forecast volume."""
        d = not_found(store.filter, store_id=store_id, category_id=category_id, dept_id=dept_id, sku_contains=q or None)
        g = (d.groupby(["sku_id", "dept_id", "category_id"], as_index=False, observed=True)
             .agg(next_12_weeks_forecast=("forecast", "sum")).sort_values("next_12_weeks_forecast", ascending=False))
        return {"store_id": store_id, "matches": int(len(g)),
                "products": records(g.head(limit), ["sku_id", "dept_id", "category_id", "next_12_weeks_forecast"])}

    @app.get("/v1/forecast/{store_id}/{sku_id}", tags=["forecasts"], dependencies=v1, responses=E401 | E404, response_model=SeriesForecast)
    def forecast(store_id: str, sku_id: str, store: ForecastStore = Depends(get_store)):
        """12-week forecast for one product at one store, with 80% and 90% ranges."""
        d = not_found(store.series, store_id, sku_id)
        first = d.iloc[0]
        cols = ["target_week", "week_start", "horizon", "promo_mechanic", "promo_depth", "forecast", "lo80", "hi80",
                "lo90", "hi90", "recommended_order", "current_rule", "actual_units"]
        return {"sku_id": sku_id, "store_id": store_id, "dept_id": str(first["dept_id"]),
                "category_id": str(first["category_id"]), "origin_week": int(first["origin_week"]),
                "model_version": store.run["model_version"], "weeks": records(d, cols)}

    @app.get("/v1/orders", tags=["forecasts"], dependencies=v1, responses=E401 | E404, response_model=OrdersPage)
    def orders(store_id: str, week: int, category_id: str | None = None, dept_id: str | None = None,
               offset: int = Query(default=0, ge=0), limit: int = Query(default=100, ge=1),
               store: ForecastStore = Depends(get_store)):
        """Recommended order quantities for one store and week, largest first."""
        limit = min(limit, settings.max_page_size)
        d = not_found(store.filter, store_id=store_id, week=week, category_id=category_id, dept_id=dept_id)
        d = d.sort_values("recommended_order", ascending=False)
        cols = ["sku_id", "store_id", "dept_id", "target_week", "promo_mechanic", "forecast", "lo80", "hi80",
                "recommended_order"]
        return {"total": int(len(d)), "offset": offset, "limit": limit,
                "total_recommended_units": int(d["recommended_order"].sum()),
                "lines": records(d.iloc[offset: offset + limit], cols)}

    @app.get("/v1/aggregate", tags=["forecasts"], dependencies=v1, responses=E401 | E404)
    def aggregate(store_id: str | None = None, category_id: str | None = None, dept_id: str | None = None,
                  store: ForecastStore = Depends(get_store)):
        """Weekly totals of forecast, actual sales, current rule and recommended orders for any slice."""
        d = not_found(store.filter, store_id=store_id, category_id=category_id, dept_id=dept_id)
        if d.empty:
            raise ApiError(404, "not_found", "no forecasts for that combination")
        return {"store_id": store_id or "all", "category_id": category_id or "all", "dept_id": dept_id or "all",
                "note": "totals of point forecasts; ranges are per product and cannot be added up",
                "weeks": store.aggregate(d)}

    @app.get("/v1/kpis", tags=["forecasts"], dependencies=v1, responses=E401 | E404)
    def kpis(store_id: str | None = None, category_id: str | None = None,
             max_horizon: int = Query(default=4, ge=1, le=12, description="score forecasts made up to this many weeks ahead"),
             store: ForecastStore = Depends(get_store)):
        """Forecast accuracy, bias and range coverage on weeks whose sales are already known."""
        d = not_found(store.filter, store_id=store_id, category_id=category_id)
        return {"store_id": store_id or "all", "category_id": category_id or "all", **store.kpis(d, max_horizon)}

    @app.post("/v1/scenarios", tags=["scenarios"], dependencies=v1, responses=E401 | E422 | E503)
    def scenario(req: ScenarioRequest, request: Request):
        """What-if: re-score one product-store with a different promotion in one week (live model call)."""
        sc = request.app.state.scenarios
        if sc.state != "ready":
            raise ApiError(503, "scenarios_unavailable", f"scenario engine is {sc.state}; try again shortly")
        from northfield.serving.forecaster import ForecastError, Scenario
        try:
            return sc.engine.run(Scenario(req.sku_id, req.store_id, req.target_week, req.mechanic, req.depth))
        except ForecastError as e:
            raise ApiError(422, "invalid_scenario", str(e)) from None

    @app.post("/v1/agent/chat", tags=["assistant"], dependencies=v1, responses=E401 | {
        404: {"model": ErrorResponse, "description": "no language model configured on this server"},
        503: {"model": ErrorResponse, "description": "the language model is not reachable"}})
    def agent_chat(req: AgentRequest, request: Request):
        """Planner assistant: answers questions by calling read-only forecast tools (an LLM with tool calling).
        Every number in the reply is checked against the tool results; see `grounding`."""
        agent = request.app.state.agent
        if agent is None:
            raise ApiError(404, "assistant_disabled", "the planner assistant is not enabled on this server")
        from northfield.agent.loop import AgentUnavailable
        try:
            return agent.chat([m.model_dump() for m in req.messages])
        except AgentUnavailable as e:
            raise ApiError(503, "assistant_unavailable", str(e)) from None
        except ValueError as e:
            raise ApiError(422, "invalid_conversation", str(e)) from None

    static = Path(__file__).resolve().parents[1] / "web" / "static"
    if static.exists():          # the data science web app; its data calls go through /v1 with the key
        app.mount("/app", NoCacheStatic(directory=static, html=True), name="app")
    return app


logging.basicConfig(level=logging.INFO, format="%(message)s")


def __getattr__(name):            # `uvicorn northfield.api.main:app` builds the app on first access
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
