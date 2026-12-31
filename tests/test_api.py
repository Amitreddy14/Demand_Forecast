"""API tests on a small synthetic forecast table: no model bundle or panel needed."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from northfield.api.main import ScenarioLoader, create_app
from northfield.api.settings import Settings
from northfield.api.store import ForecastStore

WEEKS = list(range(11605, 11617))


def fake_store() -> ForecastStore:
    rows = []
    for store in ("CA_1", "TX_3"):
        for sku, level in (("FOODS_3_090", 40.0), ("HOBBIES_1_001", 2.0)):
            for h, wk in enumerate(WEEKS, start=1):
                promo = "TPR" if (sku == "FOODS_3_090" and h == 3) else None
                f = level * (1.5 if promo else 1.0)
                rows.append({"sku_id": sku, "store_id": store, "dept_id": sku.rsplit("_", 1)[0],
                             "category_id": sku.split("_")[0], "origin_week": 11604, "target_week": wk,
                             "week_start": pd.Timestamp("2016-02-27") + pd.Timedelta(weeks=h - 1), "horizon": h,
                             "promo_mechanic": promo, "promo_depth": 0.2 if promo else np.nan, "forecast": f,
                             "lo80": 0.6 * f, "hi80": 1.4 * f, "lo90": 0.5 * f, "hi90": 1.6 * f,
                             "recommended_order": int(np.ceil(1.4 * f)), "current_rule": level,
                             "actual_units": f * 1.1 if h <= 8 else np.nan})
    df = pd.DataFrame(rows)
    run = {"origin_week": 11604, "model_version": "lgbm_v4_final-test", "created_utc": "2026-12-29T00:00:00",
           "seconds": 1.0, "checks": {"problems": []}, "model": {"model": "lgbm_v4_final"}}
    return ForecastStore(df, run)


class FakeEngine:
    def run(self, sc):
        from northfield.serving.forecaster import ForecastError
        if sc.store_id != "CA_1":
            raise ForecastError("unknown product-store")
        plan = {"target_week": sc.target_week, "promo_mechanic": None, "promo_depth": 0.0, "forecast": 40.0,
                "lo80": 24.0, "hi80": 56.0, "recommended_order": 56}
        test = plan | {"promo_mechanic": sc.mechanic, "promo_depth": sc.depth, "forecast": 50.0, "hi80": 70.0,
                       "recommended_order": 70}
        return {"sku_id": sc.sku_id, "store_id": sc.store_id, "weeks": [
            {"target_week": sc.target_week, "role": "scenario week", "as_planned": plan, "with_scenario": test,
             "change_units": 10.0, "change_pct": 25.0, "order_change_units": 14}]}


def make_client(api_key=None, scenario_state="ready"):
    s = Settings(bundle_dir=None, forecasts_dir=None, panel_path=None, api_key=api_key, enable_scenarios=False)
    loader = ScenarioLoader(s, 11604)
    loader.state = scenario_state
    loader.engine = FakeEngine() if scenario_state == "ready" else None
    return TestClient(create_app(s, store=fake_store(), scenarios=loader))


@pytest.fixture
def client():
    with make_client() as c:
        yield c


def test_health_is_open_and_reports_state(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["scenarios"] == "ready" and r.json()["forecast_rows"] == 2 * 2 * 12
    assert "X-Request-ID" in r.headers


def test_api_key_is_enforced():
    with make_client(api_key="secret") as c:
        assert c.get("/v1/stores").status_code == 401
        assert c.get("/v1/stores", headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.get("/v1/stores", headers={"X-API-Key": "secret"}).status_code == 200
        assert c.get("/health").status_code == 200


def test_forecast_for_one_product(client):
    r = client.get("/v1/forecast/CA_1/FOODS_3_090")
    assert r.status_code == 200
    body = r.json()
    assert len(body["weeks"]) == 12 and body["weeks"][2]["promo_mechanic"] == "TPR"
    w = body["weeks"][0]
    assert w["lo80"] <= w["forecast"] <= w["hi80"] and w["lo90"] <= w["lo80"]
    assert body["weeks"][11]["actual_units"] is None      # future week: no actual yet


def test_unknown_product_is_404_with_error_body(client):
    r = client.get("/v1/forecast/CA_1/NOPE_1_001")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"


def test_orders_sorted_and_paged(client):
    r = client.get("/v1/orders", params={"store_id": "CA_1", "week": 11607, "limit": 1})
    body = r.json()
    assert body["total"] == 2 and len(body["lines"]) == 1
    assert body["lines"][0]["sku_id"] == "FOODS_3_090"   # largest order first
    assert body["total_recommended_units"] == int(np.ceil(1.4 * 60)) + int(np.ceil(1.4 * 2))


def test_orders_bad_week_is_404(client):
    assert client.get("/v1/orders", params={"store_id": "CA_1", "week": 1}).status_code == 404


def test_kpis_only_use_known_weeks_within_horizon(client):
    body = client.get("/v1/kpis", params={"max_horizon": 4}).json()
    assert body["rows_scored"] == 2 * 2 * 4
    assert body["bias"] == pytest.approx(1 / 1.1 - 1, abs=1e-3)   # forecast = actual / 1.1
    assert body["coverage_80"] == 1.0


def test_products_search(client):
    body = client.get("/v1/products", params={"store_id": "TX_3", "q": "foods"}).json()
    assert body["matches"] == 1 and body["products"][0]["sku_id"] == "FOODS_3_090"


def test_products_by_department(client):
    body = client.get("/v1/products", params={"store_id": "CA_1", "dept_id": "FOODS_3", "limit": 1000}).json()
    assert body["matches"] >= 1 and all(p["dept_id"] == "FOODS_3" for p in body["products"])
    vols = [p["next_12_weeks_forecast"] for p in body["products"]]
    assert vols == sorted(vols, reverse=True)          # biggest sellers first


def test_scenario_validation_and_errors(client):
    ok = {"sku_id": "FOODS_3_090", "store_id": "CA_1", "target_week": 11607, "mechanic": "TPR", "depth": 0.2}
    assert client.post("/v1/scenarios", json=ok).status_code == 200
    assert client.post("/v1/scenarios", json=ok | {"depth": 0.9}).status_code == 422       # schema
    assert client.post("/v1/scenarios", json=ok | {"mechanic": "bogof"}).status_code == 422
    r = client.post("/v1/scenarios", json=ok | {"store_id": "WI_9"})                         # engine
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_scenario"


def test_scenarios_503_while_loading():
    with make_client(scenario_state="loading") as c:
        r = c.post("/v1/scenarios", json={"sku_id": "FOODS_3_090", "store_id": "CA_1", "target_week": 11607})
        assert r.status_code == 503


def test_home_redirects_to_docs(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/app/"


def test_aggregate_sums_points_not_ranges(client):
    body = client.get("/v1/aggregate", params={"store_id": "CA_1"}).json()
    assert len(body["weeks"]) == 12
    w1 = body["weeks"][0]
    assert w1["forecast"] == 42.0 and w1["rows"] == 2 and "hi80" not in w1
    assert body["weeks"][11]["actual_units"] is None


def test_web_app_is_served(client):
    r = client.get("/app/")
    assert r.status_code == 200 and "Northfield" in r.text


def test_web_app_files_are_revalidated(client):
    # after a deploy a browser must not mix a new page with an old cached stylesheet or script
    for path in ("/app/", "/app/styles.css", "/app/app.js"):
        r = client.get(path)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
