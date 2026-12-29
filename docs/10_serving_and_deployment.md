# 10 — Serving and deployment: API, Docker, planner agent, hosting

Status: v1.0, 29 Dec 2026 · Objective 6 · Model served: `lgbm_v4_final` (unchanged from docs/07–09)
Code: `src/northfield/{serving,api,agent,ops,web}`, `scripts/{export_model,forecast_batch,build_web_assets}.py`, `Dockerfile`, `docker-compose.yml`, `render.yaml` · Tests: `tests/test_api.py`, `tests/test_agent.py`, `tests/test_registry.py` (70 tests in the suite, all passing)

| Question | Answer |
|---|---|
| Is the served model the one that was tested? | Yes, exactly. The saved bundle reproduces the test predictions with a maximum difference of 0.0 units on all 348,992 rows, for the mean and all four range models (§2). The batch job's accuracy (62.51%), bias (+3.52%) and 80% coverage (80.48%) match docs/07 §11. |
| How do planners get forecasts? | A weekly batch job writes every product-store-week for the next 12 weeks to one table. A FastAPI service, a web app and a planner assistant all read that table, so they always show the same numbers (§3–§5). |
| Is it promotion-aware live? | Yes. `POST /v1/scenarios` re-scores one product with a different promotion through the same model in about 70–90 ms, including the week after (§3.3). |
| Can the assistant invent numbers? | It is checked. Every number in an answer is compared with the tool results; unsupported numbers trigger one self-correction round, and anything still unsupported is shown with a warning. On the 29 Dec test run every answer ended fully verified, one after self-correction (§4). |
| Where does it run, and at what cost? | Zero cost. Main deployment: the Docker stack on the laptop, published on HTTPS through a Cloudflare quick tunnel, with the LLM on the laptop GPU. Always-on backup: Render's free tier in a lite mode (no what-if, no assistant) (§6). |

## 1. Architecture

```mermaid
flowchart LR
    subgraph Registry["Model registry (private HF dataset)"]
        B[bundle: 5 boosters, calibration, manifest]
        F[forecast runs]
        P[weekly panel]
    end
    subgraph Image["Docker image northfield-forecast (code only)"]
        J[batch job] -->|forecasts table| A[FastAPI /v1]
        A --> W[web app /app]
        A --> G[planner agent]
        A --> S[what-if engine]
    end
    Registry -->|pull + fingerprint check| Image
    G -->|OpenAI-compatible API| L[Qwen3 8B in Ollama, laptop GPU]
    A --> T[Cloudflare quick tunnel: public HTTPS]
    A -.lite mode.-> R[Render free tier: backup]
    F --> PBI[Power BI, DA track]
```

**One image, several containers.** The same image runs as `api` (always on), `batch` (once a week) and, on a host, `space` (pull artefacts, then serve). `docker/entrypoint.sh` picks the role from the container's first argument.

**Code and artefacts are separate.** The image holds code and libraries only. Model bundles, forecast runs and the panel live in the registry and are pulled at start. A new model is a registry upload and a restart, never an image rebuild.

## 2. The model bundle (`scripts/export_model.py`)

`run_model.py` saved only the mean model. Serving ranges also needs the four quantile models and the conformal calibration factors, so `export_model.py` retrains the locked configuration (`FINAL = v4q`) on exactly the test fold's training window and writes:

| File | Content |
|---|---|
| `mean.txt`, `q05.txt`, `q10.txt`, `q90.txt`, `q95.txt` | LightGBM boosters (text format) |
| `calibration.json` | CQR factors per group (3 horizon bands × 4 size bands × promotion flag), fitted on the three validation folds |
| `manifest.json` | settings, the 46 feature names, training origins, SHA-256 of the data file, library versions, the reproducibility check |

**Reproducibility check.** The new predictions are compared row by row with the saved test predictions. Result: `identical` (maximum difference 0.0 units for every model). Training took 17 minutes on the laptop (24 threads).

**Load-time checks** (`serving/bundle.py`): every file must exist, and each booster's feature list must equal the manifest's, so a model can never be served with inputs it was not trained on.

## 3. Forecasting

### 3.1 Weekly batch (`scripts/forecast_batch.py`)

| Step | What happens |
|---|---|
| Features | `feature_matrix`: the function the model was trained on, at the forecast origin |
| Predict | mean and quantile models × each product's own scale (relative target) |
| Ranges | calibrated 80% and 90% ranges; recommended order = top of the 80% range, rounded up |
| Baseline | the planner rule (13-week in-stock mean × promotion lift) on the same rows |
| Checks | no missing or negative values, 90% range contains 80% range, no duplicates; the run fails otherwise |
| Output | `forecasts_<origin>.parquet` (one row per product-store-week) and `run_<origin>.json` (metadata and checks) |

Run on the laptop: 348,992 rows in 18 seconds. **Demo origin:** 20 Feb 2016, the test origin, the one date whose next 12 weeks of actual sales are also known, so forecast and actual can be shown side by side.

**Range nesting.** The two range levels are calibrated separately, so on 10,265 rows (2.9%) the 90% range did not fully contain the 80% one at an edge. The batch widens the 90% range to contain it and reports the count. Effect: 90% coverage 90.5% → 91.0% (slightly cautious, the safe side); 80% coverage unchanged at 80.5%.

### 3.2 Serving (`src/northfield/api`)

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, model version, what-if and assistant state (open, for health checks) |
| `GET /v1/model` | bundle manifest and the batch run's checks |
| `GET /v1/stores`, `GET /v1/products` | lists and product search |
| `GET /v1/forecast/{store}/{sku}` | 12 weeks: forecast, 80% / 90% ranges, recommended order, planner rule, actual |
| `GET /v1/orders` | recommended orders for a store and week, paged, largest first |
| `GET /v1/aggregate` | weekly totals for any store / category / department (point forecasts only: ranges do not add up) |
| `GET /v1/kpis` | accuracy, bias, coverage, gain over the planner rule, on weeks with known sales |
| `POST /v1/scenarios` | live what-if promotion |
| `POST /v1/agent/chat` | planner assistant |

Engineering basics: versioned routes (`/v1`), request and response validation (Pydantic), API key in the `X-API-Key` header compared in constant time, one JSON log line per request with an `X-Request-ID`, one error format for every error, OpenAPI documentation at `/docs` with an Authorize button.

**Memory.** The forecast table is loaded lean: only the 18 served columns, ids as categoricals, measures as float32, and the loader's temporary buffers returned to the OS. Measured footprint: 263 MB without the what-if engine (was 480 MB), about 1.6 GB with it.

### 3.3 What-if engine (`serving/forecaster.py`, `ScenarioEngine`)

Re-scores one product-store with a changed promotion in one week, through the same feature code and bundle, and returns the scenario week and the week after (the post-promotion dip). The panel loads in a background thread (about 16 seconds), so the API serves forecasts immediately and `/v1/scenarios` answers 503 until the engine is ready.

Two checks proved it serves exactly what the batch serves: with the plan unchanged, the scenario forecast equals the batch forecast; and the batch forecast equals the training predictions to 0.0 units. A bug found before release: a one-product subset renumbered store and department codes (CA_3 seen as store 0). The engine pins every categorical column to the full chain's categories.

## 4. Planner assistant (`src/northfield/agent`)

### 4.1 How it works

```
question -> LLM -> tool calls -> run tools on the forecast table -> results back to the LLM -> answer   (at most 5 rounds)
```

| Decision | Choice | Alternatives and why not |
|---|---|---|
| Model | Qwen3 8B (4-bit, 5.2 GB) in Ollama on the laptop RTX 4060 | Hosted APIs cost money (mentor rule: free). Smaller models call tools less reliably. |
| Interface | OpenAI-compatible `/chat/completions` with tool calling | Ollama's native API would tie the code to Ollama; this way the model is a setting (`NORTHFIELD_LLM_URL`, `NORTHFIELD_LLM_MODEL`). |
| Tools | 5 read-only tools: `find_products`, `get_forecast`, `get_orders`, `get_accuracy`, `run_promotion_scenario` | Free-form SQL or API access would let the model fetch or change anything. |
| Tool inputs | store, product, "weeks ahead" 1–12, plain promotion names | Internal week ids (11607) confuse LLMs. |
| Thinking | `reasoning_effort: "none"` | Ollama's OpenAI endpoint ignores `/no_think` and `think: false`; with thinking on, answers took 35–73 s. |

### 4.2 Guardrails

- Read-only tools: the assistant recommends orders, it never places them.
- The server owns the system prompt: the API accepts only `user` and `assistant` turns (a test proves a `system` turn is rejected).
- Capped history (12 turns), message length (2,000 characters) and tool rounds (5).
- **Grounding check.** Every number in an answer is compared with the numbers in the tool results, allowing rounding, percentage scaling and signs written as words ("a 6.1% drop"); dates and the names of the ranges are not counted as claims.
- **Self-correction.** If an answer contains numbers no tool returned, the model is told which ones and must call the right tool and answer again. Anything still unsupported is appended as a warning and shown in amber in the web app.
- **KPI status from code.** Green / amber / red labels come from `northfield/kpi.py` (the KPI document's thresholds) and are returned by the tools; the model must use them and not its own words, so the assistant and the dashboard judge a number the same way.

### 4.3 Results (laptop, Qwen3 8B, 29 Dec 2026)

| Question | Tools | Grounding | Time |
|---|---|---|---|
| How much FOODS_3_090 should CA_1 order next week? | get_forecast | 4 of 4 verified | 8.4 s |
| Is a flyer worth it for FOODS_3_090 at CA_1 in 3 weeks? | run_promotion_scenario | 10 of 10 | 10.2 s |
| How accurate is the forecast for TX_3? | get_accuracy | 4 of 4, self-corrected | 7.6 s |
| Which products need the biggest orders at WI_1 next week? | get_orders | 20 of 20 | 15.4 s |
| Write me a poem | none | declined | 6.1 s |

**What the first run showed.** Before the fixes, the TX_3 question was answered with no tool call and invented figures (92.1% accuracy; the real figure is 64.0%). The grounding check flagged all of them, which led to the self-correction step; the same question now ends verified. The same run took 35–73 s per answer, and one request hit Cloudflare's 100-second timeout (HTTP 524); switching thinking off and warming the model at start-up fixed both.

## 5. Web app (objective 7, served by the same container)

`/app`: Overview, Forecast explorer, What-if promotions, Orders (CSV download), Planner assistant, Model and validation, Data insights. It calls the same `/v1` API with the access key; Model and EDA pages read `report.json`, packaged from the audited reports by `scripts/build_web_assets.py`, so the app never retypes a number. The chart library is shipped with the app rather than loaded from a CDN, so the demo works on networks that block CDNs.

## 6. Hosting

| | A: laptop + Cloudflare quick tunnel (main) | B: Render free tier (backup) |
|---|---|---|
| Runs | full stack: forecasts, what-if, assistant on the GPU | lite: forecasts, orders, KPIs, web app |
| Cost | free, no account | free, no card |
| URL | random `*.trycloudflare.com`, new on each tunnel restart | fixed `*.onrender.com` |
| Limits | laptop must be on; quick tunnels have no uptime guarantee; 100-second response limit | 0.1 CPU, 512 MB; sleeps after 15 idle minutes (about 1 minute to wake) |
| Start | `docker compose --profile public up -d`, then `docker compose logs tunnel` | `render.yaml` Blueprint; deploys on every push |

**Why not Hugging Face Spaces.** Planned first; since 2026, Docker and Gradio Spaces need a paid plan (the registry, a dataset repo, stays free). Cloud Run, Oracle Cloud, Fly.io and Koyeb all need a card, which the free-only rule excludes.

**Registry pull.** The full host downloads the bundle and panel and refuses to serve if the panel's SHA-256 differs from the manifest. The lite host downloads only the forecasts and the manifest (about 15 MB) and refuses a forecast run not produced by that bundle. The registry is private because the panel derives from Kaggle M5 data, which is not ours to republish.

## 7. Testing

| File | Covers |
|---|---|
| `tests/test_api.py` | every endpoint, API key, errors, paging, KPIs on known weeks only, aggregates sum points not ranges, scenario validation, 503 while loading, web app served |
| `tests/test_agent.py` | scripted fake LLM: tool use, invented numbers caught and self-corrected, warnings, tool errors fed back, round cap, think tags removed, system-prompt injection rejected, LLM down (503), disabled (404), thinking switched off, KPI statuses |
| `tests/test_registry.py` | lite and full pulls, mismatched run refused, wrong panel refused |

Also verified by hand: the export reproduced the test exactly; the batch matched the documented results; every web page rendered in headless Chrome with no browser errors; the assistant on the real Qwen3 (§4.3).

## 8. Running it

```
python scripts/export_model.py --threads 24        # once per model: bundle + reproducibility check
python scripts/forecast_batch.py                    # weekly: forecasts table
python scripts/build_web_assets.py                  # when reports change: web app's report.json and charts
python -m northfield.ops.registry push --repo <user>/northfield-registry
docker compose build
docker compose run --rm batch                       # the weekly job, in its container
docker compose --profile public up -d               # API + web app + tunnel
```
Configuration is by environment variables (`.env`, never committed): `NORTHFIELD_API_KEY`, `NORTHFIELD_REGISTRY`, `NORTHFIELD_ENABLE_SCENARIOS`, `NORTHFIELD_LLM_URL`, `NORTHFIELD_LLM_MODEL`, `NORTHFIELD_LLM_REASONING`, `HF_TOKEN` (registry only).

## 9. Limits and next steps

| Limit now | Before production at Northfield |
|---|---|
| The demo forecasts from one fixed origin (20 Feb 2016); the panel has no rows after the data ends | Northfield's weekly feed appends the new week and the planned prices and promotions for the next 12 weeks; the batch then runs on the latest origin |
| The batch is started by hand | a scheduler (cron, Airflow or the cloud's job runner) after the weekly data load |
| One shared API key | single sign-on, per-user roles (store managers see their own store) |
| Quick-tunnel URL changes on restart | a named Cloudflare tunnel on a company domain, or the company cloud |
| Monitoring is the batch checks and request logs | dashboards and alerts on the rolling bias and coverage (KPI document, model health) and on API latency and errors |
| Assistant answers in 8–15 s on a laptop GPU | a larger or hosted model, response streaming, cached tool results |
| Display promotions are the weakest segment (docs/09 §3) | store compliance data (did the display run?) as a model input |
