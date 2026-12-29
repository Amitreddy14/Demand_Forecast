# Northfield Retail: promotion-aware demand forecasting

[![CI](https://github.com/Amitreddy14/Demand_Forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/Amitreddy14/Demand_Forecast/actions/workflows/ci.yml)

Weekly demand forecasts for every product in every store, 12 weeks ahead, that account for price, promotions and the calendar, give an honest range for each forecast, and correct for sales lost to empty shelves. Served through an API with a live what-if promotion engine, a data science dashboard and a planner assistant that answers only from the data.

**Problem.** Northfield's planners override their forecasts around promotions because they cannot tell when to trust them, and stock-outs make recorded sales understate real demand.

## Results (final test: 12 unseen weeks, 27 Feb – 14 May 2016, scored once)

| | Model | Best baseline (planner rule) |
|---|---|---|
| Accuracy per product, store, week (1 − WMAPE) | **62.5%** | 58.9% |
| Error vs planner rule | **8.7% less** | |
| Bias | +3.5% | −1.5% |
| 80% / 90% range coverage | **80.5% / 90.5%** | |
| Ordering cost (lost margin + holding) | **index 78** | 100 (rule with its best safety buffer) |
| Demand served when ordering by the model | **94.8%** | 88.9% |

Better than the baseline at every horizon, in every category and store, and in 68 of 70 store × department cells. Known weak spots: in-store display promotions and household products in TX_3 ([docs/09](docs/09_model_validation.md)).

## How it works

```mermaid
flowchart LR
    D[M5 sales + simulated promotions and stock] --> Q[quality checks] --> M[LightGBM: mean + 4 quantile models, conformal calibration]
    M --> R[(model registry)]
    R --> B[weekly batch: forecasts table]
    B --> A[FastAPI /v1]
    A --> W[dashboard /app]
    A --> S[what-if engine]
    A --> G[planner agent, Qwen3 8B]
    B --> P[Power BI, DA track]
```

| Part | What it is |
|---|---|
| Model | One global LightGBM model, direct 12-week horizon, 46 features, Tweedie loss on a relative target; stock-out weeks corrected before training; 4 quantile models with conformalized calibration ([docs/07](docs/07_modelling.md), [model card](docs/08_model_card.md)) |
| Serving | Model bundle reproduced exactly (difference 0.0 units on 348,992 rows); weekly batch job; FastAPI service with 9 versioned endpoints, API key, request logs ([docs/10](docs/10_serving_and_deployment.md)) |
| What-if | `POST /v1/scenarios` re-scores a product with a different promotion in about 90 ms, including the dip the week after |
| Planner assistant | An open LLM with 5 read-only tools; every number in an answer is checked against the data, unsupported numbers trigger self-correction |
| Dashboard | Overview, forecast explorer, what-if, orders, assistant, model evidence, data insights ([docs/11](docs/11_dashboard.md)) |
| Deployment | One Docker image run as several containers; models and data in a private registry; free hosting: laptop + Cloudflare tunnel (full) and Render (lite backup) |

## Quick start

**Run the service** (needs Docker, and the model bundle and forecasts in `artifacts/`, either built below or pulled from the registry):

```bash
cp .env.example .env                       # set NORTHFIELD_API_KEY
docker compose build
docker compose up -d api                   # http://localhost:8000  (dashboard; API docs at /docs)
docker compose --profile public up -d      # also publish on a public HTTPS URL
```

The planner assistant needs an OpenAI-compatible LLM server; by default Ollama on the host with `qwen3:8b`.

**Rebuild everything from the raw data** (M5 CSVs from Kaggle in `data/raw/`):

```bash
pip install -e ".[serve,dev]"
python scripts/build_dataset.py            # weekly panel from M5
python scripts/build_synthetic.py          # promotion and stock layers
python scripts/check_data_quality.py
python scripts/run_eda.py
python scripts/run_baselines.py
python scripts/run_model.py                # final model on the 3 validation windows
python scripts/run_model.py --folds test   # the one-time test window
python scripts/run_intervals.py && python scripts/run_intervals.py --test
python scripts/run_cost.py && python scripts/run_cost.py --test
python scripts/export_model.py             # model bundle + reproducibility check
python scripts/forecast_batch.py           # forecasts table
python scripts/build_web_assets.py         # dashboard's audited results
pytest
```

## Documentation

| | Document |
|---|---|
| 01 | [Schema and data design](docs/01_schema_and_data_design.md) |
| 02 | [Review dataset](docs/02_review_dataset.md) |
| 03 | [Dataset submission note](docs/03_dataset_submission_note.md) |
| 04 | [Synthetic promotion and stock layers](docs/04_synthetic_layers.md) |
| 05 | [Data quality report](docs/05_data_quality_report.md) |
| 06 | [EDA and features](docs/06_eda_and_features.md) |
| 07 | [Modelling](docs/07_modelling.md) |
| 08 | [Model card](docs/08_model_card.md) |
| 09 | [Model validation: lost sales, look-ahead, segments](docs/09_model_validation.md) |
| 10 | [Serving and deployment](docs/10_serving_and_deployment.md) |
| 11 | [Data science dashboard and demo script](docs/11_dashboard.md) |

## Repository layout

```
src/northfield/
  data/        M5 loading, weekly aggregation, price and stock-out rules, quality checks
  synthetic/   simulated promotions and stock
  features/    the 46 model inputs
  evaluation/  rolling-origin folds, baselines, metrics
  models/      LightGBM configurations, conformal intervals
  serving/     model bundle, batch forecasts, what-if engine
  api/         FastAPI service
  agent/       planner assistant (tools, loop, grounding)
  ops/         model registry
  web/static/  dashboard
  kpi.py       green / amber / red thresholds
scripts/       one script per pipeline step
tests/         70 tests, run on every push (CI)
docs/          the documents above
reports/       validation results and figures
```

## Testing

`pytest` runs 70 tests: data rules (prices, stock-outs, synthetic layers), features, evaluation, intervals, model settings, every API endpoint, the planner assistant against a scripted LLM, and the registry checks. GitHub Actions runs them and builds the Docker image on every push. No data, model or secret is needed to run them.

## Data and licence

Sales, prices and calendar: the M5 Forecasting competition data (Walmart, via Kaggle; Makridakis, Spiliotis and Assimakopoulos, *International Journal of Forecasting*, 2022). Promotions and stock levels are simulated on top of it, so true demand is known and stock-out handling can be measured. Raw and processed data are not redistributed in this repository; the model registry is private for the same reason.
