# Northfield Retail — Promotion-Aware Demand Forecasting Engine

Weekly demand forecasts per SKU and store, with price, promotion and calendar effects, honest uncertainty, and lost-sales (stock-out) handling.

Status: data stage — review dataset built, awaiting mentor clearance before modelling.

## Layout

```
data/raw/            M5 CSVs (not committed; download from the Kaggle M5 competition)
data/processed/      Built Parquet tables (not committed)
docs/                01 schema and data design, 02 review dataset
reports/             dataset_summary.json, raw_profile.json, sample CSV
scripts/             build_dataset.py, profile_raw.py
src/northfield/      config and data pipeline
tests/               rule tests for promotions and stock-outs
```

## Run

```bash
pip install -e ".[dev]"
python scripts/build_dataset.py
pytest
```

## Data

M5 Forecasting competition data (Walmart, via Kaggle; Makridakis, Spiliotis and Assimakopoulos, International Journal of Forecasting, 2022). Raw files are not redistributed in this repository.
