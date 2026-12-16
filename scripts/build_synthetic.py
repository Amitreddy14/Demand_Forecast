"""Add the synthetic promotion and stock layers to all stores.

Usage:  python scripts/build_synthetic.py
Needs data/processed/weekly_panel.parquet (run scripts/build_dataset.py first).
Writes data/processed/weekly_panel_final.parquet, synthetic_promotion(.item).parquet
and reports/synthetic_realism.json.
"""
import json
import logging

from northfield.synthetic.build import build_chain

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(json.dumps(build_chain(), indent=2, default=float))
