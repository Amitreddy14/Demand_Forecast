"""Run the data-quality suite on the raw files and the final panel.

Usage:  python scripts/check_data_quality.py
Writes reports/data_quality_checks.csv and exits with code 1 if any check FAILs,
so it can gate a pipeline (CI, scheduled rebuild) before training.
"""
import sys

import pandas as pd

from northfield.config import BuildConfig
from northfield.data.io import load_raw
from northfield.data.quality import check_panel, check_raw, to_frame

if __name__ == "__main__":
    cfg = BuildConfig()
    raw_checks = check_raw(load_raw(cfg.paths.raw))
    panel = pd.read_parquet(cfg.paths.processed / "weekly_panel_final.parquet")
    base = pd.read_parquet(cfg.paths.processed / "weekly_panel.parquet")
    df = to_frame(raw_checks + check_panel(panel, base))
    df.to_csv(cfg.paths.reports / "data_quality_checks.csv", index=False)
    pd.set_option("display.max_colwidth", 90, "display.width", 250)
    print(df[["id", "status", "rule", "measured"]].to_string(index=False))
    print(df["status"].value_counts().to_dict())
    sys.exit(1 if (df["status"] == "FAIL").any() else 0)
