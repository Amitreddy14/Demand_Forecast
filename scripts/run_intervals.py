"""Calibrate and evaluate the 80% and 90% prediction intervals (conformalized quantile regression).

Usage:  python scripts/run_intervals.py                 # validation: leave-one-fold-out check
        python scripts/run_intervals.py --test          # final: calibrate on all validation folds, score test

Reads data/predictions/<model>_<fold>.parquet written by `run_model.py` (a config with quantiles).
Default model: the final one (northfield.models.lgbm.FINAL); another with --model lgbm_v3_censored.
Validation protocol: for each validation fold, Q is fitted on the *other two* folds and coverage is
measured on this one (the fold never informs its own calibration). Writes reports/model/<model>/intervals/.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from northfield.models import intervals as iv  # noqa: E402
from northfield.models.lgbm import CONFIGS, FINAL  # noqa: E402

PRED = ROOT / "data" / "predictions"
MODEL, OUT = None, None
VAL = ["val_1", "val_2", "val_3"]


def load(fold):
    df = pd.read_parquet(PRED / f"{MODEL}_{fold}.parquet")
    df["promo"] = np.where(df["promo_recorded"], "promo", "non-promo")
    return iv.add_groups(df)


def evaluate(df, lo, hi, level, method, splits):
    rows = []
    for actual in ("y", "y_true"):
        y = df[actual].to_numpy(float)
        for split in splits:
            groups = [("all", np.arange(len(df)))] if split == "all" else \
                [(str(k), v) for k, v in df.groupby(split, observed=True).indices.items()]
            for g, idx in groups:
                rows.append({"level": level, "method": method, "scored_against": actual, "split": split, "group": g,
                             **iv.interval_stats(y[idx], lo[idx], hi[idx]), "rows": len(idx)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--model", default=CONFIGS[FINAL].name, help="model name (prediction files in data/predictions)")
    a = ap.parse_args()
    global MODEL, OUT
    MODEL, OUT = a.model, ROOT / "reports" / "model" / a.model / "intervals"
    OUT.mkdir(parents=True, exist_ok=True)
    splits = ["all", "promo", "horizon_band", "category_id", "size_band", "fold"]
    folds = {f: load(f) for f in VAL}
    rows, pin = [], []
    if not a.test:
        for f in VAL:
            cal = pd.concat([folds[g] for g in VAL if g != f], ignore_index=True)
            ev = folds[f]
            for level in iv.LEVELS:
                lo, hi = iv._bounds(ev, level)
                rows += evaluate(ev, lo, hi, level, "raw quantiles", splits)
                q = iv.fit(cal, level)
                lo, hi = iv.apply(ev, level, q)
                rows += evaluate(ev, lo, hi, level, "calibrated (CQR)", splits)
            for qc, al in (("q05", .05), ("q10", .10), ("q90", .90), ("q95", .95)):
                pin.append({"fold": f, "quantile": qc, "pinball": iv.pinball(ev["y"].to_numpy(float), ev[qc].to_numpy(float), al)})
        # pool the three held-out folds into one result per group
        res = pd.DataFrame(rows)
        tag = "validation"
    else:
        cal = pd.concat(folds.values(), ignore_index=True)
        ev = load("test")
        for level in iv.LEVELS:
            lo, hi = iv._bounds(ev, level)
            rows += evaluate(ev, lo, hi, level, "raw quantiles", splits)
            q = iv.fit(cal, level)
            lo, hi = iv.apply(ev, level, q)
            rows += evaluate(ev, lo, hi, level, "calibrated (CQR)", splits)
        res = pd.DataFrame(rows)
        tag = "test"
    res.to_csv(OUT / f"interval_metrics_{tag}.csv", index=False)
    # calibration factors fitted on all validation folds: these are what production / the test fold uses
    allval = pd.concat(folds.values(), ignore_index=True)
    factors = {str(level): iv.fit(allval, level) for level in iv.LEVELS}
    (OUT / "calibration_factors.json").write_text(json.dumps(factors, indent=2))
    if pin:
        pd.DataFrame(pin).to_csv(OUT / "pinball_validation.csv", index=False)

    # pooled summary over held-out folds (weighted by rows)
    def pooled(split):
        t = res[(res["split"] == split)]
        t = t.assign(cov_n=t["coverage"] * t["rows"], w_n=t["width_vs_actual"] * t["rows"], mw_n=t["mean_width_units"] * t["rows"])
        k = ["level", "method", "scored_against"] + ([] if split == "all" else ["group"])
        g = t.groupby(k).agg(cov_n=("cov_n", "sum"), w_n=("w_n", "sum"), mw_n=("mw_n", "sum"), rows=("rows", "sum"))
        return pd.DataFrame({"coverage": g.cov_n / g.rows, "width_vs_actual": g.w_n / g.rows,
                             "mean_width_units": g.mw_n / g.rows}).round(3)
    for sp in ["all", "promo", "horizon_band", "size_band", "category_id"]:
        print(f"--- {sp}")
        print(pooled(sp).to_string())
    print("factors (fitted on all validation folds):", json.dumps(factors))


if __name__ == "__main__":
    main()
