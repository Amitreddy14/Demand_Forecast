"""Weekly batch forecast: every product-store x the next 12 weeks, with ranges and recommended orders.

Usage:  python scripts/forecast_batch.py                          # origin = the bundle's training origin
        python scripts/forecast_batch.py --bundle artifacts/lgbm_v4_final --origin-week 11604

Reads the model bundle (scripts/export_model.py) and the weekly panel; writes
    artifacts/forecasts/forecasts_<origin>.parquet   one row per product-store-week (see serving/forecaster.py)
    artifacts/forecasts/run_<origin>.json            run metadata + checks, read by the API's /model endpoint

The same table feeds the API and the Power BI dashboard, so both always show the same numbers.
In production this runs once a week after the new sales week lands; the demo origin is the test
origin (20 Feb 2016), the one date where the next 12 weeks of actual sales are also known.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from northfield.evaluation.inputs import load_inputs  # noqa: E402
from northfield.serving.bundle import ModelBundle  # noqa: E402
from northfield.serving.forecaster import forecast_all  # noqa: E402

PANEL = Path(os.environ.get("NORTHFIELD_PANEL", ROOT / "data" / "processed" / "weekly_panel_final.parquet"))
BUNDLE = Path(os.environ.get("NORTHFIELD_BUNDLE", ROOT / "artifacts" / "lgbm_v4_final"))
FORECASTS = Path(os.environ.get("NORTHFIELD_FORECASTS", ROOT / "artifacts" / "forecasts"))


def checks(df) -> dict:
    """Sanity checks that fail the run, plus accuracy where actual sales are already known."""
    problems = []
    if df[["forecast", "lo80", "hi80", "lo90", "hi90"]].isna().any().any():
        problems.append("missing forecast values")
    if (df["forecast"] < 0).any() or (df["lo80"] < 0).any():
        problems.append("negative forecasts")
    if not ((df["lo90"] <= df["lo80"] + 1e-6) & (df["hi80"] <= df["hi90"] + 1e-6)).all():
        problems.append("90% range does not contain the 80% range")
    if df.duplicated(["sku_id", "store_id", "target_week"]).any():
        problems.append("duplicate product-store-weeks")
    out = {"rows": int(len(df)), "range_nesting_fixed_rows": int(df.attrs.get("nesting_fixed_rows", 0)), "product_stores": int(df[["sku_id", "store_id"]].drop_duplicates().shape[0]),
           "weeks": sorted(int(x) for x in df["target_week"].unique()), "problems": problems}
    known = df[df["actual_units"].notna()]
    if len(known):
        y = known["actual_units"].to_numpy(float)
        f, r = known["forecast"].to_numpy(float), known["current_rule"].to_numpy(float)
        out["actuals_known_rows"] = int(len(known))
        out["accuracy"] = round(1 - np.abs(y - f).sum() / y.sum(), 4)
        out["current_rule_accuracy"] = round(1 - np.abs(y - r).sum() / y.sum(), 4)
        out["bias"] = round((f.sum() - y.sum()) / y.sum(), 4)
        out["coverage_80"] = round(float(((y >= known["lo80"]) & (y <= known["hi80"])).mean()), 4)
        out["coverage_90"] = round(float(((y >= known["lo90"]) & (y <= known["hi90"])).mean()), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(BUNDLE))
    ap.add_argument("--panel", default=str(PANEL))
    ap.add_argument("--origin-week", type=int, default=None, help="week id of the forecast origin")
    ap.add_argument("--out", default=str(FORECASTS))
    a = ap.parse_args()
    t0 = time.time()
    bundle = ModelBundle.load(a.bundle)
    data = load_inputs(Path(a.panel))
    w = data.w
    week = a.origin_week or bundle.manifest["forecast_origin_week"]
    if week not in set(int(x) for x in w.weeks):
        raise SystemExit(f"origin week {week} is not in the panel")
    origin = int(np.searchsorted(w.weeks, week))
    df = forecast_all(bundle, w, data.hist, origin, data.demand_true, data.true_promo)
    res = checks(df)
    if res["problems"]:
        raise SystemExit(f"batch checks failed: {res['problems']}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"forecasts_{week}.parquet", index=False)
    run = {"origin_week": int(week), "model_version": bundle.version, "model": bundle.info(),
           "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "seconds": round(time.time() - t0, 1), "checks": res,
           "file": f"forecasts_{week}.parquet"}
    (out / f"run_{week}.json").write_text(json.dumps(run, indent=2, default=str))
    print(json.dumps(res | {"weeks": f"{res['weeks'][0]}..{res['weeks'][-1]}"}, indent=2))
    print(f"wrote {len(df):,} rows to {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
