"""Package the audited validation results and charts for the web app's Model and EDA pages.

Usage:  python scripts/build_web_assets.py

Reads   reports/model/<model>/... (written by run_model, run_intervals, run_cost, segment_analysis,
        check_leakage, validate_lost_sales) and reports/figures/*.png
Writes  src/northfield/web/static/report.json and src/northfield/web/static/figures/*.png

The web app never recomputes these numbers; it shows exactly what the reports say. Re-run this
script whenever the reports change, then rebuild the image.
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL = "lgbm_v4_final"
REP = ROOT / "reports" / "model" / MODEL
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "src" / "northfield" / "web" / "static"

FIGURES = {
    "eda": [("01_weekly_units_by_category.png", "Weekly units by category: strong yearly seasonality, Christmas closure"),
            ("02_promotion_lift_by_mechanic.png", "Promotion lift by mechanic: flyer + display lifts most"),
            ("08_promotion_event_study.png", "Sales around a promotion: the lift, then a dip the week after"),
            ("06_week_of_year_seasonality.png", "Week-of-year seasonality"),
            ("05_store_trends.png", "Store trends: stores grow at different rates"),
            ("09_lost_sales_by_quarter.png", "Demand lost to empty shelves, by quarter: worst in promotion weeks")],
    "model": [("11_model_vs_baselines_validation.png", "Model vs baselines on the three validation windows"),
              ("10_baselines_by_horizon.png", "Error by forecast horizon"),
              ("12_interval_calibration.png", "Range coverage before and after calibration"),
              ("13_ordering_cost.png", "Ordering cost by policy"),
              ("15_segments_test.png", "Gain over the planner rule by segment (test)"),
              ("16_store_dept_test.png", "Gain by store x department (test)")],
}
NAMES = {"lgbm_v4_final": "Model (LightGBM v4)", "promo_rule": "Planner rule (13-week in-stock mean x lift)",
         "instock_13": "13-week in-stock mean", "mean_13": "13-week mean", "mean_4": "4-week mean",
         "naive": "Last week", "seasonal_naive": "Same week last year"}


def r(x, n=4):
    return None if pd.isna(x) else round(float(x), n)


def metrics() -> dict:
    m = pd.read_csv(REP / "metrics_test.csv")
    rec = m[m["scored_against"] == "recorded_sales"]
    overall = rec[rec["split"] == "fold"]
    out = {"overall": [{"forecast": NAMES.get(f, f), "key": f, "wmape": r(g.wmape), "bias": r(g.bias), "mase": r(g.mase)}
                       for f, g in overall.set_index("forecast").iterrows()]}
    out["overall"].sort(key=lambda d: d["wmape"])
    true = m[(m["scored_against"] == "true_demand") & (m["split"] == "fold")].set_index("forecast")
    out["true_demand"] = {"model_wmape": r(true.loc[MODEL, "wmape"]), "model_bias": r(true.loc[MODEL, "bias"])}
    for dim in ("horizon", "category_id", "store_id", "promo"):
        d = rec[rec["split"] == f"fold_set+{dim}"]
        piv = d[d["forecast"].isin([MODEL, "promo_rule"])].pivot_table(index=dim, columns="forecast", values=["wmape", "bias"])
        out[f"by_{dim}"] = [{"group": str(int(k) if dim == "horizon" else k), "model_wmape": r(v[("wmape", MODEL)]),
                             "rule_wmape": r(v[("wmape", "promo_rule")]), "model_bias": r(v[("bias", MODEL)])}
                            for k, v in piv.iterrows()]
    return out


def intervals() -> list:
    i = pd.read_csv(REP / "intervals" / "interval_metrics_test.csv")
    keep = i[(i["scored_against"] == "y") & (i["split"].isin(["all", "promo", "horizon_band"]))]
    return [{"level": r(x.level, 2), "method": x.method, "group": x.group, "coverage": r(x.coverage),
             "width_units": r(x.mean_width_units, 2)} for x in keep.itertuples()]


def cost() -> dict:
    c = pd.read_csv(REP / "cost" / "cost_test.csv")
    base = c.loc[c["policy"].str.contains("1.50"), "total_cost"].iloc[0]
    rows = [{"policy": x.policy, "fill_rate": r(x.fill_rate), "total_cost": round(float(x.total_cost)),
             "index": round(100 * x.total_cost / base)} for x in c.itertuples()]
    s = pd.read_csv(REP / "cost" / "cost_sensitivity_test.csv")
    return {"policies": rows, "sensitivity": json.loads(s.to_json(orient="records")),
            "note": "index: best-buffered planner rule = 100; margin 30%, weekly holding 8% food / 3% other (assumed)"}


def segments() -> dict:
    seg = REP / "segments"
    agg = pd.read_csv(seg / "aggregated_test.csv")
    agg = agg[agg["scored_against"] == "recorded"]
    weak = pd.read_csv(seg / "weak_segments_test.csv")
    return {"summary": json.loads((seg / "summary.json").read_text())["test"],
            "levels": [{"level": x.level, "model_wmape": r(x.wmape_model), "rule_wmape": r(x.wmape_baseline)}
                       for x in agg.itertuples()],
            "weak": [{"segment": x.segment, "dimension": x.dimension, "model_wmape": r(x.wmape_model),
                      "rule_wmape": r(x.wmape_baseline), "gain": r(x.gain_vs_baseline), "bias": r(x.bias_model),
                      "why": x.why_weak} for x in weak.head(12).itertuples()]}


def checks() -> dict:
    leak = json.loads((REP / "leakage" / "leakage_checks.json").read_text())
    ls = pd.read_csv(REP / "lost_sales" / "treatment_comparison.csv")
    return {"calibration_earlier_windows_only": leak.get("calibration_earlier_windows_only"),
            "lost_sales_treatments": json.loads(ls.to_json(orient="records"))}


def importance() -> list:
    f = pd.read_csv(REP / "feature_importance_test.csv", index_col=0)
    col = "test" if "test" in f.columns else f.columns[0]
    f = f[col].sort_values(ascending=False).head(15)
    return [{"feature": k, "share": r(v)} for k, v in f.items()]


def main():
    missing = [p for p in [REP / "metrics_test.csv", REP / "cost" / "cost_test.csv", REP / "segments" / "summary.json"]
               if not p.exists()]
    if missing:
        sys.exit(f"missing reports: {missing}")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    figures = {}
    for page, items in FIGURES.items():
        figures[page] = []
        for name, caption in items:
            src = FIG / name
            if src.exists():
                shutil.copy2(src, OUT / "figures" / name)
                figures[page].append({"file": f"figures/{name}", "caption": caption})
            else:
                print(f"warning: {name} not found, skipped")
    report = {"model": MODEL, "test_window": "12 weeks, 27 Feb - 14 May 2016 (scored once)",
              "metrics": metrics(), "intervals": intervals(), "cost": cost(), "segments": segments(),
              "checks": checks(), "feature_importance": importance(), "figures": figures}
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    n = sum(len(v) for v in figures.values())
    print(f"wrote {OUT / 'report.json'} and {n} figures")


if __name__ == "__main__":
    main()
