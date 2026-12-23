"""Target check, backtest folds and baseline scores (start of Objective 5).

Usage:  python scripts/run_baselines.py
Writes reports/backtest/: target_profile.json, folds.json, baseline_metrics.csv,
baseline_summary.json and figures/10_baselines_by_horizon.png.

Uses full weeks only. Forecasts are scored against what the retailer records
(units_sold_observed) and, for evaluation only, against true demand (demand_true).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from northfield.evaluation.baselines import BASELINES, baseline_frame  # noqa: E402
from northfield.evaluation.folds import make_folds  # noqa: E402
from northfield.evaluation.metrics import summarise  # noqa: E402
from northfield.evaluation.inputs import load_inputs  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "reports" / "backtest"
FIG = ROOT / "reports" / "figures"


def target_profile(p: pd.DataFrame) -> dict:
    """Shape of the target: zeros, skew, and how variance grows with the mean (picks the loss)."""
    q = p[(p["listed_days"] > 0) & p["is_ranged"]]
    y = q["units_sold_observed"].to_numpy(float)
    g = q.groupby(["sku_id", "store_id"], observed=True)["units_sold_observed"].agg(["mean", "var", "count"])
    g = g[(g["count"] >= 52) & (g["mean"] > 0) & (g["var"] > 0)]
    slope, intercept = np.polyfit(np.log(g["mean"]), np.log(g["var"]), 1)
    return {
        "rows": int(len(y)), "zero_share": round(float((y == 0).mean()), 3),
        "zero_share_by_category": q.assign(z=y == 0).groupby("category_id", observed=True)["z"].mean().round(3).to_dict(),
        "mean": round(float(y.mean()), 2), "median": float(np.median(y)),
        "percentiles": {str(k): float(v) for k, v in zip([75, 90, 99, 99.9], np.percentile(y, [75, 90, 99, 99.9]))},
        "max": float(y.max()), "skewness": round(float(pd.Series(y).skew()), 1),
        "series_used_for_variance_law": int(len(g)),
        "median_variance_to_mean": round(float((g["var"] / g["mean"]).median()), 2),
        "variance_power_law_slope": round(float(slope), 2),
        "reading": "variance ~ mean^slope: 1 = Poisson, 2 = Gamma; between them = Tweedie with that power",
    }


def fold_profile(w, fold, demand_true, true_promo) -> dict:
    t = slice(fold.first_target, fold.last_target + 1)
    listed = w.listed[:, t]
    meta = w.week_meta.iloc[t]
    events = sorted({e for s in meta["event_names"].astype(str) for e in s.split("|") if e and e not in ("nan", "None", "")})
    return {
        "name": fold.name, "origin_week": int(w.weeks[fold.origin]),
        "origin_start": str(pd.Timestamp(w.week_meta["week_start"].iloc[fold.origin]).date()),
        "first_target_start": str(pd.Timestamp(meta["week_start"].iloc[0]).date()),
        "last_target_start": str(pd.Timestamp(meta["week_start"].iloc[-1]).date()),
        "series_scored": int(listed.any(1).sum()),
        "recorded_promo_share": round(float((w.promo_code[:, t] >= 0)[listed].mean()), 4),
        "true_promo_share": round(float(true_promo[:, t][listed].mean()), 4),
        "lost_demand_share": round(float(1 - np.nansum(w.y[:, t][listed]) / np.nansum(demand_true[:, t][listed])), 4),
        "chain_closed_days": int(meta["chain_closed_days"].sum()),
        "events": events,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_inputs(PROC / "weekly_panel_final.parquet", keep_panel=True)
    profile = target_profile(data.panel)
    (OUT / "target_profile.json").write_text(json.dumps(profile, indent=2))
    print("target:", {k: profile[k] for k in ["zero_share", "skewness", "variance_power_law_slope"]})
    w, hist, demand_true, true_promo = data.w, data.hist, data.demand_true, data.true_promo
    data.panel = None

    folds = make_folds(len(w.weeks))
    (OUT / "folds.json").write_text(json.dumps([fold_profile(w, f, demand_true, true_promo) for f in folds], indent=2))

    df = pd.concat([baseline_frame(w, hist, f, demand_true, true_promo) for f in folds], ignore_index=True)
    df["fold_set"] = np.where(df["fold"] == "test", "test", "validation")
    df["promo"] = np.where(df["promo_recorded"], "promo", "non-promo")
    tables = []
    for actual, label in (("y", "recorded_sales"), ("y_true", "true_demand")):
        for by in (["fold"], ["fold_set"], ["fold_set", "horizon_band"], ["fold_set", "promo"],
                   ["fold_set", "category_id"], ["fold_set", "store_id"]):
            t = summarise(df, actual, BASELINES, by)
            t.insert(0, "scored_against", label)
            t.insert(1, "split", "+".join(by))
            tables.append(t)
    res = pd.concat(tables, ignore_index=True)
    res.to_csv(OUT / "baseline_metrics.csv", index=False)

    def pick(split, actual="recorded_sales"):
        return res[(res["split"] == split) & (res["scored_against"] == actual)]

    summary = {"folds": [f.__dict__ for f in folds]}
    for split in ["fold_set", "fold_set+promo", "fold_set+horizon_band"]:
        for actual in ["recorded_sales", "true_demand"]:
            t = pick(split, actual)
            idx = [c for c in t.columns if c in ("fold_set", "promo", "horizon_band")]
            summary[f"{split}|{actual}"] = {
                " / ".join(map(str, k)): {r.forecast: {"wmape": round(r.wmape, 3), "bias": round(r.bias, 3),
                                                       "mase": round(r.mase, 3)} for r in g.itertuples()}
                for k, g in t.groupby(idx, observed=True)}
    (OUT / "baseline_summary.json").write_text(json.dumps(summary, indent=2))

    # Figure: WMAPE by horizon (validation folds), recorded sales
    by_h = summarise(df[df["fold_set"] == "validation"], "y", BASELINES, ["horizon"])
    fig, ax = plt.subplots(figsize=(9, 3.6))
    colors = {"naive": "#9AA5A8", "mean_4": "#5B8C8C", "mean_13": "#3D4F52", "instock_13": "#0F6E6E",
              "seasonal_naive": "#B5534A", "promo_rule": "#E39B2D"}
    for b in BASELINES:
        d = by_h[by_h["forecast"] == b]
        ax.plot(d["horizon"], d["wmape"], marker="o", ms=3, lw=2 if b == "promo_rule" else 1.3, color=colors[b], label=b)
    ax.set_xlabel("Weeks ahead")
    ax.set_ylabel("WMAPE (lower is better)")
    ax.set_xticks(range(1, 13))
    ax.set_title("Baseline error by horizon, 3 validation folds (recorded sales)", loc="left", fontsize=11)
    ax.legend(ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "10_baselines_by_horizon.png")
    print(pick("fold_set").pivot(index="forecast", columns="fold_set", values="wmape").round(3))


if __name__ == "__main__":
    main()
