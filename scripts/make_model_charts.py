"""Charts for the modelling results (stakeholder style, like reports/figures/stakeholder).

Usage:  python scripts/make_model_charts.py                  # final model (lgbm.FINAL)
        python scripts/make_model_charts.py --model lgbm_v3_censored
Writes reports/figures/12_interval_calibration.png, 13_ordering_cost.png, 14_example_forecast.png.
Needs the outputs of run_model.py, run_intervals.py and run_cost.py for that model.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from northfield.models import intervals as iv  # noqa: E402
from northfield.models.lgbm import CONFIGS, FINAL  # noqa: E402

MODEL = CONFIGS[FINAL].name

FIG = ROOT / "reports" / "figures"
BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#b9b9b9", "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "Inter", "font.size": 11, "text.color": INK, "axes.edgecolor": "#c2c2c2",
                     "xtick.color": INK2, "ytick.color": INK2, "savefig.dpi": 200})


def frame(title, subtitle, source, size=(10, 5)):
    fig = plt.figure(figsize=size)
    fig.text(0.04, 0.95, title, fontsize=16, fontweight="bold", va="top")
    fig.text(0.04, 0.875, subtitle, fontsize=11, color=INK2, va="top")
    fig.text(0.04, 0.025, source, fontsize=8.5, color=INK2)
    return fig


def calibration_chart():
    r = pd.read_csv(ROOT / "reports/model" / MODEL / "intervals/interval_metrics_validation.csv")
    r = r[(r["level"] == 0.8) & (r["scored_against"] == "y")]
    groups = [("all", "all", "All weeks"), ("promo", "promo", "Promotion weeks"), ("size_band", "<2/wk", "Slow sellers"),
              ("size_band", "50+/wk", "Fast sellers"), ("horizon_band", "9-12", "9-12 weeks ahead")]
    vals = {}
    for m in ("raw quantiles", "calibrated (CQR)"):
        t = r[r["method"] == m]
        vals[m] = [float((t[(t.split == s) & (t.group == g)].eval("coverage*rows").sum())
                         / t[(t.split == s) & (t.group == g)]["rows"].sum()) * 100 for s, g, _ in groups]
    fig = frame("Calibrated 80% bands contain 80% of outcomes, for every kind of week",
                "Share of actual weekly sales inside the 80% band, on windows the calibration never saw",
                "Source: validation windows Jun 2015 - Feb 2016; each window calibrated on the other two (leave-one-out).")
    ax = fig.add_axes([0.08, 0.13, 0.88, 0.62])
    x = np.arange(len(groups))
    ax.bar(x - 0.19, vals["raw quantiles"], 0.36, color=GREY, label="Raw quantile model")
    ax.bar(x + 0.19, vals["calibrated (CQR)"], 0.36, color=BLUE, label="Calibrated")
    for xi, a, b in zip(x, vals["raw quantiles"], vals["calibrated (CQR)"]):
        ax.text(xi - 0.19, a + 1, f"{a:.0f}%", ha="center", fontsize=10)
        ax.text(xi + 0.19, b + 1, f"{b:.0f}%", ha="center", fontsize=10.5, fontweight="bold")
    ax.axhline(80, color=INK2, lw=1, ls="--")
    ax.text(-0.62, 80.6, "target 80%", ha="left", fontsize=9, color=INK2)
    ax.set_xticks(x, [g[2] for g in groups])
    ax.set_ylim(50, 92)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0, labelsize=11, labelcolor=INK)
    ax.legend(frameon=False, loc="upper right", fontsize=10, bbox_to_anchor=(1, 1.12), ncol=2)
    fig.savefig(FIG / "12_interval_calibration.png", facecolor="white")


def cost_chart():
    t = pd.read_csv(ROOT / "reports/model" / MODEL / "cost/cost_validation.csv")
    t = t[~t["policy"].str.startswith("13-week")]
    names = {t.policy.iloc[0]: "Promotion rule\n(stock the forecast)", t.policy.iloc[1]: "Promotion rule\n+ best buffer",
             t.policy.iloc[2]: "Model\n(stock the mean)", t.policy.iloc[3]: "Model\n(stock to 90th pct)",
             t.policy.iloc[4]: "Model\n(stock to 95th pct)"}
    base = t["total_cost"].iloc[1]
    v = (t["total_cost"] / base * 100).to_numpy()
    saving = 100 - v[3]
    fig = frame(f"Stocking to the model's 90th percentile costs {saving:.0f}% less than the best baseline",
                "Cost of lost margin + holding/waste, indexed to the promotion rule with its best safety buffer (= 100)",
                "Assumptions: margin 30%; weekly holding + waste 8% (food) / 3% (other). Single-week view vs true demand; "
                "validation windows. Fill rate under each bar.")
    ax = fig.add_axes([0.08, 0.19, 0.88, 0.56])
    x = np.arange(len(v))
    colors = [GREY, ORANGE, "#9dc8f7", BLUE, "#9dc8f7"]
    ax.bar(x, v, 0.6, color=colors)
    for xi, val, fr in zip(x, v, t["fill_rate"]):
        ax.text(xi, val + 2, f"{val:.0f}", ha="center", fontsize=12, fontweight="bold")
        ax.text(xi, -12, f"fill {fr:.0%}", ha="center", fontsize=9.5, color=INK2)
    ax.axhline(100, color=INK2, lw=1, ls="--")
    ax.set_xticks(x, [names[p] for p in t["policy"]])
    ax.set_ylim(0, 145)
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0, labelsize=10, labelcolor=INK, pad=22)
    fig.savefig(FIG / "13_ordering_cost.png", facecolor="white")


def example_chart():
    df = iv.add_groups(pd.read_parquet(ROOT / "data/predictions" / f"{MODEL}_val_3.parquet"))
    import json
    fx = json.loads((ROOT / "reports/model" / MODEL / "intervals/calibration_factors.json").read_text())
    df["lo80"], df["hi80"] = iv.apply(df, 0.8, fx["0.8"])
    df["lo90"], df["hi90"] = iv.apply(df, 0.9, fx["0.9"])
    # a typical fast-selling food item with a promotion in the window
    # representative, not cherry-picked: among food items selling 20-80 a week with a promotion in the
    # window, the one whose forecast error is closest to the median error of that group
    df["abs_err"] = (df["y"] - df[MODEL]).abs()
    g = df.groupby("series_idx").agg(vol=("y", "mean"), promos=("promo_recorded", "sum"), cat=("category_id", "first"),
                                     err=("abs_err", "sum"), units=("y", "sum"))
    g["wmape"] = g["err"] / g["units"]
    cand = g[(g.cat == "FOODS") & (g.promos.between(1, 4)) & (g.vol.between(20, 80))]
    s = (cand["wmape"] - cand["wmape"].median()).abs().idxmin()
    print("example series", s, "wmape", round(cand.loc[s, "wmape"], 3), "group median", round(cand["wmape"].median(), 3))
    d = df[df.series_idx == s].sort_values("horizon")
    fig = frame("What the planner sees: a forecast with a range, 1 to 12 weeks ahead",
                "A typical food product in one store (its error is the median for similar products); forecast made 28 Nov 2015",
                "Dots = actual sales. Bands calibrated on earlier windows. Shaded weeks: promotion on the planner's calendar.")
    ax = fig.add_axes([0.08, 0.13, 0.88, 0.62])
    h = d["horizon"].to_numpy()
    for i, pr in enumerate(d["promo_recorded"].to_numpy()):
        if pr:
            ax.axvspan(h[i] - 0.5, h[i] + 0.5, color="#fde3d6", lw=0)
    ax.fill_between(h, d["lo90"], d["hi90"], color=BLUE, alpha=0.12, lw=0, label="90% range")
    ax.fill_between(h, d["lo80"], d["hi80"], color=BLUE, alpha=0.22, lw=0, label="80% range")
    ax.plot(h, d[MODEL], color=BLUE, lw=2.2, label="Forecast")
    ax.plot(h, d["promo_rule"], color=ORANGE, lw=1.4, ls="--", label="Promotion rule")
    ax.scatter(h, d["y"], color=INK, s=28, zorder=5, label="Actual sales")
    ax.set_xticks(h, [f"wk {i}" for i in h])
    ax.set_ylabel("Units per week", color=INK2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color=GRID)
    ax.legend(frameon=False, fontsize=9.5, ncol=5, loc="upper left", bbox_to_anchor=(0, 1.08))
    fig.savefig(FIG / "14_example_forecast.png", facecolor="white")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    MODEL = ap.parse_args().model
    calibration_chart(); cost_chart(); example_chart()
    print("ok")
