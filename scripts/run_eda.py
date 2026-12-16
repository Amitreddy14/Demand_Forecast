"""Exploratory data analysis on the final weekly panel.

Usage:  python scripts/run_eda.py
Writes reports/eda_summary.json and reports/figures/*.png; numbers quoted in
docs/06_eda_and_features.md come from here.

Uses only full weeks. Real M5 effects (events, SNAP, seasonality) are measured on the
real sales column `units_sold`; promotion and stock effects on the synthetic columns.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC, REP = ROOT / "data" / "processed", ROOT / "reports"
FIG = REP / "figures"
FIG.mkdir(parents=True, exist_ok=True)
CAT_COLORS = {"FOODS": "#1D9E75", "HOUSEHOLD": "#534AB7", "HOBBIES": "#D85A30"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def trailing_baseline(df: pd.DataFrame, col: str, k: int = 4) -> np.ndarray:
    """Mean of the previous k weeks of `col` within each series (df sorted by series, week)."""
    v = df[col].to_numpy(float)
    key = df["series"].to_numpy()
    new = np.r_[True, key[1:] != key[:-1]]
    start = np.maximum.accumulate(np.where(new, np.arange(len(df)), 0))
    pos = np.arange(len(df)) - start
    c = np.r_[0.0, np.cumsum(v)]
    i = np.arange(len(df))
    n = np.minimum(pos, k)
    return np.where(n >= 2, (c[i] - c[i - n]) / np.maximum(n, 1), np.nan)


def main():
    p = pd.read_parquet(PROC / "weekly_panel_final.parquet")
    p = p[~p["is_partial_week"]].sort_values(["store_id", "sku_id", "week_id"]).reset_index(drop=True)
    p["series"] = p["store_id"].astype(str) + "|" + p["sku_id"].astype(str)
    out = {}

    # ---------- 1. demand types (Syntetos-Boylan) ----------
    y = p["units_sold_observed"]
    g = p.assign(nz=y > 0, ynz=y.where(y > 0)).groupby("series")
    adi = g.size() / g["nz"].sum().clip(lower=1)
    cv2 = (g["ynz"].std() / g["ynz"].mean()) ** 2
    vol = g["units_sold_observed"].sum()
    cls = np.select([(adi < 1.32) & (cv2 < 0.49), (adi < 1.32), (cv2 < 0.49)], ["smooth", "erratic", "intermittent"], "lumpy")
    cls = pd.Series(cls, index=adi.index)
    out["demand_types"] = {
        "series_share": cls.value_counts(normalize=True).round(3).to_dict(),
        "volume_share": (vol.groupby(cls).sum() / vol.sum()).round(3).to_dict(),
        "rule": "ADI >= 1.32 = intermittent timing; CV^2 >= 0.49 = variable size (Syntetos-Boylan)",
    }
    srt = vol.sort_values(ascending=False)
    out["pareto"] = {"top_20pct_series_volume_share": float(srt.iloc[: len(srt) // 5].sum() / srt.sum()),
                     "bottom_50pct_series_volume_share": float(srt.iloc[len(srt) // 2:].sum() / srt.sum())}
    out["volume_share"] = {
        "category": (p.groupby("category_id", observed=True)["units_sold_observed"].sum() / y.sum()).round(3).to_dict(),
        "store": (p.groupby("store_id", observed=True)["units_sold_observed"].sum() / y.sum()).round(3).to_dict(),
    }

    # ---------- 2. trend and seasonality (real sales) ----------
    wk = p.groupby(["week_start", "category_id"], observed=True)["units_sold"].sum().unstack()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for c in wk.columns:
        ax.plot(wk.index, wk[c] / 1000, color=CAT_COLORS[c], lw=1.2, label=c.title())
    ax.set_ylabel("Units per week (thousands)")
    ax.set_title("Weekly units by category, all 10 stores (real M5 sales)", loc="left")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "01_weekly_units_by_category.png")
    plt.close(fig)
    yearly = p.groupby("fiscal_year")["units_sold"].sum()
    out["trend"] = {"units_by_fiscal_year": yearly.astype(int).to_dict(),
                    "growth_2012_to_2015": float(yearly.get(2015) / yearly.get(2012) - 1)}

    # ---------- 3. calendar events (real sales, chain-category level) ----------
    ch = p.groupby(["category_id", "week_id"], observed=True).agg(u=("units_sold", "sum")).reset_index()
    ch = ch.merge(p.drop_duplicates("week_id")[["week_id", "event_names", "n_events", "chain_closed_days"]], on="week_id")
    ch = ch.sort_values(["category_id", "week_id"]).rename(columns={"category_id": "series"})
    ch["base"] = trailing_baseline(ch, "u")
    ev = ch[(ch["n_events"] > 0)].copy()
    ev["event"] = ev["event_names"].astype(str).str.split("|")
    ev = ev.explode("event")
    ev["ratio"] = ev["u"] / ev["base"]
    ev_tab = ev.groupby(["event", "series"])["ratio"].mean().unstack().round(3)
    ev_tab["max_abs_effect"] = (ev_tab - 1).abs().max(1)
    out["events"] = ev_tab.sort_values("max_abs_effect", ascending=False).drop(columns="max_abs_effect").head(12).to_dict(orient="index")
    out["events_note"] = "Week total vs mean of the previous 4 weeks, averaged over years; Christmas week includes the store closure"

    # ---------- 4. SNAP benefit days (FOODS, real sales) ----------
    f = p[p["category_id"] == "FOODS"].groupby(["store_id", "week_id"], observed=True).agg(
        u=("units_sold", "sum"), snap=("snap_days", "first"), yr=("fiscal_year", "first")).reset_index()
    f["rel"] = f["u"] / f.groupby(["store_id", "yr"], observed=True)["u"].transform("mean")
    out["snap_foods"] = f.groupby("snap")["rel"].mean().round(3).to_dict()

    # ---------- 5. promotions (synthetic layer, recorded calendar = what the planner sees) ----------
    p["base_obs"] = trailing_baseline(p, "units_sold_observed")
    p["base_dem"] = trailing_baseline(p, "demand_true")
    ok = p["base_obs"] > 0
    promo = p[p["is_promo"] & ok]
    norm = p[~p["is_promo"] & ~p["true_is_promo"] & ok]
    def pooled(d, col="units_sold_observed", base="base_obs"):
        return float(d[col].sum() / d[base].sum())
    by_mech = {m: {"observed": pooled(d), "true_demand": pooled(d, "demand_true", "base_dem"), "weeks": int(len(d))}
               for m, d in promo.groupby("promo_mechanic", observed=True)}
    out["promotions"] = {"lift_by_mechanic": by_mech, "normal_weeks": pooled(norm)}
    tpr = promo[promo["promo_mechanic"] == "TPR"].copy()
    tpr["depth_bin"] = pd.cut(tpr["promo_depth"], [0.09, 0.15, 0.2, 0.25, 0.3, 0.41])
    out["promotions"]["tpr_lift_by_depth"] = {str(k): pooled(d) for k, d in tpr.groupby("depth_bin", observed=True)}
    so = p["true_stockout_days"] > 0
    out["promotions"]["stockout_week_share"] = {"recorded_promo": float(so[p["is_promo"]].mean()),
                                                "other": float(so[~p["is_promo"]].mean())}
    lost_promo = p.loc[p["true_is_promo"], "true_lost_units"].sum() / p.loc[p["true_is_promo"], "demand_true"].sum()
    lost_other = p.loc[~p["true_is_promo"], "true_lost_units"].sum() / p.loc[~p["true_is_promo"], "demand_true"].sum()
    out["promotions"]["lost_demand_share"] = {"promo": float(lost_promo), "other": float(lost_other)}
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    mechs = list(by_mech)
    x = np.arange(len(mechs))
    ax.bar(x - 0.2, [by_mech[m]["true_demand"] for m in mechs], 0.4, color="#534AB7", label="True demand")
    ax.bar(x + 0.2, [by_mech[m]["observed"] for m in mechs], 0.4, color="#AFA9EC", label="Recorded sales (after stock-outs)")
    ax.axhline(1, color="#888780", lw=0.8)
    ax.set_xticks(x, [m.replace("_", " + ") for m in mechs])
    ax.set_ylabel("× normal weekly level")
    ax.set_title("Promotion lift by mechanic, and how much stock-outs hide", loc="left")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "02_promotion_lift_by_mechanic.png")
    plt.close(fig)

    # ---------- 6. stock-outs (synthetic) ----------
    out["stock"] = {
        "lost_demand_share_by_category": (p.groupby("category_id", observed=True)["true_lost_units"].sum()
                                          / p.groupby("category_id", observed=True)["demand_true"].sum()).round(4).to_dict(),
        "recorded_zero_stock_flags_true_stockout": float(so[p["on_hand_units"] == 0].mean()),
        "true_stockout_weeks_with_recorded_zero_stock": float((p.loc[so, "on_hand_units"] == 0).mean()),
    }

    # ---------- 7. autocorrelation: how useful are lags the 12-week rule allows? ----------
    rng = np.random.default_rng(0)
    big = vol[vol > vol.quantile(0.5)].index
    sample = rng.choice(big, size=min(3000, len(big)), replace=False)
    sp = p[p["series"].isin(sample)]
    mat = sp.pivot(index="series", columns="week_id", values="units_sold_observed").to_numpy(float)
    mat = np.log1p(mat)
    acf = {}
    for k in range(1, 61):
        a, b = mat[:, k:], mat[:, :-k]
        a = a - np.nanmean(a, 1, keepdims=True)
        b = b - np.nanmean(b, 1, keepdims=True)
        num = np.nansum(a * b, 1)
        den = np.sqrt(np.nansum(a * a, 1) * np.nansum(b * b, 1))
        acf[k] = float(np.nanmedian(num / np.where(den > 0, den, np.nan)))
    out["autocorrelation_median"] = {k: round(acf[k], 3) for k in (1, 4, 8, 12, 13, 26, 52)}
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ks = np.arange(1, 61)
    ax.bar(ks, [acf[k] for k in ks], color=["#AFA9EC" if k < 12 else "#1D9E75" for k in ks])
    ax.axvline(11.5, color="#A32D2D", lw=1, ls="--")
    ax.text(0.8, max(acf.values()) * 1.02, "only for shorter horizons (lag ≥ h)", color="#534AB7", fontsize=9)
    ax.text(12.3, max(acf.values()) * 0.72, "known at every horizon 1–12 →", color="#0F6E56", fontsize=9)
    ax.set_xlabel("Lag (weeks)")
    ax.set_ylabel("Median correlation")
    ax.set_title("How much last weeks' sales predict this week (log units, top-half sellers)", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "03_autocorrelation.png")
    plt.close(fig)

    # ---------- 8. launches ----------
    new = p[p["pair_launch_week_id"] > p["week_id"].min()]
    curve = new[new["weeks_since_launch"] <= 52].groupby("weeks_since_launch")["units_sold"].mean()
    out["launch"] = {"series_launched_in_window": int(new["series"].nunique()),
                     "mean_units_week0_vs_week26": float(curve.iloc[0] / curve.loc[26]),
                     "weeks_to_reach_80pct_of_week26": int((curve / curve.loc[26] >= 0.8).idxmax())}
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(curve.index, curve / curve.loc[26], color="#534AB7")
    ax.axhline(1, color="#888780", lw=0.8)
    ax.set_xlabel("Weeks since launch in the store")
    ax.set_ylabel("× level at week 26")
    ax.set_title("New products ramp up over their first weeks", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "04_launch_curve.png")
    plt.close(fig)

    # ---------- 9. how much is level vs week-to-week movement ----------
    ly = np.log1p(p["units_sold_observed"].to_numpy(float))
    series_mean = p.assign(ly=ly).groupby("series")["ly"].transform("mean").to_numpy()
    out["variance_explained_by_series_level"] = float(1 - np.var(ly - series_mean) / np.var(ly))

    (REP / "eda_summary.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
