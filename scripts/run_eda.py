"""Exploratory data analysis on the final weekly panel.

Usage:  python scripts/run_eda.py && python scripts/run_eda.py --part2
Writes reports/eda_summary.json and reports/figures/*.png; numbers quoted in
docs/06_eda_and_features.md come from here.

Uses only full weeks in which the product is ranged (on sale; long no-sales gaps in M5 are
excluded, as in modelling). Real M5 effects (events, SNAP, seasonality) are measured on the
real sales column `units_sold`; promotion and stock effects on the synthetic columns.
"""
import json
import warnings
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


def add_segments(p: pd.DataFrame) -> pd.Series:
    """Segment id per row: a series restarts after any gap (weeks it was not ranged), so that
    "previous week" calculations never reach across a gap. p is sorted by series and week."""
    wk = pd.Series(pd.factorize(np.sort(p["week_id"].unique()))[0], index=np.sort(p["week_id"].unique()))
    pos = wk.loc[p["week_id"]].to_numpy()
    ser = p["series"].to_numpy()
    new = np.r_[True, (ser[1:] != ser[:-1]) | (pos[1:] != pos[:-1] + 1)]
    return pd.Series(np.cumsum(new), index=p.index)


def trailing_baseline(df: pd.DataFrame, col: str, k: int = 4, key_col: str = "series") -> np.ndarray:
    """Mean of the previous k weeks of `col` within each series (df sorted by series, week)."""
    v = df[col].to_numpy(float)
    key = df[key_col].to_numpy()
    new = np.r_[True, key[1:] != key[:-1]]
    start = np.maximum.accumulate(np.where(new, np.arange(len(df)), 0))
    pos = np.arange(len(df)) - start
    c = np.r_[0.0, np.cumsum(v)]
    i = np.arange(len(df))
    n = np.minimum(pos, k)
    return np.where(n >= 2, (c[i] - c[i - n]) / np.maximum(n, 1), np.nan)


def main():
    p = pd.read_parquet(PROC / "weekly_panel_final.parquet")
    p = p[~p["is_partial_week"] & p["is_ranged"]].sort_values(["store_id", "sku_id", "week_id"]).reset_index(drop=True)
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
    p["seg"] = add_segments(p)
    p["base_obs"] = trailing_baseline(p, "units_sold_observed", key_col="seg")
    p["base_dem"] = trailing_baseline(p, "demand_true", key_col="seg")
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
    def median_acf(col):
        mat = np.log1p(sp.pivot(index="series", columns="week_id", values=col).to_numpy(float))
        res = {}
        for k in range(1, 61):
            a, b = mat[:, k:], mat[:, :-k]
            both = ~np.isnan(a) & ~np.isnan(b)                 # only pairs of weeks that both exist
            a, b = np.where(both, a, np.nan), np.where(both, b, np.nan)
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                a = a - np.nanmean(a, 1, keepdims=True)
                b = b - np.nanmean(b, 1, keepdims=True)
                num = np.nansum(a * b, 1)
                den = np.sqrt(np.nansum(a * a, 1) * np.nansum(b * b, 1))
                res[k] = float(np.nanmedian(num / np.where(den > 0, den, np.nan)))
        return res
    acf = median_acf("units_sold_observed")
    acf_real = median_acf("units_sold")
    out["autocorrelation_median"] = {k: round(acf[k], 3) for k in (1, 2, 4, 8, 12, 13, 26, 52)}
    out["autocorrelation_median_real_m5_sales"] = {k: round(acf_real[k], 3) for k in (1, 2, 4, 8, 12, 13, 26, 52)}
    out["autocorrelation_note"] = ("Recorded sales (what the model sees) vs real M5 sales. Simulated stock-outs follow "
                                   "high-demand weeks, which weakens the 1-week link; real M5 sales keep their own "
                                   "stock-out runs, persistent low stretches that raise it.")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ks = np.arange(1, 61)
    ax.bar(ks, [acf[k] for k in ks], color=["#AFA9EC" if k < 12 else "#1D9E75" for k in ks], label="Recorded sales (model input)")
    ax.plot(ks, [acf_real[k] for k in ks], color="#444441", lw=1.2, label="Real M5 sales")
    ax.axvline(11.5, color="#A32D2D", lw=1, ls="--")
    top = max(max(acf.values()), max(acf_real.values()))
    ax.text(12.3, top * 0.72, "known at every horizon 1–12 →", color="#0F6E56", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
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


EXTRA_COLS = ["sku_id", "store_id", "dept_id", "category_id", "week_id", "week_start", "fiscal_year", "fiscal_week",
              "is_partial_week", "units_sold", "sell_price", "is_promo", "true_is_promo", "true_promo_scope",
              "true_demand_multiplier", "demand_true", "true_lost_units", "true_stockout_days", "listed_days", "is_ranged",
              "demand_imputed_days"]


def extra_analyses(out: dict) -> None:
    """Part 2: stores, week-of-year seasonality, real price response, promotion timing, stock-outs.

    Loads only the columns it needs, to keep memory low on 6.7M rows."""
    p = pd.read_parquet(PROC / "weekly_panel_final.parquet", columns=EXTRA_COLS)
    p = p[~p["is_partial_week"] & p["is_ranged"]].sort_values(["store_id", "sku_id", "week_id"]).reset_index(drop=True)
    p["series"] = pd.factorize(p["store_id"].astype(str) + "|" + p["sku_id"].astype(str))[0]
    store_colors = {"CA": "#185FA5", "TX": "#D85A30", "WI": "#1D9E75"}

    # ---------- 11. stores and states: growth and mix (real sales) ----------
    sy = p[p["fiscal_year"].between(2012, 2015)].groupby(["store_id", "fiscal_year"], observed=True)["units_sold"].sum().unstack()
    idx = sy.div(sy[2012], axis=0) * 100
    mix = p.groupby(["store_id", "category_id"], observed=True)["units_sold"].sum().unstack()
    mix = mix.div(mix.sum(axis=1), axis=0)
    wk_store = p.groupby(["week_start", "store_id"], observed=True)["units_sold"].sum().unstack()
    out["stores"] = {
        "growth_2012_to_2015_pct": (idx[2015] - 100).round(1).to_dict(),
        "foods_share": mix["FOODS"].round(3).to_dict(),
        "weekly_units_cv": (wk_store.std() / wk_store.mean()).round(3).to_dict(),
    }
    roll = wk_store.rolling(13, center=True).mean()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for st in roll.columns:
        ax.plot(roll.index, roll[st] / 1000, lw=1.3, color=store_colors[st[:2]], alpha=0.95 if st in ("CA_2", "CA_3", "WI_2") else 0.45)
        ax.text(roll.index[-8], roll[st].dropna().iloc[-1] / 1000, st, fontsize=8, color=store_colors[st[:2]], va="center")
    ax.set_ylabel("Units per week (thousands, 13-week average)")
    ax.set_title("Stores grow at different speeds (colour = state: CA blue, TX orange, WI green)", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "05_store_trends.png")
    plt.close(fig)

    # ---------- 12. week-of-year seasonality (real sales, full years) ----------
    full = p[p["fiscal_year"].between(2012, 2015)]
    wy = full.groupby(["fiscal_year", "fiscal_week", "category_id"], observed=True)["units_sold"].sum().reset_index()
    wy["rel"] = wy["units_sold"] / wy.groupby(["fiscal_year", "category_id"], observed=True)["units_sold"].transform("mean")
    season = wy.groupby(["fiscal_week", "category_id"], observed=True)["rel"].mean().unstack()
    season = season.loc[season.index <= 52]
    out["seasonality_week_of_year"] = {
        c: {"peak_week": int(season[c].idxmax()), "peak": round(float(season[c].max()), 3),
            "trough_week": int(season[c].idxmin()), "trough": round(float(season[c].min()), 3)} for c in season.columns}
    out["seasonality_note"] = "Fiscal week 1 starts in late January/early February (Walmart fiscal year)"
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for c in season.columns:
        ax.plot(season.index, season[c], color=CAT_COLORS[c], lw=1.4, label=c.title())
    ax.axhline(1, color="#888780", lw=0.8)
    ax.set_xlabel("Fiscal week (week 1 ≈ early February)")
    ax.set_ylabel("× average week")
    ax.set_title("Yearly pattern: average of 2012–2015, by category (real M5 sales)", loc="left")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(FIG / "06_week_of_year_seasonality.png")
    plt.close(fig)

    # ---------- 13. real price changes vs real sales ----------
    r = p[["series", "week_id", "sell_price", "units_sold"]].copy()
    med_price = r.groupby("series")["sell_price"].transform("median")
    med_units = r.groupby("series")["units_sold"].transform("mean")
    r = r[med_units > 0.5]
    r["price_vs_median"] = r["sell_price"] / med_price
    r["units_vs_mean"] = r["units_sold"] / med_units
    bins = [0, 0.8, 0.9, 0.97, 1.03, 1.1, 1.2, 10]
    labels = ["< −20%", "−20 to −10%", "−10 to −3%", "±3%", "+3 to +10%", "+10 to +20%", "> +20%"]
    r["band"] = pd.cut(r["price_vs_median"], bins, labels=labels)
    band = r.groupby("band", observed=True).agg(sales=("units_vs_mean", "mean"), weeks=("units_vs_mean", "size"))
    r["lp"] = np.log(r["sell_price"]) - np.log(med_price.loc[r.index])
    r["lu"] = np.log1p(r["units_sold"])
    r["lu"] = r["lu"] - r.groupby("series")["lu"].transform("mean")
    slope = float(np.cov(r["lp"], r["lu"])[0, 1] / np.var(r["lp"]))
    out["real_price_response"] = {"sales_by_price_band": band.round(3).to_dict(orient="index"),
                                  "within_series_log_slope": round(slope, 3),
                                  "note": "Real M5 prices vs real sales, products averaging > 0.5 units/week; descriptive, not causal"}
    fig, ax = plt.subplots(figsize=(8, 3.3))
    ax.bar(range(len(band)), band["sales"], color=["#1D9E75" if "−" in l else ("#888780" if l == "±3%" else "#D85A30") for l in band.index])
    ax.axhline(1, color="#888780", lw=0.8)
    ax.set_xticks(range(len(band)), band.index, fontsize=9)
    ax.set_xlabel("Price vs the product's usual (median) price")
    ax.set_ylabel("Sales × product's average")
    ax.set_title(f"Real M5: below its usual price a product sells more (within-product slope {slope:.2f}; descriptive)", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "07_real_price_vs_sales.png")
    plt.close(fig)

    # ---------- 14. promotion timing: lift, dip after, and neighbours ----------
    flag = p["true_is_promo"].to_numpy()
    key = add_segments(p).to_numpy()               # never look across a gap
    same = lambda k: np.r_[key[k:] == key[:-k], np.zeros(k, bool)] if k > 0 else np.r_[np.zeros(-k, bool), key[:k] == key[-k:]]
    start = flag & ~np.r_[False, flag[:-1] & (key[1:] == key[:-1])]
    starts = np.flatnonzero(start)
    dem = p["demand_true"].to_numpy(float)
    W = len(p)
    pre = np.full(len(starts), np.nan)
    ok = np.ones(len(starts), bool)
    vals = []
    for k in range(-6, -2):
        j = starts + k
        good = (j >= 0) & (key[np.clip(j, 0, W - 1)] == key[starts]) & ~flag[np.clip(j, 0, W - 1)]
        ok &= good
        vals.append(np.where(good, dem[np.clip(j, 0, W - 1)], np.nan))
    pre = np.nanmean(np.vstack(vals), 0)
    ok &= pre > 0
    event = {}
    for k in range(-2, 7):
        j = np.clip(starts + k, 0, W - 1)
        good = ok & (key[j] == key[starts])
        event[k] = float(dem[j][good].sum() / pre[good].sum())
    # aligned on the last promotion week, to show the dip after it ends
    end = flag & ~np.r_[flag[1:] & (key[1:] == key[:-1]), False]
    ends = np.flatnonzero(end)
    run_start = np.maximum.accumulate(np.where(start, np.arange(W), 0))[ends]
    pre_e = np.full(len(ends), np.nan)
    pre_map = dict(zip(starts[ok], pre[ok]))
    pre_e = np.array([pre_map.get(s0, np.nan) for s0 in run_start])
    ok_e = ~np.isnan(pre_e)
    after_end = {}
    for k in range(0, 5):
        j = np.clip(ends + k, 0, W - 1)
        good = ok_e & (key[j] == key[ends]) & ((k == 0) | ~flag[j])
        after_end[k] = float(dem[j][good].sum() / pre_e[good].sum())
    out["promotion_timing"] = {"weeks_relative_to_promo_start_vs_pre_level": {str(k): round(v, 3) for k, v in event.items()},
                               "weeks_after_promo_end_vs_pre_level": {str(k): round(v, 3) for k, v in after_end.items()},
                               "promotions_measured": int(ok.sum())}
    sd = p.groupby(["store_id", "dept_id", "week_id"], observed=True)["true_is_promo"].transform("mean")
    non = ~p["true_is_promo"] & (p["true_demand_multiplier"] <= 1.0) & (p["demand_imputed_days"] == 0)
    cann = p[non].assign(share=sd[non]).groupby(pd.cut(sd[non], [-0.01, 0.0, 0.05, 0.1, 1.0], labels=["0%", "0–5%", "5–10%", ">10%"]),
                                                observed=True).apply(lambda d: d["demand_true"].sum() / d["units_sold"].sum(), include_groups=False)
    out["promotion_timing"]["neighbour_demand_vs_real_by_share_of_dept_promoted"] = cann.round(4).to_dict()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True, gridspec_kw={"width_ratios": [9, 5]})
    ks = list(event)
    ax.bar(ks, [event[k] for k in ks], color=["#D3D1C7" if k < 0 else "#534AB7" for k in ks])
    ax.axhline(1, color="#888780", lw=0.8)
    ax.set_xlabel("Weeks from promotion start")
    ax.set_ylabel("True demand × pre-promotion level")
    ax.set_title("Lined up by start: lift fades", loc="left")
    ke = list(after_end)
    ax2.bar(ke, [after_end[k] for k in ke], color=["#534AB7"] + ["#D85A30"] * (len(ke) - 1))
    ax2.axhline(1, color="#888780", lw=0.8)
    ax2.set_xlabel("Weeks after the last promotion week")
    ax2.set_title("Lined up by end: dip after", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "08_promotion_event_study.png")
    plt.close(fig)

    # ---------- 15. how promotions are spread ----------
    out["promotion_spread"] = {
        "recorded_promo_week_share_by_category": p.groupby("category_id", observed=True)["is_promo"].mean().round(4).to_dict(),
        "recorded_promo_week_share_by_year": p.groupby("fiscal_year")["is_promo"].mean().round(4).to_dict(),
        "true_promo_weeks_by_scope": p.loc[p["true_is_promo"], "true_promo_scope"].value_counts(normalize=True).round(3).to_dict(),
        "recorded_promo_week_share_by_store": p.groupby("store_id", observed=True)["is_promo"].mean().round(4).to_dict(),
    }

    # ---------- 16. stock-outs by store and over time ----------
    so = p.assign(q=p["week_start"].dt.to_period("Q"))
    by_q = so.groupby(["q", "category_id"], observed=True).apply(
        lambda d: d["true_lost_units"].sum() / d["demand_true"].sum(), include_groups=False).unstack()
    by_store = p.groupby("store_id", observed=True).apply(lambda d: pd.Series({
        "stockout_day_share": d["true_stockout_days"].sum() / d["listed_days"].sum(),
        "lost_demand_share": d["true_lost_units"].sum() / d["demand_true"].sum(),
        "lost_units": float(d["true_lost_units"].sum())}), include_groups=False)
    out["stockouts"] = {"by_store": by_store.round(4).to_dict(orient="index"),
                        "lost_demand_share_first_vs_last_year": {
                            "2012": float(p.loc[p["fiscal_year"] == 2012, "true_lost_units"].sum() / p.loc[p["fiscal_year"] == 2012, "demand_true"].sum()),
                            "2015": float(p.loc[p["fiscal_year"] == 2015, "true_lost_units"].sum() / p.loc[p["fiscal_year"] == 2015, "demand_true"].sum())}}
    fig, ax = plt.subplots(figsize=(9, 3.3))
    for c in by_q.columns:
        ax.plot(by_q.index.to_timestamp(), by_q[c] * 100, color=CAT_COLORS[c], marker="o", ms=3, lw=1.2, label=c.title())
    ax.set_ylabel("% of demand lost to stock-outs")
    ax.set_title("Lost sales by quarter and category (synthetic stock layer)", loc="left")
    ax.legend(frameon=False, ncol=3)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(FIG / "09_lost_sales_by_quarter.png")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    # Two parts in separate processes keep peak memory low on 6.7M rows:
    #   python scripts/run_eda.py          -> part 1 (writes eda_summary.json)
    #   python scripts/run_eda.py --part2  -> part 2 (adds to eda_summary.json)
    if "--part2" in sys.argv:
        summary = json.loads((REP / "eda_summary.json").read_text())
        extra_analyses(summary)
        (REP / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=float))
        print("part 2 done")
    else:
        main()
