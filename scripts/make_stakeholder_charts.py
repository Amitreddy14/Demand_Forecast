"""Stakeholder chart set for the EDA: one plain-language message per chart.

Usage:  python scripts/make_stakeholder_charts.py
Reads reports/eda_summary.json (and the final dataset for the monthly pattern) and writes
reports/figures/stakeholder/S01..S13.png.

Design rules (shared with the technical figures 01-10, which stay for the appendix):
- the title states the finding; the subtitle says what is measured, in plain words
- simple forms only: ranked bars, diverging bars around "normal", one heatmap
- one colour for one series; blue above normal / red below normal; values printed on the bars
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures" / "stakeholder"
EDA = json.loads((ROOT / "reports" / "eda_summary.json").read_text())

BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b9b9b9"
DIVERGING = LinearSegmentedColormap.from_list("div", [RED, "#f6b3b3", "#efefef", "#9dc8f7", BLUE])

plt.rcParams.update({
    "font.family": "Inter", "font.size": 11, "text.color": INK, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlelocation": "left",
    "figure.dpi": 100, "savefig.dpi": 200,
})


def frame(title: str, subtitle: str, source: str, size=(10, 5.0)):
    fig = plt.figure(figsize=size)
    fig.text(0.04, 0.95, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.04, 0.875, subtitle, fontsize=11, color=INK2, va="top")
    fig.text(0.04, 0.025, source, fontsize=8.5, color=INK2, va="bottom")
    return fig


def clean(ax, value_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if value_axis == "x":
        ax.spines["left"].set_visible(False)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.tick_params(axis="y", length=0, labelsize=11.5, labelcolor=INK)
    else:
        ax.spines["left"].set_visible(False)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.tick_params(axis="x", length=0, labelsize=11, labelcolor=INK)
    ax.set_axisbelow(True)
    ax.tick_params(axis=("x" if value_axis == "x" else "y"), labelsize=10)


def pct(v, signed=True):
    r = round(v)
    if not signed:
        return f"{r:.0f}%"
    return "0%" if r == 0 else f"{r:+.0f}%"


def hbar_diverging(ax, labels, values, fmt=pct, xlim=None):
    """Horizontal bars around 0 (% vs normal): blue above, red below, value printed at the end."""
    y = np.arange(len(labels))[::-1]
    colors = [BLUE if v >= 0 else RED for v in values]
    ax.barh(y, values, height=0.62, color=colors)
    ax.axvline(0, color=INK2, lw=1)
    span = max(abs(min(values)), abs(max(values)))
    for yi, v in zip(y, values):
        ax.text(v + (span * 0.025 if v >= 0 else -span * 0.025), yi, fmt(v), va="center",
                ha="left" if v >= 0 else "right", fontsize=11, fontweight="bold", color=INK)
    ax.set_yticks(y, labels)
    lo, hi = xlim if isinstance(xlim, tuple) else ((-(xlim or span * 1.3)), (xlim or span * 1.3))
    ax.set_xlim(lo if min(values) < 0 else -span * 0.05, hi)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "normal"))
    clean(ax, "x")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- charts
def s01_growth():
    t = EDA["trend"]["units_by_fiscal_year"]
    years = ["2011", "2012", "2013", "2014", "2015"]
    v = np.array([t[y] for y in years]) / 1e6
    fig = frame("Sales grew 15% between 2012 and 2015",
                "Units sold per year across the 10 stores (millions). Retail years run February to January.",
                "Source: M5 Walmart sales, 10 stores, fiscal years 2011–2015 (2016 is a part year and is not shown).")
    ax = fig.add_axes([0.08, 0.17, 0.88, 0.62])
    colors = [NEUTRAL, BLUE, BLUE, BLUE, BLUE]
    ax.bar(years, v, width=0.6, color=colors)
    for x, val in zip(years, v):
        ax.text(x, val + 0.25, f"{val:.1f}M", ha="center", fontsize=12, fontweight="bold")
    ax.set_ylim(0, v.max() * 1.18)
    ax.set_yticks([])
    clean(ax, "y")
    ax.yaxis.grid(False)
    ax.set_ylim(0, v.max() * 1.32)
    ax.annotate("", xy=(4, v.max() * 1.14), xytext=(1, v.max() * 1.14),
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1.2))
    ax.text(2.5, v.max() * 1.18, "+15% in three years", ha="center", fontsize=12, color=INK, fontweight="bold")
    ax.set_xticks(range(5), ["2011\n(range still growing)", "2012", "2013", "2014", "2015"])
    save(fig, "S01_sales_growth.png")


def s02_category_mix():
    sh = EDA["volume_share"]["category"]
    cats = [("FOODS", "Food & grocery"), ("HOUSEHOLD", "Household"), ("HOBBIES", "Hobbies")]
    fig = frame("Food is 7 of every 10 units sold",
                "Share of all units sold, 2011–2016",
                "Source: M5 Walmart sales, 10 stores. Forecast errors on food therefore matter most for cost.", size=(10, 4.2))
    ax = fig.add_axes([0.22, 0.17, 0.72, 0.58])
    labels = [c[1] for c in cats]
    vals = [sh[c[0]] * 100 for c in cats]
    y = np.arange(3)[::-1]
    ax.barh(y, vals, height=0.6, color=BLUE)
    for yi, v in zip(y, vals):
        ax.text(v + 1, yi, f"{v:.0f}%", va="center", fontsize=13, fontweight="bold")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 85)
    ax.set_xticks([])
    clean(ax, "x")
    ax.xaxis.grid(False)
    ax.spines["bottom"].set_visible(False)
    save(fig, "S02_category_mix.png")


def s03_concentration():
    top = EDA["pareto"]["top_20pct_series_volume_share"] * 100
    bot = EDA["pareto"]["bottom_50pct_series_volume_share"] * 100
    mid = 100 - top - bot
    fig = frame("A fifth of products make 71% of sales",
                "Share of units sold by product-store, ranked from best to slowest seller",
                "Source: M5 sales, 30,490 product-store combinations. Fast sellers drive cost; slow sellers are many but small.",
                size=(10, 4.2))
    ax = fig.add_axes([0.25, 0.17, 0.69, 0.58])
    labels = ["Top 20% of products", "Next 30%", "Slowest 50%"]
    vals = [top, mid, bot]
    y = np.arange(3)[::-1]
    ax.barh(y, vals, height=0.6, color=[BLUE, NEUTRAL, NEUTRAL])
    for yi, v in zip(y, vals):
        ax.text(v + 1, yi, f"{v:.0f}% of units", va="center", fontsize=12.5, fontweight="bold")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 95)
    ax.set_xticks([])
    clean(ax, "x")
    ax.xaxis.grid(False)
    ax.spines["bottom"].set_visible(False)
    save(fig, "S03_sales_concentration.png")


def s04_stores():
    g = EDA["stores"]["growth_2012_to_2015_pct"]
    order = sorted(g, key=g.get, reverse=True)
    fig = frame("Stores grow at very different speeds",
                "Change in units sold per store, 2012 to 2015",
                "Source: M5 sales. Three stores also jumped to a new level suddenly (WI_2 2012, WI_1 late 2012, CA_2 2015), "
                "so the forecast weights recent weeks.", size=(10, 5.4))
    ax = fig.add_axes([0.1, 0.12, 0.84, 0.7])
    hbar_diverging(ax, order, [g[s] for s in order], xlim=(-30, 85))
    save(fig, "S04_store_growth.png")


def s05_seasonality():
    p = pd.read_parquet(ROOT / "data/processed/weekly_panel_final.parquet",
                        columns=["category_id", "week_start", "units_sold", "is_partial_week", "is_ranged"])
    p = p[~p["is_partial_week"] & p["is_ranged"]]
    w = (p.groupby(["category_id", "week_start"], observed=True)["units_sold"].sum()
         .reset_index().sort_values(["category_id", "week_start"]))
    # each week vs the centred 53-week average around it, so growth during the year is not read as season
    w["trend"] = w.groupby("category_id", observed=True)["units_sold"].transform(
        lambda x: x.rolling(53, center=True, min_periods=53).mean())
    w = w.dropna(subset=["trend"])
    w["idx"] = w["units_sold"] / w["trend"]
    w["month"] = w["week_start"].dt.month
    grid = w.groupby(["category_id", "month"], observed=True)["idx"].mean().unstack() * 100 - 100
    grid = grid.loc[["FOODS", "HOUSEHOLD", "HOBBIES"]]
    names = {"FOODS": "Food & grocery", "HOUSEHOLD": "Household", "HOBBIES": "Hobbies"}
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig = frame("Each category has its own yearly rhythm",
                "Average weekly sales in each month vs the category's level around that time (growth removed)",
                "Source: M5 sales, weeks from late July 2011 to mid-November 2015 averaged. December includes Christmas Day, when stores are closed.",
                size=(10, 4.4))
    ax = fig.add_axes([0.17, 0.2, 0.8, 0.55])
    lim = 15
    ax.imshow(grid.to_numpy(), cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(12):
            v = grid.iat[i, j]
            ax.text(j, i, pct(v), ha="center", va="center", fontsize=10.5,
                    color="white" if abs(v) >= 9 else INK, fontweight="bold" if abs(v) >= 5 else "normal")
    ax.set_xticks(range(12), months)
    ax.set_yticks(range(3), [names[c] for c in grid.index])
    ax.tick_params(length=0, labelsize=11, labelcolor=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 12), minor=True)
    ax.set_yticks(np.arange(-0.5, 3), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    fig.text(0.97, 0.12, "blue = above the usual level · red = below", fontsize=9, color=INK2, ha="right")
    save(fig, "S05_yearly_rhythm.png")
    return grid


def s06_events():
    e = EDA["events"]
    w = EDA["volume_share"]["category"]
    names = {"SuperBowl": "Super Bowl", "NBAFinalsStart": "NBA Finals", "ValentinesDay": "Valentine's Day",
             "IndependenceDay": "Independence Day", "Cinco De Mayo": "Cinco de Mayo", "OrthodoxChristmas": "Orthodox Christmas",
             "PresidentsDay": "Presidents' Day", "NewYear": "New Year", "MemorialDay": "Memorial Day",
             "Halloween": "Halloween", "Thanksgiving": "Thanksgiving", "Christmas": "Christmas"}
    eff = {names[k]: sum(v[c] * w[c] for c in v) / sum(w[c] for c in v) * 100 - 100 for k, v in e.items() if k in names}
    order = sorted(eff, key=eff.get, reverse=True)
    fig = frame("Sporting events lift sales; big family holidays lower them",
                "Sales in the event week vs a normal week (all categories, weighted by volume)",
                "Source: M5 sales 2011–2016, events from the M5 calendar. Christmas: stores close for a day. "
                "These weeks are flagged so the forecast knows them in advance.", size=(10, 5.6))
    ax = fig.add_axes([0.21, 0.12, 0.74, 0.7])
    hbar_diverging(ax, order, [eff[k] for k in order], xlim=(-18, 14))
    save(fig, "S06_event_effects.png")


def s07_snap():
    s = EDA["snap_foods"]
    days = [str(d) for d in range(8)]
    vals = [(s[d] - 1) * 100 for d in days]
    fig = frame("Food-benefit (SNAP) days add up to 8% to grocery sales",
                "Grocery sales in a week by number of SNAP benefit days in it, vs that store's average week",
                "Source: M5 sales and SNAP calendar (benefits paid on set days each month, by state). "
                "Known in advance, so the forecast uses it.", size=(10, 4.8))
    ax = fig.add_axes([0.08, 0.14, 0.88, 0.62])
    x = np.arange(8)
    ax.bar(x, vals, width=0.62, color=[BLUE if v >= 0 else RED for v in vals])
    ax.axhline(0, color=INK2, lw=1)
    for xi, v in zip(x, vals):
        ax.text(xi, v + (0.4 if v >= 0 else -0.4), pct(v), ha="center", va="bottom" if v >= 0 else "top",
                fontsize=11.5, fontweight="bold")
    ax.set_xticks(x, [f"{d} day{'s' if d != '1' else ''}" for d in days])
    ax.set_ylim(-9, 11)
    ax.set_yticks([])
    clean(ax, "y")
    ax.yaxis.grid(False)
    ax.text(-0.45, 0.3, "store's average week", fontsize=9, color=INK2, va="bottom")
    save(fig, "S07_snap_days.png")


def s08_promo_lift():
    lb = EDA["promotions"]["lift_by_mechanic"]
    names = {"TPR": "Price cut only", "multibuy": "Multi-buy (e.g. 2 for $5)", "display": "In-store display",
             "feature": "Flyer / ad feature", "feature_display": "Flyer + display"}
    order = sorted(lb, key=lambda k: lb[k]["true_demand"])
    vals = [(lb[k]["true_demand"] - 1) * 100 for k in order]
    fig = frame("Promotions add sales, and the type of promotion matters most",
                "Extra units sold in a promotion week vs the product's normal week",
                "Source: synthetic promotion layer anchored to real promotion results (dunnhumby). "
                "Measured on true demand, before empty shelves cut sales.", size=(10, 5.0))
    ax = fig.add_axes([0.25, 0.12, 0.7, 0.68])
    y = np.arange(len(order))
    ax.barh(y, vals, height=0.6, color=BLUE)
    for yi, v in zip(y, vals):
        ax.text(v + 3, yi, f"+{v:.0f}%", va="center", fontsize=12.5, fontweight="bold")
    ax.set_yticks(y, [names[k] for k in order])
    ax.set_xlim(0, max(vals) * 1.18)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"+{v:.0f}%"))
    clean(ax, "x")
    save(fig, "S08_promotion_lift.png")


def s09_promo_timing():
    st = EDA["promotion_timing"]["weeks_relative_to_promo_start_vs_pre_level"]
    en = EDA["promotion_timing"]["weeks_after_promo_end_vs_pre_level"]
    labels = ["2 weeks\nbefore", "1 week\nbefore", "Promo\nweek 1", "Promo\nweek 2", "Promo\nweek 3", "Week after\nit ends"]
    vals = [st["-2"], st["-1"], st["0"], st["1"], st["2"], en["1"]]
    vals = [(v - 1) * 100 for v in vals]
    fig = frame("The boost is biggest in week one, and sales dip right after",
                "Sales vs the product's level before the promotion",
                "Source: synthetic promotion layer, 152,865 promotions. The dip happens because shoppers stocked up.",
                size=(10, 5.0))
    ax = fig.add_axes([0.08, 0.19, 0.88, 0.58])
    x = np.arange(len(vals))
    colors = [NEUTRAL, NEUTRAL, BLUE, BLUE, BLUE, RED]
    ax.bar(x, vals, width=0.6, color=colors)
    ax.axhline(0, color=INK2, lw=1)
    for xi, v in zip(x, vals):
        ax.text(xi, v + (2 if v >= 0 else -2), pct(v), ha="center", va="bottom" if v >= 0 else "top",
                fontsize=12, fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylim(-25, 105)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "normal"))
    clean(ax, "y")
    save(fig, "S09_promotion_timing.png")


def s10_price():
    b = EDA["real_price_response"]["sales_by_price_band"]
    names = {"< −20%": "More than 20% below usual", "−20 to −10%": "10–20% below", "−10 to −3%": "3–10% below",
             "±3%": "Usual price (±3%)", "+3 to +10%": "3–10% above", "+10 to +20%": "10–20% above",
             "> +20%": "More than 20% above usual"}
    keys = list(names)
    vals = [(b[k]["sales"] - 1) * 100 for k in keys]
    fig = frame("When the price is lower, more units sell",
                "Weekly sales vs the product's average, by how far the price is from its usual level (real prices)",
                "Source: M5 real prices and sales. Shows how sales move with price; it is not a measured price elasticity.",
                size=(10, 5.2))
    ax = fig.add_axes([0.27, 0.12, 0.68, 0.7])
    hbar_diverging(ax, [names[k] for k in keys], vals, xlim=28)
    save(fig, "S10_price_response.png")


def s11_lost_sales():
    ls = EDA["promotions"]["lost_demand_share"]
    vals = [ls["promo"] * 100, ls["other"] * 100]
    fig = frame("Empty shelves cost twice as much during promotions",
                "Share of customer demand lost because the product was out of stock",
                "Source: synthetic stock layer (daily replenishment simulation; 93% of demand is met overall).",
                size=(10, 4.2))
    ax = fig.add_axes([0.22, 0.17, 0.72, 0.56])
    y = np.array([1, 0])
    ax.barh(y, vals, height=0.55, color=[ORANGE, NEUTRAL])
    for yi, v in zip(y, vals):
        ax.text(v + 0.3, yi, f"{v:.1f}% lost", va="center", fontsize=13, fontweight="bold")
    ax.set_yticks(y, ["Promotion weeks", "Other weeks"])
    ax.set_xlim(0, 17)
    ax.set_xticks([])
    clean(ax, "x")
    ax.xaxis.grid(False)
    ax.spines["bottom"].set_visible(False)
    save(fig, "S11_lost_sales.png")


def s12_recorded_vs_true():
    lb = EDA["promotions"]["lift_by_mechanic"]
    names = {"TPR": "Price cut only", "multibuy": "Multi-buy", "display": "In-store display",
             "feature": "Flyer / ad feature", "feature_display": "Flyer + display"}
    order = sorted(lb, key=lambda k: lb[k]["true_demand"])
    true = np.array([(lb[k]["true_demand"] - 1) * 100 for k in order])
    rec = np.array([(lb[k]["observed"] - 1) * 100 for k in order])
    fig = frame("Sales records understate what promotions really do",
                "Extra units in a promotion week: what customers wanted vs what the sales records show",
                "Source: synthetic layers. The gap is demand lost to empty shelves, so a forecast trained on sales alone "
                "under-plans promotions.", size=(10, 5.2))
    ax = fig.add_axes([0.22, 0.12, 0.74, 0.66])
    y = np.arange(len(order)) * 1.0
    h = 0.36
    ax.barh(y + h / 2 + 0.02, true, height=h, color=BLUE, label="Customer demand")
    ax.barh(y - h / 2 - 0.02, rec, height=h, color=ORANGE, label="Recorded sales")
    for yi, t, r in zip(y, true, rec):
        ax.text(t + 2.5, yi + h / 2 + 0.02, f"+{t:.0f}%", va="center", fontsize=10.5, fontweight="bold")
        ax.text(r + 2.5, yi - h / 2 - 0.02, f"+{r:.0f}%", va="center", fontsize=10.5)
    ax.set_yticks(y, [names[k] for k in order])
    ax.set_xlim(0, true.max() * 1.2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"+{v:.0f}%"))
    clean(ax, "x")
    ax.legend(loc="lower right", frameon=False, fontsize=10.5)
    save(fig, "S12_recorded_vs_true.png")


def s13_memory():
    a = EDA["autocorrelation_median_real_m5_sales"]
    labels = ["Last week", "4 weeks ago", "12 weeks ago", "A year ago"]
    keys = ["1", "4", "12", "52"]
    vals = [a[k] * 100 for k in keys]
    fig = frame("Recent sales say a lot about next week, little about next quarter",
                "How closely this week's sales follow the same product's sales in an earlier week (0 = no link, 100 = same pattern)",
                "Source: M5 real sales, top-half sellers (median correlation of log weekly sales). "
                "This is why long-range forecasts lean on planned prices, promotions and the calendar.", size=(10, 4.8))
    ax = fig.add_axes([0.08, 0.14, 0.88, 0.62])
    x = np.arange(4)
    ax.bar(x, vals, width=0.55, color=[BLUE, BLUE, NEUTRAL, NEUTRAL])
    for xi, v in zip(x, vals):
        ax.text(xi, v + 1, f"{v:.0f}", ha="center", fontsize=14, fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 60)
    ax.set_yticks([])
    clean(ax, "y")
    ax.yaxis.grid(False)
    save(fig, "S13_recent_vs_old_sales.png")


if __name__ == "__main__":
    s01_growth(); s02_category_mix(); s03_concentration(); s04_stores()
    g = s05_seasonality()
    print((g.round(1)).to_string())
    s06_events(); s07_snap(); s08_promo_lift(); s09_promo_timing(); s10_price(); s11_lost_sales()
    s12_recorded_vs_true(); s13_memory()
    print("written to", OUT)
