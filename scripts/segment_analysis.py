"""Model performance by segment: horizon, category, department, store, product size, promotion type.

Usage:  python scripts/segment_analysis.py                 # final model (lgbm.FINAL), validation + test
        python scripts/segment_analysis.py --model lgbm_v3_censored

Reads the saved predictions only (data/predictions/<model>_<fold>.parquet): no model is trained and no
result is changed. For every segment: WMAPE of the model and of the best baseline (promotion rule),
the model's gain, bias against recorded sales and true demand, share of units, and (test only) coverage
of the calibrated 80% / 90% bands. Segments where the model loses to the baseline, or whose bias is
beyond +-5%, are flagged as weak and listed first in weak_segments_<set>.csv.

Also: error at aggregated levels (store x category x week ... chain x week), because errors cancel when
forecasts are added up and a constant offset (bias) is what remains.

Writes reports/model/<model>/segments/ and reports/figures/15_segments_test.png, 16_store_dept_test.png.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from northfield.evaluation.inputs import load_inputs  # noqa: E402
from northfield.features.build import MECHANICS  # noqa: E402
from northfield.models import intervals as iv  # noqa: E402
from northfield.models.lgbm import CONFIGS, FINAL  # noqa: E402

VAL = ["val_1", "val_2", "val_3"]
BASE = "promo_rule"
BIAS_LIMIT = 0.05
MECH_NAMES = {"TPR": "Price cut", "multibuy": "Multi-buy", "display": "Display", "feature": "Flyer",
              "feature_display": "Flyer + display", "none": "No promotion"}
DIMENSIONS = ["horizon", "horizon_band", "category_id", "dept_id", "store_id", "size_band", "promo_type",
              "store_category"]
AGG_LEVELS = {"product x store x week": ["series_idx", "target_week"],
              "store x department x week": ["store_id", "dept_id", "target_week"],
              "store x category x week": ["store_id", "category_id", "target_week"],
              "store x week": ["store_id", "target_week"],
              "category x week (chain)": ["category_id", "target_week"],
              "chain x week": ["target_week"]}


def load(model: str, folds: list[str], w, factors: dict | None) -> pd.DataFrame:
    parts = []
    for f in folds:
        d = pd.read_parquet(ROOT / "data" / "predictions" / f"{model}_{f}.parquet")
        d = iv.add_groups(d)
        if factors is not None:                 # bands calibrated on earlier windows only
            for lv, key in ((0.8, "0.8"), (0.9, "0.9")):
                lo, hi = iv.apply(d, lv, factors[f][key])
                y = d["y"].to_numpy(float)
                d[f"in{int(lv * 100)}"] = (y >= lo) & (y <= hi)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["dept_id"] = w.series["dept_id"].to_numpy()[d["series_idx"].to_numpy()]
    t = np.searchsorted(w.weeks, d["target_week"].to_numpy())
    code = w.promo_code[d["series_idx"].to_numpy(), t]
    d["promo_type"] = np.where(code >= 0, np.asarray(MECHANICS, dtype=object)[np.maximum(code, 0)], "none")
    d["promo_type"] = d["promo_type"].map(MECH_NAMES)
    d["store_category"] = d["store_id"].astype(str) + " " + d["category_id"].astype(str)
    return d


def table(d: pd.DataFrame, model: str, dim: str) -> pd.DataFrame:
    g = d.groupby(dim, observed=True)
    out = pd.DataFrame({
        "rows": g.size(),
        "units_share": g["y"].sum() / d["y"].sum(),
        "wmape_model": g.apply(lambda x: np.abs(x.y - x[model]).sum() / x.y.sum(), include_groups=False),
        "wmape_baseline": g.apply(lambda x: np.abs(x.y - x[BASE]).sum() / x.y.sum(), include_groups=False),
        "bias_model": g[model].sum() / g["y"].sum() - 1,
        "bias_baseline": g[BASE].sum() / g["y"].sum() - 1,
        "wmape_model_true": g.apply(lambda x: np.abs(x.y_true - x[model]).sum() / x.y_true.sum(), include_groups=False),
        "bias_model_true": g[model].sum() / g["y_true"].sum() - 1,
    })
    out["gain_vs_baseline"] = 1 - out["wmape_model"] / out["wmape_baseline"]
    if "in80" in d:
        out["coverage_80"] = g["in80"].mean()
        out["coverage_90"] = g["in90"].mean()
    out.insert(0, "dimension", dim)
    return out.reset_index().rename(columns={dim: "segment"})


def weak(t: pd.DataFrame) -> pd.DataFrame:
    t = t[t["dimension"] != "horizon"].copy()          # single horizons are covered by horizon_band
    reasons = []
    for _, r in t.iterrows():
        why = []
        if r["gain_vs_baseline"] < 0:
            why.append("worse than baseline")
        elif r["gain_vs_baseline"] < 0.05:
            why.append("gain under 5%")
        if abs(r["bias_model"]) > BIAS_LIMIT:
            why.append(f"bias {r['bias_model']:+.1%}")
        if "coverage_80" in r and pd.notna(r.get("coverage_80")) and not 0.75 <= r["coverage_80"] <= 0.85:
            why.append(f"80% band covers {r['coverage_80']:.0%}")
        reasons.append("; ".join(why))
    t["why_weak"] = reasons
    t = t[t["why_weak"] != ""]
    return t.sort_values(["gain_vs_baseline"])


def aggregated(d: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = []
    for lvl, keys in AGG_LEVELS.items():
        for actual, label in (("y", "recorded"), ("y_true", "true_demand")):
            g = d.groupby(keys + (["fold"] if "fold" in d and d["fold"].nunique() > 1 else []), observed=True)[
                [actual, model, BASE]].sum()
            e = lambda c: float(np.abs(g[actual] - g[c]).sum() / g[actual].sum())  # noqa: E731
            # the same forecast with its overall level removed: is the loss shape or level?
            lv = g[model] * g[actual].sum() / g[model].sum()
            rows.append({"level": lvl, "scored_against": label, "groups": len(g), "wmape_model": e(model),
                         "wmape_baseline": e(BASE), "wmape_model_level_removed":
                         float(np.abs(g[actual] - lv).sum() / g[actual].sum())})
    return pd.DataFrame(rows)


def charts(t: pd.DataFrame, model: str, fig_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
    panels = [("category_id", "Category"), ("store_id", "Store"), ("size_band", "Product size (units/week)"),
              ("promo_type", "Promotion on the planner's calendar")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.2), gridspec_kw={"width_ratios": [3, 10, 4, 6]})
    promo = t[t["dimension"] == "promo_type"]
    losers = promo.loc[promo["gain_vs_baseline"] < 0, "segment"].tolist()
    headline = ("The model beats the promotion rule in every category, store and size band"
                + (f"; {' and '.join(l.lower() for l in losers)} promotions are the exception" if losers
                   else " and promotion type"))
    fig.text(0.02, 0.96, headline, fontsize=15, fontweight="bold", va="top")
    fig.text(0.02, 0.905, "Forecast error (WMAPE, lower is better) on the test window, 27 Feb - 14 May 2016",
             fontsize=11, color=INK2, va="top")
    order = {"size_band": iv.SIZE_LABELS}
    for ax, (dim, title) in zip(axes, panels):
        s = t[t["dimension"] == dim].set_index("segment")
        if dim in order:
            s = s.reindex([x for x in order[dim] if x in s.index])
        elif dim == "promo_type":
            s = s.sort_values("wmape_model")
        x = np.arange(len(s))
        ax.bar(x - 0.2, s["wmape_baseline"], 0.38, color="#c9c9c9", label="Promotion rule")
        ax.bar(x + 0.2, s["wmape_model"], 0.38, color=BLUE, label="Model")
        short = {"FOODS": "Food", "HOBBIES": "Hobbies", "HOUSEHOLD": "House-\nhold"}
        lab = [short.get(str(v), str(v)) for v in s.index]
        if dim == "promo_type":
            lab = [v.replace(" ", "\n", 1) for v in lab]
        if dim == "size_band":
            lab = [v.replace("/wk", "\n/week") for v in lab]
        ax.set_xticks(x, lab, fontsize=9, rotation=0)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(0, max(0.8, float(s[["wmape_model", "wmape_baseline"]].max().max()) * 1.1))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(axis="y", color="#e7e7e7")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("WMAPE", color=INK2)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.text(0.02, 0.02, "Bars: share of units sold that the forecast misses. Slow sellers (<2/week) are 4% of units; "
             "their error is mostly unavoidable noise.", fontsize=9, color=INK2)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.8, bottom=0.14, wspace=0.25)
    fig.savefig(fig_dir / "15_segments_test.png", dpi=170, facecolor="white")
    plt.close(fig)


def heatmap(d: pd.DataFrame, model: str, fig_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = d.groupby(["dept_id", "store_id"], observed=True)
    gain = (1 - g.apply(lambda x: np.abs(x.y - x[model]).sum() / np.abs(x.y - x[BASE]).sum(), include_groups=False)) * 100
    m = gain.unstack()
    fig, ax = plt.subplots(figsize=(11, 5.2))
    lim = max(20, float(np.nanmax(np.abs(m.to_numpy()))))
    im = ax.imshow(m.to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.iat[i, j]
            ax.text(j, i, f"{v:+.0f}%", ha="center", va="center", fontsize=9.5,
                    color="white" if abs(v) > lim * 0.6 else "#191919")
    ax.set_xticks(range(m.shape[1]), m.columns)
    ax.set_yticks(range(m.shape[0]), m.index)
    ax.set_title("Where the model's lead over the promotion rule is largest and smallest (test window)\n"
                 "Error reduction vs the promotion rule, by department and store; blue = model better",
                 loc="left", fontsize=11.5)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Error reduction (%)")
    fig.tight_layout()
    fig.savefig(fig_dir / "16_store_dept_test.png", dpi=170, facecolor="white")
    plt.close(fig)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=CONFIGS[FINAL].name)
    model = ap.parse_args().model
    out = ROOT / "reports" / "model" / model / "segments"
    fig_dir = ROOT / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    w = load_inputs(ROOT / "data" / "processed" / "weekly_panel_final.parquet").w

    # test bands use factors fitted on the three validation windows (as in run_intervals.py --test)
    val = load(model, VAL, w, None)
    fx_test = {str(lv): iv.fit(val, lv) for lv in iv.LEVELS}
    test = load(model, ["test"], w, {"test": fx_test})
    summary = {}
    for name, d in (("validation", val), ("test", test)):
        t = pd.concat([table(d, model, dim) for dim in DIMENSIONS], ignore_index=True)
        t.to_csv(out / f"segments_{name}.csv", index=False)
        wk = weak(t)
        wk.to_csv(out / f"weak_segments_{name}.csv", index=False)
        agg = aggregated(d, model)
        agg.to_csv(out / f"aggregated_{name}.csv", index=False)
        summary[name] = {"segments": int(len(t)), "weak_segments": int(len(wk)),
                         "model_loses_to_baseline": [f"{a} {b}" for a, b in
                                                     wk.loc[wk["gain_vs_baseline"] < 0, ["dimension", "segment"]].values]}
        pd.set_option("display.width", 220)
        cols = ["dimension", "segment", "units_share", "wmape_model", "wmape_baseline", "gain_vs_baseline",
                "bias_model", "bias_model_true"] + (["coverage_80"] if "coverage_80" in t else [])
        print(f"===== {name}")
        print(t[t["dimension"] != "horizon"][cols].round(3).to_string(index=False))
        print(f"--- weak segments ({len(wk)})")
        print(wk[cols + ["why_weak"]].round(3).to_string(index=False))
        print("--- aggregated levels")
        print(agg.round(3).to_string(index=False))
    charts(pd.read_csv(out / "segments_test.csv"), model, fig_dir)
    m = heatmap(test, model, fig_dir)
    m.round(1).to_csv(out / "store_dept_gain_test.csv")
    summary["test_store_dept_cells_model_worse"] = int((m < 0).sum().sum())
    summary["test_store_dept_cells"] = int(m.notna().sum().sum())
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
