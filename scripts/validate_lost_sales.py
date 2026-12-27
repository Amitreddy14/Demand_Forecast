"""Validate the lost-sales treatment (stock-out weeks) on the three VALIDATION windows.

Usage:  python scripts/validate_lost_sales.py --threads 24          # ~25-35 min on a 24-thread laptop
        python scripts/validate_lost_sales.py --threads 24 --skip-alternatives   # parts A and B only, ~5 min

The final model (v4) treats a week whose recorded end-of-week stock is zero as "censored": sales show
only what was on the shelf, so true demand was at least that. A first model estimates demand in those
weeks and the training label becomes max(sold, estimate). Three questions:

A. Does the zero-stock flag find the real stock-outs?   (no model needed)
   Flag vs the simulator's true stock-out days: precision, recall, and how much lost demand sits in
   weeks the flag misses.
B. Are the corrected labels closer to true demand?       (the first-pass model, as in training)
   In censored training weeks: recorded sales vs corrected label vs true demand.
C. Is "impute" the best option?                           (main model retrained, validation only)
   none = train on sales as recorded; drop = leave censored weeks out; impute = v4 as delivered
   (its saved predictions). Scored against recorded sales and true demand, all and promotion weeks.

The test window is NOT used: it was scored once with the locked v4 and stays that way. Nothing in
data/, models/ or data/predictions/ is changed; results go to reports/model/<model>/lost_sales/.
Whatever C shows is reported, not acted on: switching the treatment after the test would void it.
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from northfield.evaluation.folds import make_folds  # noqa: E402
from northfield.evaluation.inputs import load_inputs  # noqa: E402
from northfield.models.lgbm import (CONFIGS, FINAL, feature_matrix, fold_origins, impute_censored,  # noqa: E402
                                    train_fold, with_threads)

PANEL = ROOT / "data" / "processed" / "weekly_panel_final.parquet"
VAL = ["val_1", "val_2", "val_3"]


def wmape(y, p):
    return float(np.abs(y - p).sum() / y.sum())


def bias(y, p):
    return float(p.sum() / y.sum() - 1)


def true_stockout_matrix(w):
    p = pd.read_parquet(PANEL, columns=["sku_id", "store_id", "week_id", "is_partial_week",
                                        "true_stockout_days", "true_lost_units"])
    p = p[~p["is_partial_week"]]
    key = pd.MultiIndex.from_frame(w.series[["sku_id", "store_id"]])
    r = key.get_indexer(pd.MultiIndex.from_arrays([p["sku_id"].astype(str), p["store_id"].astype(str)]))
    c = np.searchsorted(w.weeks, p["week_id"].to_numpy())
    so = np.zeros(w.y.shape, bool)
    lost = np.zeros(w.y.shape, np.float32)
    so[r, c] = p["true_stockout_days"].to_numpy(float) > 0
    lost[r, c] = np.nan_to_num(p["true_lost_units"].to_numpy(float))
    return so, lost


def part_a(w, data, so, lost, origins_by_fold):
    """Flag quality on the weeks the validation models train on (on-range weeks, up to the last origin)."""
    last = max(max(o) for o in origins_by_fold.values())
    rng = np.zeros(w.y.shape[1], bool)
    rng[: last + 1] = True
    valid = w.listed & rng[None, :] & np.isfinite(w.y)
    flag = valid & (w.on_hand == 0)
    true = valid & so
    promo = w.promo_code >= 0
    out = {}
    for name, m in (("all weeks", valid), ("promotion weeks", valid & promo), ("other weeks", valid & ~promo)):
        f, t = flag & m, true & m
        dem = np.nansum(data.demand_true[m])
        out[name] = {
            "weeks": int(m.sum()), "flagged_share": round(float(f.sum() / m.sum()), 4),
            "precision_flag_is_real_stockout": round(float((f & t).sum() / max(f.sum(), 1)), 4),
            "recall_real_stockouts_flagged": round(float((f & t).sum() / max(t.sum(), 1)), 4),
            "lost_demand_share": round(float(lost[m].sum() / dem), 4),
            "lost_demand_in_flagged_weeks": round(float(lost[f].sum() / max(lost[m].sum(), 1)), 4)}
    return out


def part_b(w, data, cfg, fold):
    """First pass exactly as training does it; compare labels in censored weeks with true demand."""
    tr, _ = fold_origins(fold, cfg)
    X, y, k, feats, cats = feature_matrix(w, data.hist, tr, cfg.drop_features, cfg.relative_target)
    y_imp, extra = impute_censored(X, y, k, feats, cats, cfg)
    t_idx = np.searchsorted(w.weeks, k["target_week"].to_numpy())
    yt = data.demand_true[k["series_idx"].to_numpy(), t_idx].astype(float)
    cens = k["censored"].to_numpy()
    ok = np.isfinite(yt)
    c, u = cens & ok, ~cens & ok
    return {
        "fold": fold.name, "training_rows": int(len(y)), "censored_share": round(float(cens.mean()), 4),
        "censored_rows_raised": extra["censored_raised_share"],
        "censored_weeks_true_demand_vs_recorded_sales_bias": round(bias(yt[c], y[c].astype(float)), 4),
        "censored_weeks_true_demand_vs_corrected_label_bias": round(bias(yt[c], y_imp[c].astype(float)), 4),
        "censored_weeks_wmape_recorded_sales_vs_true": round(wmape(yt[c], y[c].astype(float)), 4),
        "censored_weeks_wmape_corrected_label_vs_true": round(wmape(yt[c], y_imp[c].astype(float)), 4),
        "censored_weeks_share_of_true_demand": round(float(yt[c].sum() / yt[ok].sum()), 4),
        "uncensored_weeks_recorded_vs_true_bias": round(bias(yt[u], y[u].astype(float)), 4),
        "all_labels_vs_true_bias_before": round(bias(yt[ok], y[ok].astype(float)), 4),
        "all_labels_vs_true_bias_after": round(bias(yt[ok], y_imp[ok].astype(float)), 4)}


def score(df, col):
    pr = df["promo_recorded"].to_numpy()
    r = {}
    for actual, lab in (("y", "recorded"), ("y_true", "true_demand")):
        y, p = df[actual].to_numpy(float), df[col].to_numpy(float)
        r[f"wmape_{lab}"] = round(wmape(y, p), 4)
        r[f"bias_{lab}"] = round(bias(y, p), 4)
        r[f"promo_wmape_{lab}"] = round(wmape(y[pr], p[pr]), 4)
        r[f"promo_bias_{lab}"] = round(bias(y[pr], p[pr]), 4)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--skip-alternatives", action="store_true", help="parts A and B only (no retraining)")
    a = ap.parse_args()
    base = with_threads(CONFIGS[FINAL], a.threads)
    model = base.name
    out = ROOT / "reports" / "model" / model / "lost_sales"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = load_inputs(PANEL)
    w = data.w
    folds = {f.name: f for f in make_folds(w.y.shape[1])}
    so, lost = true_stockout_matrix(w)
    res = {}

    res["A_flag_quality"] = part_a(w, data, so, lost, {f: fold_origins(folds[f], base)[0] for f in VAL})
    print("A. flag quality:", json.dumps(res["A_flag_quality"], indent=2), flush=True)

    cfg_pt = replace(base, quantiles=())
    res["B_label_check"] = []
    for f in VAL:
        r = part_b(w, data, cfg_pt, folds[f])
        res["B_label_check"].append(r)
        print("B.", json.dumps(r), f"({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(res["B_label_check"]).to_csv(out / "label_check.csv", index=False)

    if not a.skip_alternatives:
        rows = []
        saved = pd.concat([pd.read_parquet(ROOT / "data" / "predictions" / f"{model}_{f}.parquet") for f in VAL],
                          ignore_index=True)
        rows.append({"treatment": "impute (v4 as delivered)", **score(saved, model)})
        for treatment in ("none", "drop"):
            cfg = replace(cfg_pt, censored=treatment)
            frames = []
            for f in VAL:
                _, pred, info = train_fold(w, data.hist, folds[f], cfg, log=lambda *x: None)
                m = saved.loc[saved["fold"] == f, ["series_idx", "target_week", "y", "y_true", "promo_recorded"]].merge(
                    pred[["series_idx", "target_week", "pred"]], on=["series_idx", "target_week"], validate="one_to_one")
                frames.append(m)
                print(f"C. {treatment} {f}: trained in {info['train_seconds']:.0f}s ({time.time() - t0:.0f}s)", flush=True)
            rows.append({"treatment": treatment, **score(pd.concat(frames, ignore_index=True), "pred")})
        alt = pd.DataFrame(rows)
        alt.to_csv(out / "treatment_comparison.csv", index=False)
        res["C_treatment_comparison"] = rows
        pd.set_option("display.width", 220)
        print("C. treatment comparison (3 validation windows pooled):")
        print(alt.to_string(index=False))
    (out / "lost_sales_validation.json").write_text(json.dumps(res, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
