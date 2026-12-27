"""Look-ahead audit: is any information from after the forecast date used anywhere?

Usage:  python scripts/check_leakage.py                 # final model, test window
        python scripts/check_leakage.py --model lgbm_v4_final --threads 24

Nothing is retrained and no result changes: the script reads the panel, the saved predictions and the
saved test booster (models/<model>_test.txt), and re-predicts with inputs altered on purpose.

1. Input timing: every model input and why it is known at the forecast date (inputs.csv).
2. Feature code: re-runs the unit tests that overwrite all future sales and stock with random numbers
   and check that no input changes (tests/test_features.py, tests/test_evaluation.py).
3. Calibration: the interval factors for each window fitted on EARLIER windows only.
4. Data build, simulated stock: when a product launches or returns, the simulator sized the opening
   order on the next 4 weeks of true demand, so stock on hand just after a (re)launch carries future
   information. Test: blank the stock inputs on those rows and re-predict.
5. Data build, range flag: weeks in a long no-sales gap are "not on the range". Whether a gap counts
   as long was decided from the whole history, after the forecast date included. Test: rebuild the
   inputs treating past gap weeks as on-sale weeks with zero sales, re-predict, and do the same for
   the promotion-rule baseline (which uses the same flag).

Writes reports/model/<model>/leakage/.
"""
import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from northfield.evaluation.baselines import baseline_frame  # noqa: E402
from northfield.evaluation.folds import make_folds  # noqa: E402
from northfield.evaluation.inputs import load_inputs  # noqa: E402
from northfield.features.build import history_matrices  # noqa: E402
from northfield.models import intervals as iv  # noqa: E402
from northfield.models.lgbm import CONFIGS, FINAL, feature_matrix  # noqa: E402

PANEL = ROOT / "data" / "processed" / "weekly_panel_final.parquet"
STOCK_INPUTS = ["on_hand_last", "weeks_of_cover", "stockout_share_13"]

# (input or prefix, which week it describes, why it is known at the forecast date)
INPUTS = [
    ("y_last, mean_4..52, mean_instock_4..52, std_13, trend_4_26, zero_share_13, weeks_since_sale",
     "weeks up to the forecast date", "the product-store's own sales history"),
    ("item_mean_13, store_dept_mean_13, log_scale", "weeks up to the forecast date",
     "chain-wide and department averages of the same history"),
    ("y_same_week_last_year", "target week - 52", "52 weeks back is before the forecast date for horizons 1-12"),
    ("on_hand_last, weeks_of_cover, stockout_share_13", "weeks up to the forecast date",
     "the store's stock counts; see check 4 for a data-build caveat"),
    ("store_id, dept_id, category_id, region_id", "fixed", "product and store master data"),
    ("weeks_since_launch", "target week", "launch date is known"),
    ("fiscal_week, n_events, has_*_event, event_names, chain_closed_days", "target week",
     "published retail and event calendar"),
    ("snap_days", "target week", "SNAP benefit days are set by each state in advance"),
    ("price, price_vs_regular, price_vs_hist_13", "target week",
     "planned shelf price (assumption: the price list is set before the forecast)"),
    ("promo_mechanic, is_promo, promo_depth, promo_prev_week, promo_next_week", "target week +-1",
     "the planner's promotion calendar as recorded, not what actually ran (17% of test-window displays "
     "never ran)"),
    ("horizon", "-", "weeks ahead"),
    ("is_ranged (which rows exist; gap weeks masked in history)", "all weeks",
     "assumption: the assortment plan is known; in this data it was inferred from the whole history (check 5)"),
]


def wmape(y, p):
    return float(np.abs(y - p).sum() / y.sum())


def range_flags(w):
    """(on the M5 calendar, on the range) matrices aligned to w.series x w.weeks."""
    p = pd.read_parquet(PANEL, columns=["sku_id", "store_id", "week_id", "listed_days", "is_ranged", "is_partial_week"])
    p = p[~p["is_partial_week"]]
    key = pd.MultiIndex.from_frame(w.series[["sku_id", "store_id"]])
    r = key.get_indexer(pd.MultiIndex.from_arrays([p["sku_id"].astype(str), p["store_id"].astype(str)]))
    c = np.searchsorted(w.weeks, p["week_id"].to_numpy())
    S, W = w.y.shape
    m5l, rg = np.zeros((S, W), bool), np.zeros((S, W), bool)
    m5l[r, c] = p["listed_days"].to_numpy() > 0
    rg[r, c] = p["is_ranged"].to_numpy(bool)
    return m5l, rg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=CONFIGS[FINAL].name)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    model = a.model
    out = ROOT / "reports" / "model" / model / "leakage"
    out.mkdir(parents=True, exist_ok=True)
    res = {}

    pd.DataFrame(INPUTS, columns=["inputs", "describes", "known_at_forecast_date_because"]).to_csv(out / "inputs.csv", index=False)

    # 2. feature-code tests
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_features.py", "tests/test_evaluation.py",
                        "tests/test_model.py::test_training_targets_never_reach_the_scored_weeks"],
                       cwd=ROOT, capture_output=True, text=True)
    res["feature_code_tests"] = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]
    print("2. feature code tests:", res["feature_code_tests"])

    # 3. calibration on earlier windows only
    pred = lambda f: iv.add_groups(pd.read_parquet(ROOT / "data" / "predictions" / f"{model}_{f}.parquet"))  # noqa: E731
    d = {f: pred(f) for f in ["val_1", "val_2", "val_3", "test"]}
    cal = []
    for ev, use in [("val_2", ["val_1"]), ("val_3", ["val_1", "val_2"]), ("test", ["val_1", "val_2", "val_3"])]:
        c = pd.concat([d[x] for x in use], ignore_index=True)
        e = d[ev]
        y, promo = e["y"].to_numpy(float), e["promo_recorded"].to_numpy()
        row = {"window": ev, "calibrated_on": "+".join(use)}
        for lv in iv.LEVELS:
            lo, hi = iv.apply(e, lv, iv.fit(c, lv))
            inside = (y >= lo) & (y <= hi)
            row[f"coverage_{int(lv * 100)}"] = round(float(inside.mean()), 4)
            row[f"coverage_{int(lv * 100)}_promo"] = round(float(inside[promo].mean()), 4)
        cal.append(row)
    pd.DataFrame(cal).to_csv(out / "calibration_earlier_windows_only.csv", index=False)
    res["calibration_earlier_windows_only"] = cal
    print("3. calibration on earlier windows only:", pd.DataFrame(cal).to_string(index=False), sep="\n")

    # 4 and 5 on the test window, with the saved test booster
    data = load_inputs(PANEL)
    w = data.w
    S, W = w.y.shape
    fold = {f.name: f for f in make_folds(W)}["test"]
    o = fold.origin
    booster = lgb.Booster(model_file=str(ROOT / "models" / f"{model}_test.txt"))
    X, y, k, feats, _ = feature_matrix(w, data.hist, [o], (), True)
    sc = k["scale"].to_numpy()
    p0 = np.clip(booster.predict(X, num_threads=a.threads) * sc, 0, None)
    saved = pd.read_parquet(ROOT / "data" / "predictions" / f"{model}_test.parquet")
    chk = k[["series_idx", "target_week"]].assign(p=p0).merge(saved[["series_idx", "target_week", model, "y_true"]],
                                                              on=["series_idx", "target_week"], validate="one_to_one")
    res["rebuilt_predictions_match_saved"] = float((chk["p"] - chk[model]).abs().max())
    print("re-predicted test rows match the saved predictions, max difference:", res["rebuilt_predictions_match_saved"])
    yt, ytrue = y.astype(float), chk["y_true"].to_numpy(float)
    si = k["series_idx"].to_numpy()

    m5l, rg = range_flags(w)
    ranged = m5l & rg
    start = ranged & ~np.c_[np.zeros((S, 1), bool), ranged[:, :-1]]
    near_launch = start[:, max(o - 2, 0):o + 1].any(1)[si]                # opening order still in stock
    in_gap = (m5l[:, o] & ~rg[:, o])[si]                                  # off the range at the forecast date

    # 4. stock inputs blanked near a (re)launch
    X4 = X.copy()
    X4[np.ix_(near_launch, [feats.index(c) for c in STOCK_INPUTS])] = np.nan
    p4 = np.clip(booster.predict(X4, num_threads=a.threads) * sc, 0, None)
    res["stock_inputs"] = {
        "rows_affected": int(near_launch.sum()), "share_of_test_rows": round(float(near_launch.mean()), 4),
        "affected_rows_wmape": round(wmape(yt[near_launch], p0[near_launch]), 4),
        "affected_rows_wmape_stock_inputs_blanked": round(wmape(yt[near_launch], p4[near_launch]), 4),
        "other_rows_wmape": round(wmape(yt[~near_launch], p0[~near_launch]), 4),
        "test_wmape": round(wmape(yt, p0), 4), "test_wmape_stock_inputs_blanked": round(wmape(yt, p4), 4),
        "mean_abs_change_units_affected_rows": round(float(np.abs(p4 - p0)[near_launch].mean()), 3)}
    print("4. stock inputs near a (re)launch:", json.dumps(res["stock_inputs"], indent=2))

    # 5. range flag: past gap weeks treated as on-sale weeks with zero sales
    gap = m5l & ~rg
    listed2 = w.listed.copy()
    listed2[:, :o + 1] |= gap[:, :o + 1]
    y2 = w.y.copy()
    y2[:, :o + 1] = np.where(gap[:, :o + 1] & np.isnan(y2[:, :o + 1]), 0, y2[:, :o + 1])
    w2 = dataclasses.replace(w, listed=listed2, y=y2)
    h2 = history_matrices(w2)
    X5, _, k5, _, _ = feature_matrix(w2, h2, [o], (), True)
    m = k5[["series_idx", "target_week"]].reset_index().merge(k[["series_idx", "target_week"]].reset_index(),
                                                              on=["series_idx", "target_week"], suffixes=("5", "0"))
    p5 = np.full(len(k), np.nan)
    p5[m["index0"].to_numpy()] = np.clip(booster.predict(X5, num_threads=a.threads) * k5["scale"].to_numpy(), 0, None)[
        m["index5"].to_numpy()]
    ok = np.isfinite(p5)
    b0 = baseline_frame(w, data.hist, fold, data.demand_true, data.true_promo)
    b5 = baseline_frame(w2, h2, fold, data.demand_true, data.true_promo)
    bb = (k[["series_idx", "target_week"]].merge(b0[["series_idx", "target_week", "promo_rule"]], how="left")
          .merge(b5[["series_idx", "target_week", "promo_rule"]], how="left", on=["series_idx", "target_week"],
                 suffixes=("", "_gap")))
    r0, r5 = bb["promo_rule"].to_numpy(float), bb["promo_rule_gap"].to_numpy(float)
    res["range_flag"] = {
        "rows_off_range_at_forecast_date": int(in_gap.sum()), "share_of_test_rows": round(float(in_gap.mean()), 4),
        "rows_rebuilt": int(ok.sum()),
        "model_wmape_those_rows": round(wmape(yt[in_gap & ok], p0[in_gap & ok]), 4),
        "model_wmape_those_rows_without_flag": round(wmape(yt[in_gap & ok], p5[in_gap & ok]), 4),
        "model_test_wmape": round(wmape(yt[ok], p0[ok]), 4),
        "model_test_wmape_without_flag": round(wmape(yt[ok], p5[ok]), 4),
        "baseline_test_wmape": round(wmape(yt, r0), 4),
        "baseline_test_wmape_without_flag": round(wmape(yt, r5), 4),
        "model_gain_vs_baseline": round(1 - wmape(yt[ok], p0[ok]) / wmape(yt, r0), 4),
        "model_gain_vs_baseline_without_flag": round(1 - wmape(yt[ok], p5[ok]) / wmape(yt, r5), 4),
        "note": "without-flag model numbers are an upper bound: the booster was trained with the flag"}
    print("5. range flag:", json.dumps(res["range_flag"], indent=2))
    (out / "leakage_checks.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
