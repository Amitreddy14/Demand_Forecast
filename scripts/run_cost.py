"""Over- vs under-forecast cost: what the forecast errors would cost in money, and how to order.

Usage:  python scripts/run_cost.py              # validation folds
        python scripts/run_cost.py --test       # test fold (after the final model is fixed)

Single-week newsvendor view (a forecast-quality cost proxy, not a full inventory simulation):
for each product-store-week the store stocks Q units; true demand D arrives.
    under-forecast (D > Q): lost margin      = (D - Q) x price x margin
    over-forecast  (Q > D): holding + waste  = (Q - D) x price x holding
The cost-optimal stock is the demand quantile at the critical ratio CR = Cu / (Cu + Co)
(e.g. 30% margin, 8% holding -> CR 0.79: stock to about the 80th percentile, not the mean).

Unit costs are assumptions (Northfield has given none); a sensitivity grid is written too.
Scored against true demand (evaluation only): what customers wanted, not what was sold.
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
from northfield.models import intervals as iv  # noqa: E402
from northfield.models.lgbm import CONFIGS, FINAL  # noqa: E402

PRED = ROOT / "data" / "predictions"
MODEL, OUT = None, None          # set from --model in main(); outputs in reports/model/<model>/cost
MARGIN = 0.30                                    # gross margin on a lost sale
HOLDING = {"FOODS": 0.08, "HOUSEHOLD": 0.03, "HOBBIES": 0.03}   # weekly holding + waste on an excess unit


def policies(df: pd.DataFrame, factors: dict) -> dict:
    lo80, hi80 = iv.apply(df, 0.80, factors["0.8"])
    lo90, hi90 = iv.apply(df, 0.90, factors["0.9"])
    return {
        "Promotion rule (best baseline): stock the forecast": df["promo_rule"].to_numpy(float),
        "13-week average: stock the forecast": df["mean_13"].to_numpy(float),
        "Model: stock the mean forecast": df[MODEL].to_numpy(float),
        "Model: stock to 90th percentile (top of 80% band)": hi80,
        "Model: stock to 95th percentile (top of 90% band)": hi90,
    }


def cost_table(df, price, pol, margin, holding):
    d = df["y_true"].to_numpy(float)
    cu = price * margin
    co = price * df["category_id"].map(holding).to_numpy(float)
    rows = []
    for name, q in pol.items():
        short, excess = np.maximum(d - q, 0), np.maximum(q - d, 0)
        rows.append({"policy": name, "lost_units": short.sum(), "excess_units": excess.sum(),
                     "lost_margin": (short * cu).sum(), "holding_cost": (excess * co).sum(),
                     "total_cost": (short * cu + excess * co).sum(),
                     "fill_rate": 1 - short.sum() / d.sum()})
    t = pd.DataFrame(rows)
    t["cost_vs_baseline"] = t["total_cost"] / t.loc[0, "total_cost"] - 1
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--model", default=CONFIGS[FINAL].name, help="model name (prediction files in data/predictions)")
    a = ap.parse_args()
    global MODEL, OUT
    MODEL, OUT = a.model, ROOT / "reports" / "model" / a.model / "cost"
    OUT.mkdir(parents=True, exist_ok=True)
    folds = ["test"] if a.test else ["val_1", "val_2", "val_3"]
    df = iv.add_groups(pd.concat([pd.read_parquet(PRED / f"{MODEL}_{f}.parquet") for f in folds], ignore_index=True))
    factors = json.loads((ROOT / "reports/model" / MODEL / "intervals/calibration_factors.json").read_text())
    if not a.test:
        # validation: each fold's bands use factors fitted on the other folds (no self-calibration)
        parts = []
        for f in folds:
            cal = df[df["fold"] != f]
            fx = {str(l): iv.fit(cal, l) for l in iv.LEVELS}
            parts.append((df["fold"] == f, fx))
    w = load_inputs(ROOT / "data/processed/weekly_panel_final.parquet").w
    t_idx = np.searchsorted(w.weeks, df["target_week"].to_numpy())
    price = w.price[df["series_idx"].to_numpy(), t_idx].astype(float)
    price = np.where(np.isfinite(price), price, np.nanmedian(price))

    if a.test:
        pol = policies(df, factors)
    else:
        pol = None
        for mask, fx in parts:
            p = policies(df[mask], fx)
            if pol is None:
                pol = {k: np.zeros(len(df)) for k in p}
            for k, v in p.items():
                pol[k][mask.to_numpy()] = v
    tag = "test" if a.test else "validation"
    # fair comparison: give the baseline a safety buffer too -- the single markup k that minimises its
    # cost, chosen on the very weeks being scored (an advantage the model does not get)
    d_true = df["y_true"].to_numpy(float)
    cu_ = price * MARGIN
    co_ = price * df["category_id"].map(HOLDING).to_numpy(float)
    base = df["promo_rule"].to_numpy(float)
    ks = np.round(np.arange(1.0, 3.01, 0.05), 2)
    costs = [(np.maximum(d_true - k * base, 0) * cu_ + np.maximum(k * base - d_true, 0) * co_).sum() for k in ks]
    k_best = float(ks[int(np.argmin(costs))])
    pol = {**{k: v for k, v in list(pol.items())[:1]},
           f"Promotion rule x {k_best:.2f} (best buffer, tuned on these weeks)": base * k_best,
           **{k: v for k, v in list(pol.items())[1:]}}
    main_t = cost_table(df, price, pol, MARGIN, HOLDING)
    main_t.to_csv(OUT / f"cost_{tag}.csv", index=False)
    promo = df["promo_recorded"].to_numpy()
    split = pd.concat([cost_table(df[m].reset_index(drop=True), price[m], {k: v[m] for k, v in pol.items()},
                                  MARGIN, HOLDING).assign(weeks=lab)
                       for lab, m in (("promo", promo), ("non-promo", ~promo))])
    split.to_csv(OUT / f"cost_by_promo_{tag}.csv", index=False)
    # sensitivity: savings of the best model policy vs the baseline under other cost assumptions
    sens = []
    for margin in (0.20, 0.30, 0.40):
        for hold in (0.03, 0.08, 0.15):
            t = cost_table(df, price, pol, margin, {c: hold for c in HOLDING})
            best = t.iloc[3:].sort_values("total_cost").iloc[0]
            # the buffered baseline gets its own best markup for these costs too
            fair = min((np.maximum(d_true - k * base, 0) * price * margin
                        + np.maximum(k * base - d_true, 0) * price * hold).sum() for k in ks)
            sens.append({"margin": margin, "holding": hold, "critical_ratio": round(margin / (margin + hold), 2),
                         "best_policy": best["policy"], "saving_vs_baseline": round(-best["cost_vs_baseline"], 3),
                         "saving_vs_buffered_baseline": round(1 - best["total_cost"] / fair, 3)})
    pd.DataFrame(sens).to_csv(OUT / f"cost_sensitivity_{tag}.csv", index=False)
    # error direction: how the forecast misses split into over- and under-forecast units
    d = df["y_true"].to_numpy(float)
    direction = {k: {"over_units_share": float(np.maximum(v - d, 0).sum() / d.sum()),
                     "under_units_share": float(np.maximum(d - v, 0).sum() / d.sum())}
                 for k, v in pol.items()}
    (OUT / f"error_direction_{tag}.json").write_text(json.dumps(direction, indent=2))
    pd.set_option("display.width", 200)
    print(main_t.round(3).to_string())
    print(split[["weeks", "policy", "total_cost", "cost_vs_baseline", "fill_rate"]].round(3).to_string())
    print(pd.DataFrame(sens).to_string())


if __name__ == "__main__":
    main()
