"""Quick model experiments on a fixed sample of product-stores (for choosing settings fast).

Usage:  python scripts/experiment.py --fold val_3 --sample 0.33 --set tweedie_variance_power=1.2 --set learning_rate=0.1
Prints WMAPE and bias (all / promo weeks) against recorded sales and true demand, next to the
promotion-rule baseline on the same rows. The sample is fixed (seed), so runs are comparable.
Full-data results come from scripts/run_model.py; this is only for relative comparisons.
"""
import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from northfield.evaluation.baselines import baseline_frame  # noqa: E402
from northfield.evaluation.folds import make_folds  # noqa: E402
from northfield.evaluation.inputs import load_inputs  # noqa: E402
from northfield.evaluation.metrics import bias, wmape  # noqa: E402
from northfield.models.lgbm import ModelConfig, train_fold  # noqa: E402


def subset(w, hist, idx):
    S = w.y.shape[0]
    kw = {}
    for f in dataclasses.fields(w):
        v = getattr(w, f.name)
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == S:
            v = v[idx]
        elif f.name == "series":
            v = v.iloc[idx].reset_index(drop=True)
        kw[f.name] = v
    return type(w)(**kw), {k: m[idx] for k, m in hist.items()}


def _fold_matrix(w, hist, fold, cfg):
    from northfield.models.lgbm import feature_matrix
    X, _, k, _, _ = feature_matrix(w, hist, [fold.origin], cfg.drop_features, cfg.relative_target)
    return X, k


def parse(v):
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="val_3")
    ap.add_argument("--sample", type=float, default=0.33)
    ap.add_argument("--rounds", type=int, default=3000)
    ap.add_argument("--set", action="append", default=[], help="LightGBM param=value")
    ap.add_argument("--drop", default="", help="comma-separated feature-name prefixes to drop (ablation)")
    ap.add_argument("--label", default="")
    ap.add_argument("--relative", action="store_true", help="predict units / own recent level")
    ap.add_argument("--censored", default="none", choices=["none", "drop", "impute"])
    ap.add_argument("--curve", default="", help="comma-separated tree counts to score (learning curve)")
    a = ap.parse_args()
    t0 = time.time()
    data = load_inputs(ROOT / "data" / "processed" / "weekly_panel_final.parquet")
    S = data.w.y.shape[0]
    idx = np.sort(np.random.default_rng(7).choice(S, int(S * a.sample), replace=False))
    w, hist = subset(data.w, data.hist, idx)
    dt, tp = data.demand_true[idx], data.true_promo[idx]
    del data
    params = dict(ModelConfig().params)
    params.update({k: parse(v) for k, v in (s.split("=", 1) for s in a.set)})
    cfg = ModelConfig(name="exp", num_boost_round=a.rounds, params=params,
                      early_stopping_rounds=(10 ** 6 if a.curve else ModelConfig().early_stopping_rounds),
                      drop_features=tuple(p for p in a.drop.split(",") if p), relative_target=a.relative,
                      censored=a.censored)
    fold = {f.name: f for f in make_folds(len(w.weeks))}[a.fold]
    booster, pred, info = train_fold(w, hist, fold, cfg, log=lambda *m: print(*m, flush=True))
    base = baseline_frame(w, hist, fold, dt, tp)
    df = base.merge(pred[["series_idx", "target_week", "pred"]], on=["series_idx", "target_week"], validate="one_to_one")
    p = df["promo_recorded"]
    if a.curve:
        Xf, kf = _fold_matrix(w, hist, fold, cfg)
        mult = kf["scale"].to_numpy() if cfg.relative_target else 1.0
        for k in [int(x) for x in a.curve.split(",")]:
            pk = np.clip(booster.predict(Xf, num_iteration=k) * mult, 0, None)
            m = pd.DataFrame({"series_idx": pred["series_idx"], "target_week": pred["target_week"], "pk": pk})
            d = base.merge(m, on=["series_idx", "target_week"])
            pp = d["promo_recorded"]
            print({"label": a.label, "fold": a.fold, "trees": k, "wmape": round(wmape(d.y, d.pk), 4),
                   "bias": round(bias(d.y, d.pk), 4), "promo_wmape": round(wmape(d.y[pp], d.pk[pp]), 4),
                   "promo_bias": round(bias(d.y[pp], d.pk[pp]), 4), "true_bias": round(bias(d.y_true, d.pk), 4)})
    row = {"label": a.label or " ".join(a.set) or "default", "iters": info["best_iteration"],
           "secs": round(time.time() - t0)}
    for name, col in (("model", "pred"), ("rule", "promo_rule")):
        row[f"{name}_wmape"] = round(wmape(df.y, df[col]), 4)
        row[f"{name}_bias"] = round(bias(df.y, df[col]), 4)
        row[f"{name}_promo_wmape"] = round(wmape(df.y[p], df[col][p]), 4)
        row[f"{name}_promo_bias"] = round(bias(df.y[p], df[col][p]), 4)
        row[f"{name}_true_bias"] = round(bias(df.y_true, df[col]), 4)
    print(row)
    with open(ROOT / "reports" / "model" / "experiments.jsonl", "a") as fh:
        import json
        fh.write(json.dumps({"fold": a.fold, "sample": a.sample, "drop": a.drop, **row}) + "\n")


if __name__ == "__main__":
    main()
