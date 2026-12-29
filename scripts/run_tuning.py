"""Hyperparameter sweep for the v3 model, on the validation folds only (the test fold is never used).

Usage (run on a machine with many cores; resumable -- rerun the same command after a stop):
    python scripts/run_tuning.py                      # stage 1: 30 random settings + v3, one-third sample
    python scripts/run_tuning.py --stage 2            # stage 2: top 3 of stage 1 + v3, full data
    python scripts/run_tuning.py --report             # print the ranking from what has run so far
Options: --threads N (default: all cores), --trials N (stage 1, default 30), --sample F (stage 1, default 0.33)

How it works
- Per fold, the training matrix, the lost-sales fill-in labels and the fold's evaluation rows are
  built ONCE and reused by every setting. The fill-in uses the v3 settings for all trials, so the
  trials differ only in the final model's settings.
- Each trial trains up to its largest checkpoint and is scored at every checkpoint (50..800 trees)
  from that one model, so the number of trees is tuned for free.
- Results are appended to reports/model/tuning/stage<k>.jsonl after every (trial, fold), so a stopped
  run resumes where it left off.

Selection rule (fixed before looking at results): lowest mean WMAPE over the 3 validation folds
among settings whose bias is within +-5% overall AND in promotion weeks (recorded sales); ties
broken by WMAPE against true demand.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from northfield.evaluation.baselines import baseline_frame  # noqa: E402
from northfield.evaluation.folds import make_folds  # noqa: E402
from northfield.evaluation.inputs import load_inputs, sample_series, subset_series  # noqa: E402
from northfield.evaluation.metrics import bias, wmape  # noqa: E402
from northfield.models.lgbm import CONFIGS, _target, feature_matrix, fold_origins, impute_censored  # noqa: E402

OUT = ROOT / "reports" / "model" / "tuning"
CHECKPOINTS = [50, 75, 100, 150, 200, 300, 400, 600, 800]
SPACE = {
    "num_leaves": [63, 127, 255, 511],
    "min_data_in_leaf": [50, 100, 200, 500, 1000],
    "learning_rate": [0.03, 0.05, 0.1],
    "feature_fraction": [0.6, 0.8, 1.0],
    "bagging_fraction": [0.6, 0.8, 1.0],
    "lambda_l2": [0.0, 1.0, 10.0],
    "tweedie_variance_power": [1.05, 1.1, 1.2, 1.3],
}
V3 = CONFIGS["v3"]
KEYS = list(SPACE)


def trials_stage1(n: int, seed: int = 20261223) -> list[dict]:
    rng = np.random.default_rng(seed)
    base = {k: V3.params[k] for k in KEYS}
    out, seen = [{"trial": "v3", **base}], {tuple(base.values())}
    while len(out) < n + 1:
        t = {k: rng.choice(v).item() for k, v in SPACE.items()}
        if tuple(t.values()) not in seen:
            seen.add(tuple(t.values()))
            out.append({"trial": f"t{len(out):02d}", **t})
    return out


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    return {(r["trial"], r["fold"]) for r in map(json.loads, path.read_text().splitlines()) if r.get("trees") == CHECKPOINTS[0]}


def prepare_fold(w, hist, fold, threads):
    """Training matrix + fill-in labels + evaluation rows for one fold (built once, used by all trials)."""
    tr, es = fold_origins(fold, V3)
    X, y, k, feats, cats = feature_matrix(w, hist, tr, (), True)      # same training origins as v3
    cfg = replace(V3, params={**V3.params, "num_threads": threads})
    y, extra = impute_censored(X, y, k, feats, cats, cfg)
    lab, wt = _target(y, k, True)
    ds = lgb.Dataset(X, label=lab, weight=wt, feature_name=feats, categorical_feature=cats, free_raw_data=True,
                     params={"max_bin": 255, "feature_pre_filter": False, "verbose": -1, "num_threads": threads})
    ds.construct()
    del X, y, lab, wt
    Xf, _, kf, _, _ = feature_matrix(w, hist, [fold.origin], (), True)
    return ds, Xf, kf, extra


def score_rows(w, hist, fold, kf, demand_true, true_promo):
    base = baseline_frame(w, hist, fold, demand_true, true_promo)
    m = kf[["series_idx", "target_week"]].reset_index().merge(base, on=["series_idx", "target_week"], validate="one_to_one")
    if len(m) != len(kf):
        raise RuntimeError("fold rows and scored rows do not match")
    m = m.sort_values("index")                  # evaluation rows in the same order as the feature matrix
    return m["index"].to_numpy(), m


def run(stage: int, trials: list[dict], sample: float, threads: int):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"stage{stage}.jsonl"
    done = done_keys(path)
    t0 = time.time()
    data = load_inputs(ROOT / "data" / "processed" / "weekly_panel_final.parquet")
    idx = sample_series(data.w.y.shape[0], sample)
    w, hist = subset_series(data.w, data.hist, idx)
    dt, tp = data.demand_true[idx], data.true_promo[idx]
    del data
    print(f"stage {stage}: {len(trials)} settings x 3 folds on {len(idx):,} product-stores, {threads} threads "
          f"(loaded in {time.time() - t0:.0f}s); {len(done)} (setting, fold) pairs already done", flush=True)
    for fold in [f for f in make_folds(len(w.weeks)) if f.name != "test"]:
        todo = [t for t in trials if (t["trial"], fold.name) not in done]
        if not todo:
            continue
        tf = time.time()
        ds, Xf, kf, extra = prepare_fold(w, hist, fold, threads)
        order, ev = score_rows(w, hist, fold, kf, dt, tp)
        Xf = Xf[order]
        scale = kf["scale"].to_numpy()[order]
        y, yt, pr = ev["y"].to_numpy(float), ev["y_true"].to_numpy(float), ev["promo_recorded"].to_numpy()
        print(f"[{fold.name}] prepared in {time.time() - tf:.0f}s ({ds.num_data():,} rows; fill-in raised "
              f"{extra['censored_raised_share']:.0%} of censored weeks)", flush=True)
        for t in todo:
            ts = time.time()
            params = {**V3.params, **{k: t[k] for k in KEYS}, "num_threads": threads, "verbose": -1,
                      "feature_pre_filter": False}
            booster = lgb.train(params, ds, num_boost_round=max(CHECKPOINTS))
            rows = []
            for n in CHECKPOINTS:
                p = np.clip(booster.predict(Xf, num_iteration=n) * scale, 0, None)
                rows.append({"trial": t["trial"], "fold": fold.name, "trees": n, **{k: t[k] for k in KEYS},
                             "wmape": wmape(y, p), "bias": bias(y, p), "promo_wmape": wmape(y[pr], p[pr]),
                             "promo_bias": bias(y[pr], p[pr]), "true_wmape": wmape(yt, p), "true_bias": bias(yt, p),
                             "seconds": round(time.time() - ts, 1), "sample": sample})
            with open(path, "a") as fh:
                fh.write("".join(json.dumps(r) + "\n" for r in rows))
            best = min(rows, key=lambda r: r["wmape"])
            print(f"[{fold.name}] {t['trial']}: best {best['wmape']:.4f} at {best['trees']} trees "
                  f"(bias {best['bias']:+.3f}) in {time.time() - ts:.0f}s", flush=True)
        del ds, Xf
    print(f"stage {stage} finished in {(time.time() - t0) / 60:.0f} min", flush=True)


def ranking(stage: int) -> pd.DataFrame:
    r = pd.read_json(OUT / f"stage{stage}.jsonl", lines=True)
    g = r.groupby(["trial", "trees"] + KEYS).agg(
        folds=("fold", "nunique"), wmape=("wmape", "mean"), bias=("bias", "mean"),
        promo_wmape=("promo_wmape", "mean"), promo_bias=("promo_bias", "mean"),
        true_wmape=("true_wmape", "mean"), true_bias=("true_bias", "mean"),
        worst_fold_wmape=("wmape", "max")).reset_index()
    g = g[g["folds"] == 3]
    g["eligible"] = (g["bias"].abs() <= 0.05) & (g["promo_bias"].abs() <= 0.05)
    # each setting at its best tree count, eligible first
    best = g.sort_values(["eligible", "wmape", "true_wmape"], ascending=[False, True, True]).groupby("trial").head(1)
    return best.sort_values(["eligible", "wmape", "true_wmape"], ascending=[False, True, True]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--sample", type=float, default=0.33)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        for st in (1, 2):
            if (OUT / f"stage{st}.jsonl").exists():
                print(f"--- stage {st} ranking (best tree count per setting)")
                print(ranking(st).head(15).round(4).to_string())
        return
    if a.stage == 1:
        trials = trials_stage1(a.trials)
        run(1, trials, a.sample, a.threads)
    else:
        top = ranking(1)
        # 3 best eligible settings; if fewer pass the bias rule on the sample, fill with the closest misses
        top["miss"] = np.maximum(top["bias"].abs(), top["promo_bias"].abs()) - 0.05
        top = pd.concat([top[top["eligible"]].head(3),
                         top[~top["eligible"]].sort_values(["miss", "wmape"]).head(3)]).head(3)
        print("stage 2 settings:", top[["trial", "wmape", "bias", "promo_bias", "eligible"]].to_dict("records"))
        trials = [{"trial": r.trial, **{k: getattr(r, k) for k in KEYS}} for r in top.itertuples()]
        if "v3" not in {t["trial"] for t in trials}:
            trials.append({"trial": "v3", **{k: V3.params[k] for k in KEYS}})
        run(2, trials, 1.0, a.threads)
    rk = ranking(a.stage)
    rk.to_csv(OUT / f"ranking_stage{a.stage}.csv", index=False)
    print(rk.head(10).round(4).to_string())


if __name__ == "__main__":
    main()
