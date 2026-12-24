"""Train the global LightGBM model per backtest fold and score it against the baselines.

Usage:  python scripts/run_model.py                      # final model (lgbm.FINAL), 3 validation folds
        python scripts/run_model.py --config v3q --threads 24
        python scripts/run_model.py --folds val_3        # one fold (quick check)
        python scripts/run_model.py --folds test         # final score: run once, at the end

Writes reports/model/<model name>/: metrics.csv (same splits as the baselines), summary.json,
feature_importance.csv, training.json; predictions to data/predictions/ and boosters to models/
(both gitignored). Scored rows and metrics match scripts/run_baselines.py exactly, so the model
and the baselines are compared on identical product-store weeks.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from northfield.evaluation.baselines import BASELINES, baseline_frame  # noqa: E402
from northfield.evaluation.folds import make_folds  # noqa: E402
from northfield.evaluation.inputs import load_inputs  # noqa: E402
from northfield.evaluation.metrics import summarise  # noqa: E402
from northfield.models.lgbm import CONFIGS, FINAL, importance, train_fold, with_threads  # noqa: E402

SPLITS = [["fold"], ["fold_set"], ["fold_set", "horizon_band"], ["fold_set", "promo"],
          ["fold_set", "category_id"], ["fold_set", "store_id"], ["fold_set", "horizon"]]


def plot_by_horizon(res: pd.DataFrame, model: str, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = res[(res["split"] == "fold_set+horizon") & (res["scored_against"] == "recorded_sales")]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    style = {model: ("#257de0", 2.4, "LightGBM model"), "promo_rule": ("#f47230", 1.6, "Promotion rule (best baseline)"),
             "mean_13": ("#9a9a9a", 1.2, "13-week average")}
    for name, (c, lw, lab) in style.items():
        d = t[t["forecast"] == name].sort_values("horizon")
        ax.plot(d["horizon"], d["wmape"], color=c, lw=lw, marker="o", ms=3.5, label=lab)
        ax.text(12.25, d["wmape"].iloc[-1], f"{d['wmape'].iloc[-1]:.3f}", va="center", fontsize=9, color=c)
    ax.set_xticks(range(1, 13))
    ax.set_xlim(0.7, 12.9)
    ax.set_xlabel("Weeks ahead")
    ax.set_ylabel("WMAPE (lower is better)")
    ax.set_title("Forecast error by weeks ahead, validation windows (recorded sales)", loc="left", fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e7e7e7")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="val_1,val_2,val_3")
    ap.add_argument("--config", default=FINAL, help="named setting in northfield.models.lgbm.CONFIGS")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: the config's, 2)")
    args = ap.parse_args()
    cfg = CONFIGS[args.config]
    if args.threads:
        cfg = with_threads(cfg, args.threads)
    out_dir = ROOT / "reports" / "model" / cfg.name
    pred_dir, model_dir = ROOT / "data" / "predictions", ROOT / "models"
    for d in (out_dir, pred_dir, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    data = load_inputs(ROOT / "data" / "processed" / "weekly_panel_final.parquet")
    w = data.w
    print(f"loaded {w.y.shape[0]:,} series x {w.y.shape[1]} weeks in {time.time() - t0:.0f}s")
    folds = {f.name: f for f in make_folds(len(w.weeks))}
    wanted = args.folds.split(",")
    if "test" in wanted and len(wanted) > 1:
        raise SystemExit("score the test fold on its own, after model choices are final")

    frames, infos, imps = [], [], []
    for name in wanted:
        fold = folds[name]
        booster, pred, info = train_fold(w, data.hist, fold, cfg)
        base = baseline_frame(w, data.hist, fold, data.demand_true, data.true_promo)
        qcols = [c for c in pred.columns if c.startswith("q") and c[1:].isdigit()]
        pred = pred.rename(columns={"scale": "model_scale"})       # `scale` in the baseline frame is the MASE scale
        df = base.merge(pred[["series_idx", "target_week", "pred", "model_scale"] + qcols],
                        on=["series_idx", "target_week"], how="left", validate="one_to_one")
        if df["pred"].isna().any():
            raise RuntimeError(f"{int(df['pred'].isna().sum())} scored rows have no model prediction")
        df = df.rename(columns={"pred": cfg.name})
        df.to_parquet(pred_dir / f"{cfg.name}_{name}.parquet", index=False)
        booster.save_model(str(model_dir / f"{cfg.name}_{name}.txt"), num_iteration=booster.best_iteration)
        imps.append(importance(booster).rename(name))
        infos.append(info)
        frames.append(df)
        print(f"[{name}] WMAPE model {np.abs(df.y - df[cfg.name]).sum() / df.y.sum():.4f} | "
              f"promo_rule {np.abs(df.y - df.promo_rule).sum() / df.y.sum():.4f}")

    df = pd.concat(frames, ignore_index=True)
    df["fold_set"] = np.where(df["fold"] == "test", "test", "validation")
    df["promo"] = np.where(df["promo_recorded"], "promo", "non-promo")
    methods = [cfg.name] + BASELINES
    tables = []
    for actual, label in (("y", "recorded_sales"), ("y_true", "true_demand")):
        for by in SPLITS:
            t = summarise(df, actual, methods, by)
            t.insert(0, "scored_against", label)
            t.insert(1, "split", "+".join(by))
            tables.append(t)
    res = pd.concat(tables, ignore_index=True)
    tag = "test" if wanted == ["test"] else "validation"
    res.to_csv(out_dir / f"metrics_{tag}.csv", index=False)
    imp = pd.concat(imps, axis=1)
    imp["mean"] = imp.mean(axis=1)
    imp.sort_values("mean", ascending=False).to_csv(out_dir / f"feature_importance_{tag}.csv")
    (out_dir / f"training_{tag}.json").write_text(json.dumps({"config": {k: v for k, v in cfg.__dict__.items()},
                                                              "folds": infos}, indent=2, default=str))

    plot_by_horizon(res, cfg.name, ROOT / "reports" / "figures" / f"11_model_vs_baselines_{tag}.png")
    pick = res[(res["split"] == "fold_set+promo") | (res["split"] == "fold_set")]
    show = pick[pick["forecast"].isin([cfg.name, "promo_rule", "mean_13"])]
    print(show.pivot_table(index=["scored_against", "forecast"], columns=["promo"], values=["wmape", "bias"],
                           dropna=False).round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
