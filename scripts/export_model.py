"""Train the final model at the test origin once more and save everything a forecast needs.

Usage:  python scripts/export_model.py --threads 24

Why: run_model.py saves only the main (mean) booster. Serving forecasts with ranges also needs the
four quantile boosters and the conformal calibration factors. This script retrains the locked final
config (northfield.models.lgbm.FINAL) on exactly the test fold's training window, then writes a
versioned model bundle:

    artifacts/<model>/
        mean.txt, q05.txt, q10.txt, q90.txt, q95.txt    LightGBM boosters (text format)
        calibration.json                                 CQR factors per group, fitted on validation folds
        manifest.json                                    config, features, data fingerprint, checks

Reproducibility check: the new forecasts are compared row by row with the saved test predictions
(data/predictions/<model>_test.parquet). If they match, the bundle is the model that was scored.
Nothing here changes the model, the data or the test result.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from northfield.evaluation.folds import make_folds  # noqa: E402
from northfield.evaluation.inputs import load_inputs  # noqa: E402
from northfield.models import intervals as iv  # noqa: E402
from northfield.models.lgbm import CONFIGS, FINAL, train_fold, with_threads  # noqa: E402

PANEL = ROOT / "data" / "processed" / "weekly_panel_final.parquet"
PRED = ROOT / "data" / "predictions"
QCOLS = ["q05", "q10", "q90", "q95"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def calibration_factors(model: str) -> dict:
    """CQR factors fitted on all three validation folds (the same rule run_intervals.py --test uses)."""
    frames = []
    for f in ("val_1", "val_2", "val_3"):
        df = pd.read_parquet(PRED / f"{model}_{f}.parquet")
        frames.append(iv.add_groups(df))
    cal = pd.concat(frames, ignore_index=True)
    return {str(level): iv.fit(cal, level) for level in iv.LEVELS}


def compare(new: pd.DataFrame, saved: pd.DataFrame, model: str) -> dict:
    m = saved.merge(new, on=["series_idx", "target_week"], suffixes=("_saved", "_new"), validate="one_to_one")
    if len(m) != len(saved):
        raise RuntimeError(f"row mismatch: saved {len(saved):,}, matched {len(m):,}")
    out = {"rows": int(len(m))}
    y = m["y"].to_numpy(float)
    for col_saved, col_new in [(model, "pred")] + [(f"{q}_saved", f"{q}_new") for q in QCOLS]:
        a, b = m[col_saved].to_numpy(float), m[col_new].to_numpy(float)
        name = "mean" if col_new == "pred" else col_new[:3]
        out[name] = {"max_abs_diff_units": float(np.abs(a - b).max()),
                     "wmape_saved": float(np.abs(y - a).sum() / y.sum()),
                     "wmape_new": float(np.abs(y - b).sum() / y.sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None, help="bundle folder (default artifacts/<model>)")
    a = ap.parse_args()
    cfg = CONFIGS[FINAL]
    if a.threads:
        cfg = with_threads(cfg, a.threads)
    out = Path(a.out) if a.out else ROOT / "artifacts" / cfg.name
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    data = load_inputs(PANEL)
    w = data.w
    fold = {f.name: f for f in make_folds(len(w.weeks))}["test"]
    print(f"loaded {w.y.shape[0]:,} series x {w.y.shape[1]} weeks; test origin {w.weeks[fold.origin]}")

    keep: dict = {}
    booster, pred, info = train_fold(w, data.hist, fold, cfg, keep=keep)
    booster.save_model(str(out / "mean.txt"), num_iteration=booster.best_iteration)
    for q in QCOLS:
        keep[q].save_model(str(out / f"{q}.txt"))
    factors = calibration_factors(cfg.name)
    (out / "calibration.json").write_text(json.dumps(factors, indent=2))

    saved_path = PRED / f"{cfg.name}_test.parquet"
    check = None
    if saved_path.exists():
        saved = pd.read_parquet(saved_path)
        check = compare(pred[["series_idx", "target_week", "pred"] + QCOLS], saved, cfg.name)
        worst = max(v["max_abs_diff_units"] for k, v in check.items() if isinstance(v, dict))
        check["verdict"] = "identical" if worst < 1e-3 else ("matches (tiny float differences)" if worst < 0.5 else "DIFFERENT")
    else:
        print(f"no saved predictions at {saved_path}; skipping the reproducibility check")

    manifest = {
        "model": cfg.name,
        "config": FINAL,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "forecast_origin_week": int(w.weeks[fold.origin]),
        "horizons": sorted(int(h) for h in pred["horizon"].unique()),
        "train_origin_weeks": [int(w.weeks[o]) for o in keep["train_origins"]],
        "features": keep["features"],
        "categorical": keep["categorical"],
        "relative_target": cfg.relative_target,
        "params": {k: v for k, v in cfg.params.items() if k != "num_threads"},
        "num_boost_round": int(booster.best_iteration),
        "quantile_rounds": cfg.quantile_rounds,
        "interval_levels": {str(k): list(v) for k, v in iv.LEVELS.items()},
        "data_file": PANEL.name,
        "data_sha256": sha256(PANEL),
        "training": info,
        "reproducibility_check": check,
        "versions": {"python": platform.python_version(), "lightgbm": lgb.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(json.dumps(check, indent=2) if check else "")
    print(f"bundle written to {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
