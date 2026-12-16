"""Leakage tests for the feature builder: nothing after the forecast origin may change a feature."""
import numpy as np
import pandas as pd

from northfield.features.build import build_features, feature_columns, history_matrices, to_wide


def _toy_panel(S=6, W=80, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(S):
        for w in range(W):
            y = rng.poisson(5)
            promo = rng.random() < 0.1
            rows.append({
                "sku_id": f"FOODS_1_{s:03d}", "store_id": "CA_1" if s % 2 else "TX_1", "dept_id": "FOODS_1",
                "category_id": "FOODS", "region_id": "CA" if s % 2 else "TX", "week_id": 11101 + w,
                "week_start": pd.Timestamp("2011-01-29") + pd.Timedelta(weeks=w), "fiscal_week": w % 52 + 1,
                "n_events": int(w % 13 == 0), "event_names": "SuperBowl" if w % 13 == 0 else "",
                "has_sporting_event": w % 13 == 0, "has_cultural_event": False, "has_national_event": False,
                "has_religious_event": False, "chain_closed_days": 0, "is_partial_week": False,
                "units_sold_observed": y, "listed_days": 7, "on_hand_units": float(rng.integers(0, 20)),
                "sell_price": 3.0, "regular_price": 3.0, "is_promo": promo,
                "promo_mechanic": "TPR" if promo else None, "promo_depth": 0.2 if promo else np.nan,
                "snap_days": 2, "weeks_since_launch": w,
            })
    return pd.DataFrame(rows)


def _features(panel, origin):
    w = to_wide(panel)
    return build_features(w, history_matrices(w), [origin])


def test_future_sales_and_stock_do_not_change_features():
    panel = _toy_panel()
    origin = 60
    before = _features(panel, origin)
    cut = 11101 + origin
    tampered = panel.copy()
    after_origin = tampered["week_id"] > cut
    rng = np.random.default_rng(1)
    tampered.loc[after_origin, "units_sold_observed"] = rng.poisson(500, after_origin.sum())
    tampered.loc[after_origin, "on_hand_units"] = 0.0
    after = _features(tampered, origin)
    cols = feature_columns(before)
    pd.testing.assert_frame_equal(before[cols], after[cols])
    assert not before["target"].equals(after["target"])      # only the target may change


def test_one_row_per_series_and_horizon():
    feats = _features(_toy_panel(), 60)
    assert len(feats) == 6 * 12
    assert sorted(feats["horizon"].unique()) == list(range(1, 13))
    assert (feats["target_week"] - feats["origin_week"] == feats["horizon"]).all()
