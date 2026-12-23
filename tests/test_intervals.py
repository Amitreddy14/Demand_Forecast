"""Conformal calibration gives the stated coverage on new data, even from badly calibrated quantiles."""
import numpy as np
import pandas as pd

from northfield.models import intervals as iv


def _frame(n, rng, shrink):
    scale = rng.uniform(1, 50, n)
    y = rng.poisson(scale).astype(float)
    # deliberately too-narrow "quantiles" (shrink < 1) around the true mean
    sd = np.sqrt(scale)
    return iv.add_groups(pd.DataFrame({"y": y, "model_scale": scale, "horizon_band": rng.choice(["1-4", "5-8", "9-12"], n),
                         "promo_recorded": rng.random(n) < 0.1,
                         "q05": scale - 1.645 * sd * shrink, "q95": scale + 1.645 * sd * shrink,
                         "q10": scale - 1.282 * sd * shrink, "q90": scale + 1.282 * sd * shrink}))


def test_cqr_reaches_stated_coverage_on_new_data():
    rng = np.random.default_rng(0)
    cal, new = _frame(20000, rng, 0.5), _frame(20000, rng, 0.5)
    for level in (0.80, 0.90):
        raw = iv.interval_stats(new["y"].to_numpy(), *iv._bounds(new, level))["coverage"]
        lo, hi = iv.apply(new, level, iv.fit(cal, level))
        cov = iv.interval_stats(new["y"].to_numpy(), lo, hi)["coverage"]
        assert raw < level - 0.1                     # the raw band is clearly too narrow
        assert abs(cov - level) < 0.015              # calibrated band hits the stated share


def test_bands_never_negative_and_pinball_is_zero_when_exact():
    rng = np.random.default_rng(1)
    df = _frame(1000, rng, 3.0)
    lo, hi = iv.apply(df, 0.9, iv.fit(df, 0.9))
    assert (lo >= 0).all() and (hi >= lo).all()
    assert iv.pinball(np.array([3.0, 5.0]), np.array([3.0, 5.0]), 0.9) == 0.0
