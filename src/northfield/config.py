"""Central configuration for the dataset build.

Every rule threshold lives here so that a reviewer can see, in one place,
which assumptions shape the derived fields. Change a value here, rebuild,
and the dataset report records the values that were used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    raw: Path = REPO_ROOT / "data" / "raw"
    processed: Path = REPO_ROOT / "data" / "processed"
    reports: Path = REPO_ROOT / "reports"


@dataclass(frozen=True)
class PromoRules:
    # Regular price = highest shelf price over this many trailing weeks (current week included).
    regular_price_window_weeks: int = 8
    # Discount depth (1 - price / regular price) needed to call a week discounted.
    # The build computes flags for every threshold below; `primary_threshold` feeds the promotion tables.
    thresholds: tuple[float, ...] = (0.05, 0.10, 0.15)
    primary_threshold: float = 0.10
    # A discount lasting longer than this is a permanent price change, not a promotion.
    max_promo_weeks: int = 8
    # After a promotion the price must rise back by at least this share of the threshold
    # (e.g. 0.5 x 10% = 5% above the lowest promo price) to confirm the drop was temporary.
    bounce_back_share: float = 0.5


@dataclass(frozen=True)
class StockoutRules:
    # Daily selling rate is estimated from this many calendar days before a zero run.
    rate_window_days: int = 56
    # Need at least this many listed, open days in that window to trust the rate.
    min_history_days: int = 14
    # A run with too little history before it (e.g. in the first weeks of the data) is tested
    # against the same window *after* the run instead. These are labels for historical data,
    # never model inputs, so looking forward is allowed here.
    forward_history_fallback: bool = True
    # How P(zero day) is estimated before a run:
    #   "empirical": share of zero days in the window (Laplace-smoothed) — robust to bursty demand
    #   "poisson":   exp(-rate) — assumes Poisson demand; over-flags on M5 (kept for comparison)
    method: str = "empirical"
    # A zero run is a likely stock-out when P(run | normal selling) is below this.
    # Strict because millions of runs are tested (multiple testing).
    p_threshold: float = 0.001
    # Improbable zero runs longer than this are labelled "inactive" (delisting, seasonal gap), not stock-outs.
    max_stockout_run_days: int = 56
    # A store-day is closed when the store's total units fall below this share of its median day.
    closure_share_of_median: float = 0.10
    # A week is "mostly out of stock" when at least this many listed days are stock-out days.
    mostly_out_days: int = 4


@dataclass(frozen=True)
class BuildConfig:
    paths: Paths = field(default_factory=Paths)
    promo: PromoRules = field(default_factory=PromoRules)
    stockout: StockoutRules = field(default_factory=StockoutRules)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["paths"] = {k: str(v) for k, v in d["paths"].items()}
        return d
