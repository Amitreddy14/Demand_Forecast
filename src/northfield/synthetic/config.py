"""Every assumption behind the synthetic layers, in one place.

Lift anchors come from measured promotion lifts on real retail data (dunnhumby
"Breakfast at the Frat", analysed in the Tailwyndz Propel P3 assignment):
feature + display +336%, feature only +193%, display only +75%, price cut only +33%.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class PromoSimConfig:
    seed: int = 20261214
    # Share of product-weeks that should be on promotion (actual executions)
    target_promo_week_share: float = 0.07
    # Mechanic mix (must sum to 1)
    mechanic_mix: dict = field(default_factory=lambda: {
        "TPR": 0.55, "display": 0.15, "feature": 0.15, "feature_display": 0.08, "multibuy": 0.07})
    # Median lift of each mechanic at a 20% discount (anchored to real measured lifts)
    mechanic_lift: dict = field(default_factory=lambda: {
        "TPR": 0.33, "display": 0.75, "feature": 1.93, "feature_display": 3.36, "multibuy": 0.50})
    # Category response scale (assumption: grocery responds most, hobbies least)
    category_scale: dict = field(default_factory=lambda: {"FOODS": 1.0, "HOUSEHOLD": 0.75, "HOBBIES": 0.5})
    depth_range: tuple = (0.10, 0.40)
    depth_elasticity_power: float = 0.7      # lift grows with (depth / 0.20) ** power
    duration_probs: tuple = (0.40, 0.30, 0.20, 0.10)   # 1, 2, 3, 4 weeks
    week_decay: tuple = (1.0, 0.85, 0.72, 0.62)        # promotion fatigue by week of the event
    skus_per_event: tuple = (3, 40)
    # Who an event is planned for: whole chain, one region (state) or one store
    scope_mix: dict = field(default_factory=lambda: {"chain": 0.6, "region": 0.3, "store": 0.1})
    store_effect_sd: float = 0.10            # stores respond a little differently to the same event
    store_noncompliance_share: float = 0.03  # store did not set up a planned promotion
    product_effect_sd: float = 0.30          # some products respond far more than others
    non_responder_share: float = 0.10        # products that barely react to promotions
    event_effect_sd: float = 0.15
    weekly_noise_sd: float = 0.15
    # The random part of a lift (product x store x event x week) is at most this many times the
    # expected lift for its mechanic, depth and category; and no week exceeds max_multiplier.
    # Without these caps the lognormal tail produced lifts up to 17.8x (found in the data audit).
    lift_noise_cap: float = 2.0
    max_multiplier: float = 10.0
    post_promo_dip: tuple = (0.05, 0.25)     # share of the lift "paid back" the week after
    cannibal_max: float = 0.10               # max sales loss for non-promoted SKUs in the same dept-week
    # Recording errors (what the planner's promotion calendar gets wrong)
    not_executed_share: float = 0.05         # event planned and recorded, but cancelled everywhere
    unrecorded_share: float = 0.03           # ran, but missing from the calendar
    timing_error_share: float = 0.04         # calendar start shifted by one week
    missing_depth_share: float = 0.05        # discount depth blank in the calendar


@dataclass(frozen=True)
class AvailabilityConfig:
    """How the real M5 data's own gaps are treated in the synthetic world (data audit, 21 Dec).

    - Long improbable zero runs (the detector's "inactive" label) mean the product was not on
      sale in that store: those weeks are *not ranged*. No demand, promotions or orders there.
    - Short likely stock-outs in M5 hide real demand. On those days the base demand is imputed
      from the product's selling rate on nearby in-stock days, so `demand_true` is complete and
      the only stock-outs in the observed sales are the simulated, fully known ones.
    """
    seed: int = 20261221
    rate_window_days: int = 56               # days of clean history used for the imputation rate
    min_history_days: int = 14               # else use the same window after the gap, else the series average


@dataclass(frozen=True)
class StockSimConfig:
    seed: int = 20261215
    lead_time_weeks_probs: tuple = (0.60, 0.30, 0.10)  # 1, 2, 3 weeks
    safety_z_range: tuple = (1.2, 2.2)       # per product-store service target varies
    forecast_window_weeks: int = 4           # replenishment forecast = trailing mean of observed sales
    planner_promo_uplift_share: float = 0.75  # planners add only part of the true expected uplift
    # The replenishment system scales up history weeks that had stock-out days (7 / in-stock days,
    # capped at 2x), as real systems do, so one stock-out does not spiral into the next.
    unconstrain_history: bool = True
    late_delivery_share: float = 0.10        # delivery arrives one week late
    partial_delivery_share: float = 0.08     # delivery short-shipped
    partial_fill_range: tuple = (0.5, 0.9)
    daily_shrink_rate: float = 0.002         # ~1.4% of stock lost per week (theft, damage)
    count_error_share: float = 0.12          # stock snapshot off by a random amount
    count_error_sd: float = 0.15
    phantom_stock_share: float = 0.01        # system shows stock when the shelf is empty
    missing_snapshot_share: float = 0.02
    case_pack_options: tuple = (1, 6, 12, 24)


@dataclass(frozen=True)
class SyntheticConfig:
    promo: PromoSimConfig = field(default_factory=PromoSimConfig)
    stock: StockSimConfig = field(default_factory=StockSimConfig)
    availability: AvailabilityConfig = field(default_factory=AvailabilityConfig)

    def as_dict(self) -> dict:
        return asdict(self)
