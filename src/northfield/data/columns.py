"""Column contract for weekly_panel_final: what each column may be used for.

Ground-truth columns describe the simulation's hidden truth. Using any of them as a model
input would leak information a real retailer never has, so the modelling code must build
its inputs only from FEATURE_SAFE (plus features derived from them).
"""

KEYS = ["sku_id", "store_id", "week_id"]

# What the model learns to predict, and what it is scored against
TARGET_OBSERVED = "units_sold_observed"      # what the retailer actually records
TARGET_TRUE = "demand_true"                   # evaluation only: demand before stock-outs

# Allowed as model inputs (known to the retailer at forecast time, or derivable from history)
FEATURE_SAFE = [
    "dept_id", "category_id", "region_id", "week_start", "fiscal_year", "fiscal_week",
    "sell_price", "regular_price", "discount_depth",
    "is_promo", "promo_mechanic", "promo_depth", "promo_price",
    "pair_launch_week_id", "weeks_since_launch", "chain_closed_days",
    "n_events", "event_names", "has_sporting_event", "has_cultural_event", "has_national_event",
    "has_religious_event", "snap_days", "listed_days",
    "on_hand_units", "units_ordered", "units_delivered",
    # assortment plan: the product is on sale in this store this week (a retailer knows its range)
    "is_ranged",
]

# Never model inputs: the simulation's hidden truth
GROUND_TRUTH_ONLY = [
    "demand_true", "true_is_promo", "true_promo_mechanic", "true_promo_depth", "true_promo_scope",
    "true_demand_multiplier", "true_lost_units", "true_stockout_days", "true_on_hand_end",
    "demand_imputed_days",
]

# Real M5 sales and the flags derived from them (describe the real data under the synthetic layers)
REAL_M5_DESCRIPTIVE = [
    "units_sold", "days_in_week_data", "open_listed_days", "stockout_days", "inactive_days",
    "is_promo_t05", "is_promo_t10", "is_promo_t15", "stock_status_week", "is_censored",
    "demand_units", "demand_source", "is_partial_week",
]

LABELS = ["promo_id", "promo_source", "stock_source"]
