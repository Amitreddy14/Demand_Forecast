# 06 — EDA and Features

Status: v1, 16 Dec 2026
EDA: `python scripts/run_eda.py` → `reports/eda_summary.json`, `reports/figures/` · Features: `src/northfield/features/build.py`
Data: `weekly_panel_final.parquet`, full weeks only (6,688,671 rows). Real M5 effects (trend, events, SNAP) are measured on real sales (`units_sold`); promotion and stock effects on the synthetic layers.

## 1. What drives demand — findings

| # | Finding | Number | What it means for the model |
|---|---|---|---|
| 1 | A product-store's own level explains half of all variation | 53% of the variance of log weekly units | Strong rolling-mean features; simple baselines will be hard to beat |
| 2 | Recent weeks matter, but fade fast | Correlation of log sales: lag 1 = 0.53, lag 4 = 0.40, lag 12 = 0.14, lag 52 = 0.03 | Short horizons gain most from recent sales; at 12 weeks ahead, level and planned drivers carry the forecast |
| 3 | Demand is concentrated | Top 20% of product-stores = 71% of units; bottom 50% = 9% | Weighted metrics (WMAPE) reflect business impact; report slow sellers separately |
| 4 | Many products sell irregularly | Smooth 48% of series (66% of units), intermittent 35%, erratic 9%, lumpy 9% (Syntetos-Boylan rule) | One model must handle zeros: quantile / Tweedie loss, no MAPE |
| 5 | FOODS is most of the business | FOODS 69% of units, HOUSEHOLD 22%, HOBBIES 9% | Category-level reporting; FOODS errors dominate cost |
| 6 | Demand grew | +15% from 2012 to 2015 | Recent windows (4–26 weeks) adapt to trend; no long-run detrending needed |
| 7 | Events move whole categories | Super Bowl +10% (FOODS, HOUSEHOLD); NBA Finals +8–12%; Christmas week −9 to −14% (store closed one day); Thanksgiving −5 to −10% | Event flags and names for the **target** week |
| 8 | SNAP benefit days lift FOODS | Weeks with 5 SNAP days +8% vs 0 days −6% (relative to the store-year average) | SNAP days per state in the target week |
| 9 | Promotions lift demand by mechanic | Recorded-calendar lift vs normal level: price cut 1.15×, multi-buy 1.23×, display 1.35×, feature 1.83×, feature + display 2.50× | Mechanic, depth and promotion flags for the target week |
| 10 | Deeper price cuts lift more | Price-cut lift 1.09× at 10–15% off up to 1.21× at 25–30% off | Depth as a number (capped at 50%) |
| 11 | Stock-outs hide promotion demand | Promotion weeks lose 12.3% of demand to empty shelves vs 6.9% in other weeks; recorded sales understate feature + display lift (2.27× vs 2.50× true) | Lost-sales handling matters most in promotion weeks |
| 12 | Recorded zero stock is a reliable stock-out signal | 90% of weeks with recorded zero stock had a true stock-out; 97% of true stock-out weeks show zero stock | Use the recorded snapshot to mark censored weeks — available to a real retailer |
| 13 | New products settle quickly | Launch week at 69% of the week-26 level; above 80% from week 1 | Weeks-since-launch feature; launch week is partial |

Figures: `01_weekly_units_by_category.png` (trend, seasonality, Christmas dips), `02_promotion_lift_by_mechanic.png` (true vs recorded lift), `03_autocorrelation.png` (lags by horizon), `04_launch_curve.png`.

## 2. Forecasting setup

- **Direct multi-horizon, one global model.** At a forecast origin week *o* (last week with known sales), predict each target week *t = o + h* for *h* = 1…12. The horizon *h* is a feature, so one model learns how information fades with distance.
- **Global** = one model for all 30,490 product-stores, so slow sellers borrow strength from similar products.
- **Target:** `units_sold_observed` (what the retailer records). Evaluation also scores against `demand_true` to measure lost-sales recovery.

## 3. Features (45 inputs)

Every feature is either **history** (data up to the origin week only) or **planned** (about the target week, but known in advance by a retailer). Nothing realised in the target week is used.

| Group | Features | Type |
|---|---|---|
| Forecast setup | horizon | — |
| Identity | store, department, category, region | Static |
| Recent level | last week's units; mean of last 4, 8, 13, 26, 52 weeks | History |
| Lost-sales-aware level | the same means over **in-stock weeks only** (recorded stock not zero) | History |
| Shape | std of last 13 weeks, share of zero weeks, 4-vs-26-week trend, weeks since last sale | History |
| Stock | stock-out share of last 13 weeks, last stock snapshot, weeks of cover | History |
| Hierarchy pooling | same product across all stores (13-week in-stock mean), store-department mean | History |
| Seasonality | same week last year (target − 52 weeks), fiscal week of the target | History / planned |
| Calendar | number of events, event names, event types (sporting, cultural, national, religious), store-closed days, SNAP days for the state | Planned |
| Price | planned shelf price, price vs regular price, price vs last-13-week average | Planned |
| Promotion (recorded calendar) | on promotion, mechanic, depth (capped at 50%), promotion the week before, promotion the week after | Planned |
| Lifecycle | weeks since launch in the store | Planned |

Build size: 4 origins × 12 horizons = 1.82M rows × 45 features in 13 seconds (323 MB). Missing values are kept as missing (no fill): history features are missing only before a product has data; promotion depth is missing outside promotions and in 5% of recorded promotions.

Leakage test (`tests/test_features.py`): every sales and stock value after the origin is overwritten with random numbers; all 45 features stay identical and only the target changes.

First signal check (rank correlation with the target, 4 origins): 4-week mean 0.71, 13-week in-stock mean 0.70 (0.75 at 1 week ahead → 0.65 at 12 weeks), same week last year 0.51; promotion weeks average 18.5 units vs 8.1 in other weeks. The in-stock means score about the same as plain means against recorded sales; their value shows when scoring against true demand, which is tested in modelling.

## 4. Assumptions and limits

- Planned price and the recorded promotion calendar are treated as known 12 weeks ahead. Real planners may finalise some promotions later; a later test can drop promotion features beyond a cut-off horizon.
- Promotion and stock findings come from the synthetic layers and follow their assumptions (docs/04).
- Event effects are averaged over 5 years and categories; single events vary year to year.
