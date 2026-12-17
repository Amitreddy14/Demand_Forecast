# 06 — EDA and Features

Status: v2, 17 Dec 2026 — EDA extended (findings 14–20); numbers refreshed after the synthetic promotion fix
EDA: `python scripts/run_eda.py && python scripts/run_eda.py --part2` → `reports/eda_summary.json`, `reports/figures/` · Features: `src/northfield/features/build.py`
Data: `weekly_panel_final.parquet`, full weeks only (6,688,671 rows). Real M5 effects (trend, events, SNAP) are measured on real sales (`units_sold`); promotion and stock effects on the synthetic layers.

## 1. What drives demand — findings

| # | Finding | Number | What it means for the model |
|---|---|---|---|
| 1 | A product-store's own level explains half of all variation | 53% of the variance of log weekly units | Strong rolling-mean features; simple baselines will be hard to beat |
| 2 | Recent weeks matter, but fade fast | Correlation of log sales: lag 1 = 0.52, lag 4 = 0.39, lag 12 = 0.13, lag 52 = 0.02 | Short horizons gain most from recent sales; at 12 weeks ahead, level and planned drivers carry the forecast |
| 3 | Demand is concentrated | Top 20% of product-stores = 71% of units; bottom 50% = 9% | Weighted metrics (WMAPE) reflect business impact; report slow sellers separately |
| 4 | Many products sell irregularly | Smooth 48% of series (67% of units), intermittent 35%, erratic 9%, lumpy 8% (Syntetos-Boylan rule) | One model must handle zeros: quantile / Tweedie loss, no MAPE |
| 5 | FOODS is most of the business | FOODS 69% of units, HOUSEHOLD 22%, HOBBIES 9% | Category-level reporting; FOODS errors dominate cost |
| 6 | Demand grew | +15% from 2012 to 2015 | Recent windows (4–26 weeks) adapt to trend; no long-run detrending needed |
| 7 | Events move whole categories | Super Bowl +10% (FOODS, HOUSEHOLD); NBA Finals +8–12%; Christmas week −9 to −14% (store closed one day); Thanksgiving −5 to −10% | Event flags and names for the **target** week |
| 8 | SNAP benefit days lift FOODS | Weeks with 5 SNAP days +8% vs 0 days −6% (relative to the store-year average) | SNAP days per state in the target week |
| 9 | Promotions lift demand by mechanic | Recorded-calendar lift vs normal level (true demand): price cut 1.17×, multi-buy 1.22×, display 1.36×, feature 1.79×, feature + display 2.33× | Mechanic, depth and promotion flags for the target week |
| 10 | Deeper price cuts lift more | Price-cut lift 1.10× at 10–15% off up to 1.19× at 25–30% off | Depth as a number (capped at 50%) |
| 11 | Stock-outs hide promotion demand | Promotion weeks lose 12.6% of demand to empty shelves vs 6.8% in other weeks; recorded sales understate feature + display lift (2.17× vs 2.33× true) | Lost-sales handling matters most in promotion weeks |
| 12 | Recorded zero stock is a reliable stock-out signal | 90% of weeks with recorded zero stock had a true stock-out; 97% of true stock-out weeks show zero stock | Use the recorded snapshot to mark censored weeks — available to a real retailer |
| 13 | New products settle quickly | Launch week at 69% of the week-26 level; above 80% from week 1. Caveat: M5 lists a price only once a product sells, so some "launches" are first sales in the data, not true launches | Weeks-since-launch feature; launch week is partial |
| 14 | Stores change level abruptly and grow at different speeds | Growth 2012–2015 from −15% (WI_3) to +71% (WI_1); step jumps in WI_2 (2012), WI_1 (late 2012), CA_2 (2015); WI_1 and WI_2 the most volatile (week-to-week variation 0.29 and 0.34 vs 0.12–0.20 elsewhere) | Recent-window features and store as an input; report error by store; recent jumps make long windows misleading |
| 15 | A clear yearly pattern | FOODS peaks around fiscal week 23 (June, +13%) and is lowest in week 48 (December, −15%, includes the Christmas closure); HOUSEHOLD peaks week 36 (September, +12%); HOBBIES varies least (±10%) | Fiscal week of the target week and same week last year |
| 16 | Real prices and sales move in opposite directions over the longer run | Real M5 weeks priced 10–20% below a product's usual price sell 1.25× its average; 10–20% above sell 0.86×; within-product slope −0.52 | Planned price and price ratios as features. Descriptive only: long-run price levels differ from the short reactive markdowns in finding A of docs/02, which showed no lift |
| 17 | Promotion lift is front-loaded, then dips | Lined up by start: week 1 1.80×, week 2 1.37×, week 3 1.16×. Lined up by end: the week after a promotion 0.89× the pre-promotion level | Promotion-week-of-event is implicit; promotion the week before is a feature, to capture the dip |
| 18 | Promotions pull sales from neighbours | Non-promoted products lose 1% when up to 5% of their store-department is promoted, and 5% when more than 10% is | Share of the department on promotion is a candidate feature for modelling |
| 19 | Promotions are spread evenly | Recorded promotion share 6.9–7.3% by category, 7.1–7.3% by store, 6.0–7.9% by year; 86% of promoted weeks come from chain-wide events | Training and test periods see similar promotion frequency |
| 20 | Stock-outs are steady across stores and time | Lost demand 7.2–8.3% by store; 7.9% in 2012 vs 7.6% in 2015; FOODS loses most (8.1%) | One lost-sales treatment for all stores |

Figures: `01_weekly_units_by_category.png` (trend, seasonality, Christmas dips), `02_promotion_lift_by_mechanic.png` (true vs recorded lift), `03_autocorrelation.png` (lags by horizon), `04_launch_curve.png`, `05_store_trends.png`, `06_week_of_year_seasonality.png`, `07_real_price_vs_sales.png`, `08_promotion_event_study.png`, `09_lost_sales_by_quarter.png`.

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
- The EDA found and fixed a flaw in the synthetic promotion generator: start weeks were uniform over time, so 2011 had twice the promoted share of 2015 (10.2% vs 5.2%). Start weeks now follow the number of products on sale; the share is 5.8–7.9% in every year.
