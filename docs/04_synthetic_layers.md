# 04 — Synthetic Promotion and Stock Layers

Status: v3, 17 Dec 2026 — approved by mentor; built for all 10 stores; promotion start weeks now follow the assortment size (EDA fix)
Build: `python scripts/build_synthetic.py` (about 70 seconds) · Settings: `src/northfield/synthetic/config.py`
Numbers below: `reports/synthetic_realism.json`

## 1. What was added, and what was not touched

- Final dataset: `data/processed/weekly_panel_final.parquet` — 6,719,161 rows × 56 columns.
- The 36 real M5 columns are **identical** to `weekly_panel.parquet` (checked in code on every build).
- 20 synthetic columns are added, marked by `promo_source = "synthetic"` and `stock_source = "synthetic"`, in two groups:
  - **Recorded** — what a planner or model would see in a real retailer's systems, *including their errors*.
  - **Ground truth** (`demand_true` and every `true_*` column) — what really happened in the simulation. Used only to evaluate and audit (for example, how many lost sales the model recovers). **Never a model input.**
- Two schema tables: `synthetic_promotion.parquet` (1,592 events) and `synthetic_promotion_item.parquet` (239,683 product-store rows).

## 2. How the promotion layer works

1. **Planned once for the chain**, like a real merchandising team: each event has a department, 3–40 products (median 22), 1–4 weeks, a mechanic, a depth and a **scope** — whole chain (62% of events), one state (28%) or one store (10%). 90% of events cover more than one store. Start weeks are drawn in proportion to how many product-stores are on sale that week, so the promoted share stays stable as the assortment grows (5.8–7.9% in every year).
2. **Mechanic mix:** price cut (TPR) 55%, feature (flyer) 16%, display 14%, feature + display 8%, multi-buy 7%. Discount depth 10–40% (median 21%).
3. **Lift** depends on mechanic, category, depth, product, store and event, plus weekly noise. Anchors are lifts measured on real promotion data (dunnhumby): price cut +33%, display +75%, feature +193%, feature + display +336%. Grocery responds fully, household at 75%, hobbies at 50%; 10% of products barely respond; lift fades in later weeks.
4. **After-effects:** a post-promotion dip and small cannibalisation of non-promoted products in the same store and department.
5. **Applied to real daily sales:** extra units added with random (Poisson) noise sized by the product's recent selling rate; dips remove units at random (binomial thinning).
6. **Execution and recording errors:** events cancelled but still on the calendar, stores not setting up a planned promotion, events run but missing from the calendar, one-week timing errors, missing depths.

## 3. How the stock layer works

A day-by-day replenishment simulation per product-store (each store has its own random stream):
1. Due deliveries arrive.
2. Every Saturday the store orders up to: forecast × (lead time + 1 week) + safety stock. The forecast is the trailing 4-week mean of **observed** sales (weeks with stock-outs scaled up, as real systems do), raised for **recorded** promotions by only 75% of their true uplift. Orders round up to case packs (1, 6, 12 or 24).
3. Customers buy: observed sales = min(true demand, stock on shelf). Unmet demand is a lost sale.
4. Shrinkage removes about 1.4% of stock per week.

Realistic errors: lead times of 1–3 weeks, 10% late deliveries, 8% short shipments, stock snapshots with count errors (12%), phantom stock (1% of empty shelves) and missing records (2%).

## 4. Realism check (all stores, 6,688,671 full weeks)

| Measure | Synthetic | Reference | Verdict |
|---|---|---|---|
| Product-weeks on promotion (true / recorded) | 6.8% / 7.2%; 5.8–7.9% in every year | Target 5–10%, stable over time | ✅ |
| Lift: price cut | 1.28× | 1.33× (real data) | ✅ |
| Lift: display | 1.59× | 1.75× | ✅ |
| Lift: feature | 2.59× | 2.93× | ✅ |
| Lift: feature + display | 3.47× | 4.36× | ✅ |
| Lift: multi-buy | 1.34× | 1.50× (assumption) | ✅ |
| Week after a promotion | 0.89× (dip) | Dip expected | ✅ |
| Calendar errors (of 1,592 events) | 83 cancelled, 43 unrecorded, 65 shifted, 75 depth missing; 6,889 product-store non-executions | Deliberate | ✅ |
| Recorded calendar agrees with truth | 98.9% of weeks | Mostly right, not perfect | ✅ |
| Stock-out days (share of listed days) | 5.0% (4.8–5.3% by store) | Published retail rates around 5–10% | ✅ |
| Weeks with a stock-out: promotion / other | 15.1% / 8.6% | Promotions run out more often | ✅ |
| Units demanded that were sold (fill rate) | 92.3% (91.7–92.8% by store) | Typical 90–97% | ✅ |
| Stock snapshots wrong / missing | 7.0% / 2.0% | Deliberate | ✅ |

Lifts sit below the anchors because household and hobbies respond less, lift fades in later weeks, and some products barely respond.

## 5. New columns

| Column | Group | Meaning |
|---|---|---|
| promo_id | Recorded | Promotion event on the planner's calendar (blank = none recorded) |
| promo_mechanic | Recorded | TPR, display, feature, feature_display, multibuy |
| promo_depth | Recorded | Discount depth as recorded (can be blank) |
| is_promo | Recorded | Week is on promotion according to the calendar |
| promo_price | Recorded | `sell_price × (1 − promo_depth)` |
| units_sold_observed | Recorded | Units sold after synthetic promotions and synthetic stock-outs |
| on_hand_units | Recorded | End-of-week stock snapshot (with count errors, can be blank) |
| units_ordered, units_delivered | Recorded | Replenishment orders and deliveries that week |
| promo_source, stock_source | Label | Always `synthetic` |
| demand_true | Ground truth | True demand: real sales plus promotion effects, before stock-outs |
| true_is_promo, true_promo_mechanic, true_promo_depth, true_promo_scope | Ground truth | What really ran, and where |
| true_demand_multiplier | Ground truth | Lift or dip applied that week (1.0 = none) |
| true_lost_units | Ground truth | `demand_true − units_sold_observed` |
| true_stockout_days | Ground truth | Days the shelf was empty or demand went unmet |
| true_on_hand_end | Ground truth | Actual end-of-week stock |

The earlier M5-derived columns (`is_promo_t05/10/15`, `stockout_days`, `stock_status_week`, `is_censored`) stay in the file and describe the real M5 sales underneath.

## 6. Limitations

- Promotion effects are simulated: a model can only learn effects shaped by these assumptions. Results on promotion weeks show the method works; real lift sizes need Northfield's own data.
- The real M5 sales underneath already contain some real, unrecorded stock-outs (4.2% of days, detected earlier); the synthetic stock layer adds to them.
