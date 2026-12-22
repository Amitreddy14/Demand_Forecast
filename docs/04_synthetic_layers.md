# 04 — Synthetic Promotion and Stock Layers

Status: v4, 21 Dec 2026 — rebuilt after the data audit (section 7): availability-aware ground truth, capped lifts, restocking after range gaps
Build: `python scripts/build_synthetic.py` (about 80 seconds, deterministic: same seeds give identical data) · Settings: `src/northfield/synthetic/config.py`
Numbers below: `reports/synthetic_realism.json`

## 1. What was added, and what was not touched

- Final dataset: `data/processed/weekly_panel_final.parquet` — 6,719,161 rows × 58 columns.
- The 36 real M5 columns are **identical** to `weekly_panel.parquet` (checked in code on every build).
- 22 synthetic columns are added, in three groups:
  - **Recorded** — what a planner or model would see in a real retailer's systems, *including their errors*.
  - **Assortment** — `is_ranged`: the product is on sale in that store that week. A retailer knows its range, so this is a known input; weeks that are not ranged are never forecast or scored.
  - **Ground truth** (`demand_true`, every `true_*` column, `demand_imputed_days`) — what really happened in the simulation. Used only to evaluate and audit. **Never a model input.**
- Two schema tables: `synthetic_promotion.parquet` (1,633 events) and `synthetic_promotion_item.parquet` (216,498 product-store rows).

## 2. Availability: how the real data's own gaps are treated

M5 has no stock or range data, but its sales show two kinds of gaps, found by the stock-out detector (docs/02):

| Gap in the real data | Size | Treatment |
|---|---|---|
| **Long no-sales gaps** (improbable zero runs over 56 days: delisted, seasonal or not on shelf) | 12.3% of listed weeks | Week is **not ranged**: no demand, no promotions, no orders, no stock count. Excluded from training and scoring. |
| **Short likely stock-outs** (improbable zero runs up to 56 days) | 4.9% of ranged days | Real demand is hidden, so the base demand is **imputed** from the product's selling rate on nearby in-stock days (56 days before the gap, else after it, else its average), with weekday pattern and Poisson noise. |

Why: before this, `demand_true` treated M5's own stock-out days as zero demand, and promotions were planned on products that were not on sale. Now `demand_true` is complete demand, and the only stock-outs in the recorded sales are the simulated ones, which are fully known.

## 3. How the promotion layer works

1. **Planned once for the chain**, like a real merchandising team: each event has a department, 3–40 products (median 20), 1–4 weeks, a mechanic, a depth and a **scope**: whole chain (62% of events), one state (29%) or one store (10%). 90% of events cover more than one store. Events are only planned where the product is ranged for the whole event. Start weeks follow how many product-stores are on sale, so the promoted share stays stable over time.
2. **Mechanic mix:** price cut (TPR) 54%, display 16%, feature (flyer) 15%, feature + display 8%, multi-buy 8%. Discount depth 10–40% (median 21%).
3. **Lift** depends on mechanic, category, depth, product, store and event, plus weekly noise. Anchors are lifts measured on real promotion data (dunnhumby): price cut +33%, display +75%, feature +193%, feature + display +336%. Grocery responds fully, household at 75%, hobbies at 50%; 10% of products barely respond; lift fades in later weeks. **Caps:** the random part of a lift is at most 2× the expected lift for its mechanic, depth and category, and no week exceeds 10×.
4. **After-effects:** a post-promotion dip and small cannibalisation of non-promoted products in the same store and department.
5. **Applied to daily base demand:** extra units added with Poisson noise, sized by the product's selling rate in a 4-week window centred on the day; dips remove units at random (binomial thinning).
6. **Execution and recording errors:** events cancelled but still on the calendar, stores not setting up a planned promotion, events run but missing from the calendar, one-week timing errors, missing depths.

## 4. How the stock layer works

A day-by-day replenishment simulation per product-store (each store has its own random stream):
1. Due deliveries arrive.
2. At the **start of each ranged segment** (launch, or return after a range gap) the store places an opening order sized on the next 4 weeks of demand.
3. Every Saturday the store orders up to: forecast × (lead time + 1 week) + safety stock. The forecast is the mean of the last 4 weeks of **observed** sales *since the segment started* (weeks with stock-outs scaled up, as real systems do), raised for **recorded** promotions by only 75% of their true uplift. Orders round up to case packs (1, 6, 12 or 24).
4. Customers buy: observed sales = min(true demand, stock on shelf). Unmet demand is a lost sale.
5. Shrinkage removes about 1.4% of stock per week.

Realistic errors: lead times of 1–3 weeks, 10% late deliveries, 8% short shipments, stock snapshots with count errors (12%), phantom stock (1% of empty shelves) and missing records (2%).

## 5. Realism check (ranged full weeks: 5,864,543)

| Measure | Synthetic | Reference | Verdict |
|---|---|---|---|
| Product-weeks on promotion (true / recorded) | 6.8% / 7.0%; 5.8–7.9% by year | Target 5–10%, stable over time | ✅ |
| Lift: price cut | 1.27× | 1.33× (real data) | ✅ |
| Lift: display | 1.59× | 1.75× | ✅ |
| Lift: feature | 2.54× | 2.93× | ✅ |
| Lift: feature + display | 4.09× | 4.36× | ✅ |
| Lift: multi-buy | 1.40× | 1.50× (assumption) | ✅ |
| Largest weekly lift | 10.0× (99.9th percentile 8.3×; 68 weeks at the cap) | No extreme tail | ✅ |
| Week after a promotion | 0.88× (dip) | Dip expected | ✅ |
| Promotions on weeks not ranged | 0 | None | ✅ |
| Calendar errors (of 1,633 events) | 68 cancelled, 46 unrecorded, 59 shifted, 87 depth missing; 6,296 product-store non-executions | Deliberate | ✅ |
| Recorded calendar agrees with truth | 99.0% of weeks | Mostly right, not perfect | ✅ |
| Stock-out days (share of ranged days) | 5.0% (4.7–5.3% by store) | Published retail rates around 5–10% | ✅ |
| Weeks with a stock-out: promotion / other | 17.1% / 8.9% | Promotions run out more often | ✅ |
| Units demanded that were sold (fill rate) | 92.9% (92.5–93.6% by store) | Typical 90–97% | ✅ |
| Demand lost in the first 4 weeks after a launch / after a range gap | 5.5% / 6.9% (7.1% overall) | No starving after a gap | ✅ |
| Stock snapshots wrong / missing (ranged weeks) | 6.9% / 2.0% | Deliberate | ✅ |

Lifts are measured against real sales on weeks without imputed days. They sit below the anchors because household and hobbies respond less, lift fades in later weeks, some products barely respond, and lifts are capped.

## 6. New columns

| Column | Group | Meaning |
|---|---|---|
| promo_id | Recorded | Promotion event on the planner's calendar (blank = none recorded) |
| promo_mechanic | Recorded | TPR, display, feature, feature_display, multibuy |
| promo_depth | Recorded | Discount depth as recorded (can be blank) |
| is_promo | Recorded | Week is on promotion according to the calendar |
| promo_price | Recorded | `sell_price × (1 − promo_depth)` |
| units_sold_observed | Recorded | Units sold after synthetic promotions and synthetic stock-outs (0 when not ranged) |
| on_hand_units | Recorded | End-of-week stock snapshot (with count errors; blank when missing or not ranged) |
| units_ordered, units_delivered | Recorded | Replenishment orders and deliveries that week |
| is_ranged | Assortment | Product on sale in this store this week (known input; not-ranged weeks are excluded) |
| promo_source, stock_source | Label | Always `synthetic` |
| demand_true | Ground truth | True demand: base demand (real sales, imputed on M5 stock-out days) plus promotion effects, before stock-outs |
| demand_imputed_days | Ground truth | Days in the week whose base demand was imputed (M5 stock-out) |
| true_is_promo, true_promo_mechanic, true_promo_depth, true_promo_scope | Ground truth | What really ran, and where |
| true_demand_multiplier | Ground truth | Lift or dip applied that week (1.0 = none) |
| true_lost_units | Ground truth | `demand_true − units_sold_observed` |
| true_stockout_days | Ground truth | Days the shelf was empty or demand went unmet |
| true_on_hand_end | Ground truth | Actual end-of-week stock |

The earlier M5-derived columns (`is_promo_t05/10/15`, `stockout_days`, `inactive_days`, `stock_status_week`, `is_censored`) stay in the file and describe the real M5 sales underneath.

## 7. Data audit, 21 Dec 2026: what was found and fixed

A full audit of the final dataset before modelling found five problems. Each is fixed in code, covered by a unit test, and guarded by a data-quality check that fails the build if it returns.

| # | Problem found | Size | Fix | Guard |
|---|---|---|---|---|
| 1 | Zero runs in the first weeks of the data were never tested by the stock-out detector (too little history before them) | 83,264 runs | Such runs are tested against the 56 days after them; labels only, never model inputs | `tests/test_stockouts.py`; dataset summary shows 0 untested runs |
| 2 | Promotions ran in weeks M5 shows the product unavailable (long no-sales gaps or mostly out of stock), and uplift was added there (one product with 0 real sales showed 4,421 units) | 68,475 promotion weeks (15% of all) | Long gaps become not-ranged weeks (no demand, promotions or orders); short stock-outs get imputed demand (row 3) | P23; `test_no_promotions_outside_ranged_weeks` |
| 3 | M5's own short stock-outs were treated as zero true demand | 4.9% of ranged days | Base demand imputed from nearby in-stock days | P17, P25; `test_imputation_fills_only_real_stockout_days` |
| 4 | Lift tail too long: up to 17.8×, 6,358 weeks above 5× | 1.4% of promotion weeks | Random part capped at 2× expected; weekly cap 10× | P24; `test_lifts_are_capped` |
| 5 | After a range gap the replenishment planned from the empty weeks and starved the shelf | 32% of demand lost in the first 4 weeks back | Opening order at every segment start; forecast uses weeks since the start only | `test_shelf_is_restocked_when_a_product_returns_after_a_gap` |

Also changed: promotion uplift is sized from a 4-week window centred on the day (a trailing window lagged sudden level changes), and no stock count is recorded in weeks a product is not ranged.

**Effect on the data:** zero-sales weeks fall from 25% to 12% of the modelling rows, because half of the old zeros were weeks the product was not on sale. Fill rate 92.9%, stock-out days 5.0% and the promoted share 7.0% stay in the realistic range.

## 8. Limitations

- Promotion effects are simulated: a model can only learn effects shaped by these assumptions. Results on promotion weeks show the method works; real lift sizes need Northfield's own data.
- Imputed base demand (4.9% of ranged days) follows the product's nearby selling rate; it cannot recover demand spikes that happened during a real M5 stock-out.
- "Not ranged" is inferred from long zero runs, because M5 has no range data. A real deployment would read the range plan directly.
- Simulated stock-outs are short and frequent (about 3.7 days per affected week), while the stock-outs visible in real M5 come in longer runs. This makes recorded week-to-week sales noisier than real M5 sales: correlation with the week before is 0.24 for recorded sales against 0.47 for real sales, and the two match from about 6 weeks back (figure 03). It makes the forecasting task slightly harder, not easier.
