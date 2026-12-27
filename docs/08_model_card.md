# 08 — Model card: Northfield promotion-aware demand forecast (v4)

Status: v1.1, 27 Dec 2026 (validation review added: docs/09) · Model: `lgbm_v4_final` (config `v4q` in `src/northfield/models/lgbm.py`) · Owner: Amit Reddy, Data Science Intern, Tailwyndz
Full method and every result: `docs/07_modelling.md` · Data: `docs/02`–`06`

## 1. What it is

One global LightGBM model that forecasts weekly unit demand for every product in every store (30,490 product-stores), 1 to 12 weeks ahead, with calibrated 80% and 90% ranges. It is built for promotions: the planner's promotion calendar and planned prices are inputs, so a planned promotion moves the forecast before it happens.

| | |
|---|---|
| Algorithm | LightGBM gradient-boosted trees, direct multi-horizon (horizon is an input; one model for all 12 weeks) |
| Target | units per week ÷ the product-store's own recent level (in-stock 13-week mean, fallbacks, floor 0.5); predictions are multiplied back to units |
| Loss | Tweedie, variance power 1.2, weighted by the level so errors count in units |
| Settings | learning rate 0.03 × 800 trees, 511 leaves, ≥ 200 rows per leaf, 80% features / 60% rows per tree, L2 10 (chosen by a tuning sweep, docs/07 §8) |
| Lost sales | weeks with recorded zero end-of-week stock are treated as "demand ≥ sales": a first pass estimates demand there, and the label becomes max(sold, estimate) |
| Ranges | 4 quantile models (5%, 10%, 90%, 95%), calibrated with conformalized quantile regression per horizon band × size band × promo/non-promo |
| Inputs | 46: recent sales levels (4–52 weeks, in-stock only, same week last year), trend, volatility, zero and stock-out shares; product, store, department, category, region; calendar, events, SNAP days; planned price, discount vs regular and vs recent price; planned promotion mechanic, depth, previous and next week; stock on hand at the forecast date |
| Training data | the 104 weeks before the forecast date, a forecast origin every 4 weeks: about 8 million rows |
| Training time | ~5–6 minutes on a 24-thread laptop (mean model 2.5 min, quantiles 2 min, the rest building features) |

**Every input is known at forecast time:** either history up to the forecast date or something planned in advance (price, promotion calendar, events). A test replaces all future sales with random numbers and checks that no input changes. Full audit, including two look-aheads found in how the data was built and measured: docs/09 §2.

**Assumption: the assortment plan is known.** Weeks when a product is off the range (delisted or seasonal) are not forecast, and are left out of its sales averages. A retailer knows this from its range plan; in this data it was inferred from the whole history. Without it, test error is at most 0.385 (baseline 0.429), and the model's lead holds (docs/09 §2.2).

## 2. Intended use

- **Users:** category and replenishment planners at Northfield Retail.
- **Decision:** how many units to stock per product-store-week, especially around promotions, 1–12 weeks ahead.
- **Recommended use:** order to the **top of the 80% range (the 90th percentile)**. With the assumed costs (30% margin; weekly holding and waste 8% for food, 3% otherwise) this is the cost-optimal level. Use the mean forecast for reporting, budgets and the promotion-uplift view.
- **Level:** product × store × week. Totals for a store or category can be summed from it; the ranges cannot simply be added.

**Not for:**
- daily or intraday replenishment (the model is weekly);
- new products with no sales history in any store (they fall back to chain-wide levels; not evaluated separately);
- pricing decisions, i.e. choosing the discount that maximises profit. The model shows how demand responds to the planned promotion; the price elasticity it learned comes from the synthetic promotion layer, not from Northfield's real history;
- forecasts beyond 12 weeks.

## 3. How it was evaluated

Rolling-origin backtest: four 12-week windows, each forecast only from data before it. Three validation windows (origins 13 Jun, 5 Sep and 28 Nov 2015) were used for every design and tuning choice. The **test window** (forecast on 20 Feb 2016 for 27 Feb – 14 May 2016) was run once, after every choice was written down (docs/07 §9).

Metrics:
- **WMAPE:** total absolute error ÷ total units. Business-weighted, and works with zero weeks.
- **Bias:** total forecast ÷ total actual − 1; shows the direction.
- **MASE:** error relative to a naive forecast, so each product counts equally.
- Interval **coverage** and **width**.
- **Cost** of over- and under-stocking.

Each is reported against recorded sales and against true demand (known here because the promotion and stock layers are simulated).

## 4. Results

| | Validation | **Test** |
|---|---|---|
| WMAPE: model | 0.3735 | **0.375** |
| WMAPE: best baseline (13-week average × promotion lift) | 0.419 | 0.411 |
| Improvement | 10.9% | **8.7%** |
| WMAPE in promotion weeks: model / baseline | 0.368 / 0.400 | 0.393 / 0.413 |
| Bias vs recorded sales: all / promotion weeks | −0.3% / −1.4% | +3.5% / +6.1% |
| Bias vs true demand: all / promotion weeks | −6.9% / −12.8% | −3.3% / −6.9% |
| 80% range coverage / mean width | 80.0% / 11.9 units | 80.5% / 12.5 units |
| 90% range coverage / mean width | 90.0% / 15.6 units | 90.5% / 16.5 units |
| Cost at the 90th percentile vs best-buffered baseline | −21% (fill 94% vs 89%) | **−22% (fill 95% vs 89%)** |

- **Test breakdown:** better than the baseline at every horizon (6–12%), in every category (3–11%) and in every store (3–14%).
- **Error by horizon (test):** 0.348 for weeks 1–4, 0.381 for weeks 5–8, 0.395 for weeks 9–12.
- **Without the promotion inputs** (ablation on validation): promotion-week WMAPE rises from 0.38 to 0.46, and those weeks are under-forecast by 31%.
- **By segment (test):** better than the baseline in 68 of 70 store × department cells (not in HOUSEHOLD_1 at TX_3 and TX_1), and in every promotion type except in-store displays (0.408 vs 0.399) (docs/09 §3).
- **Aggregated (test, forecast accuracy = 1 − WMAPE):** 94% at store × category × week, 96% for the chain. At these levels the +3.5% level shift dominates, and the baseline is slightly better against recorded sales (docs/09 §3.6).

## 5. Limitations and risks

1. **Synthetic promotions and stock.** The demand history is real (Walmart M5). The promotion calendar, the lifts (anchored to published dunnhumby results: +33% to +336% by mechanic) and the stock levels are simulated. The results show the method learns and forecasts promotion effects; real lift sizes must be re-learned on Northfield's own promotion history before the numbers are relied on.
2. **Forecast level moved in the test window.** It was +3.5% against recorded sales (+6.1% in promotion weeks; TX_3 +9.4%), against −0.3% in validation. Against true demand it stayed slightly under (−3.3%). One window cannot separate spring seasonality from drift, so it is monitored, not tuned away (section 7).
3. **Stock-outs cap the history.** Training on capped sales leaves the forecast below true demand, by 3–7% overall and more in promotion weeks. The ranges inherit this: against true demand in promotion weeks they cover 77% / 88% instead of 80% / 90%. Daily on-shelf stock data would reduce it.
4. **Wide ranges at product-store level.** A typical 80% range is about 12 units wide around a typical forecast of about 10. This is real demand noise for single items in single stores. Ranges narrow when aggregated, and orders use only the upper edge.
5. **Cost figures rest on assumed margins and holding costs.** Northfield has not supplied any. The ranking held in all 9 tested combinations (margin 20–40%, holding 3–15%), but the size of the saving depends on them.
6. **Single-week cost view.** Leftover stock is not carried to the next week, and lead times, pack sizes and shelf limits are not modelled. It measures forecast quality in money; it is not an inventory simulation.
7. **Weakest segments:** in-store display promotions on the test window (worse than the baseline, +21% bias; 17% of planned displays never ran); flyer + display weeks, whose 80% band covers 72%; household and TX_3 (gains of 3%); HOBBIES and slow sellers (mostly unavoidable noise). Details and causes: docs/09 §3.5.
8. **Assortment plan assumed known** (see section 1). Without it, test error is at most 0.385 instead of 0.375.

## 6. Fairness and data protection

The data has no customer or personal information: products, stores and weeks only. The main fairness risk is operational: slow sellers and small stores get proportionally wider ranges, so a single range rule overstocks them more. Ranges are calibrated separately by sales size, so each size band gets its stated coverage.

## 7. Operating it

- **Retraining:** weekly, on the latest 104 weeks; about 6 minutes on one machine. Recalibrate the ranges each quarter on the latest scored windows.
- **Monitoring:** compare each week's forecast with actuals as they arrive, by store and category:
  - Alert when the 4-week bias passes ±5% or the 80% coverage leaves 75–85%. Both happened in places in the test window (promotion-week bias +6.1%).
  - Break bias down by promotion type: display promotions over-forecast on the test window.
  - Track the share of stock-out weeks: if it rises, the gap to true demand grows.
- **Fallback:** if the model or its inputs fail, use the promotion rule (13-week in-stock average × typical lift per mechanic), which is always computable.
- **Reproducibility:** fixed seeds, versioned configs (`CONFIGS` in `lgbm.py`), the data rebuild is deterministic (identical hash), and 37 automated tests.

## 8. Before production at Northfield

1. Replace the synthetic layers with Northfield's real promotion calendar and stock records; re-run the data-quality suite (42 checks), the backtest and the calibration.
2. Get real unit margins and holding/waste costs per category; re-run the cost analysis.
3. Agree the ordering quantile with planners: the 90th percentile under the current assumptions.
4. Run in shadow mode for 4–8 weeks: forecasts produced, not acted on, compared with planners' orders.
