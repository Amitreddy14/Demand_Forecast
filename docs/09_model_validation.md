# 09 — Model validation: lost sales, look-ahead, performance by segment

Status: v1.1, 27 Dec 2026 (lost-sales label check and treatment comparison added) · Model: `lgbm_v4_final` (v4, unchanged) · Answers the mentor's review of 26 Dec 2026
Scripts: `scripts/validate_lost_sales.py`, `scripts/check_leakage.py`, `scripts/segment_analysis.py` → `reports/model/lgbm_v4_final/{lost_sales,leakage,segments}/`

None of these checks retrains the delivered model or changes a result. They read the data, the saved predictions and the saved test model. The headline numbers in docs/07 §11 stand.

| Question | Answer |
|---|---|
| Does the lost-sales treatment work? | Yes. The zero-stock flag finds 97% of real stock-out weeks (89% of flagged weeks are real), and the weeks it misses hold 3% of lost demand. In stock-out weeks it brings training labels from 38% below true demand to 22% below. Against the alternatives (ignore or drop stock-out weeks) it has the lowest error and bias against true demand, especially in promotion weeks; it costs 0.5% error against recorded sales, which stock-outs cap (§1.3). |
| Was future information used? | Not in features, tuning or calibration (§2.1). Two look-aheads were found in how the *data* was built. One has no effect (0.3749 → 0.3750). The other, the range flag, is a stated assumption: without it, test error is at most 0.385 and the baseline's 0.429, so the model's lead holds (§2.2). |
| How does it perform by segment? | Better than the baseline at every horizon, in every category, store and size band, and in 68 of 70 store × department cells. Weakest: in-store display promotions on test (worse than baseline, +21% bias), household in TX_3, slow sellers and flyer + display bands (72% coverage) (§3). |

## 1. Lost-sales treatment

**What it does.** Recorded sales stop at what was on the shelf. A week whose recorded end-of-week stock is zero is treated as *censored*: true demand was at least the recorded sales. A first model, trained on the other weeks, estimates demand in censored weeks. The training label becomes max(sold, estimate), and the final model trains on those labels (docs/07 §5). The flag uses only the store's own stock count, which a retailer has.

### 1.1 Does the flag find the real stock-outs?

Measured on the weeks the validation models train on (4.75 M product-store-weeks). It is compared with the simulator's true stock-out days, which are known here only because stock is simulated.

| | All weeks | Promotion weeks | Other weeks |
|---|---|---|---|
| Weeks flagged | 10.3% | 16.7% | 9.9% |
| Flagged weeks that are real stock-outs (precision) | 89.0% | 91.8% | 88.6% |
| Real stock-out weeks that are flagged (recall) | 97.0% | 97.0% | 97.0% |
| Demand lost to stock-outs | 7.2% | 12.1% | 6.2% |
| Lost demand inside flagged weeks | 97.0% | 97.1% | 96.9% |

The flag misses only weeks where a short stock-out was refilled before the end-of-week count, and those hold 3% of the lost demand. It works as well in promotion weeks as elsewhere.

### 1.2 Effect on the model (validation, 3 windows)

| | v2, sales as recorded | v3, lost sales treated |
|---|---|---|
| Bias vs recorded sales | −2.5% | +0.6% |
| Bias vs true demand | −9.1% | −6.2% |
| Bias vs true demand, promotion weeks | −15.8% | −11.7% |
| WMAPE vs recorded sales | 0.373 | 0.376 |

About a third of the gap to true demand closes, at almost the same error. The rest remains because the history the first model learns from is itself capped.

### 1.3 Label check and alternative treatments

`python scripts/validate_lost_sales.py --threads 24`: validation windows only (the test window is not used); results in `reports/model/lgbm_v4_final/lost_sales/`.

**Are the corrected labels closer to true demand?** The first pass is run exactly as in training, and the labels are compared with the simulator's true demand.

| Training labels (per validation window: 1 / 2 / 3) | Value |
|---|---|
| Training rows flagged as stock-out weeks | 10.1% / 10.1% / 10.1% |
| Their share of true demand | 18.2% / 18.2% / 17.9% |
| Stock-out weeks: recorded sales vs true demand | −38.5% / −38.3% / −38.1% |
| Stock-out weeks: corrected labels vs true demand | **−22.4% / −22.3% / −22.0%** |
| Stock-out weeks: label error (WMAPE vs true), before → after | 0.385 → 0.269 / 0.383 → 0.268 / 0.381 → 0.266 |
| Labels raised by the correction | 46% of stock-out weeks |
| Other weeks: recorded sales vs true demand | −0.3% (the flag leaves almost no lost demand behind) |
| All labels vs true demand, before → after | −7.2% → −4.3% / −7.2% → −4.3% / −7.0% → −4.2% |

Stock-out weeks are only a tenth of the rows but a fifth of demand: stock-outs hit fast sellers and promotions. Their recorded sales understate demand by 38%. The correction closes about 40% of that gap. It cannot close all of it, because the first pass learns from history that is itself capped; it raises a label only where its estimate is above what was sold.

**Is "impute" the best treatment?** The main model was retrained with the v4 settings under each option, on the 3 validation windows pooled.

| Treatment | WMAPE vs recorded sales | Bias vs recorded | Promo bias vs recorded | WMAPE vs true demand | Bias vs true demand | Promo WMAPE vs true | Promo bias vs true |
|---|---|---|---|---|---|---|---|
| None: train on sales as recorded | **0.3716** | −3.3% | −6.0% | 0.3672 | −9.7% | 0.3702 | −16.9% |
| Drop: leave stock-out weeks out | 0.3717 | −2.8% | −4.8% | 0.3658 | −9.3% | 0.3666 | −15.8% |
| **Impute (v4 as delivered)** | 0.3735 | **−0.3%** | **−1.4%** | **0.3653** | **−6.9%** | **0.3623** | **−12.8%** |

How to read it:
- **Against true demand, what orders must cover, impute is best on every measure.** It has the lowest error, and its bias is 2.8 points smaller overall and 4.1 points smaller in promotion weeks than training on sales as recorded.
- **Against recorded sales, the other two look 0.5% better.** Recorded sales are themselves capped by stock-outs, so a forecast that repeats past stock-outs scores better against them. Scoring only against recorded sales would reward learning the stock-outs.
- **"Drop" is a weaker fix.** Its error against true demand is close to impute's (0.3658 vs 0.3653), but its bias is not: leaving stock-out weeks out removes exactly the high-demand weeks, so the model still learns a lower level.
- **Impute also gives the steadiest forecast against recorded sales** (bias −0.3% vs −2.8% to −3.3%), so planners see no systematic shortfall.

Conclusion: the treatment is validated. Impute is kept; the choice was made before the test, and this comparison supports it.

## 2. Look-ahead audit

### 2.1 Model, tuning, calibration

| Check | How | Result |
|---|---|---|
| Inputs | Each of the 46 inputs is listed with the week it describes and why it is known at the forecast date (`leakage/inputs.csv`): history up to the forecast date; master data; the published calendar; SNAP days; the planned price; the planner's promotion calendar *as recorded* (17% of test-window displays never ran); horizon | ✅ |
| Feature code | Unit tests overwrite all future sales and stock with random numbers; every input stays identical. Baselines likewise | ✅ 7 tests pass |
| Training labels | Every label's week is on or before the forecast date (test) | ✅ |
| Tuning | Only the 3 validation windows; selection rule fixed before the sweep; choices committed to git before the test ran | ✅ |
| Calibration | Each window's interval factors fitted on **earlier windows only**. (docs/07 §6 used leave-one-out, which let later windows calibrate earlier ones; the test always used earlier windows only) | ✅ Coverage below |

| Window | Calibrated on | 80% band | 80%, promo weeks | 90% band | 90%, promo weeks |
|---|---|---|---|---|---|
| Validation 2 | Validation 1 | 80.3% | 80.6% | 90.9% | 89.9% |
| Validation 3 | Validations 1–2 | 80.4% | 80.1% | 90.4% | 90.0% |
| Test | Validations 1–3 | 80.5% | 80.0% | 90.5% | 90.3% |

### 2.2 How the data was built: two look-aheads, measured

Tested on the test window with the saved test model, re-predicting with inputs altered on purpose. The re-predicted rows match the saved predictions to 6 × 10⁻¹⁴.

**Simulated stock after a launch or return. No effect.** At a launch or a return after a gap, the stock simulator sized the opening order on the next 4 weeks of *true* demand. So stock on hand in the first weeks carries future information.

| | Value |
|---|---|
| Test rows affected (forecast date 0–2 weeks after a launch or return) | 9,844 (2.8%) |
| Their WMAPE / with stock inputs blanked | 0.404 / 0.413 |
| Other rows' WMAPE | 0.374 |
| Test WMAPE / with stock inputs blanked on affected rows | 0.3749 / 0.3750 |

The affected rows are *harder* than the rest, not easier, so the model is not exploiting the look-ahead. Not rebuilt: a rebuild would mean retraining and re-scoring the test window for a 0.0001 effect.

**Range flag. A stated assumption.** Weeks in a long run of no sales are marked "not on the range" (delisted or seasonal) rather than zero demand (docs/04 §7). Those weeks are never forecast and are left out of sales averages. Whether a run counts as long was decided from the *whole* history, after the forecast date included.

| | Model | Promotion rule |
|---|---|---|
| Test rows off the range at the forecast date (product returns within 12 weeks) | 16,212 (4.6%) | same |
| WMAPE on those rows: with the flag / without | 0.487 / 0.691 | — |
| Test WMAPE: with the flag / without | **0.375 / 0.385** | 0.411 / 0.429 |
| Model's lead over the baseline: with / without | 8.7% / 10.3% | |

*Without* means past gap weeks are treated as on-sale weeks with zero sales and the inputs rebuilt. The model's number is an upper bound, because the model was trained with the flag.

How to read it: in a retailer this is the **assortment plan** (which products are ranged in which weeks), which is known before forecasting. It looked ahead here only because it had to be inferred from sales. **Assumption: the assortment plan is known at forecast time.** If it is not, test error is at most 0.385, and the model still leads the baseline, which loses more without the flag.

## 3. Performance by segment

From the saved predictions. Validation = the 3 windows pooled; test = the locked test window. Gain = error reduction against the promotion rule. Coverage = calibrated 80% band (test).

### 3.1 By forecast horizon

| Weeks ahead | Validation: model / rule | Test: model / rule | Test gain | Test bias | Test 80% coverage |
|---|---|---|---|---|---|
| 1–4 | 0.348 / 0.390 | 0.348 / 0.381 | 8.8% | +2.4% | 80.2% |
| 5–8 | 0.375 / 0.423 | 0.381 / 0.418 | 8.9% | +5.0% | 80.6% |
| 9–12 | 0.396 / 0.444 | 0.395 / 0.431 | 8.5% | +3.1% | 80.7% |

Error grows with distance, from 0.339 at 1 week to 0.39–0.41 at 9–12 weeks, as expected. The gain over the baseline stays at 6–12% at every single horizon (`segments/segments_test.csv`). Bias peaks at +5% to +7.5% at horizons 7–9, just after the test window's busiest promotion weeks (6–8, when 13–14% of products are on promotion; §3.5).

### 3.2 By category and department

| | Share of units | Validation: model / gain | Test: model / gain | Test bias |
|---|---|---|---|---|
| FOODS | 68% | 0.359 / 13.4% | 0.358 / 10.9% | +2.9% |
| — FOODS_1 / 2 / 3 | 8% / 15% / 46% | 0.410 / 0.376 / 0.345 | 0.405 / 0.368 / 0.347 | |
| HOUSEHOLD | 23% | 0.385 / 7.6% | 0.392 / **3.4%** | **+5.4%** |
| — HOUSEHOLD_1 / 2 | 18% / 5% | 0.352 / 0.525 | 0.357 (gain **2.2%**) / 0.527 | +6.0% / +3.0% |
| HOBBIES | 9% | 0.449 / **3.1%** | 0.461 / 6.5% | +3.8% |
| — HOBBIES_1 / 2 | 8% / 1% | 0.418 / 0.719 | 0.433 / 0.709 | |

### 3.3 By store

| Store | Validation: model / gain / bias | Test: model / gain / bias |
|---|---|---|
| CA_1 | 0.357 / 10.9% / +3.1% | 0.358 / 10.0% / +4.8% |
| CA_2 | 0.390 / 7.0% / **−11.1%** | 0.368 / 8.1% / +0.5% |
| CA_3 | 0.351 / 15.6% / +2.1% | 0.365 / 6.7% / **+7.8%** |
| CA_4 | 0.394 / 8.1% / +1.5% | 0.402 / 7.8% / +1.3% |
| TX_1 | 0.397 / 10.3% / +2.2% | 0.411 / 6.9% / +5.4% |
| TX_2 | 0.370 / 9.5% / −0.9% | 0.385 / 10.2% / +5.6% |
| TX_3 | 0.382 / 11.9% / +3.1% | 0.401 / **3.2%** / **+9.4%** |
| WI_1 | 0.358 / 9.0% / +3.1% | 0.350 / 9.5% / +4.6% |
| WI_2 | 0.380 / 11.8% / −2.1% | 0.365 / 14.1% / −4.6% |
| WI_3 | 0.384 / 10.2% / −3.8% | 0.369 / 9.1% / +0.7% |

Store × department (figure 16): the model is better in **68 of 70** cells on test. It is worse in HOUSEHOLD_1 at TX_3 (−7%) and TX_1 (−1%).

### 3.4 By product size and promotion type (test)

| Segment | Share of units | Model | Rule | Gain | Bias | 80% coverage |
|---|---|---|---|---|---|---|
| Fast sellers, 50+/week | 28% | 0.303 | 0.352 | 14.0% | +3.3% | 81.5% |
| 10–50/week | 43% | 0.343 | 0.376 | 8.7% | +4.2% | 81.2% |
| 2–10/week | 25% | 0.452 | 0.482 | 6.1% | +2.6% | 80.6% |
| Slow sellers, <2/week | 4% | 0.748 | 0.763 | **1.9%** | +3.6% | 79.6% |
| No promotion | 84% | 0.371 | 0.410 | 9.5% | +3.0% | 80.5% |
| Price cut | 4.1% | 0.360 | 0.387 | 7.2% | +4.9% | 82.2% |
| Multi-buy | 1.3% | 0.300 | 0.333 | 10.0% | −4.0% | 82.4% |
| Display | 2.7% | 0.408 | 0.399 | **−2.5%** | **+20.7%** | 82.6% |
| Flyer | 5.5% | 0.422 | 0.441 | 4.4% | +2.8% | 75.4% |
| Flyer + display | 2.6% | 0.417 | 0.452 | 7.7% | +4.9% | **71.7%** |

### 3.5 Weaker segments, and why

Weak = worse than the baseline, a gain under 5%, bias beyond ±5%, or 80% coverage outside 75–85%. Full lists: `segments/weak_segments_{validation,test}.csv` (18 of 75 segments in validation, 30 in test, mostly store × category cells with small volume).

| Segment | What | Likely reason | What to do |
|---|---|---|---|
| **In-store display promotions (test)** | Worse than the baseline (0.408 vs 0.399); +21% vs recorded sales, +11% vs true demand. Validation: 9% better, −3% bias | 17% of displays on the test calendar never ran (7–12% in the other windows; 11% in the 2 years it trained on), and 62% were on household and hobby products, which respond less | Monitor bias by promotion type; feed back which planned promotions actually ran |
| **Flyer + display bands (test)** | 80% band covers 72% (flyer alone 75%) | The largest, most variable lifts; bands are calibrated by promo vs non-promo, not by promotion type | Calibrate by promotion type when there is enough history |
| **HOUSEHOLD, TX_3 (test)** | Gains of 3.4% and 3.2%; TX_3 household worse than the baseline (−4%); bias +5% to +14% | The spring-2016 level shift (docs/07 §11) is concentrated here | Weekly bias check per store and category |
| **HOBBIES (validation)** | Gain 3.1% | Intermittent, slow sellers with few promotions, where neither method has much to learn from | Expected; small share of units |
| **Slow sellers, <2/week** | Error 0.75, gain 2% | One sale more or less is a 50–100% miss: mostly unavoidable noise | Order by the upper band, not the mean |
| **CA_2 (validation)** | Bias −11% | The store jumped to a new sales level in 2015 (EDA S04); the model catches up within a quarter (test bias +0.5%) | Detect level shifts in monitoring |

### 3.6 Aggregated levels

Errors partly cancel when forecasts are added up, so what remains is the bias.

| Level | Validation: model / rule | Test: model / rule | Test: model with its overall level removed |
|---|---|---|---|
| Product × store × week | 0.374 / 0.419 | 0.375 / 0.411 | 0.371 |
| Store × department × week | 0.064 / 0.097 | 0.068 / 0.065 | 0.059 |
| Store × category × week | 0.055 / 0.083 | 0.061 / 0.054 | 0.050 |
| Store × week | 0.045 / 0.071 | 0.055 / 0.042 | 0.044 |
| Chain × week | 0.025 / 0.050 | 0.036 / 0.029 | 0.019 |

On validation the model is better at every level. On test it loses at store and chain level against recorded sales, entirely because of the +3.5% level shift: with that removed it is better at every level. Against true demand it is better at every level on test (store × category 0.057 vs 0.088).

## 4. Conclusions

1. The lost-sales treatment is validated: the flag is accurate (97% recall, 89% precision); in stock-out weeks the corrected labels close about 40% of the gap to true demand; and against ignoring or dropping stock-out weeks, it has the lowest error and bias against true demand, at a 0.5% cost against stock-out-capped recorded sales.
2. No future information enters the model, its tuning or its calibration. Two look-aheads in the data build were measured: one has no effect, the other is now a stated assumption with its sensitivity reported.
3. The model's lead is broad: every horizon, category, store and size band, and 68 of 70 store × department cells. Its weak spots are display promotions and the spring-2016 level in a few stores, which production monitoring by promotion type, store and category is designed to catch.
4. v4 and its test score are unchanged.

Figures: `reports/figures/15_segments_test.png` (error by category, store, size, promotion type) · `16_store_dept_test.png` (lead over the baseline by department × store).
