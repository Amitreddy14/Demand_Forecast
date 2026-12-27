# 07 — Modelling (Objective 5)

Status: v1.0, 24 Dec 2026 — final model v4; choices locked before the test (section 9); test score in section 11. Model card: docs/08_model_card.md
Run: `python scripts/run_baselines.py` → `reports/backtest/` (target_profile.json, folds.json, baseline_metrics.csv, baseline_summary.json), `reports/figures/10_baselines_by_horizon.png`
Code: `src/northfield/evaluation/` (folds, metrics, baselines) · Tests: `tests/test_evaluation.py`

## 1. Target shape → loss function

The target is weekly units per product-store (`units_sold_observed`), full weeks where the product is ranged: 5,864,543 rows.

| Check | Result | What it means |
|---|---|---|
| Zero weeks | 12.1% (FOODS 6%, HOUSEHOLD 15%, HOBBIES 21%) | The model must still predict zeros and small counts well |
| Skew | Median 5, mean 11.8, 99th percentile 119, max 6,774; skewness 20.1 | Squared-error loss would be pulled by the few huge weeks |
| Variance vs mean | Median variance/mean = 2.1; across 29,899 series, variance grows as mean^1.61 | Too spread for Poisson (power 1), not Gamma (power 2): fits a **Tweedie** distribution |

**Decision:** the point forecast uses a **Tweedie loss** (LightGBM `objective="tweedie"`), with the variance power tuned on the validation folds around 1.1–1.6. Prediction intervals come from separate **quantile** models (pinball loss), then are calibrated on the validation folds. MAPE is not used: it is undefined on zero weeks.

## 2. Backtest design

Rolling-origin backtest with a 12-week horizon. Each fold has one forecast origin (the last week with known sales) and scores the next 12 weeks. Folds sit back to back, so no week is scored twice. A model for a fold is trained only on target weeks up to its origin. Only ranged weeks are scored.

| Fold | Origin week | Weeks scored | Recorded promo share | Lost demand | Events in window | Use |
|---|---|---|---|---|---|---|
| val_1 | 13 Jun 2015 | 20 Jun – 5 Sep 2015 | 7.6% | 6.4% | Father's Day, Independence Day, Eid al-Fitr, Labor Day | Model choice, tuning, interval calibration |
| val_2 | 5 Sep 2015 | 12 Sep – 28 Nov 2015 | 7.5% | 6.6% | Halloween, Thanksgiving, Columbus Day, Veterans Day, Eid al-Adha | Same |
| val_3 | 28 Nov 2015 | 5 Dec 2015 – 20 Feb 2016 | 8.9% | 7.1% | Christmas (store closed 1 day), New Year, Super Bowl, Valentine's Day + 6 more | Same |
| test | 20 Feb 2016 | 27 Feb – 14 May 2016 | 7.6% | 6.6% | Easter, St Patrick's Day, Mother's Day, Cinco de Mayo + 3 more | Final score, touched once |

The four windows together cover a full year (summer, autumn, the holiday season, spring), and each has 7.5–8.9% promoted weeks. So the promo vs non-promo error split is measured on enough promoted weeks in every fold. 28,665–30,246 product-stores are scored per fold.

## 3. Baselines

Every method uses only data up to the origin.

| Baseline | Rule |
|---|---|
| naive | Last week's sales |
| mean_4, mean_13 | Average of the last 4 / 13 ranged weeks |
| instock_13 | Average of the last 13 in-stock weeks |
| seasonal_naive | Same week last year |
| promo_rule | instock_13 × the average lift of the planned promotion type in that category (learned from history) — a planner's spreadsheet rule |

**Results** (scored against recorded sales; validation = 3 folds pooled):

| Baseline | WMAPE val | WMAPE test | Bias val | Bias test | MASE val | Promo-week WMAPE val | Promo-week bias val |
|---|---|---|---|---|---|---|---|
| promo_rule | **0.419** | **0.411** | +2.7% | −1.5% | **0.87** | **0.400** | **−5.2%** |
| instock_13 | 0.429 | 0.429 | −1.2% | −6.8% | 0.89 | 0.465 | −29.8% |
| mean_13 | 0.429 | 0.429 | −1.7% | −6.8% | 0.88 | 0.468 | −30.4% |
| mean_4 | 0.443 | 0.455 | −3.5% | −2.8% | 0.92 | 0.475 | −31.6% |
| naive | 0.511 | 0.561 | −4.0% | −3.2% | 1.07 | 0.510 | −30.0% |
| seasonal_naive | 0.610 | 0.606 | −10.1% | −15.5% | 1.18 | 0.597 | −36.4% |

What the baselines show:

- **Promotions break simple averages.** Every average under-forecasts promoted weeks by about 30%. The promotion rule cuts that to −5% and the promoted-week error from 0.47 to 0.40 (test: −8% bias, 0.41 vs 0.53). This is the promotion effect the engine is meant to capture.
- **The promotion rule is best at every horizon,** and error grows with distance: 0.39 for 1–4 weeks ahead, 0.42 for 5–8 and 0.44 for 9–12 on validation (figure 10). A 13-week level beats last week and the 4-week average, because single weeks are noisy (stock-outs, promotions).
- **Same week last year is the worst baseline** (0.61). One product-store week is too noisy; seasonality has to come from smoothed inputs, which the model has.
- **Recorded history under-forecasts true demand.** Against true demand, every baseline is biased low: promo_rule −4.2% on validation and −7.9% on test, the averages −8% to −13%. Sales history is cut short by stock-outs, so a forecast learned from it orders too little. This is the case for lost-sales handling in the model.
- **The in-stock average is no better than the plain average** (0.429 vs 0.429). Stock-outs affect about 5% of days, so leaving those weeks out changes a 13-week average little. Its value is tested again in the model, against true demand.
- **MASE below 1** for the level baselines (promo_rule 0.87) means they beat each series' own one-week-ahead naive error inside its history; last week's sales (1.07) and same week last year (1.18) do not.
- Errors are similar by category (FOODS 0.41, HOUSEHOLD 0.42, HOBBIES 0.46 for promo_rule) and by store (0.39–0.44).

**The bar for the model:** beat promo_rule (validation WMAPE 0.419, test 0.411) overall, in promoted weeks and at every horizon, with bias within ±5%.

A WMAPE near 0.4 is typical at single product-store-week level; error falls when forecasts are added up to store or category level, which is where most ordering and planning decisions are reviewed.

**Effect of the 21 Dec data audit:** before it, baseline WMAPE was about 0.53 and zero weeks 25%. The drop to about 0.42 comes from no longer scoring weeks when the product was not on sale (they were zeros the baselines could not predict) and from cleaner promotion effects. Comparisons between methods stay the same: the promotion rule is still the bar.

## 4. The model: global LightGBM (v2)

Run: `python scripts/run_model.py --config v2` (about 7 minutes for the 3 validation folds, peak memory 3.6 GB) → `reports/model/lgbm_v2_relative/` (metrics_validation.csv, feature_importance_validation.csv, training_validation.json), `reports/figures/11_model_vs_baselines_validation.png`. Code: `src/northfield/models/lgbm.py` · Tests: `tests/test_model.py` · Experiment log: `reports/model/experiments.jsonl`, `scripts/experiment.py`.

**What it is.** One gradient-boosted tree model for all 30,490 product-stores and all 12 horizons, using the 45 features of docs/06 plus the product's own level. For each fold it is trained on forecast origins every 4 weeks over the 2 years before the fold (7.4–7.8M rows), with every training target week before the fold's origin.

**Settings (v2) and why:**

| Setting | Value | Why |
|---|---|---|
| Target | Units ÷ the product's own recent level (13-week in-stock mean, floored at 0.5), multiplied back after prediction; rows weighted by that level | Trees cannot predict above what they saw in training; a relative target carries growth and lets one model serve slow and fast sellers. Weighting keeps the loss in units, so fast sellers count more, as in WMAPE |
| Loss | Tweedie, variance power 1.1 | Zero-heavy counts (docs/07 section 1). Power 1.1 keeps forecast totals in balance with actual totals; 1.5 under-forecast by about 1% even on its own training data |
| Trees | 150 at learning rate 0.1, 255 leaves, min 100 rows per leaf, 80% features / 70% rows per tree | Chosen on the validation learning curves (below) |
| Categorical inputs | store, department, category, region, promotion mechanic, event name | LightGBM handles categories natively; codes fixed across all builds |

**How the settings were chosen (one-third sample of product-stores, the 3 validation folds):**

| Experiment | WMAPE | Bias | Finding |
|---|---|---|---|
| v1: raw units, power 1.5, early stopping on the latest training origin (3,000 trees; val_3 only) | 0.393 | −8.7% | Early stopping on one recent week kept adding trees while the forecast got worse |
| Same, 250 trees (3 folds) | 0.380 | −3.6% | Error and bias rise with every tree after about 250 in all 3 folds |
| Power 1.2 / 1.05 instead of 1.5 (1,000 trees, val_3) | 0.389 / 0.391 vs 0.386 | −4.5% / −4.8% vs −5.6% | Lower power: slightly better bias, slightly worse error |
| **Relative target, power 1.1, 150 trees (v2)** | **0.379** | **−3.0%** | Best error and bias; promotion weeks 0.382 |
| v2 without the promotion calendar | 0.400 | −2.1% | Promotion weeks: WMAPE 0.463 and bias −31% (with it: 0.382 and −5%) |

**Results (full data, validation folds pooled; scored on exactly the baseline rows):**

| Measure | v2 model | Promotion rule | v1 model | Target |
|---|---|---|---|---|
| WMAPE | **0.373** | 0.419 | 0.380 | Beat 0.419: met (11% lower) |
| WMAPE, promoted weeks | **0.369** | 0.400 | 0.379 | Met (8% lower) |
| WMAPE 1–4 / 5–8 / 9–12 weeks ahead | **0.348 / 0.375 / 0.396** | 0.390 / 0.423 / 0.444 | — | Met at every horizon (figure 11) |
| Bias | **−2.5%** | +2.7% | −5.8% | Within ±5%: met |
| Bias, promoted weeks | **−4.9%** | −5.2% | −9.4% | Met |
| MASE | **0.81** | 0.87 | 0.81 | — |
| By fold (WMAPE) | 0.372 / 0.371 / 0.377 | 0.404 / 0.430 / 0.423 | 0.380 / 0.376 / 0.383 | Every fold |
| By category (WMAPE) | FOODS 0.359, HOUSEHOLD 0.384, HOBBIES 0.447 | 0.414 / 0.416 / 0.463 | — | Every category |
| By store (WMAPE) | 0.351–0.396 | 0.393–0.442 | — | Every store |

**What the model relies on** (share of total gain, mean of 3 folds): promotion mechanic 20%, 52-week level 11%, store-department level 7%, same product across stores 6%, recent in-stock level 4%, store 4%, on-promotion flag 4%, event name 3%, price vs recent price 3%. With the level factored out, the model spends most of its splits on what moves sales away from normal: promotions, price and events.

**Open issue: lost sales.** Against true demand the model is biased −9.1% (promoted weeks −15.8%), because it learns from recorded sales that stock-outs cut short. This matters for ordering: a forecast of sales repeats last period's stock-outs. Next step (v3): treat weeks with recorded zero stock as censored when training, using only data a retailer has.

## 5. Lost-sales handling (v3, the working model)

Run: `python scripts/run_model.py --config v3` (`v3q` also trains the interval models) → `reports/model/lgbm_v3_censored/`.

**Problem.** Recorded sales stop at what was on the shelf. v2 learns from them and is biased −9.1% against true demand (−15.8% in promotion weeks). A forecast of sales repeats last period's stock-outs when used for ordering.

**Signal a retailer has.** The recorded end-of-week stock count. A zero count marks a censored week (true demand ≥ sales); it is right in 89% of cases and catches 97% of true stock-out weeks (docs/06, finding 12). 10.1% of training rows are censored.

**Method: two-pass fill-in.** Pass 1 trains on uncensored weeks only. Each censored week's label becomes max(sold, pass-1 prediction): 46% of censored weeks are raised, adding 3.2% units to training. Pass 2 trains on all weeks with these labels. Uses only retailer data; true demand is never used in training.

| Option (one-third sample, 3 folds) | WMAPE recorded | Bias recorded | Bias vs true demand |
|---|---|---|---|
| v2, no treatment | 0.379 | −2.8% | −9.3% |
| Drop censored weeks | 0.380 | −2.4% | −9.0% (dropping removes the strongest weeks: censoring is linked to high demand) |
| **Two-pass fill-in** | 0.382 | +0.3% | **−6.4%** |

**Full data, validation folds:**

| Measure | v3 | v2 | Promotion rule |
|---|---|---|---|
| WMAPE vs recorded sales | 0.376 | 0.373 | 0.419 |
| Bias vs recorded sales (all / promo weeks) | **+0.6% / −0.2%** | −2.5% / −4.9% | +2.7% / −5.2% |
| WMAPE vs true demand | **0.367** | 0.368 | 0.408 |
| Bias vs true demand (all / promo weeks) | **−6.2% / −11.7%** | −9.1% / −15.8% | −4.2% / −16.1% |
| WMAPE 1–4 / 5–8 / 9–12 weeks (recorded) | 0.351 / 0.378 / 0.399 | 0.348 / 0.375 / 0.396 | 0.390 / 0.423 / 0.444 |
| MASE (recorded) | 0.81 | 0.81 | 0.87 |

**Decision:** v3 is the working model. Against true demand, which drives ordering, it is as accurate as v2 and a third less biased; against recorded sales its bias is almost exactly zero. It costs +0.003 WMAPE on recorded sales, because the forecast correctly sits above sales in weeks when shelves ran empty. The remaining −6% against true demand cannot be removed with weekly stock counts alone (history features are also built from capped sales); daily on-shelf data would close more of it.

## 6. Prediction intervals (80% and 90%)

Run: `python scripts/run_model.py --config v3q` then `python scripts/run_intervals.py` → `reports/model/intervals/` (interval_metrics_validation.csv, calibration_factors.json, pinball_validation.csv), figure 12. Code: `src/northfield/models/intervals.py` · Tests: `tests/test_intervals.py`.

**Method: conformalized quantile regression (CQR).**
1. Four LightGBM quantile models (5th, 10th, 90th, 95th percentile) trained on the v3 rows and labels. The 80% band is 10th–90th, the 90% band 5th–95th. Quantile loss is about 5× slower per row than Tweedie, so these use a fixed random 25% of training rows (1.8–1.9M) and 127-leaf trees; calibration corrects what this costs.
2. Calibration: for each validation fold, measure how far actuals fall outside the raw band on the *other* folds, in units of the product's level; widen or narrow the band by the conformal quantile of that distance. One factor per group: horizon band × product size (from the level at the forecast origin) × promo / non-promo, 24 groups. Calibrated on recorded sales (what a retailer can observe).

**Results (each validation fold calibrated on the other two):**

| | 80% raw | **80% calibrated** | 90% raw | **90% calibrated** |
|---|---|---|---|---|
| Coverage, recorded sales | 76.8% | **80.0%** | 85.7% | **90.0%** |
| Coverage, promotion weeks | 73.9% | **80.2%** | 84.2% | **90.1%** |
| Coverage, fast sellers (50+/wk) | 69.0% | **80.2%** | 80.2% | **90.1%** |
| Coverage, slow sellers (<2/wk) | 76.2% | **79.8%** | 80.4% | **90.0%** |
| Coverage, 1–4 / 5–8 / 9–12 weeks ahead | 77.3 / 77.0 / 76.1% | **80.0 / 79.9 / 80.0%** | 85.9 / 85.8 / 85.4% | **90.0 / 90.0 / 90.0%** |
| Coverage vs true demand | 76.0% | 79.1% | 85.1% | 89.3% |
| Mean band width (units/week) | 10.8 | 11.9 | 14.1 | 15.6 |
| Band width ÷ actual sales | 1.05 | 1.16 | 1.37 | 1.51 |

A single calibration factor gave 80% on average but 69% for the fastest sellers and 76% in promotion weeks; the per-group factors make the stated level hold for each kind of product-week. Coverage against true demand is about 1 point lower, because stock-outs cap the recorded sales the bands are calibrated on.

**Width vs coverage (the brief's trade-off).** The 90% band is 31% wider than the 80% band (15.6 vs 11.9 units per product-store-week) for 10 points more coverage. Which to use depends on the cost of a miss (section 7): for most of the range the top of the 80% band (90th percentile) is the cheaper stock level; the 90% band suits high-margin, low-holding-cost lines. Bands are wide at single product-store-week level (about 1.2× weekly sales); they narrow when added up to store or category.

## 7. Over- vs under-forecast cost

Run: `python scripts/run_cost.py` → `reports/model/cost/` (cost_validation.csv, cost_by_promo_validation.csv, cost_sensitivity_validation.csv, error_direction_validation.json), figure 13.

**View.** Single-week newsvendor, scored against true demand: a lost sale costs the margin (assumed 30% of price); an excess unit costs a week of holding and waste (assumed 8% of price for food, 3% otherwise). The cost-optimal stock is the demand quantile at the critical ratio Cu / (Cu + Co), 0.79 for food and 0.91 otherwise. It is a forecast-quality cost proxy, not an inventory simulation: excess stock carrying into the next week is ignored. Northfield has given no unit costs, so a sensitivity grid is reported.

**Error direction (share of true demand, validation).** Promotion rule: 18.3% over-forecast units, 22.5% under. Model v3 mean: 15.3% over, 21.4% under. The model misses less in both directions.

**Results (default costs, validation folds, each fold's bands calibrated on the other two):**

| Stocking policy | Cost index | Fill rate |
|---|---|---|
| Promotion rule, stock the forecast | 130 | 77% |
| Promotion rule × 1.45 (best buffer, tuned on the scored weeks: an advantage) | **100** | 89% |
| Model v3, stock the mean forecast | 119 | 79% |
| **Model v3, stock to the 90th percentile (top of 80% band)** | **79** | **94%** |
| Model v3, stock to the 95th percentile (top of 90% band) | 87 | 96% |

Against the baseline with its best buffer, stocking to the model's 90th percentile costs **21% less** with a higher fill rate (94% vs 89%); in promotion weeks also 21% less (fill 92% vs 86%). Across 9 margin / holding combinations (margin 20–40%, holding 3–15%) the best model policy costs 2–30% less than the buffered baseline in every case. The gain is smallest where the optimal stock level is near the 70th percentile, which the model does not yet produce; training the quantile at the business's own critical ratio is a cheap improvement.

## 8. Tuning and the final model (v4)

**Why tune at all, and how without fooling ourselves.** v3's settings (learning rate 0.1, 150 trees, 255 leaves) were sensible defaults, not chosen. A sweep checks whether better settings exist. Tuning on many settings and keeping the best one overstates its quality (the winner is partly lucky), so: the selection rule was written down *before* the sweep, the sweep used only the three validation windows, and the test window stays untouched.

**Selection rule (fixed in advance):** lowest mean validation WMAPE among settings with |bias| ≤ 5% overall and in promotion weeks; ties broken on WMAPE against true demand.

**Design** (`scripts/run_tuning.py`, results in `reports/model/tuning/`):
- Stage 1: 30 random settings + v3, on a fixed one-third sample of product-stores, 3 windows, checkpoints from 50 to 800 trees. Search space: leaves 63–511, rows per leaf 50–1000, learning rate 0.03–0.1, feature and row sampling 0.6–1, L2 0–10, Tweedie power 1.05–1.3.
- Stage 2: the top 3 + v3 on all 30,490 product-stores.
- Only the main model was tuned. The lost-sales fill-in pass and the quantile models keep v3's settings (different jobs, judged by different measures).

**Results**

| | Stage 1 (sample) | Stage 2 (full data) |
|---|---|---|
| Spread of 31 settings | WMAPE 0.379–0.385 | — |
| Best (t19) | 0.3791 | **0.3731**, worst window 0.3764 |
| v3 | 0.3808 | 0.3759, worst window 0.3793 |

Every one of 31 settings lands within 1.6% of each other: **the model is not fragile to its settings**; the large gains came from design (relative target, tree count, lost sales). t19 beats v3 in each of the three windows, so the 0.75% gain is consistent, not one lucky window.

**v4 = t19:** learning rate 0.03 × 800 trees, 511 leaves with at least 200 rows each, 80% of features and 60% of rows per tree, L2 10, Tweedie power 1.2. Smaller steps over more, more regularised trees: each tree corrects a little, and sampling rows and features makes the trees less alike, so their noise averages out.

**Reproduced in the real pipeline** (`run_model.py --config v4q`, all 3 validation windows):

| | v3 | v4 |
|---|---|---|
| WMAPE, recorded sales | 0.3761 | **0.3735** (sweep 0.3731: reproduces within 0.0004) |
| by window | 0.373 / 0.375 / 0.380 | 0.372 / 0.372 / 0.377 |
| by horizon 1–4 / 5–8 / 9–12 | 0.351 / 0.378 / 0.399 | 0.348 / 0.375 / 0.396 |
| Bias, all / promotion weeks | +0.6% / −0.2% | −0.3% / −1.4% |
| MASE | 0.810 | 0.805 |
| vs true demand: WMAPE / bias / promo bias | 0.367 / −6.2% / −11.7% | 0.365 / −6.9% / −12.8% |
| Training per window (incl. quantiles) | ~6 min | ~15 min |

v4 is better in every window, every category, every store and every horizon band, and still beats the promotion rule everywhere (by at least 8% per window, 3% per category, 7% per store, 9% per horizon).

**What did not improve, stated plainly:**
- *True-demand bias* is 0.7 points more negative (−6.9% vs −6.2%). Both are inside the rule (it constrains recorded-sales bias); the cause stays the same (stock-outs cap the history, section 5).
- *Cost is unchanged* (index 79, fill 94%). The recommended order is the top of the calibrated 80% band, which comes from the quantile models, not the mean forecast. The tuning gain is a forecast-accuracy gain; the money comes from the calibrated bands.

**Quantile models: also tuned? Tested, rejected.** Calibration guarantees coverage whichever quantile models are used, so the only possible gain is narrower bands. `v4qt` trained the quantile models with t19's settings too:

| | v4q (v3 quantile settings) | v4qt (tuned) |
|---|---|---|
| 80% band: coverage / width | 80.0% / 11.90 units | 79.9% / 11.86 (−0.3%) |
| 90% band: coverage / width | 90.0% / 15.58 | 90.0% / 15.51 (−0.4%) |
| 80% coverage, worst–best window | 79.6–80.4% | **78.8–81.3%** |
| Pinball loss, 4 quantiles | — | worse on q05, q10, q95; better on q90 |

Narrower by under half a percent, but coverage swings more between windows, and pinball loss is worse on 3 of 4 quantiles. The brief asks that intervals cover the stated share; steadier coverage is worth more than 0.3% width. **Final: v4q.**

## 9. Locked before the test score (24 Dec)

Written before the test window (origin 20 Feb 2016, scored 27 Feb – 14 May 2016) was used for anything:

| Choice | Locked value |
|---|---|
| Model | `v4q` (`lgbm_v4_final`): v4 mean model + quantile models with v3q settings; trained on 104 weeks before the origin |
| Intervals | CQR, per group (horizon band × size band × promo), calibrated on all three validation windows (`reports/model/lgbm_v4_final/intervals/calibration_factors.json`) |
| Ordering policy | stock to the top of the 80% band (90th percentile); cost assumptions as section 7 |
| Baselines | the same six; the buffered promotion rule again gets its best markup tuned on the scored weeks |
| Reported | WMAPE, bias, MASE; promo vs non-promo; by horizon, category, store; recorded sales and true demand; coverage and width; cost |

The test is run once. Whatever it shows is reported, including if it is worse than validation; no setting is changed afterwards.

Commands:
```
python scripts/run_model.py --config v4q --folds test --threads 24
python scripts/run_intervals.py --test
python scripts/run_cost.py --test
```

## 10. Next

1. Model card: `docs/08_model_card.md`. Validation review (lost sales, look-ahead audit, performance by segment): `docs/09_model_validation.md`.
2. Objective 6: API, Docker, dashboard and planner agent; Objective 7: business readout.

## 11. Final test score (run once, 24 Dec)

Test window: forecasts made on 20 Feb 2016 for the 12 weeks 27 Feb – 14 May 2016; 348,992 product-store-weeks. The model was trained on the 104 weeks before the origin with the settings locked in section 9; the intervals use the calibration factors fitted on the three validation windows. Nothing was changed after this run.

**Accuracy (recorded sales)**

| | Validation (3 windows) | **Test** |
|---|---|---|
| Model WMAPE | 0.3735 | **0.375** |
| Promotion rule (best baseline) | 0.419 | 0.411 |
| Model better by | 10.9% | **8.7%** |
| Promotion weeks: model / rule | 0.368 / 0.400 | 0.393 / 0.413 |
| By horizon 1–4 / 5–8 / 9–12 | 0.348 / 0.375 / 0.396 | 0.348 / 0.381 / 0.395 |
| MASE | 0.805 | 0.809 |

The error carried over from validation to an unseen season almost unchanged (+0.4%). The model beats the promotion rule at every one of the 12 horizons (by 6–12%), in every category (FOODS 11%, HOBBIES 7%, HOUSEHOLD 3%) and in every store (3–14%).

**Bias: the one result that moved**

| | Validation | Test |
|---|---|---|
| vs recorded sales: all / promotion weeks | −0.3% / −1.4% | **+3.5% / +6.1%** |
| vs true demand: all / promotion weeks | −6.9% / −12.8% | **−3.3% / −6.9%** |
| Promotion rule vs true demand: all / promo | −4.2% / −16.1% | −7.9% / −19.5% |

The forecast sits about 4 points higher in the test window than in validation, against both recorded sales and true demand. Two readings, stated honestly:
- Against **recorded sales**, promotion weeks are over-forecast by 6.1%, outside the ±5% limit used to pick the model. The largest store gaps are TX_3 (+9.4%) and CA_3 (+7.8%); HOUSEHOLD is +5.4%.
- Against **true demand**, the quantity orders should cover, the model is still slightly *under* (−3.3%), its best result so far and half the promotion rule's −7.9%. Part of what looks like over-forecasting is demand that stock-outs stopped from being sold.

One window cannot separate a seasonal effect (spring growth: the 13-week average under-forecasts by 6.8% here, against 1.7% in validation) from drift. That is what production monitoring is for: weekly bias by store and category, with an alert when the 4-week bias passes ±5% (Objective 6).

**Intervals**

| | Validation | Test |
|---|---|---|
| 80% band: coverage / width | 80.0% / 11.9 units | **80.5% / 12.5** |
| 90% band: coverage / width | 90.0% / 15.6 | **90.5% / 16.5** |
| Promotion weeks 80% / 90% | 80.2% / 90.1% | 80.0% / 90.3% |
| Fast sellers (50+/wk) 80% / 90% | 80.2% / 90.1% | 81.5% / 91.0% |
| Horizon bands 80% | 79.9–80.0% | 80.2–80.7% |
| vs true demand 80% / 90% | 79.1% / 89.3% | 79.6% / 89.9% |

Calibration fitted on 2015 windows held in spring 2016, in every group, slightly on the safe side. Without calibration the raw quantiles would have covered 77.4% / 86.4%, and only 70.7% for fast sellers. Weakest group: promotion weeks scored against true demand, 77.0% / 87.7%. The bands are calibrated on recorded sales, which stock-outs cap, so they lean slightly low exactly where stock-outs are most common.

**Cost (assumptions as section 7; vs true demand)**

| Policy | Cost index | Fill rate |
|---|---|---|
| Promotion rule, stock the forecast | 132 | 75.8% |
| Promotion rule × 1.50, best buffer tuned on these very weeks | 100 | 88.9% |
| Model, stock the mean | 112 | 80.2% |
| **Model, stock to the 90th percentile (recommended)** | **78** | **94.8%** |
| Model, stock to the 95th percentile | 88 | 96.9% |

- **22% cheaper** than the best-buffered baseline (validation: 21%), while meeting 94.8% of demand instead of 88.9%.
- Promotion weeks: 20% cheaper, fill rate 92.1% vs 85.2%.
- Sensitivity: the model wins all 9 margin/holding combinations, by 5% to 32% against the buffered baseline.
- Error direction (mean forecast vs true demand): 16.6% of units over, 19.8% under; the promotion rule 16.2% over, 24.2% under.

**Verdict.** Accuracy and the cost result generalise to an unseen season; the intervals cover their stated share. The open point is a higher forecast level in spring 2016 (+3.5% vs recorded sales, +6.1% in promotion weeks), to be watched in production rather than tuned away: changing the model after seeing the test would make this score meaningless.
