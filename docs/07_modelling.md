# 07 — Modelling (Objective 5)

Status: v0.3, 23 Dec 2026 — LightGBM v2 beats every baseline on the validation folds; lost-sales handling and intervals next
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

## 5. Next

1. v3: lost-sales handling (censored training weeks), judged on true-demand bias without losing recorded-sales accuracy.
2. Small tuning sweep (leaves, rows per leaf, learning rate) on the validation folds.
3. Quantile models (10/90 and 5/95) and calibration of the 80% and 90% intervals on the validation folds.
4. Over- vs under-forecast cost (newsvendor view), and what interval level to order against.
5. Final test score, once: WMAPE, bias, MASE, pinball loss, coverage and width; promo vs non-promo; by horizon; recorded sales and true demand. Then the model card.
