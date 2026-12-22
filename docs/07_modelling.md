# 07 — Modelling (Objective 5)

Status: v0.2, 21 Dec 2026 — target check, backtest design and baselines re-run on the audited dataset; LightGBM model next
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

## 4. Next

1. LightGBM global model, Tweedie loss, the 45 features from docs/06; trained per fold on origins every 4 weeks.
2. Tune the Tweedie power and a few tree settings on the validation folds.
3. Feature importance and a test that drops the promotion features, to measure their value.
4. Quantile models (10/90 and 5/95) and calibration of the 80% and 90% intervals.
5. Final test score: WMAPE, bias, MASE, pinball loss, interval coverage and width; promo vs non-promo; by horizon; against recorded sales and true demand; over- vs under-forecast cost.
