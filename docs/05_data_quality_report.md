# 05 — Data-Quality Report

Status: v2, 21 Dec 2026 (re-run after the data audit; docs/04 section 7) · Run: `python scripts/check_data_quality.py` (exits with an error if any check fails, so it can gate a rebuild or CI)
Results file: `reports/data_quality_checks.csv` · Code: `src/northfield/data/quality.py`, `src/northfield/data/columns.py`

## 1. Result

**42 checks: 32 pass, 10 warn, 0 fail.** The raw M5 files and the final dataset (`weekly_panel_final.parquet`, 6,719,161 rows × 58 columns; 5,864,543 ranged full weeks used for modelling) are fit for modelling. Every warning is a known issue that is measured and has a stated handling rule.

Status meanings: **PASS** = the data meets the rule. **WARN** = a known issue, measured, and handled downstream. **FAIL** = the data breaks a rule the pipeline relies on; the build stops.

## 2. Issues that need handling (warnings)

| ID | Issue | Measured | How it is handled |
| --- | --- | --- | --- |
| R10 | Week-to-week price changes stay within ×0.5–×2 | 4,033 changes outside range (0.0590% of changes); 1,466 are one-week blips that return | Kept as recorded; regular price uses an 8-week max, so a one-week blip does not move it |
| R16 | Price stays above 25% of the product-store's median price | 603 rows (0.0088%) in 201 product-stores | Likely entry errors or clearance; kept, but flagged for the price features (cap discount depth at 50% when building features) |
| R14 | Daily units stay below 25× the series' average (and 20 units) | 1,614 day-rows (0.00273%) in 789 series | Kept: bulk purchases are real demand; robust metrics and quantile loss limit their pull |
| P04 | Recorded promotions have a discount depth | 23,779 promo weeks without depth | Deliberate recording error; model treats depth as missing (not zero) |
| P05 | Stock snapshots present in ranged weeks | 2.00% missing | Deliberate recording error; features must tolerate missing stock (no count when not ranged) |
| P18 | Recorded promotion calendar matches what ran | 99.14% of weeks agree | Deliberate calendar errors; evaluation reports both views |
| P21 | Only full weeks used for training and scoring | 30,490 rows in the 2-day final week | Flagged by is_partial_week; excluded from training and evaluation |
| P25 | Demand is imputed only on days the real data shows a likely stock-out | 4.90% of ranged days imputed | Real M5 stock-outs hide demand; imputed from nearby in-stock days so demand_true is complete |
| P26 | Weeks where the product is not ranged | 12.3% of listed weeks not ranged (long no-sales gaps in M5) | Excluded from training and scoring; promotions and stock are not simulated there |
| P22 | Share of zero-sales weeks | 12.1% of ranged full product-store weeks sell zero | Intermittent demand: use scale-free metrics (WMAPE, MASE) and quantile loss, not MAPE |

## 3. All checks

### 3.1 Raw M5 files (calendar, sales, prices)

| ID | Dimension | Table | Rule | Status | Measured |
| --- | --- | --- | --- | --- | --- |
| R01 | completeness | calendar | Dates are continuous, one row per day | PASS | 1,969 days, 0 gaps |
| R02 | consistency | calendar | Weekday name matches the date | PASS | all match |
| R03 | validity | calendar | Every retail week (except the file's final week) has 7 days and starts on Saturday | PASS | 282 weeks, 0 short; final week 11621 has 2 days (no sales data); starts Saturday: True |
| R04 | consistency | calendar | Week ids increase with the date | PASS | True |
| R05 | uniqueness | sales | One row per SKU-store series | PASS | 30,490 series |
| R06 | validity | sales | Daily units are whole numbers ≥ 0 | PASS | min 0, max 763 |
| R07 | consistency | sales | Series id = item + store; item belongs to its dept and category | PASS | ids and hierarchy consistent |
| R08 | uniqueness | prices | One price per store, item and week | PASS | 6,841,121 rows |
| R09 | validity | prices | Prices are positive | PASS | min 0.01, max 107.32 |
| R10 | plausibility | prices | Week-to-week price changes stay within ×0.5–×2 | WARN | 4,033 changes outside range (0.0590% of changes); 1,466 are one-week blips that return |
| R16 | plausibility | prices | Price stays above 25% of the product-store's median price | WARN | 603 rows (0.0088%) in 201 product-stores |
| R11 | integrity | sales ↔ prices | Every series has prices and every price has a series | PASS | 0 series without prices, 0 prices without series |
| R12 | integrity | sales ↔ prices | No sales on days without a price (product not listed) | PASS | 0 day-rows |
| R13 | completeness | prices | Once listed, a product keeps a price every week | PASS | 0 series with gaps, 0 missing weeks |
| R14 | plausibility | sales | Daily units stay below 25× the series' average (and 20 units) | WARN | 1,614 day-rows (0.00273%) in 789 series |
| R15 | plausibility | sales | No chain-wide near-zero sales days except known closures | PASS | 5 near-zero chain days (Christmas Day ×5) |

### 3.2 Final dataset (real + synthetic layers)

| ID | Dimension | Table | Rule | Status | Measured |
| --- | --- | --- | --- | --- | --- |
| P01 | uniqueness | weekly_panel_final | One row per SKU, store and week | PASS | 6,719,161 rows |
| P02 | consistency | weekly_panel_final | Every column is in the column contract (features, truth, labels) | PASS | missing [], uncontracted [] |
| P03 | completeness | weekly_panel_final | No missing values outside the expected promotion and stock columns | PASS | unexpected nulls: none |
| P04 | completeness | weekly_panel_final | Recorded promotions have a discount depth | WARN | 23,779 promo weeks without depth |
| P05 | completeness | weekly_panel_final | Stock snapshots present in ranged weeks | WARN | 2.00% missing |
| P06 | validity | weekly_panel_final | Units are ≥ 0 | PASS | True |
| P07 | validity | weekly_panel_final | Discount depth in [0, 1] | PASS | True |
| P08 | validity | weekly_panel_final | Listed days ≤ days in week | PASS | True |
| P09 | validity | weekly_panel_final | Stock-out days ≤ listed open days | PASS | True |
| P10 | validity | weekly_panel_final | Stock on hand ≥ 0 | PASS | True |
| P11 | validity | weekly_panel_final | Promo depth in [0, 0.5] | PASS | True |
| P12 | consistency | weekly_panel_final | Observed sales ≤ true demand | PASS | True |
| P13 | consistency | weekly_panel_final | Lost units = true demand − observed sales | PASS | True |
| P14 | consistency | weekly_panel_final | Is_promo ⇔ promo_id present | PASS | True |
| P15 | consistency | weekly_panel_final | Promo price ≤ shelf price | PASS | True |
| P16 | consistency | weekly_panel_final | True multiplier > 1 in true promotion weeks | PASS | True |
| P17 | consistency | weekly_panel_final | Demand equals real sales outside synthetic effects and imputed days | PASS | True |
| P18 | consistency | weekly_panel_final | Recorded promotion calendar matches what ran | WARN | 99.14% of weeks agree |
| P19 | integrity | weekly_panel_final ↔ weekly_panel | Real M5 columns unchanged by synthetic layers | PASS | True |
| P20 | completeness | weekly_panel_final | Each series is sorted and has no duplicate weeks | PASS | ordered |
| P21 | completeness | weekly_panel_final | Only full weeks used for training and scoring | WARN | 30,490 rows in the 2-day final week |
| P22 | plausibility | weekly_panel_final | Share of zero-sales weeks | WARN | 12.1% of ranged full product-store weeks sell zero |
| P23 | consistency | weekly_panel_final | No promotions, demand or sales in weeks a product is not ranged | PASS | 824,128 unranged weeks; clean = True |
| P24 | plausibility | weekly_panel_final | Promotion lift stays at or below 10x | PASS | max multiplier 10.00 |
| P25 | consistency | weekly_panel_final | Demand is imputed only on days the real data shows a likely stock-out | WARN | 4.90% of ranged days imputed |
| P26 | completeness | weekly_panel_final | Weeks where the product is not ranged | WARN | 12.3% of listed weeks not ranged (long no-sales gaps in M5) |

P23–P26 were added after the data audit of 21 Dec 2026; each one guards a fix (docs/04, section 7).

## 4. Problems found and fixed

| Date | Check | What was wrong | Cause | Fix |
| --- | --- | --- | --- | --- |
| 16 Dec | R03 | 1 retail week did not have 7 days | `calendar.csv` stops on a Sunday, so its final week (11621, a future week with no sales) has 2 days | Rule now excludes the file's final week and reports it |
| 16 Dec | P17 | 3 of 1.77M rows had demand 1 unit below real sales where the multiplier showed 1.0 | The multiplier column was rounded to 3 decimals, hiding tiny cannibalisation effects | Multiplier stored at full precision |
| 17 Dec | (EDA) | Promoted share fell from 10.2% (2011) to 5.2% (2015) | Promotion start weeks were uniform while the range grew | Start weeks follow the number of products on sale |
| 21 Dec | detector | 83,264 zero runs in the first weeks of the data were never tested | Too little history before them | Tested against the 56 days after them (labels only) |
| 21 Dec | P23 (new) | 68,475 promotion weeks fell where M5 shows the product unavailable; uplift was added there | Promotions were planned on listed, not available, weeks | Long no-sales gaps are not-ranged weeks: no demand, promotions or orders |
| 21 Dec | P17, P25 (new) | M5's own stock-out days counted as zero true demand | No treatment of real stock-outs in the ground truth | Base demand imputed from nearby in-stock days (4.9% of ranged days) |
| 21 Dec | P24 (new) | Weekly lifts up to 17.8×; 6,358 weeks above 5× | Long lognormal tail of random effects | Random part capped at 2× expected; weekly cap 10× |
| 21 Dec | (stock) | 32% of demand lost in the first 4 weeks after a range gap | Replenishment planned from the gap's empty weeks | Opening order at every segment start; forecast uses weeks since the start |

## 5. Column contract (prevents data leakage)

The final dataset holds both what a retailer would see and the simulation's hidden truth. Using hidden truth as a model input would make results look better than they could ever be in production (data leakage). `src/northfield/data/columns.py` therefore classifies every column, and check P02 fails if a column is added without a class.

| Class | Columns | Use |
| --- | --- | --- |
| Keys | sku_id, store_id, week_id | Identify a row |
| Target | units_sold_observed | What the model learns to forecast |
| Feature-safe | price, promotion calendar, calendar, launch, stock snapshot and order columns, `is_ranged` (28) | Model inputs, and features derived from their history |
| Ground truth only | demand_true, all `true_*` columns, demand_imputed_days (10) | Evaluation and audit only, never model inputs |
| Real M5 descriptive | units_sold, M5-derived promotion and stock-out flags (13) | Describe the real sales underneath; analysis only |
| Labels | promo_id, promo_source, stock_source | Identify sources |

## 6. What this means for modelling

- Train and score only on full weeks where the product is ranged (`~is_partial_week & is_ranged`): 5,864,543 rows.
- 12% of those weeks sell zero (FOODS 6%, HOUSEHOLD 15%, HOBBIES 21%): use WMAPE, MASE and Tweedie or quantile loss; avoid MAPE, which breaks on zeros.
- Treat missing promotion depth and missing stock snapshots as missing, not zero.
- Cap discount depth used in features at 50% to limit the effect of implausible prices (R16).
- Keep outlier sales (R14): they are real demand; the loss and robust metrics limit their pull on the model.
