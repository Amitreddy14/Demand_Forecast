# 02 — Review Dataset (for mentor clearance)

Project: Promotion-Aware Demand Forecasting Engine (Northfield Retail)
Status: v1, 13 Dec 2026 — awaiting clearance before any modelling preprocessing
Build: `python scripts/build_dataset.py` (about 1 minute); every number below is in `reports/dataset_summary.json`

---

## 1. What this dataset is, and what it is not

| Done in this step | Not done (waits for clearance) |
|---|---|
| Reshape M5 into the schema tables of `docs/01` | Lag and rolling features, encodings, scaling |
| Join sales, price, calendar, product and store into one weekly table | Train / validation / test splits |
| Derived fields: regular price, discount depth, promotion flags and events, launch week, store closures, stock-out flags, calendar descriptors | Imputation of stocked-out days (awaiting approval) |
| Data contract checks on the raw files (columns, duplicate keys, negative values) | Removing any rows |

**No sales value is changed.** Stock-out weeks are flagged, not corrected: `demand_units` equals `units_sold` everywhere, and `demand_source` says which rows are censored.

## 2. Deliverable files (`data/processed/`, Parquet, not committed to Git)

| Table | Rows | One row per |
|---|---|---|
| `weekly_panel` (review table) | 6,719,161 | SKU × store × week (listed weeks only), all fields joined |
| `weekly_sales` | 6,719,161 | SKU × store × week (schema fact table) |
| `price` | 6,841,121 | SKU × store × week with a price (includes 4 future weeks) |
| `promotion` / `promotion_item` | 3,227 / 9,686 | Promotion event / SKU-store in an event (10% threshold) |
| `stock_status` | 7,423,647 | SKU × store × day flagged `likely_stockout` or `inactive` (unflagged = available) |
| `calendar_day`, `calendar_week`, `calendar_event`, `benefit_day` | 1,969 / 282 / 167 / 1,950 | |
| `product`, `department`, `category`, `store`, `region` | 3,049 / 7 / 3 / 10 / 3 | |

A 5-SKU sample (store CA_1, FOODS_3) is in `reports/weekly_panel_sample_CA1_FOODS3.csv` for quick inspection in Excel.

Coverage: 30,490 SKU-store series, 277 full weeks (11101–11616, 29 Jan 2011 – 20 May 2016) plus one 2-day partial week (11617, flagged `is_partial_week`). Weeks before a SKU is listed in a store are not rows.

## 3. Data dictionary — `weekly_panel`

Source: **direct** = M5 value as is; **derived** = computed by a rule in `src/northfield/data/`.

| Column | Type | Source | Meaning |
|---|---|---|---|
| sku_id, store_id | category | direct | SKU (M5 `item_id`) and store |
| dept_id, category_id, region_id | category | direct | Product and location hierarchy |
| week_id | int | direct | Retail week Sat–Fri (M5 `wm_yr_wk`) |
| week_start | date | derived | Saturday that starts the week |
| fiscal_year, fiscal_week | int | derived | Parsed from `week_id` |
| units_sold | int | derived (sum of daily) | Recorded units in the week — untouched |
| days_in_week_data | int | derived | Days of the week present in M5 (7, or 2 for the partial week) |
| listed_days | int | derived | Days the SKU had a price in that store |
| open_listed_days | int | derived | Listed days on which the store was open |
| sell_price | float | direct | Shelf price that week |
| regular_price | float | derived | Highest price over the trailing 8 weeks |
| discount_depth | float | derived | `1 − sell_price / regular_price` |
| is_promo_t05 / t10 / t15 | bool | derived | Temporary price reduction at a 5 / 10 / 15% threshold (rule in §4.1) |
| stockout_days | int | derived | Days flagged as likely stock-out |
| inactive_days | int | derived | Days inside an improbable zero run longer than 56 days |
| stock_status_week | category | derived | `in_stock`, `partial_stockout` (1–3 days), `mostly_out` (≥ 4 days), `inactive` (≥ 4 inactive days) |
| is_censored | bool | derived | `stock_status_week != in_stock` |
| demand_units | float | derived | Equals `units_sold` (no treatment applied yet) |
| demand_source | category | derived | `observed` or `censored_untreated` |
| pair_launch_week_id | int | derived | First week this SKU had a price in this store |
| weeks_since_launch | int | derived | Weeks since `pair_launch_week_id` (0 = launch week) |
| is_partial_week | bool | derived | Week has fewer than 7 days of data |
| chain_closed_days | int | derived | Days in the week when every store was closed (Christmas) |
| n_events, event_names | int, category | derived from direct | Count and names of calendar events in the week |
| has_sporting / cultural / national / religious_event | bool | derived from direct | Event type present in the week |
| snap_days | int | derived from direct | SNAP benefit days in the week for the store's state |

## 4. Derivation rules (all thresholds in `src/northfield/config.py`)

### 4.1 Promotions (temporary price reductions)
1. Regular price = highest shelf price over the trailing 8 weeks.
2. A week is discounted when `discount_depth ≥ threshold`.
3. A run of discounted weeks is a promotion if it lasts ≤ 8 weeks **and** the price rises back afterwards by at least half the threshold (or the run reaches the last price week). Otherwise it is a permanent price change.
4. Promotion events: runs in the same department with the same start and end week form one promotion (this gives 1 promotion : N SKUs).

### 4.2 Stock-outs
1. Only listed days count; unlisted days break a zero run. A store-day is closed when the store's total units fall below 10% of its median day; closed days sit inside runs without counting.
2. For each run of zero-sale days, estimate how often the item normally has a zero day: `p0 = (zero days + 1) / (days + 2)` over the 56 days before the run (at least 14 days of history needed). Runs with less history before them (the first weeks of the data) use the 56 days after the run instead (added 21 Dec: 83,264 runs were untested before; now 0).
3. Chance of the run by luck ≈ `p0 ^ run length`. Below 0.001 → likely stock-out. Improbable runs longer than 56 days → `inactive` (delisting or seasonal gap).

## 5. Results

### 5.1 Promotions

| Threshold | Promo weeks | Share of weeks | SKU-stores with any promo | Median depth | Runs rejected as permanent cuts |
|---|---|---|---|---|---|
| 5% | 24,246 | 0.36% | 5,747 | 21% | 13,991 |
| 10% | 20,706 | 0.31% | 5,229 | 25% | 7,182 |
| 15% | 16,239 | 0.24% | 4,492 | 31% | 3,319 |

At 10%: 3,227 promotion events; 50% cover more than one SKU, 42% more than one store. Promotion weeks carry 0.44% of all units sold.

### 5.2 Stock-outs

| Week status | Share of SKU-store-weeks |
|---|---|
| in_stock | 82.7% |
| partial_stockout | 1.4% |
| mostly_out | 4.3% |
| inactive | 11.7% |

Likely stock-out days are 4.2% of open listed days (industry studies usually cite out-of-stock rates around 8%; an inferred rate below that is expected because short or partial stock-outs are not detectable from daily totals). Flagged runs: median 12 days (10th–90th percentile 4–37). Censored-week share: FOODS 19.4%, HOUSEHOLD 16.4%, HOBBIES 13.9%.

## 6. Findings that need a decision

### Finding A — Price drops in M5 do not behave like promotions
Lift against each series' own trailing 4-week average (10% threshold):

| Weeks | Rows | Lift |
|---|---|---|
| Promotion weeks | 19,285 | 0.97 |
| Week before a promotion | 8,174 | 0.85 |
| Week after a promotion | 9,201 | 1.05 |
| All other weeks (control) | 5.8 M | 0.99 |

Promotion weeks sell no more than normal weeks, and sales are already weak the week before the price drops. This pattern points to **reactive markdowns** (price cut because sales fell) rather than planned promotions, consistent with Walmart's everyday-low-price strategy. The flags are still valid *price-reduction events*, but a model cannot learn a "promotion lift" from them, and the brief's promotion story would rest on 0.3% of weeks with no measurable lift.

Options:
1. **Keep M5 only.** Frame the drivers as price and price-reduction events; report the promo/non-promo error split with these flags and state the limitation.
2. **Keep M5 and add a dataset with real promotion records** for the promotion module, e.g. Dominick's (weekly price and deal codes, 1989–1997, academic-use licence) or Favorita (real daily `onpromotion` flag, no prices).
3. **Switch the primary dataset** to one with real promotions (cost: about 2–3 days of rework).

### Finding B — Stock-out detector: method change after the first run
The first version used a Poisson assumption (`p0 = exp(−rate)`) and flagged 29% of weeks as censored — not plausible. Real demand is burstier than Poisson, so zero runs are more common than that model expects. The empirical method above (no distribution assumption, stricter threshold for millions of tests) gives 5.7% stock-out weeks plus 11.7% inactive (after the 21 Dec fix for runs at the start of the data: 5.8% plus 12.3%). The Poisson version is kept in code (`method="poisson"`) for comparison. Formal validation (synthetic test or FreshRetailNet-50K) is still pending approval.

### Finding C — 11.7% of weeks are "inactive"
Long improbable zero runs (SKU listed with a price, but no sales for 8+ weeks after selling regularly). These look like delistings or long supply gaps. Proposal: exclude them from training targets and evaluation later, because they say nothing about demand.

**Decided 21 Dec (data audit):** these weeks are treated as *not ranged* (`is_ranged = False`, 12.3% of listed weeks after the detector fix): no synthetic demand, promotions or orders, and excluded from training and scoring. Short likely stock-outs get imputed base demand in the synthetic ground truth. See docs/04, sections 2 and 7.

## 7. Decisions requested

1. Finding A: which option for promotions (1, 2 or 3)?
2. Primary promotion threshold: 10% proposed (5% admits more noise; 15% loses shallow promotions).
3. Stock-out handling: approve imputation for `partial_stockout` weeks, or exclude all censored weeks from training and evaluation?
4. Detector validation: synthetic test on a copy of the data, or FreshRetailNet-50K labels?
5. Inactive weeks: exclude from training and evaluation?

## 8. Reproduce

```bash
pip install -e ".[dev]"
python scripts/build_dataset.py      # writes data/processed/*.parquet and reports/dataset_summary.json
pytest                               # 12 rule tests (promotion and stock-out logic)
```
