# Dataset Submission Note — Promotion-Aware Demand Forecasting Engine

Prepared by: Amit Reddy · Date: 14 Dec 2026 · Status: submitted for approval

## 1. Source

| Item | Detail |
|---|---|
| Dataset | M5 Forecasting competition data (Walmart, USA), via Kaggle |
| Files used | `sales_train_evaluation.csv` (daily unit sales), `sell_prices.csv` (weekly prices), `calendar.csv` (dates, events, SNAP days) |
| Licence | Kaggle M5 competition rules; used for research / internship demonstration only. Raw data is not redistributed in the GitHub repo. Citation: Makridakis, Spiliotis and Assimakopoulos, *International Journal of Forecasting*, 2022 |
| Size | 3,049 products × 10 stores (3 states) = 30,490 product-store series |
| Time span | 29 Jan 2011 – 22 May 2016: 1,941 days, 277 full retail weeks (Sat–Fri) |
| Built dataset | 6,719,161 product-store-week rows × 36 columns (`weekly_panel`), plus 14 schema tables |
| Known gaps | No promotion records, no stock records, no online channel, product names anonymised, one partial final week (flagged) |

## 2. Coverage of the required schema

| Required table | Source | Status |
|---|---|---|
| Product (SKU → department → category) | M5, real | Complete |
| Store (store → state) | M5, real | Complete (no online channel in any public dataset) |
| Calendar (weeks, events, SNAP, closures) | M5, real | Complete |
| Weekly Sales | M5, real (daily summed to weekly) | Complete |
| Price | M5, real | Complete |
| Promotion | **Synthetic layer** (see §4) | M5 has no promotion records; its price drops do not lift sales (markdowns, not promotions) |
| Stock | **Synthetic layer** (see §4) | No public retail dataset with these products has stock levels |

Diagrams: `docs/diagrams/er_diagram.pdf` (entities and relationships) and `docs/diagrams/schema_diagram.pdf` (tables, columns, types, keys, row counts).

## 3. Quality checks already applied

- Contract checks on raw files: expected columns, no duplicate keys, no negative sales, no non-positive prices, every sales day present in the calendar.
- Store closures detected (e.g. Christmas Day) and flagged, never treated as stock-outs.
- Partial final week flagged. Weeks before a product's launch in a store excluded as rows.
- Price-based promotion flags and zero-run stock-out flags derived by documented rules, with 12 unit tests.
- Finding: M5 price drops show no sales lift (0.97 vs 0.99 for normal weeks; 0.85 the week before), i.e. reactive markdowns. This is why promotions need the synthetic layer.

## 4. Synthetic layers (method for approval)

Principles: real M5 values are never overwritten; every synthetic value is in its own column and labelled `source = "synthetic"`; all generation is seeded and reproducible; noise is added on purpose so the data is **not cleaner than real retail data**.

### 4.1 Promotions
- **Calendar:** promotion events planned per department and week, covering roughly 5–10% of product-weeks; one event covers many products and stores (1 promotion : N SKUs).
- **Mechanics:** temporary price reduction, feature (flyer), display, multi-buy; discount depth 10–40%; duration 1–4 weeks.
- **Effect on sales:** lift varies by product, category, depth and mechanic (drawn from realistic distributions, not one fixed number); some promotions have little or no effect.
- **Realistic messiness:** post-promotion dip (customers stocked up), cannibalisation of similar products, random noise on every week, about 5% of planned promotions not executed, about 3% executed but missing from the calendar, occasional ±1 week timing errors, some missing depth values.
- **Columns:** `promo_id`, `promo_mechanic`, `promo_depth`, `is_promo`, `promo_price` (recorded calendar) plus `true_*` ground-truth columns. Real `units_sold` and `sell_price` stay untouched alongside.

### 4.2 Stock
- **Simulation:** daily on-hand stock per product-store from a replenishment policy (weekly review, reorder point, order-up-to level, lead time 1–2 weeks).
- **Realistic messiness:** late and partial deliveries, shrinkage (1–2% loss), stock-count errors, missing stock snapshots.
- **Lost sales:** when simulated stock runs out, sales are capped at what was on the shelf. True demand is kept in a separate column, so the lost-sales handling can be **measured against known truth**.
- **Columns:** `on_hand_units`, `units_sold_observed`, `units_ordered`, `units_delivered`, `demand_true`, `true_lost_units`, `true_stockout_days`, `stock_source = "synthetic"`.

### 4.3 Known limitation (stated up front)
A model trained on synthetic promotions can only learn effects shaped by the simulation. Results on promotion weeks therefore show the pipeline handles promotions correctly; the size of real-world promotion lifts would need Northfield's own data (or a real-promotion dataset such as Dominick's, kept as a future validation option).

## 5. Approval requested
1. M5 as the primary dataset for the five real tables.
2. Synthetic promotion and stock layers as described in §4.
3. Proceed to data preparation and modelling once approved.
