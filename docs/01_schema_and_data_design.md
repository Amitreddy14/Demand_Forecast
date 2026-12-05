# 01 — Schema and Data Design

Project: Promotion-Aware Demand Forecasting Engine (Northfield Retail)
Status: v1, 4 Dec 2026
Source data profiled: M5 (`sales_train_evaluation.csv`, `sell_prices.csv`, `calendar.csv`)

---

## 1. Purpose

This schema describes the data a retailer like Northfield needs to forecast weekly demand per product and location with price, promotion, calendar and stock effects. It is written for the retailer, not for one dataset. M5 is loaded into it through an adapter; columns M5 cannot fill stay `NULL`, and columns we derive are marked with their source so nobody mistakes an inference for an observation.

## 2. Grain and conventions

| Convention | Decision |
|---|---|
| Forecast grain | One row per **SKU × store × week** |
| Raw grain | One row per **SKU × store × day** (kept for stock-out detection and weekday patterns) |
| Week definition | Retail week **Saturday to Friday**, identified by `week_id` (M5 `wm_yr_wk`, e.g. `11101` = fiscal 2011, week 01) |
| Keys | Natural business keys (`sku_id`, `store_id`, `week_id`, `date`); no surrogate keys needed at this size |
| Lineage | Every derived value carries a `*_source` column: `observed`, `derived` or `imputed` |
| Money | Prices in the source currency (USD for M5), `DECIMAL(10,2)` |

## 3. Entities

Core tables (the seven named in the brief) plus the supporting tables needed to keep them normalised.

| Table | Type | Grain / one row per | Core? |
|---|---|---|---|
| `product` | Dimension | SKU | Yes |
| `store` | Dimension | Store or online channel | Yes |
| `calendar_day` | Dimension | Date | Yes (Calendar) |
| `calendar_week` | Dimension | Retail week | Yes (Calendar) |
| `weekly_sales` | Fact | SKU × store × week | Yes |
| `price` | Fact | SKU × store × week | Yes |
| `promotion` | Dimension | Promotion event | Yes |
| `stock_status` | Fact | SKU × store × day | Yes (Stock) |
| `department`, `category` | Dimension | Product hierarchy levels | Supporting |
| `region` | Dimension | State / region | Supporting |
| `calendar_event` | Dimension | Event on a date | Supporting |
| `benefit_day` | Fact | Region × date with a benefit payment (SNAP) | Supporting |
| `promotion_item` | Bridge | Promotion × SKU × store | Supporting (resolves 1 promotion : N SKUs) |
| `daily_sales` | Fact (staging) | SKU × store × day | Supporting |

## 4. ER diagram

```mermaid
erDiagram
  CATEGORY ||--|{ DEPARTMENT : contains
  DEPARTMENT ||--|{ PRODUCT : contains
  REGION ||--|{ STORE : contains
  CALENDAR_WEEK ||--|{ CALENDAR_DAY : contains
  CALENDAR_DAY ||--o{ CALENDAR_EVENT : has
  REGION ||--o{ BENEFIT_DAY : pays
  CALENDAR_DAY ||--o{ BENEFIT_DAY : on
  PRODUCT ||--o{ DAILY_SALES : sold
  STORE ||--o{ DAILY_SALES : sells
  CALENDAR_DAY ||--o{ DAILY_SALES : on
  PRODUCT ||--o{ WEEKLY_SALES : sold
  STORE ||--o{ WEEKLY_SALES : sells
  CALENDAR_WEEK ||--o{ WEEKLY_SALES : in
  PRODUCT ||--o{ PRICE : priced
  STORE ||--o{ PRICE : sets
  CALENDAR_WEEK ||--o{ PRICE : in
  PROMOTION ||--|{ PROMOTION_ITEM : covers
  PRODUCT ||--o{ PROMOTION_ITEM : included_in
  STORE ||--o{ PROMOTION_ITEM : runs
  PRODUCT ||--o{ STOCK_STATUS : tracked
  STORE ||--o{ STOCK_STATUS : holds
  CALENDAR_DAY ||--o{ STOCK_STATUS : on

  CATEGORY { string category_id PK }
  DEPARTMENT { string dept_id PK  string category_id FK }
  PRODUCT { string sku_id PK  string dept_id FK  int launch_week_id }
  REGION { string region_id PK }
  STORE { string store_id PK  string region_id FK  string channel }
  CALENDAR_WEEK { int week_id PK  date week_start  int fiscal_year }
  CALENDAR_DAY { date date PK  int week_id FK  string weekday }
  CALENDAR_EVENT { date date PK  string event_name PK  string event_type }
  BENEFIT_DAY { string region_id PK  date date PK  string benefit_type }
  DAILY_SALES { string sku_id PK  string store_id PK  date date PK  int units_sold }
  WEEKLY_SALES { string sku_id PK  string store_id PK  int week_id PK  int units_sold  int stockout_days  float demand_units  string demand_source }
  PRICE { string sku_id PK  string store_id PK  int week_id PK  decimal sell_price  decimal regular_price  float discount_depth }
  PROMOTION { string promo_id PK  string promo_type  int start_week_id  int end_week_id  string promo_source }
  PROMOTION_ITEM { string promo_id PK  string sku_id PK  string store_id PK  float discount_depth }
  STOCK_STATUS { string sku_id PK  string store_id PK  date date PK  boolean in_stock  int on_hand_units  float p_zero_run  string stock_source }
```

## 5. Table specifications

Legend for the "M5" column: **direct** = loaded as is; **derived** = computed by our rules from M5; **reshaped** = same values, different layout; **null** = not available in M5.

### 5.1 `category`
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| category_id | VARCHAR | PK | Top product level (FOODS, HOBBIES, HOUSEHOLD) | direct (`cat_id`) |

### 5.2 `department`
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| dept_id | VARCHAR | PK | Department, e.g. FOODS_3 | direct |
| category_id | VARCHAR | FK → category | Parent category | direct |

### 5.3 `product`
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| sku_id | VARCHAR | PK | Stock keeping unit, e.g. FOODS_3_090 | direct (`item_id`) |
| dept_id | VARCHAR | FK → department | Parent department | direct |
| sku_name, brand, pack_size | VARCHAR | | Descriptive attributes | null |
| launch_week_id | INT | FK → calendar_week | First week the SKU has a price in any store | derived (min `wm_yr_wk` in prices) |

### 5.4 `region`
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| region_id | VARCHAR | PK | State / region (CA, TX, WI) | direct (`state_id`) |

### 5.5 `store`
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| store_id | VARCHAR | PK | Store or channel location, e.g. CA_1 | direct |
| region_id | VARCHAR | FK → region | Parent region | direct |
| channel | VARCHAR | | `store` or `online` | constant `store` (M5 has no online channel) |
| size_sqft, format, open_date | — | | Store attributes | null |

### 5.6 `calendar_week`
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| week_id | INT | PK | Retail week (Sat–Fri) | direct (`wm_yr_wk`) |
| week_start | DATE | | Saturday that starts the week | derived |
| fiscal_year, week_of_year | INT | | Parsed from week_id | derived |
| n_days_in_data | INT | | Days with sales data (flags partial weeks) | derived |

### 5.7 `calendar_day`
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| date | DATE | PK | Calendar date | direct |
| week_id | INT | FK → calendar_week | Week the day belongs to | direct |
| weekday | VARCHAR | | Saturday … Friday | direct |
| month, year | INT | | Calendar month and year | direct |
| is_store_closed | BOOLEAN | | All stores report ~zero sales (e.g. 25 Dec) | derived |

### 5.8 `calendar_event`
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| date | DATE | PK, FK → calendar_day | Event date | reshaped (`event_name_1/2`) |
| event_name | VARCHAR | PK | e.g. SuperBowl, Thanksgiving | reshaped |
| event_type | VARCHAR | | Sporting, Cultural, National, Religious | reshaped |

### 5.9 `benefit_day`
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| region_id | VARCHAR | PK, FK → region | State paying the benefit | reshaped (`snap_CA/TX/WI`) |
| date | DATE | PK, FK → calendar_day | Day purchases with SNAP benefits are allowed | reshaped |
| benefit_type | VARCHAR | | `SNAP` | constant |

### 5.10 `daily_sales` (staging)
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| sku_id, store_id, date | | PK | Grain | reshaped from wide `d_1 … d_1941` |
| units_sold | INT | | Recorded units sold (censored by stock) | direct |

### 5.11 `stock_status`
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| sku_id, store_id, date | | PK | Grain | — |
| in_stock | BOOLEAN | | Was the item available to buy? | derived (zero-run detector) |
| on_hand_units | INT | | Physical stock count | null |
| p_zero_run | FLOAT | | Probability the surrounding zero run happens by chance | derived |
| stock_source | VARCHAR | | `observed` (retailer feed) or `inferred` (detector) | constant `inferred` |

### 5.12 `weekly_sales`
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| sku_id, store_id, week_id | | PK | Forecast grain | — |
| units_sold | INT | | Recorded weekly units | derived (sum of daily) |
| days_selling | INT | | Days in the week with data and store open | derived |
| stockout_days | INT | | Days flagged out of stock | derived |
| is_censored | BOOLEAN | | `stockout_days > 0` | derived |
| demand_units | FLOAT | | Best estimate of true demand | derived (= units_sold, or imputed) |
| demand_source | VARCHAR | | `observed`, `imputed` or `excluded` | derived |

### 5.13 `price`
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| sku_id, store_id, week_id | | PK | Grain | — |
| sell_price | DECIMAL(10,2) | | Shelf price that week | direct |
| regular_price | DECIMAL(10,2) | | Normal shelf price (trailing 8-week max) | derived |
| discount_depth | FLOAT | | `1 − sell_price / regular_price` | derived |

### 5.14 `promotion`
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| promo_id | VARCHAR | PK | Promotion event | derived |
| promo_type | VARCHAR | | `TPR` (temporary price reduction), `feature`, `display`, … | constant `TPR` |
| start_week_id, end_week_id | INT | FK → calendar_week | Promotion window | derived |
| promo_source | VARCHAR | | `observed` (retailer calendar) or `derived` (price rule) | constant `derived` |

### 5.15 `promotion_item` (bridge)
| Column | Type | Key | Description | M5 |
|---|---|---|---|---|
| promo_id | VARCHAR | PK, FK → promotion | | derived |
| sku_id, store_id | VARCHAR | PK, FK | SKU in a store covered by the promotion | derived |
| discount_depth | FLOAT | | Depth for this SKU-store | derived |

Grouping rule for M5: discounted SKU-store weeks in the **same department** with the **same start and end week** form one promotion. This is how one promotion covers many SKUs.

## 6. Relationships and cardinality

| Relationship | Cardinality | Meaning |
|---|---|---|
| category → department → product | 1 : N : N | A SKU belongs to exactly one department and one category |
| region → store | 1 : N | A store belongs to one region |
| calendar_week → calendar_day | 1 : 7 | A retail week has seven days |
| SKU : store : week (`weekly_sales`) | 1 : N : N | One SKU sells in many stores, each over many weeks |
| promotion → promotion_item | 1 : N | One promotion covers many SKUs and stores |
| product ↔ promotion | M : N | A SKU joins many promotions over time; resolved by `promotion_item` |
| calendar_day → calendar_event | 1 : 0..N | Most days have no event; 5 days in M5 have two |
| region × day → benefit_day | 0..1 | SNAP days differ by state |

Why `price` is its own table and not a column in `weekly_sales`: prices are **known in advance** (planned), sales are not. In M5, prices exist for the 4 weeks after the last sales week. Keeping price separate lets the forecasting service read future prices without future sales rows.

## 7. Hierarchies (M5 counts)

| Hierarchy | Levels and counts |
|---|---|
| Product | 3 categories → 7 departments → 3,049 SKUs (FOODS_3 largest at 823 SKUs) |
| Location | 3 regions → 10 stores (CA 4, TX 3, WI 3); no online channel |
| Time | 278 sales weeks → 1,941 sales days (29 Jan 2011 – 22 May 2016); calendar runs to 19 Jun 2016 |
| Series | 3,049 SKUs × 10 stores = 30,490 SKU-store series; all sold at least once |

Forecasts are produced at SKU × store × week and can be summed up either hierarchy (department, category, region, chain).

## 8. Seasonality and weekday patterns (from M5)

Index = average daily units for that day or month divided by the overall average (1.00 = typical).

**Weekday (all years):** weekends dominate in every category.

| Category | Sat | Sun | Mon | Tue | Wed | Thu | Fri |
|---|---|---|---|---|---|---|---|
| FOODS | 1.19 | 1.20 | 0.97 | 0.89 | 0.88 | 0.88 | 0.99 |
| HOBBIES | 1.23 | 1.11 | 0.93 | 0.89 | 0.90 | 0.90 | 1.04 |
| HOUSEHOLD | 1.26 | 1.22 | 0.94 | 0.86 | 0.85 | 0.86 | 1.01 |

**Month (full years 2012–2015):** summer peak for FOODS and HOUSEHOLD, January trough everywhere.

| Category | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FOODS | 0.94 | 0.97 | 0.98 | 0.97 | 0.98 | 1.06 | 1.05 | 1.07 | 1.05 | 1.00 | 0.96 | 0.95 |
| HOBBIES | 0.92 | 1.01 | 0.99 | 1.01 | 1.00 | 1.06 | 1.00 | 0.99 | 0.96 | 1.04 | 1.01 | 1.01 |
| HOUSEHOLD | 0.84 | 0.99 | 0.99 | 0.97 | 0.96 | 1.03 | 1.04 | 1.11 | 1.10 | 1.04 | 1.00 | 0.95 |

Implications for the weekly model:
- Weekday patterns are absorbed by the weekly total, but they matter for stock-out imputation (a missing Saturday is worth more than a missing Tuesday) and for weeks that contain closures or holidays.
- Yearly seasonality is modest (±10–16%) compared with promotion and event effects; week-of-year and event features carry it.
- SNAP days lift FOODS in a state-specific pattern; they enter as "SNAP days in the week" per region.

## 9. Data facts that shape the design

| Fact | Consequence |
|---|---|
| 68% of daily SKU-store values are zero | Intermittent demand is the norm; zero-run detection must use each series' own rate |
| Christmas Day totals 11–20 units across all 30,490 series | Stores closed; flagged in `calendar_day.is_store_closed`, never treated as stock-outs |
| Last sales week (11617) has only 2 days | Partial week; dropped from training and evaluation |
| 6.84M price rows for 30,490 SKU-store pairs over 282 weeks | Missing price = not yet launched; first price week = `launch_week_id` |
| Median of 2 price changes per SKU-store over 5 years; 8,247 pairs never change price | Derived promotions will be sparse and concentrated; non-price promotions are invisible in M5 |

## 10. Design decisions and alternatives

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Model style | Star schema with snowflaked hierarchies | One wide flat table | Clear ownership of each fact, no duplicated attributes; a flat feature table is built from it later for modelling |
| Price location | Separate fact table | Column in weekly_sales | Future prices are known before sales exist |
| Promotion model | Event + bridge table | `is_promo` flag on sales rows | Represents 1 promotion : N SKUs and multi-week events; the flag is still derivable |
| Stock model | Daily status with source column | Weekly flag only | One-day stock-outs vanish in weekly totals |
| Lineage | `*_source` columns | Separate "derived" tables | Keeps observed and inferred values side by side and auditable |
| Keys | Natural keys | Surrogate integer keys | Data volume is modest; natural keys keep joins readable |

## 11. Open items

- Physical storage (e.g. Parquet + DuckDB for analytics, a relational store for serving) is decided in the architecture step.
- Mentor approval pending on imputation of stocked-out days and the synthetic detector test; `demand_source = 'excluded'` path works without either.
- Kaggle M5 data-use clause to be quoted in the data-sourcing note.
