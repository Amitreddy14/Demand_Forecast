# Northfield Power BI: DAX measures for the 14 KPIs (KPI doc v4)

Paste each block into the formula bar after **Home → New measure** (with the `_Measures` table selected).
"Expected" = what a card shows with the report filter `dim_date[is_test_window] = 1` (the 12 test weeks).
All expected values were reproduced in Python from the same CSV files Power BI loads.

---

## 0. Assumptions (one place to change them)

```dax
Margin rate = 0.30
```
Format: Percentage, 0 decimals. Expected: 30%

```dax
Holding rate foods = 0.08
```
```dax
Holding rate other = 0.03
```

---

## 1. Calculated column (not a measure)

Table view → click `fact_sales` → **Table tools → New column**.

```dax
is_post_promo_week =
VAR prevPromo =
    LOOKUPVALUE (
        fact_sales[is_promo],
        fact_sales[sku_id], fact_sales[sku_id],
        fact_sales[store_id], fact_sales[store_id],
        fact_sales[week_start], fact_sales[week_start] - 7
    )
RETURN
    IF ( fact_sales[is_promo] = 0 && prevPromo = 1, 1, 0 )
```
1 = the week right after a promotion week, for the same product and store. Set Summarization to Don't summarize.

---

## 2. Page 1: Sales and stock (KPIs 1 to 5)

### KPI 1 Sales revenue
```dax
Revenue =
SUMX ( fact_sales, fact_sales[units_sold] * fact_sales[price_paid] )
```
Currency, 0 decimals. Expected: **$11,246,272**

```dax
Revenue LY =
CALCULATE ( [Revenue], DATEADD ( dim_date[date], -364, DAY ) )
```
Same weeks last year: 364 days = 52 weeks back, so Saturday lines up with Saturday. Expected: **$9,597,884**

```dax
Revenue growth % =
DIVIDE ( [Revenue] - [Revenue LY], [Revenue LY] )
```
Percentage, 1 decimal. Expected: **17.2%**

```dax
Revenue per week =
DIVIDE ( [Revenue], DISTINCTCOUNT ( fact_sales[week_start] ) )
```
Expected: **$937,189**

### KPI 2 Stock-out rate
```dax
Stock-out rate =
DIVIDE ( SUM ( fact_sales[is_stockout_week] ), COUNT ( fact_sales[is_stockout_week] ) )
```
COUNT skips the empty cells (weeks with no stock reading). Expected: **10.4%**

```dax
Stock-out rate promo weeks =
CALCULATE ( [Stock-out rate], fact_sales[is_promo] = 1 )
```
Expected: **18.1%**

### KPI 3 Revenue lost to stock-outs
```dax
Lost revenue =
SUMX ( fact_sales, fact_sales[eval_lost_units] * fact_sales[price_paid] )
```
Expected: **$733,652** (CA_3 highest: $123,588)

```dax
Lost revenue % of demand =
DIVIDE ( [Lost revenue], [Revenue] + [Lost revenue] )
```
Expected: **6.1%**

```dax
Lost revenue share in promo weeks =
DIVIDE ( CALCULATE ( [Lost revenue], fact_sales[is_promo] = 1 ), [Lost revenue] )
```
Expected: **27.3%**

### KPI 4 Inventory value and weeks of cover
```dax
Stock value at cost =
VAR lastWeek = MAX ( fact_sales[week_start] )
VAR costShare = 1 - [Margin rate]
RETURN
    CALCULATE (
        SUMX ( fact_sales, fact_sales[on_hand_units] * fact_sales[regular_price] * costShare ),
        fact_sales[week_start] = lastWeek
    )
```
Stock at the end of the latest selected week. Expected: **$1,369,778**

```dax
Weeks of cover =
VAR lastWeek = MAX ( fact_sales[week_start] )
VAR stockUnits = CALCULATE ( SUM ( fact_sales[on_hand_units] ), fact_sales[week_start] = lastWeek )
VAR avgWeeklySales = DIVIDE ( SUM ( fact_sales[units_sold] ), DISTINCTCOUNT ( fact_sales[week_start] ) )
RETURN
    DIVIDE ( stockUnits, avgWeeklySales )
```
Decimal, 1 decimal. Expected: **2.0**

### KPI 5 Excess stock value
```dax
Excess stock value =
VAR lastWeek = MAX ( fact_sales[week_start] )
VAR costShare = 1 - [Margin rate]
RETURN
    SUMX (
        SUMMARIZE ( fact_sales, fact_sales[sku_id], fact_sales[store_id] ),
        VAR avgSales = CALCULATE ( AVERAGE ( fact_sales[units_sold] ) )
        VAR stock = CALCULATE ( SUM ( fact_sales[on_hand_units] ), fact_sales[week_start] = lastWeek )
        VAR unitCost = CALCULATE ( MAX ( fact_sales[regular_price] ), fact_sales[week_start] = lastWeek ) * costShare
        RETURN MAX ( stock - 4 * avgSales, 0 ) * unitCost
    )
```
Stock above 4 weeks of that product's average sales, at cost. Expected: **$256,105**

```dax
Share over 4 weeks of cover =
VAR lastWeek = MAX ( fact_sales[week_start] )
VAR pairs =
    CALCULATETABLE (
        SUMMARIZE ( fact_sales, fact_sales[sku_id], fact_sales[store_id] ),
        fact_sales[week_start] = lastWeek
    )
RETURN
    DIVIDE (
        COUNTROWS (
            FILTER (
                pairs,
                VAR avgSales = CALCULATE ( AVERAGE ( fact_sales[units_sold] ) )
                VAR stock = CALCULATE ( SUM ( fact_sales[on_hand_units] ), fact_sales[week_start] = lastWeek )
                RETURN NOT ISBLANK ( stock ) && stock > 4 * avgSales
            )
        ),
        COUNTROWS ( pairs )
    )
```
Expected: **21.2%**

---

## 3. Page 2: Promotions (KPIs 6 to 9)

```dax
Baseline units =
SUMX ( fact_sales, DIVIDE ( fact_sales[units_sold], fact_sales[eval_promo_lift] ) )
```
What those weeks would have sold without the promotion effect. Used by KPIs 6, 7 and 8, so they agree.

### KPI 6 Promotion uplift by type
```dax
Promotion uplift =
VAR ratio =
    CALCULATE (
        DIVIDE ( SUM ( fact_sales[units_sold] ), [Baseline units] ),
        fact_sales[is_promo] = 1
    )
RETURN
    IF ( NOT ISBLANK ( ratio ), ratio - 1 )
```
Use with `dim_promotion[promotion_type]` on the axis. Blank (not −100%) for "No promotion", where there is nothing to measure. Expected: price cut **+24%**, display **+29%**, multi-buy **+35%**, flyer **+150%**, flyer + display **+288%**

### KPI 7 Promotion return
```dax
Promotion return =
VAR m = [Margin rate]
RETURN
    CALCULATE (
        SUMX (
            fact_sales,
            fact_sales[units_sold] * ( fact_sales[price_paid] - ( 1 - m ) * fact_sales[regular_price] )
                - DIVIDE ( fact_sales[units_sold], fact_sales[eval_promo_lift] ) * m * fact_sales[regular_price]
        ),
        fact_sales[is_promo] = 1
    )
```
Margin earned in promotion weeks minus the margin the baseline would have earned at the regular price. Expected total: **−$74,965**. By type: display +$19,514, flyer + display +$6,003, multi-buy −$10,122, flyer −$34,696, price cut −$55,665

```dax
Return per promotion week =
DIVIDE ( [Promotion return], CALCULATE ( COUNTROWS ( fact_sales ), fact_sales[is_promo] = 1 ) )
```
Use with `fact_sales[discount_band]` on the axis. Expected: no discount +$3.84, up to 15% +$0.19, 15–25% −$4.69, over 25% −$10.77

### KPI 8 Post-promotion dip
```dax
Post-promotion dip =
VAR ratio =
    CALCULATE (
        DIVIDE ( SUM ( fact_sales[units_sold] ), [Baseline units] ),
        fact_sales[is_post_promo_week] = 1
    )
RETURN
    IF ( NOT ISBLANK ( ratio ), ratio - 1 )
```
Expected: **−11.6%**

### KPI 9 Forecast bias in promotion weeks
(Needs `Forecast bias` from section 4 first.)
```dax
Forecast bias promo weeks =
CALCULATE ( [Forecast bias], fact_forecast[promo_mechanic] <> "none" )
```
Expected: **+6.1%**

---

## 4. Page 3: Ordering and forecast trust (KPIs 10 to 14)

### KPI 10 Recommended order quantity
```dax
Units to order next week =
CALCULATE ( SUM ( fact_forecast[recommended_order] ), fact_forecast[horizon] = 1 )
```
Whole number. Expected: **501,496**

### KPI 11 Savings from forecast-based ordering
```dax
Model order cost =
VAR m = [Margin rate]
VAR hf = [Holding rate foods]
VAR ho = [Holding rate other]
RETURN
    SUMX (
        fact_forecast,
        VAR d = fact_forecast[eval_true_demand]
        VAR q = fact_forecast[hi80]
        VAR p = fact_forecast[price]
        VAR h = IF ( RELATED ( dim_product[category_id] ) = "FOODS", hf, ho )
        RETURN MAX ( d - q, 0 ) * p * m + MAX ( q - d, 0 ) * p * h
    )
```
Expected: **$604,663**

```dax
Rule order cost =
VAR m = [Margin rate]
VAR hf = [Holding rate foods]
VAR ho = [Holding rate other]
RETURN
    SUMX (
        fact_forecast,
        VAR d = fact_forecast[eval_true_demand]
        VAR q = 1.5 * fact_forecast[current_rule]
        VAR p = fact_forecast[price]
        VAR h = IF ( RELATED ( dim_product[category_id] ) = "FOODS", hf, ho )
        RETURN MAX ( d - q, 0 ) * p * m + MAX ( q - d, 0 ) * p * h
    )
```
Expected: **$776,653**

```dax
Savings =
[Rule order cost] - [Model order cost]
```
Expected: **$171,990**

```dax
Savings % =
DIVIDE ( [Savings], [Rule order cost] )
```
Expected: **22.1%**

For the waterfall (lost margin and holding cost for each policy):
```dax
Lost margin model =
VAR m = [Margin rate]
RETURN SUMX ( fact_forecast, MAX ( fact_forecast[eval_true_demand] - fact_forecast[hi80], 0 ) * fact_forecast[price] * m )
```
Expected: $183,074
```dax
Lost margin rule =
VAR m = [Margin rate]
RETURN SUMX ( fact_forecast, MAX ( fact_forecast[eval_true_demand] - 1.5 * fact_forecast[current_rule], 0 ) * fact_forecast[price] * m )
```
Expected: $418,455
```dax
Holding cost model =
[Model order cost] - [Lost margin model]
```
Expected: $421,590
```dax
Holding cost rule =
[Rule order cost] - [Lost margin rule]
```
Expected: $358,198

### KPI 12 Forecast accuracy vs planner rule
```dax
Forecast accuracy =
1 - DIVIDE (
    SUMX ( fact_forecast, ABS ( fact_forecast[forecast] - fact_forecast[actual_units] ) ),
    SUM ( fact_forecast[actual_units] )
)
```
Expected: **62.5%**

```dax
Rule accuracy =
1 - DIVIDE (
    SUMX ( fact_forecast, ABS ( fact_forecast[current_rule] - fact_forecast[actual_units] ) ),
    SUM ( fact_forecast[actual_units] )
)
```
Expected: **58.9%**

```dax
Accuracy improvement =
1 - DIVIDE ( 1 - [Forecast accuracy], 1 - [Rule accuracy] )
```
"How much less error than the rule". Expected: **8.7%**

### KPI 13 Forecast bias
```dax
Forecast bias =
DIVIDE (
    SUM ( fact_forecast[forecast] ) - SUM ( fact_forecast[actual_units] ),
    SUM ( fact_forecast[actual_units] )
)
```
Expected: **+3.5%**

```dax
Rolling 4-week bias =
CALCULATE (
    [Forecast bias],
    DATESINPERIOD ( dim_date[date], MAX ( dim_date[date] ), -28, DAY )
)
```
For the line chart with `dim_date[week_start]` on the X axis.

### KPI 14 Forecast range coverage
```dax
Range coverage 80 =
DIVIDE (
    COUNTROWS (
        FILTER (
            fact_forecast,
            fact_forecast[actual_units] >= fact_forecast[lo80]
                && fact_forecast[actual_units] <= fact_forecast[hi80]
        )
    ),
    COUNTROWS ( fact_forecast )
)
```
Expected: **80.5%**

```dax
Rolling 4-week coverage =
CALCULATE (
    [Range coverage 80],
    DATESINPERIOD ( dim_date[date], MAX ( dim_date[date] ), -28, DAY )
)
```
