# 11 — Data science dashboard (web app)

Status: v1.0, 29 Dec 2026 · Objective 7 · Served at `/app` by the forecast API (docs/10) · Model: `lgbm_v4_final`
Code: `src/northfield/web/static/{index.html,app.js,styles.css}`, `scripts/build_web_assets.py` · Separate from the DA track's Power BI dashboard, which serves business stakeholders from the same forecast table.

| Question | Answer |
|---|---|
| Who is it for? | Planners (what to order, which forecasts to trust, what a promotion does) and the data science team and reviewers (how good the model is, and the evidence). |
| What does it show? | Seven pages: Overview, Forecast explorer, What-if promotions, Orders, Planner assistant, Model and validation, Data insights (§2). |
| Where do its numbers come from? | Live pages call the forecast API (`/v1`). Model and EDA pages read `report.json`, packaged from the audited reports. The app computes no metric of its own, so it cannot disagree with the reports. |
| Does it match the documented results? | Yes. With "1–12 weeks ahead" selected, the Overview shows 62.5% accuracy (planner rule 58.9%), 8.7% less error, +3.5% bias and 80.5% / 91.0% coverage, the test results of docs/07 §11 and docs/10 §3.1. |

## 1. Design

| Decision | Choice | Why, and the alternative |
|---|---|---|
| Technology | Plain HTML, CSS and JavaScript, served as static files by the API container | Streamlit or Dash would add a second server process and ~150 MB of memory, which the 512 MB backup host cannot spare. A React build adds a toolchain the project does not need. |
| Charts | Plotly 2.35, shipped inside the app (`vendor/`) | A CDN can be blocked on company networks (it was in development); a shipped copy always loads. |
| Data access | The same `/v1` API every other client uses, with the access key | The app is just another client: no private back door, and the API's tests cover its data. |
| Audited results | `report.json` built by `scripts/build_web_assets.py` from `reports/model/lgbm_v4_final/` | The app never retypes a number from a document. |
| Status colours | Green / amber / red from the KPI document's thresholds, always with a text label | Same bands as the assistant (`northfield/kpi.py`) and the Power BI KPI document; a label means colour is never the only signal. |
| Sign-in | Access key kept for the browser tab only (`sessionStorage`) | Closing the tab signs out; nothing is stored on the computer. |
| Visual system (revised 31 Dec after mentor review) | Graphite neutrals, one teal accent for the model, amber price tags for promotion weeks; IBM Plex Sans and Plex Mono (figures, codes) and Lucide icons, all shipped in `vendor/` | Review said the first version looked generic. Colour now carries meaning only: teal = the model, grey = the planner rule and the plan, black = actual sales, amber = a promotion. Status is a dot plus a word (on target, watch, off target). |
| Product picker | Store → category → department → product, the product list ranked by its 12-week forecast with a search box (`/v1/products?dept_id=`) | M5 products have codes, not names, so a planner narrows down by department and finds a product by how much it sells, instead of typing a code they do not know. |
| Charts and report figures | Every chart has an expand button; report figures open full size with previous / next and Esc | The evidence pages had many small charts that were unreadable without zooming. |

## 2. Pages

| Page | Question it answers | Main content |
|---|---|---|
| Overview | Is the forecast working, and is it saving money? | KPI cards (accuracy vs planner rule, less error than the rule, bias, 80% / 90% coverage, order cost index, units to order next week); weekly forecast vs actual vs rule; accuracy by store with status. Filters: store, category, horizon (1–4 or 1–12 weeks ahead). |
| Forecast explorer | What will this product sell, and how sure are we? | 12-week forecast with 80% and 90% bands, actual sales, planner rule, promotion weeks highlighted; week-by-week table with recommended orders. |
| What-if promotions | What would a different promotion do? | Starts from the planned promotion; change type and discount, the model re-scores live (about 90 ms) for the scenario week and the week after. The result is one sentence in plain words, the changes in figures, the 12 weeks as planned (grey) against the scenario (teal) with the changed weeks marked, and a side-by-side table. |
| Orders | What should this store order this week? | Recommended orders (top of the 80% range), largest first, paged, with the 80% range drawn in each row and a bar for order size; filters by category and department; CSV download. |
| Planner assistant | (plain-English questions) | Chat with the agent of docs/10 §4; each answer shows the data it used, how many of its numbers were verified, and its time. |
| Model and validation | How good is the model, and is the evidence sound? | Test metrics vs 6 baselines, error by horizon, category and store, accuracy by level, ordering cost by policy, feature importance, weak segments, calibration and lost-sales checks, 6 report charts. |
| Data insights | What drives demand here? | EDA headlines (stock-outs 10.3%, lost demand 7.2%, −11% post-promotion dip) and 6 EDA charts. |

**Honesty in the charts.** Store and chain charts add up point forecasts only and say so, because 80% ranges of single products do not add up to an 80% range of the total. Each accuracy card names its level and horizon, because accuracy rises as forecasts are added up (62.5% per product-store-week, 96.4% for the chain).

## 3. Checks

- Every page rendered in headless Chrome with the real model and data, with no browser errors; the result of each check below is from those screens.
- The Overview's all-horizons figures equal the batch run's checks and docs/07 §11.
- The store table reproduces docs/09's weak spots: TX_3 amber (59.9% accuracy, 3.2% less error than the rule, +9.4% bias); amber bias also in CA_3, TX_1 and TX_2.
- Dates are computed in UTC so they do not shift by a day in time zones ahead of UTC (a bug found in review: the forecast date showed 19 Feb in India instead of 20 Feb).
- The API behind the app is covered by `tests/test_api.py` and `tests/test_agent.py` (docs/10 §7).

## 4. Demo script (about 8 minutes)

Before the demo: start the stack (`docker compose --profile public up -d`), take the current tunnel URL from `docker compose logs tunnel`, open it once so Qwen3 is loaded, and sign in. Backup: the Render URL (no what-if or assistant).

| Time | Page | Do | Say |
|---|---|---|---|
| 0:00 | Overview | Set "Forecasts made" to 1–12 weeks | "This is the final test: 12 weeks the model never saw. 62.5% accuracy per product, store and week against 58.9% for the planner's rule, so 8.7% less error. Bias +3.5%, and the 80% ranges hold 80.5% of actual sales." |
| 1:00 | Overview | Scroll to the store table | "Not every store is equal. TX_3 is amber: only 3.2% better than the rule and +9.4% bias. That is where a planner should still check the numbers." |
| 2:00 | Forecast explorer | CA_1, FOODS_3_090 | "One product: the blue line is the forecast, the shaded bands are the 80% and 90% ranges, the diamonds are what actually sold. The recommended order is the top of the 80% band." |
| 3:00 | Forecast explorer | CA_1, FOODS_3_252 | "A flyer plus display ran in the first two weeks. The model expected about 1,200 units; 833 and 543 sold. Display promotions are its weakest segment, because 17% of planned displays never ran. We show that rather than hide it." |
| 4:00 | What-if | CA_1, FOODS_3_090, week 3, Flyer 30% off, Run | "Live, the model re-scores the product: +192% in the promotion week, and a 6% dip the week after when customers have stocked up. The order goes from 438 to 1,262." |
| 5:30 | Orders | CA_1, next week | "Every product's order for next week, largest first, downloadable for the ordering system." |
| 6:00 | Planner assistant | "How accurate is the forecast for TX_3?" | "The assistant runs on a local open model. It answers only from the data: here every number is checked, and it uses the same green / amber / red as the dashboard." |
| 7:00 | Model and validation | Scroll | "All the evidence: baselines, horizons, calibration, the cost study (78 against 100), the weak segments, and the no-look-ahead checks." |

## 5. Limits

- One forecast origin (20 Feb 2016) is shown, the test origin, so forecasts can be compared with actual sales; in production the batch would run weekly on the latest data (docs/10 §9).
- The status thresholds exist twice, in `northfield/kpi.py` and `app.js`; a change must be made in both (or the app could read them from the API).
- Single shared access key; no per-user roles yet.
- The assistant page needs the full deployment with the local LLM; on the Render backup it says so.
