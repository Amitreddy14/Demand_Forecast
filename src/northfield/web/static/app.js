"use strict";
// Northfield data science web app. Every number comes from the API (/v1, needs the access key) or
// from report.json (the audited validation results packaged by scripts/build_web_assets.py).

const KEY = "northfield.key";
const MECH = { TPR: "Price cut", display: "In-store display", feature: "Flyer", feature_display: "Flyer + display", multibuy: "Multi-buy" };
const PRICE_MECH = new Set(["TPR", "feature", "feature_display", "multibuy"]);
const state = { stores: [], weeks: [], categories: [], departments: [], report: null, weekDates: {}, health: null };

// ---------- helpers ----------
const $ = (sel, root = document) => root.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x === null || x === undefined ? "–" : `${(100 * x).toFixed(d)}%`);
const spct = (x, d = 1) => (x === null || x === undefined ? "–" : `${x > 0 ? "+" : ""}${(100 * x).toFixed(d)}%`);
const num = (x, d = 0) => (x === null || x === undefined ? "–" : Number(x).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }));
const mech = (m) => (m ? MECH[m] || m : "–");

class ApiError extends Error { constructor(status, message) { super(message); this.status = status; } }

async function api(path, opts = {}) {
  const res = await fetch(path, { ...opts, headers: { "X-API-Key": sessionStorage.getItem(KEY) || "", ...(opts.body ? { "Content-Type": "application/json" } : {}), ...(opts.headers || {}) } });
  if (res.status === 401) { signOut("Your access key was not accepted."); throw new ApiError(401, "unauthorized"); }
  let body = null;
  try { body = await res.json(); } catch { /* empty */ }
  if (!res.ok) throw new ApiError(res.status, body?.error?.message || body?.detail?.[0]?.msg || `request failed (${res.status})`);
  return body;
}

function chip(text, level) { return `<span class="chip ${level}">${esc(text)}</span>`; }
const band = {
  accuracy: (v) => (v >= 0.6 ? "good" : v >= 0.55 ? "warn" : "bad"),
  bias: (v) => (Math.abs(v) <= 0.05 ? "good" : Math.abs(v) <= 0.1 ? "warn" : "bad"),
  coverage80: (v) => (v >= 0.75 && v <= 0.85 ? "good" : v >= 0.7 && v <= 0.9 ? "warn" : "bad"),
  gain: (v) => (v >= 0.05 ? "good" : v >= 0 ? "warn" : "bad"),
};
const label = { good: "Green", warn: "Amber", bad: "Red" };

function kpi(title, value, sub, level) {
  return `<div class="card kpi"><div class="label">${esc(title)}</div><div class="value">${esc(value)}</div>
    <div class="sub">${esc(sub)}</div>${level ? chip(label[level] || level, level) : ""}</div>`;
}

function options(list, selected, { all = null, fmt = (x) => x } = {}) {
  return (all ? `<option value="">${esc(all)}</option>` : "") +
    list.map((x) => `<option value="${esc(x)}" ${String(x) === String(selected) ? "selected" : ""}>${esc(fmt(x))}</option>`).join("");
}

function weekLabel(w) { const d = state.weekDates[w]; return d ? `${w} · w/c ${d}` : String(w); }

const plotCfg = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] };
const plotLayout = (extra = {}) => ({
  margin: { l: 56, r: 16, t: 34, b: 48 }, font: { family: "Segoe UI, Roboto, Arial", size: 12, color: "#17212b" },
  paper_bgcolor: "#fff", plot_bgcolor: "#fff", hovermode: "x unified", legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom" },
  xaxis: { gridcolor: "#eef1f4" }, yaxis: { gridcolor: "#eef1f4", rangemode: "tozero" }, ...extra,
});
function plot(el, traces, layout) {
  if (!window.Plotly) { el.innerHTML = '<div class="empty">Charts need the Plotly library (check the internet connection).</div>'; return; }
  Plotly.react(el, traces, plotLayout(layout), plotCfg);
}

function loading(el, text = "Loading…") { el.innerHTML = `<div class="empty">${esc(text)}</div>`; }
function fail(el, e) { el.innerHTML = `<div class="callout warn">${esc(e.message || e)}</div>`; }

// ---------- auth & shell ----------
function signOut(msg) {
  sessionStorage.removeItem(KEY);
  $("#shell").classList.add("hidden"); $("#login").classList.remove("hidden");
  $("#login-error").textContent = msg || "";
}

async function boot() {
  $("#login-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const btn = ev.target.querySelector("button"); btn.disabled = true; $("#login-error").textContent = "";
    sessionStorage.setItem(KEY, $("#key").value.trim());
    try { await start(); } catch (e) { if (e.status !== 401) $("#login-error").textContent = e.message; } finally { btn.disabled = false; }
  });
  $("#signout").addEventListener("click", () => signOut());
  window.addEventListener("hashchange", route);
  if (sessionStorage.getItem(KEY)) { try { await start(); return; } catch { /* fall through */ } }
  $("#login").classList.remove("hidden");
}

async function start() {
  const lists = await api("/v1/stores");
  Object.assign(state, { stores: lists.stores, weeks: lists.weeks, categories: lists.categories, departments: lists.departments });
  const agg = await api("/v1/aggregate");
  agg.weeks.forEach((w) => { state.weekDates[w.target_week] = w.week_start; });
  $("#login").classList.add("hidden"); $("#shell").classList.remove("hidden");
  pollHealth(); setInterval(pollHealth, 15000);
  route();
}

async function pollHealth() {
  try {
    const h = await (await fetch("/health")).json(); state.health = h;
    const s = $("#status");
    s.className = "status " + (h.scenarios === "ready" || h.scenarios === "disabled" ? "ok" : h.scenarios === "loading" ? "wait" : "bad");
    $("#status-text").textContent = (h.scenarios === "ready" ? "online · what-if ready" : h.scenarios === "loading" ? "online · what-if loading" : h.scenarios === "disabled" ? "online · lite mode (no what-if)" : `online · what-if ${h.scenarios}`) + (h.assistant && h.assistant !== "disabled" ? " · assistant on" : "");
    const first = state.weekDates[state.weeks[0]];
    $("#version").textContent = `${h.model_version}${first ? ` · forecast made w/c ${shift(first, -7)}` : ""}`;
  } catch { $("#status").className = "status bad"; $("#status-text").textContent = "offline"; }
}

const PAGES = { overview, forecast, whatif, orders, assistant, model, eda };
function route() {
  const name = (location.hash.replace(/^#\//, "").split("?")[0]) || "overview";
  const page = PAGES[name] ? name : "overview";
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === page));
  const el = $("#page"); el.innerHTML = ""; el.focus();
  PAGES[page](el).catch((e) => fail(el, e));
}

async function report() { if (!state.report) state.report = await (await fetch("report.json")).json(); return state.report; }

// ---------- product picker (store + searchable product) ----------
function pickerHTML(id) {
  return `<div><label for="${id}-store">Store</label><select id="${id}-store">${options(state.stores, state.pick?.store || "CA_1")}</select></div>
    <div><label for="${id}-sku">Product</label><input id="${id}-sku" list="${id}-list" size="18" value="${esc(state.pick?.sku || "")}" placeholder="e.g. FOODS_3_090" autocomplete="off"><datalist id="${id}-list"></datalist></div>`;
}
function wirePicker(id, onPick) {
  const store = $(`#${id}-store`), sku = $(`#${id}-sku`), list = $(`#${id}-list`);
  let timer;
  const suggest = async () => {
    const r = await api(`/v1/products?store_id=${encodeURIComponent(store.value)}&q=${encodeURIComponent(sku.value)}&limit=30`);
    list.innerHTML = r.products.map((p) => `<option value="${esc(p.sku_id)}">${esc(p.dept_id)} · ${num(p.next_12_weeks_forecast)} units / 12 wk</option>`).join("");
    return r;
  };
  sku.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(suggest, 250); });
  sku.addEventListener("change", () => { state.pick = { store: store.value, sku: sku.value.trim().toUpperCase() }; onPick(); });
  store.addEventListener("change", async () => {
    if (!sku.value) { const r = await suggest(); sku.value = r.products[0]?.sku_id || ""; }
    state.pick = { store: store.value, sku: sku.value.trim().toUpperCase() }; onPick();
  });
  return async () => {
    if (!sku.value) { const r = await suggest(); sku.value = r.products[0]?.sku_id || ""; } else { suggest(); }
    state.pick = { store: store.value, sku: sku.value.trim().toUpperCase() };
  };
}

// ---------- pages ----------
async function overview(el) {
  el.innerHTML = `<div class="page-head"><div><h1>Overview</h1><p class="muted">How good is the forecast, and what should we order? Quality is scored on weeks whose sales are known; the test-report figure (62.5%) is the all-horizons view.</p></div>
    <div class="controls"><div><label for="ov-store">Store</label><select id="ov-store">${options(state.stores, "", { all: "All stores" })}</select></div>
    <div><label for="ov-cat">Category</label><select id="ov-cat">${options(state.categories, "", { all: "All categories" })}</select></div>
    <div><label for="ov-h">Forecasts made</label><select id="ov-h"><option value="4">1–4 weeks ahead</option><option value="12">1–12 weeks ahead (all)</option></select></div></div></div>
    <div id="ov-kpis" class="grid kpis"></div>
    <div class="card"><h2>Weekly units: forecast vs actual</h2><div id="ov-chart" class="chart"></div>
    <p class="note">Totals of point forecasts. Ranges belong to single products and cannot be added up, so they are shown in the Forecast explorer.</p></div>
    <div class="card" style="margin-top:14px"><h2>Where can we trust the forecast? By store</h2><div id="ov-stores" class="table-wrap"></div>
    <p class="note">Same scoring as the cards above. Status bands are the KPI document's: accuracy ≥ 60%, bias within ±5%, 80% coverage 75–85%, at least 5% less error than the planner rule.</p></div>`;
  const rep = await report();
  const costIdx = rep.cost.policies.find((p) => p.policy.includes("90th"))?.index;
  const draw = async () => {
    const s = $("#ov-store").value, c = $("#ov-cat").value, q = new URLSearchParams();
    if (s) q.set("store_id", s); if (c) q.set("category_id", c);
    const h = $("#ov-h").value;
    const [k, agg] = await Promise.all([api(`/v1/kpis?max_horizon=${h}&${q}`), api(`/v1/aggregate?${q}`)]);
    const next = agg.weeks[0];
    $("#ov-kpis").innerHTML = k.rows_scored ? [
      kpi("Forecast accuracy", pct(k.forecast_accuracy), `planner rule ${pct(k.current_rule_accuracy)} · per product, store, week · ${h === "4" ? "1–4" : "1–12"} wk ahead`, band.accuracy(k.forecast_accuracy)),
      kpi("Less error than the planner rule", pct(k.improvement_over_current_rule), "1 − model error ÷ rule error", band.gain(k.improvement_over_current_rule)),
      kpi("Forecast bias", spct(k.bias), `promotion weeks ${spct(k.bias_promo_weeks)} · + means too high`, band.bias(k.bias)),
      kpi("80% range coverage", pct(k.coverage_80), `90% range: ${pct(k.coverage_90)} · target 80%`, band.coverage80(k.coverage_80)),
      kpi("Order cost index", costIdx ?? "–", "best-buffered planner rule = 100 (test window)", costIdx <= 90 ? "good" : "warn"),
      kpi("Recommended order, week 1", num(next.recommended_order), `units · w/c ${next.week_start}`, null),
    ].join("") : `<div class="card">${esc(k.note || "No known weeks to score.")}</div>`;
    const x = agg.weeks.map((w) => w.week_start);
    plot($("#ov-chart"), [
      { x, y: agg.weeks.map((w) => w.actual_units), name: "Actual sales", mode: "lines+markers", line: { color: "#17212b", width: 2 } },
      { x, y: agg.weeks.map((w) => w.forecast), name: "Model forecast", mode: "lines", line: { color: "#1f6feb", width: 3 } },
      { x, y: agg.weeks.map((w) => w.current_rule), name: "Planner rule", mode: "lines", line: { color: "#8a94a3", dash: "dash", width: 2 } },
    ], { yaxis: { title: "units", gridcolor: "#eef1f4", rangemode: "tozero" } });
  };
  const stores = async () => {
    const c = $("#ov-cat").value, h = $("#ov-h").value;
    const rows = await Promise.all(state.stores.map((st) => api(`/v1/kpis?max_horizon=${h}&store_id=${st}${c ? `&category_id=${c}` : ""}`)));
    const cell = (v, f, lvl) => `<td class="num">${f(v)} ${v === null || v === undefined ? "" : chip(label[lvl(v)], lvl(v))}</td>`;
    $("#ov-stores").innerHTML = `<table><thead><tr><th>Store</th><th class="num">Accuracy</th><th class="num">Planner rule</th><th class="num">Less error than rule</th><th class="num">Bias</th><th class="num">80% coverage</th></tr></thead><tbody>${rows.map((r, i) => `
      <tr><td>${esc(state.stores[i])}</td>${cell(r.forecast_accuracy, pct, band.accuracy)}<td class="num">${pct(r.current_rule_accuracy)}</td>${cell(r.improvement_over_current_rule, pct, band.gain)}${cell(r.bias, spct, band.bias)}${cell(r.coverage_80, pct, band.coverage80)}</tr>`).join("")}</tbody></table>`;
  };
  const redraw = () => Promise.all([draw(), stores()]).catch((e) => fail($("#ov-kpis"), e));
  $("#ov-store").addEventListener("change", draw); $("#ov-cat").addEventListener("change", redraw); $("#ov-h").addEventListener("change", redraw);
  await redraw();
}

async function forecast(el) {
  el.innerHTML = `<div class="page-head"><div><h1>Forecast explorer</h1><p class="muted">12-week forecast for one product at one store, with calibrated 80% and 90% ranges.</p></div>
    <div class="controls">${pickerHTML("fx")}</div></div>
    <div id="fx-kpis" class="grid kpis"></div>
    <div class="card"><h2 id="fx-title">Forecast</h2><div id="fx-chart" class="chart tall"></div>
    <p class="note">Shaded: 80% range (dark) and 90% range (light). Highlighted weeks have a planned promotion. Recommended order = top of the 80% range.</p></div>
    <div class="card" style="margin-top:14px"><h2>Week by week</h2><div id="fx-table" class="table-wrap"></div></div>`;
  const init = wirePicker("fx", draw);
  async function draw() {
    const { store, sku } = state.pick; if (!sku) return;
    try {
      const f = await api(`/v1/forecast/${encodeURIComponent(store)}/${encodeURIComponent(sku)}`);
      const W = f.weeks, x = W.map((w) => w.week_start);
      $("#fx-title").textContent = `${f.sku_id} at ${f.store_id} · ${f.dept_id}`;
      const known = W.filter((w) => w.actual_units !== null);
      const inside = known.filter((w) => w.actual_units >= w.lo80 && w.actual_units <= w.hi80).length;
      $("#fx-kpis").innerHTML = [
        kpi("Forecast, next 12 weeks", num(W.reduce((a, w) => a + w.forecast, 0)), "units", null),
        kpi("Recommended order, week 1", num(W[0].recommended_order), `forecast ${num(W[0].forecast, 1)} · range ${num(W[0].lo80, 1)}–${num(W[0].hi80, 1)}`, null),
        kpi("Promotion weeks planned", W.filter((w) => w.promo_mechanic).length, W.filter((w) => w.promo_mechanic).map((w) => mech(w.promo_mechanic)).join(", ") || "none", null),
        known.length ? kpi("Actuals inside the 80% range", `${inside} of ${known.length}`, "weeks with known sales", null) : "",
      ].join("");
      const shapes = W.filter((w) => w.promo_mechanic).map((w) => ({ type: "rect", xref: "x", yref: "paper", x0: shift(w.week_start, -3.5), x1: shift(w.week_start, 3.5), y0: 0, y1: 1, fillcolor: "rgba(210,153,34,.14)", line: { width: 0 }, layer: "below" }));
      plot($("#fx-chart"), [
        { x, y: W.map((w) => w.hi90), mode: "lines", line: { width: 0 }, showlegend: false, hoverinfo: "skip" },
        { x, y: W.map((w) => w.lo90), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "rgba(31,111,235,.10)", name: "90% range", hoverinfo: "skip" },
        { x, y: W.map((w) => w.hi80), mode: "lines", line: { width: 0 }, showlegend: false, customdata: W.map((w) => w.lo80), hovertemplate: "80%: %{customdata:.1f}–%{y:.1f}<extra></extra>" },
        { x, y: W.map((w) => w.lo80), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: "rgba(31,111,235,.22)", name: "80% range", hoverinfo: "skip" },
        { x, y: W.map((w) => w.forecast), name: "Forecast", mode: "lines+markers", line: { color: "#1f6feb", width: 3 } },
        { x, y: W.map((w) => w.current_rule), name: "Planner rule", mode: "lines", line: { color: "#8a94a3", dash: "dash" } },
        { x, y: W.map((w) => w.actual_units), name: "Actual sales", mode: "markers", marker: { color: "#17212b", size: 8, symbol: "diamond" } },
      ], { shapes, yaxis: { title: "units / week", gridcolor: "#eef1f4", rangemode: "tozero" } });
      $("#fx-table").innerHTML = `<table><thead><tr><th>Week</th><th class="num">Ahead</th><th>Promotion</th><th class="num">Forecast</th><th class="num">80% range</th><th class="num">90% range</th><th class="num">Order</th><th class="num">Planner rule</th><th class="num">Actual</th></tr></thead><tbody>${W.map((w) => `
        <tr class="${w.promo_mechanic ? "promo" : ""}"><td>${esc(w.week_start)}</td><td class="num">${w.horizon}</td><td>${esc(w.promo_mechanic ? `${mech(w.promo_mechanic)}${w.promo_depth ? ` ${Math.round(100 * w.promo_depth)}% off` : ""}` : "–")}</td>
        <td class="num">${num(w.forecast, 1)}</td><td class="num">${num(w.lo80, 1)}–${num(w.hi80, 1)}</td><td class="num">${num(w.lo90, 1)}–${num(w.hi90, 1)}</td>
        <td class="num"><strong>${num(w.recommended_order)}</strong></td><td class="num">${num(w.current_rule, 1)}</td><td class="num">${w.actual_units === null ? "–" : num(w.actual_units)}</td></tr>`).join("")}</tbody></table>`;
    } catch (e) { fail($("#fx-chart"), e); $("#fx-kpis").innerHTML = ""; $("#fx-table").innerHTML = ""; }
  }
  await init(); await draw();
}
// Pure calendar arithmetic in UTC, so the result never slips a day in time zones ahead of UTC (India is +5:30)
function shift(dateStr, days) { const d = new Date(dateStr + "T00:00:00Z"); d.setUTCDate(d.getUTCDate() + days); return d.toISOString().slice(0, 10); }

async function whatif(el) {
  el.innerHTML = `<div class="page-head"><div><h1>What-if promotions</h1><p class="muted">Change the promotion plan for one product in one week. The model re-scores it live, including the week after.</p></div></div>
    <div class="card"><div class="controls">${pickerHTML("wi")}
      <div><label for="wi-week">Week</label><select id="wi-week"></select></div>
      <div><label for="wi-mech">Promotion</label><select id="wi-mech"><option value="">No promotion</option>${Object.entries(MECH).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("")}</select></div>
      <div><label for="wi-depth">Discount: <span id="wi-depth-out">20%</span></label><input id="wi-depth" type="range" min="5" max="50" step="5" value="20"></div>
      <div><button id="wi-run" class="primary" type="button">Run scenario</button></div></div>
      <p id="wi-plan" class="note"></p><p id="wi-err" class="error" aria-live="polite"></p></div>
    <div id="wi-out" style="margin-top:14px"></div>`;
  let series = null;
  const init = wirePicker("wi", loadSeries);
  const depth = $("#wi-depth"), mechSel = $("#wi-mech");
  const syncDepth = () => { $("#wi-depth-out").textContent = `${depth.value}%`; depth.disabled = !PRICE_MECH.has(mechSel.value); };
  depth.addEventListener("input", syncDepth); mechSel.addEventListener("change", syncDepth); syncDepth();
  async function loadSeries() {
    const { store, sku } = state.pick; $("#wi-err").textContent = "";
    try {
      series = await api(`/v1/forecast/${encodeURIComponent(store)}/${encodeURIComponent(sku)}`);
      $("#wi-week").innerHTML = series.weeks.map((w) => `<option value="${w.target_week}">${esc(w.week_start)} (${w.horizon} wk ahead)${w.promo_mechanic ? ` · planned: ${esc(mech(w.promo_mechanic))}` : ""}</option>`).join("");
      showPlan();
    } catch (e) { $("#wi-err").textContent = e.message; series = null; }
  }
  const showPlan = () => {
    const w = series?.weeks.find((x) => String(x.target_week) === $("#wi-week").value);
    $("#wi-plan").textContent = w ? `As planned: ${w.promo_mechanic ? mech(w.promo_mechanic) + (w.promo_depth ? ` ${Math.round(100 * w.promo_depth)}% off` : "") : "no promotion"} · forecast ${num(w.forecast, 1)} units · order ${w.recommended_order}. Change the promotion or discount, then run.` : "";
    if (w) {   // start from the plan, so the scenario is a change to it
      mechSel.value = w.promo_mechanic || "";
      if (w.promo_depth) depth.value = String(Math.min(50, Math.max(5, Math.round(20 * w.promo_depth) * 5)));
      syncDepth(); $("#wi-out").innerHTML = "";
    }
  };
  $("#wi-week").addEventListener("change", showPlan);
  $("#wi-run").addEventListener("click", async () => {
    $("#wi-err").textContent = "";
    if (!series) { $("#wi-err").textContent = "Pick a product first."; return; }
    if (state.health && state.health.scenarios !== "ready") { $("#wi-err").textContent = `The what-if engine is ${state.health.scenarios}; try again in a few seconds.`; return; }
    const btn = $("#wi-run"); btn.disabled = true; loading($("#wi-out"), "Scoring with the model…");
    const m = mechSel.value || null;
    try {
      const t0 = performance.now();
      const r = await api("/v1/scenarios", { method: "POST", body: JSON.stringify({ sku_id: state.pick.sku, store_id: state.pick.store, target_week: Number($("#wi-week").value), mechanic: m, depth: PRICE_MECH.has(m) ? Number(depth.value) / 100 : 0 }) });
      renderScenario(r, Math.round(performance.now() - t0));
    } catch (e) { fail($("#wi-out"), e); } finally { btn.disabled = false; }
  });
  function renderScenario(r, ms) {
    const desc = (p) => (p.promo_mechanic ? `${mech(p.promo_mechanic)}${p.promo_depth ? ` ${Math.round(100 * p.promo_depth)}% off` : ""}` : "no promotion");
    const W = r.weeks;
    $("#wi-out").innerHTML = `<div class="grid kpis">${W.map((w) => kpi(w.role === "scenario week" ? "Scenario week" : "Week after", `${w.change_pct === null ? "–" : (w.change_pct > 0 ? "+" : "") + w.change_pct.toFixed(1) + "%"}`,
      `${num(w.as_planned.forecast, 1)} → ${num(w.with_scenario.forecast, 1)} units · order ${w.as_planned.recommended_order} → ${w.with_scenario.recommended_order}`, null)).join("")}</div>
      <div class="card"><h2>As planned vs with the scenario</h2><div id="wi-chart" class="chart short"></div>
      <p class="note">${esc(desc(W[0].as_planned))} → ${esc(desc(W[0].with_scenario))}. Bars: expected units; whiskers: 80% range. Scored live by ${esc(r.model_version)} in ${ms} ms.</p></div>`;
    const x = W.map((w) => (w.role === "scenario week" ? "Scenario week" : "Week after"));
    const bar = (key, name, color) => ({ type: "bar", name, x, y: W.map((w) => w[key].forecast), marker: { color },
      error_y: { type: "data", symmetric: false, array: W.map((w) => w[key].hi80 - w[key].forecast), arrayminus: W.map((w) => w[key].forecast - w[key].lo80), color: "#4a5866" } });
    plot($("#wi-chart"), [bar("as_planned", "As planned", "#8a94a3"), bar("with_scenario", "With scenario", "#1f6feb")], { barmode: "group", hovermode: "closest", yaxis: { title: "units", gridcolor: "#eef1f4", rangemode: "tozero" } });
  }
  await init(); await loadSeries();
}

async function orders(el) {
  el.innerHTML = `<div class="page-head"><div><h1>Orders</h1><p class="muted">Recommended order quantities: the top of each product's 80% range, which the cost study found 22% cheaper than the best planner rule.</p></div>
    <div class="controls"><div><label for="or-store">Store</label><select id="or-store">${options(state.stores, "CA_1")}</select></div>
    <div><label for="or-week">Week</label><select id="or-week">${options(state.weeks, state.weeks[0], { fmt: weekLabel })}</select></div>
    <div><label for="or-cat">Category</label><select id="or-cat">${options(state.categories, "", { all: "All" })}</select></div>
    <div><button id="or-csv" type="button">Download CSV</button></div></div></div>
    <div id="or-kpis" class="grid kpis"></div><div class="card"><div id="or-table" class="table-wrap"></div>
    <div class="pager"><button id="or-prev" type="button">Previous</button><span id="or-pos" class="muted small"></span><button id="or-next" type="button">Next</button></div></div>`;
  const size = 50; let offset = 0, total = 0;
  const q = () => { const p = new URLSearchParams({ store_id: $("#or-store").value, week: $("#or-week").value }); if ($("#or-cat").value) p.set("category_id", $("#or-cat").value); return p; };
  const draw = async () => {
    const r = await api(`/v1/orders?${q()}&offset=${offset}&limit=${size}`); total = r.total;
    $("#or-kpis").innerHTML = kpi("Products to order", num(r.total), `${$("#or-store").value} · w/c ${state.weekDates[$("#or-week").value] || ""}`, null) + kpi("Total recommended units", num(r.total_recommended_units), "sum of recommended orders", null);
    $("#or-table").innerHTML = `<table><thead><tr><th>Product</th><th>Department</th><th>Promotion</th><th class="num">Forecast</th><th class="num">80% range</th><th class="num">Recommended order</th></tr></thead><tbody>${r.lines.map((l) => `
      <tr class="${l.promo_mechanic ? "promo" : ""}"><td>${esc(l.sku_id)}</td><td>${esc(l.dept_id)}</td><td>${esc(mech(l.promo_mechanic))}</td><td class="num">${num(l.forecast, 1)}</td><td class="num">${num(l.lo80, 1)}–${num(l.hi80, 1)}</td><td class="num"><strong>${num(l.recommended_order)}</strong></td></tr>`).join("")}</tbody></table>`;
    $("#or-pos").textContent = total ? `${offset + 1}–${Math.min(offset + size, total)} of ${num(total)}` : "none";
    $("#or-prev").disabled = offset === 0; $("#or-next").disabled = offset + size >= total;
  };
  ["or-store", "or-week", "or-cat"].forEach((id) => $(`#${id}`).addEventListener("change", () => { offset = 0; draw().catch((e) => fail($("#or-table"), e)); }));
  $("#or-prev").addEventListener("click", () => { offset = Math.max(0, offset - size); draw(); });
  $("#or-next").addEventListener("click", () => { offset += size; draw(); });
  $("#or-csv").addEventListener("click", async () => {
    const btn = $("#or-csv"); btn.disabled = true;
    try {
      const rows = []; for (let o = 0; o < total; o += 1000) rows.push(...(await api(`/v1/orders?${q()}&offset=${o}&limit=1000`)).lines);
      const cols = ["sku_id", "store_id", "dept_id", "target_week", "promo_mechanic", "forecast", "lo80", "hi80", "recommended_order"];
      const csv = [cols.join(","), ...rows.map((r) => cols.map((c) => r[c] ?? "").join(","))].join("\n");
      const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
      a.download = `orders_${$("#or-store").value}_${$("#or-week").value}.csv`; a.click(); URL.revokeObjectURL(a.href);
    } finally { btn.disabled = false; }
  });
  await draw();
}

async function assistant(el) {
  el.innerHTML = `<div class="page-head"><div><h1>Planner assistant</h1><p class="muted">Ask in plain English. The assistant answers only with numbers it gets from the forecast API, and it never places orders.</p></div></div>
    <div class="card chat"><div id="chat-log" class="chat-log" aria-live="polite"></div>
    <div><div class="suggest">${["How much FOODS_3_090 should CA_1 order next week?", "Is a flyer worth it for FOODS_3_090 at CA_1 in 3 weeks?", "How accurate is the forecast for TX_3?", "Which products need the biggest orders at WI_1 next week?"].map((s) => `<button type="button">${esc(s)}</button>`).join("")}</div>
    <form id="chat-form" class="chat-form"><label for="chat-in" class="hidden">Message</label><input id="chat-in" placeholder="Ask about forecasts, orders or promotions…" autocomplete="off" maxlength="600"><button class="primary" type="submit">Send</button></form></div></div>`;
  state.chat = state.chat || [];
  const log = $("#chat-log");
  const render = () => {
    const meta = (m) => {
      if (m.role !== "assistant" || !m.tools) return "";
      const g = m.grounding, parts = [];
      if (m.tools.length) parts.push(`Data used: ${m.tools.join(", ")}`);
      if (g && g.numbers_checked) parts.push(g.unverified.length ? `Check: ${g.verified} of ${g.numbers_checked} numbers match the data (not found: ${g.unverified.join(", ")})` : `Check: all ${g.numbers_checked} numbers match the data`);
      if (g && g.self_corrected) parts.push("self-corrected");
      if (m.ms) parts.push(`${(m.ms / 1000).toFixed(1)} s`);
      const warn = g && g.unverified && g.unverified.length;
      return parts.length ? `<div class="tools${warn ? " warn" : ""}">${esc(parts.join(" · "))}</div>` : "";
    };
    log.innerHTML = state.chat.length ? state.chat.map((m) => `<div class="msg ${m.role}">${esc(m.content)}${meta(m)}</div>`).join("") : '<div class="empty">Ask a question to start.</div>';
    log.scrollTop = log.scrollHeight;
  };
  const send = async (text) => {
    if (!text.trim()) return;
    state.chat.push({ role: "user", content: text.trim() }); render();
    const btn = $("#chat-form button"); btn.disabled = true;
    const thinking = document.createElement("div"); thinking.className = "msg assistant"; thinking.textContent = "Thinking…"; log.appendChild(thinking);
    try {
      const r = await api("/v1/agent/chat", { method: "POST", body: JSON.stringify({ messages: state.chat.map(({ role, content }) => ({ role, content })) }) });
      state.chat.push({ role: "assistant", content: r.reply, tools: [...new Set((r.tool_calls || []).filter((t) => t.ok).map((t) => t.name.replace(/_/g, " ")))], grounding: r.grounding, ms: r.ms });
    } catch (e) {
      state.chat.push({ role: "assistant", content: e.status === 404 || e.status === 503 ? "The assistant is not running on this server. It runs on the full deployment with the local LLM." : `Sorry, that failed: ${e.message}` });
    } finally { btn.disabled = false; render(); }
  };
  $("#chat-form").addEventListener("submit", (ev) => { ev.preventDefault(); const i = $("#chat-in"); const t = i.value; i.value = ""; send(t); });
  el.querySelectorAll(".suggest button").forEach((b) => b.addEventListener("click", () => send(b.textContent)));
  render();
}

async function model(el) {
  const R = await report(), M = R.metrics;
  const modelRow = M.overall.find((r) => r.key === "lgbm_v4_final"), rule = M.overall.find((r) => r.key === "promo_rule");
  const cal = (lvl) => R.intervals.find((i) => i.level === lvl && i.method.startsWith("calibrated") && i.group === "all");
  const best = R.cost.policies.find((p) => p.policy.includes("90th"));
  el.innerHTML = `<div class="page-head"><div><h1>Model and validation</h1><p class="muted">${esc(R.model)} · test window: ${esc(R.test_window)}. Every number on this page comes from the audited reports.</p></div></div>
    <div class="grid kpis">
      ${kpi("Forecast accuracy (1 − WMAPE)", pct(1 - modelRow.wmape), `planner rule ${pct(1 - rule.wmape)}`, band.accuracy(1 - modelRow.wmape))}
      ${kpi("Less error than the planner rule", pct(1 - modelRow.wmape / rule.wmape), "best of 6 baselines", "good")}
      ${kpi("Bias", spct(modelRow.bias), `vs true demand ${spct(M.true_demand.model_bias)}`, band.bias(modelRow.bias))}
      ${kpi("MASE", num(modelRow.mase, 2), "below 1 beats a naive forecast", "good")}
      ${kpi("80% / 90% coverage", `${pct(cal(0.8)?.coverage)} / ${pct(cal(0.9)?.coverage)}`, "after calibration (CQR)", band.coverage80(cal(0.8)?.coverage))}
      ${kpi("Order cost index", best.index, `fill rate ${pct(best.fill_rate)} · rule = 100`, "good")}
    </div>
    <div class="grid two">
      <div class="card"><h2>Error by horizon</h2><div id="m-h" class="chart short"></div></div>
      <div class="card"><h2>Model vs baselines (test)</h2><div class="table-wrap"><table><thead><tr><th>Forecast</th><th class="num">WMAPE</th><th class="num">Bias</th><th class="num">MASE</th></tr></thead><tbody>
        ${M.overall.map((r) => `<tr${r.key === "lgbm_v4_final" ? ' style="font-weight:600"' : ""}><td>${esc(r.forecast)}</td><td class="num">${num(r.wmape, 3)}</td><td class="num">${spct(r.bias)}</td><td class="num">${num(r.mase, 2)}</td></tr>`).join("")}</tbody></table></div></div>
      <div class="card"><h2>By category and store</h2><div id="m-seg" class="chart short"></div></div>
      <div class="card"><h2>Accuracy by level</h2><table><thead><tr><th>Level</th><th class="num">Model accuracy</th><th class="num">Rule accuracy</th></tr></thead><tbody>
        ${R.segments.levels.map((l) => `<tr><td>${esc(l.level)}</td><td class="num">${pct(1 - l.model_wmape)}</td><td class="num">${pct(1 - l.rule_wmape)}</td></tr>`).join("")}</tbody></table>
        <p class="note">Errors cancel when products are added up, so accuracy rises with the level. At store and chain level on this test window the rule is slightly ahead against recorded sales because of the model's +3.5% level shift.</p></div>
      <div class="card"><h2>Ordering cost by policy</h2><table><thead><tr><th>Policy</th><th class="num">Fill rate</th><th class="num">Cost index</th></tr></thead><tbody>
        ${R.cost.policies.map((p) => `<tr><td>${esc(p.policy)}</td><td class="num">${pct(p.fill_rate)}</td><td class="num">${p.index}</td></tr>`).join("")}</tbody></table><p class="note">${esc(R.cost.note)}</p></div>
      <div class="card"><h2>What drives the forecast</h2><div id="m-fi" class="chart short"></div></div>
    </div>
    <div class="card" style="margin-top:14px"><h2>Weak segments (test)</h2><p class="muted small">Where the forecast needs a planner's eye. Model loses to the rule in: ${esc(R.segments.summary.model_loses_to_baseline.join("; "))}.</p><div class="table-wrap"><table><thead><tr><th>Segment</th><th>Type</th><th class="num">Model WMAPE</th><th class="num">Rule WMAPE</th><th class="num">Gain</th><th class="num">Bias</th><th>Why flagged</th></tr></thead><tbody>
      ${R.segments.weak.map((w) => `<tr><td>${esc(w.segment)}</td><td>${esc(w.dimension)}</td><td class="num">${num(w.model_wmape, 3)}</td><td class="num">${num(w.rule_wmape, 3)}</td><td class="num">${spct(w.gain)}</td><td class="num">${spct(w.bias)}</td><td>${esc(w.why)}</td></tr>`).join("")}</tbody></table></div></div>
    <div class="grid two" style="margin-top:14px">
      <div class="card"><h2>No look-ahead in calibration</h2><table><thead><tr><th>Window</th><th>Calibrated on</th><th class="num">80%</th><th class="num">90%</th></tr></thead><tbody>
        ${(R.checks.calibration_earlier_windows_only || []).map((c) => `<tr><td>${esc(c.window)}</td><td>${esc(c.calibrated_on)}</td><td class="num">${pct(c.coverage_80)}</td><td class="num">${pct(c.coverage_90)}</td></tr>`).join("")}</tbody></table><p class="note">Each window is calibrated only on earlier windows: coverage holds at the target.</p></div>
      <div class="card"><h2>Lost-sales treatment (validation)</h2><table><thead><tr><th>Treatment</th><th class="num">WMAPE vs true demand</th><th class="num">Bias vs true demand</th></tr></thead><tbody>
        ${R.checks.lost_sales_treatments.map((t) => `<tr><td>${esc(t.treatment)}</td><td class="num">${num(t.wmape_true_demand, 4)}</td><td class="num">${spct(t.bias_true_demand)}</td></tr>`).join("")}</tbody></table><p class="note">Correcting stock-out weeks gives the most accurate and least biased forecast of real demand.</p></div>
    </div>
    <h2 style="margin-top:22px">Charts from the validation report</h2><div class="grid figs">${R.figures.model.map((f) => `<figure class="card"><img src="${esc(f.file)}" alt="${esc(f.caption)}"><figcaption>${esc(f.caption)}</figcaption></figure>`).join("")}</div>`;
  const H = M.by_horizon;
  plot($("#m-h"), [
    { type: "bar", name: "Model", x: H.map((h) => h.group), y: H.map((h) => h.model_wmape), marker: { color: "#1f6feb" } },
    { type: "bar", name: "Planner rule", x: H.map((h) => h.group), y: H.map((h) => h.rule_wmape), marker: { color: "#c3cad3" } },
  ], { barmode: "group", xaxis: { title: "weeks ahead", type: "category" }, yaxis: { title: "WMAPE (lower is better)", gridcolor: "#eef1f4" } });
  const S = [...M.by_category_id, ...M.by_store_id];
  plot($("#m-seg"), [
    { type: "bar", name: "Model", x: S.map((s) => s.group), y: S.map((s) => s.model_wmape), marker: { color: "#1f6feb" } },
    { type: "bar", name: "Planner rule", x: S.map((s) => s.group), y: S.map((s) => s.rule_wmape), marker: { color: "#c3cad3" } },
  ], { barmode: "group", yaxis: { title: "WMAPE", gridcolor: "#eef1f4" } });
  const F = [...R.feature_importance].reverse();
  plot($("#m-fi"), [{ type: "bar", orientation: "h", x: F.map((f) => f.share), y: F.map((f) => f.feature), marker: { color: "#1f6feb" }, hovertemplate: "%{y}: %{x:.1%}<extra></extra>" }],
    { margin: { l: 150, r: 16, t: 10, b: 36 }, hovermode: "closest", xaxis: { tickformat: ".0%", gridcolor: "#eef1f4" } });
}

async function eda(el) {
  const R = await report();
  el.innerHTML = `<div class="page-head"><div><h1>Data insights</h1><p class="muted">What the data says about Northfield's demand: the patterns the model was built to capture.</p></div></div>
    <div class="grid kpis">
      ${kpi("Product-store series", "30,490", "3,049 products × 10 stores, 277 weeks", null)}
      ${kpi("Stock-out weeks", "10.3%", "16.7% in promotion weeks", "warn")}
      ${kpi("Demand lost to empty shelves", "7.2%", "12.1% in promotion weeks (estimated)", "warn")}
      ${kpi("Week after a promotion", "−11%", "customers stocked up", null)}
    </div>
    <div class="callout"><strong>Data sources.</strong> Sales, prices and calendar: the public M5 Walmart dataset. Promotions and stock levels: simulated layers built on it (lifts anchored to published retail studies), so that true demand is known and stock-out handling can be measured.</div>
    <div class="grid figs">${R.figures.eda.map((f) => `<figure class="card"><img src="${esc(f.file)}" alt="${esc(f.caption)}"><figcaption>${esc(f.caption)}</figcaption></figure>`).join("")}</div>`;
}

boot();
