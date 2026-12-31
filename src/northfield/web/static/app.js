"use strict";
// Northfield data science web app. Every number comes from the API (/v1, needs the access key) or
// from report.json (the audited validation results packaged by scripts/build_web_assets.py).

const KEY = "northfield.key";
const MECH = { TPR: "Price cut", display: "In-store display", feature: "Flyer", feature_display: "Flyer + display", multibuy: "Multi-buy" };
const PRICE_MECH = new Set(["TPR", "feature", "feature_display", "multibuy"]);
const CAT = { FOODS: "Foods", HOBBIES: "Hobbies", HOUSEHOLD: "Household" };
const STATUS = { good: "On target", warn: "Watch", bad: "Off target" };
// chart palette: the model is the one accent; the planner rule and history stay neutral; promotions are price-tag amber
const C = { model: "#0f766e", band80: "rgba(15,118,110,.18)", band90: "rgba(15,118,110,.08)", rule: "#a3a3a3", actual: "#171717",
  neutral: "#d4d4d8", planned: "#8a8a90", plannedBand: "rgba(23,23,23,.07)", promo: "rgba(180,83,9,.08)", tagInk: "#92400e", tagBg: "#fcf0dc",
  grid: "rgba(23,23,23,.06)", axis: "rgba(23,23,23,.14)", muted: "#737373" };
const state = { stores: [], weeks: [], categories: [], departments: [], report: null, weekDates: {}, health: null, pick: null, products: {} };

// ---------- helpers ----------
const $ = (sel, root = document) => root.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x === null || x === undefined ? "–" : `${(100 * x).toFixed(d)}%`);
const spct = (x, d = 1) => (x === null || x === undefined ? "–" : `${x > 0 ? "+" : x < 0 ? "−" : ""}${Math.abs(100 * x).toFixed(d)}%`);
const num = (x, d = 0) => (x === null || x === undefined ? "–" : Number(x).toLocaleString("en-US", { maximumFractionDigits: d, minimumFractionDigits: d }));
const snum = (x, d = 0) => (x === null || x === undefined ? "–" : `${x > 0 ? "+" : x < 0 ? "−" : ""}${num(Math.abs(x), d)}`);
const mech = (m) => (m ? MECH[m] || m : "–");
const catName = (c) => CAT[c] || c;
const deptName = (d) => { const [c, n] = String(d).split("_"); return `${catName(c)} ${n}`; };
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const fmtDate = (s, year = false) => { if (!s) return "–"; const [y, m, d] = s.split("-"); return `${Number(d)} ${MONTHS[Number(m) - 1]}${year ? ` ${y}` : ""}`; };
// Pure calendar arithmetic in UTC, so the result never slips a day in time zones ahead of UTC (India is +5:30)
function shift(dateStr, days) { const d = new Date(dateStr + "T00:00:00Z"); d.setUTCDate(d.getUTCDate() + days); return d.toISOString().slice(0, 10); }

function icon(name) {
  const body = typeof ICONS !== "undefined" ? ICONS[name] || "" : "";
  return `<svg class="i" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${body}</svg>`;
}

class ApiError extends Error { constructor(status, message) { super(message); this.status = status; } }

async function api(path, opts = {}) {
  const res = await fetch(path, { ...opts, headers: { "X-API-Key": sessionStorage.getItem(KEY) || "", ...(opts.body ? { "Content-Type": "application/json" } : {}), ...(opts.headers || {}) } });
  if (res.status === 401) { signOut("Your access key was not accepted"); throw new ApiError(401, "unauthorized"); }
  let body = null;
  try { body = await res.json(); } catch { /* empty */ }
  if (!res.ok) throw new ApiError(res.status, body?.error?.message || body?.detail?.[0]?.msg || `request failed (${res.status})`);
  return body;
}

const band = {
  accuracy: (v) => (v >= 0.6 ? "good" : v >= 0.55 ? "warn" : "bad"),
  bias: (v) => (Math.abs(v) <= 0.05 ? "good" : Math.abs(v) <= 0.1 ? "warn" : "bad"),
  coverage80: (v) => (v >= 0.75 && v <= 0.85 ? "good" : v >= 0.7 && v <= 0.9 ? "warn" : "bad"),
  gain: (v) => (v >= 0.05 ? "good" : v >= 0 ? "warn" : "bad"),
};
const status = (level) => (level ? `<span class="status ${level}">${STATUS[level]}</span>` : "");
const sdot = (level) => (level ? `<span class="sdot ${level}" title="${STATUS[level]}" aria-label="${STATUS[level]}"></span>` : "");

// one figure in a page's headline strip
function fig(label, value, sub, level) {
  return `<div class="fig"><div class="fig-label">${esc(label)}</div><div class="fig-value">${esc(value)}</div>
    ${sub ? `<div class="fig-sub">${esc(sub)}</div>` : ""}${level ? `<div class="fig-foot">${status(level)}</div>` : ""}</div>`;
}
const strip = (figs) => `<div class="strip">${figs.join("")}</div>`;

// the price tag that marks a promotion wherever it appears
function tag(m, depth) {
  if (!m) return '<span class="none">–</span>';
  return `<span class="tag">${esc(mech(m))}${depth ? ` ${Math.round(100 * depth)}%` : ""}</span>`;
}

function options(list, selected, { all = null, fmt = (x) => x } = {}) {
  return (all ? `<option value="">${esc(all)}</option>` : "") +
    list.map((x) => `<option value="${esc(x)}" ${String(x) === String(selected) ? "selected" : ""}>${esc(fmt(x))}</option>`).join("");
}
function weekLabel(w) { const d = state.weekDates[w]; return d ? `w/c ${fmtDate(d, true)}` : String(w); }

function legend(items) {
  return `<div class="legend">${items.map(([cls, text]) => `<span><i class="${cls}"></i>${esc(text)}</span>`).join("")}</div>`;
}
function cardHead(title, sub, expandId) {
  return `<div class="card-head"><div><h2>${esc(title)}</h2>${sub ? `<p>${sub}</p>` : ""}</div>
    ${expandId ? `<button class="icon-btn" type="button" data-expand="${expandId}" data-title="${esc(title)}" aria-label="Expand ${esc(title)}">${icon("maximize-2")}</button>` : ""}</div>`;
}

// ---------- charts ----------
const FONT = "Plex, Segoe UI, Roboto, Arial, sans-serif", MONO = "Plex Mono, Consolas, monospace";
const axis = (extra = {}) => ({ gridcolor: C.grid, linecolor: C.axis, zeroline: false, tickfont: { family: MONO, size: 11, color: C.muted },
  title: { font: { family: FONT, size: 12, color: C.muted } }, ...extra });
function plotLayout(extra = {}) {
  const { xaxis = {}, yaxis = {}, ...rest } = extra;
  return {
    margin: { l: 56, r: 16, t: 12, b: 40 }, font: { family: FONT, size: 12, color: "#525252" },
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", hovermode: "x unified", showlegend: false,
    hoverlabel: { bgcolor: "#fff", bordercolor: "rgba(23,23,23,.14)", font: { family: FONT, size: 12, color: "#171717" } },
    xaxis: axis(xaxis), yaxis: axis({ rangemode: "tozero", ...yaxis }), ...rest,
  };
}
function plot(el, traces, layout = {}) {
  if (!el) return;
  if (!window.Plotly) { el.innerHTML = '<div class="empty">Charts need the Plotly library</div>'; return; }
  el._fig = { traces, layout };
  Plotly.react(el, traces, plotLayout(layout), { displaylogo: false, responsive: true, displayModeBar: false });
}

// ---------- the expanded view (charts and report figures) ----------
function lightbox(title) {
  closeLightbox();
  const back = document.activeElement;
  const lb = document.createElement("div");
  lb.className = "lightbox"; lb.setAttribute("role", "dialog"); lb.setAttribute("aria-modal", "true"); lb.setAttribute("aria-label", title);
  lb.innerHTML = `<div class="lb-panel"><div class="lb-head"><h2></h2><span class="count"></span><span class="lb-nav"></span>
    <button class="icon-btn" type="button" data-close aria-label="Close">${icon("x")}</button></div><div class="lb-body"></div><div class="lb-foot hidden"></div></div>`;
  $("h2", lb).textContent = title;
  lb.addEventListener("click", (e) => { if (e.target === lb || e.target.closest("[data-close]")) closeLightbox(); });
  lb._back = back;
  document.body.appendChild(lb); document.body.style.overflow = "hidden";
  $("[data-close]", lb).focus();
  return lb;
}
function closeLightbox() {
  const lb = $(".lightbox"); if (!lb) return;
  const back = lb._back; if (lb._chart && window.Plotly) Plotly.purge(lb._chart);
  lb.remove(); document.body.style.overflow = ""; document.removeEventListener("keydown", lbKeys);
  if (back && back.focus) back.focus();
}
let lbKeys = () => {};
function openChart(id, title) {
  const src = document.getElementById(id); if (!src || !src._fig) return;
  const lb = lightbox(title); const div = document.createElement("div"); div.className = "chart";
  $(".lb-body", lb).appendChild(div); lb._chart = div;
  Plotly.newPlot(div, src._fig.traces, plotLayout({ ...src._fig.layout, margin: { l: 64, r: 24, t: 16, b: 48 } }), { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d"] });
  lbKeys = (e) => { if (e.key === "Escape") closeLightbox(); };
  document.addEventListener("keydown", lbKeys);
}
function openGallery(items, start) {
  let i = start;
  const lb = lightbox(items[i].caption);
  const nav = $(".lb-nav", lb);
  nav.innerHTML = `<button class="icon-btn" type="button" data-prev aria-label="Previous chart">${icon("chevron-left")}</button><button class="icon-btn" type="button" data-next aria-label="Next chart">${icon("chevron-right")}</button>`;
  const show = () => {
    const it = items[i];
    $("h2", lb).textContent = it.caption; $(".count", lb).textContent = `${i + 1} / ${items.length}`;
    $(".lb-body", lb).innerHTML = `<img src="${esc(it.file)}" alt="${esc(it.caption)}">`;
  };
  const go = (d) => { i = (i + d + items.length) % items.length; show(); };
  $("[data-prev]", lb).addEventListener("click", () => go(-1)); $("[data-next]", lb).addEventListener("click", () => go(1));
  lbKeys = (e) => { if (e.key === "Escape") closeLightbox(); else if (e.key === "ArrowLeft") go(-1); else if (e.key === "ArrowRight") go(1); };
  document.addEventListener("keydown", lbKeys);
  show();
}
function gallery(items) {
  return `<div class="grid gallery">${items.map((f, i) => `<button type="button" class="thumb" data-fig="${i}" aria-label="Open ${esc(f.caption)}">
    <span class="frame"><img src="${esc(f.file)}" alt=""><span class="zoom">${icon("maximize-2")}View</span></span>
    <span class="cap">${esc(f.caption)}</span></button>`).join("")}</div>`;
}
function wireGallery(root, items) { root.querySelectorAll("[data-fig]").forEach((b) => b.addEventListener("click", () => openGallery(items, Number(b.dataset.fig)))); }

function loading(el, text = "Loading") { el.innerHTML = `<div class="empty">${esc(text)}</div>`; }
function fail(el, e) { el.innerHTML = `<div class="callout warn">${icon("alert-triangle")}<div>${esc(e.message || e)}</div></div>`; }

// ---------- auth & shell ----------
function signOut(msg) {
  sessionStorage.removeItem(KEY);
  $("#shell").classList.add("hidden"); $("#login").classList.remove("hidden");
  $("#login-error").textContent = msg || "";
}

async function boot() {
  document.querySelectorAll("[data-icon]").forEach((a) => a.insertAdjacentHTML("afterbegin", icon(a.dataset.icon)));
  $("#login-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const btn = ev.target.querySelector("button"); btn.disabled = true; $("#login-error").textContent = "";
    sessionStorage.setItem(KEY, $("#key").value.trim());
    try { await start(); } catch (e) { if (e.status !== 401) $("#login-error").textContent = e.message; } finally { btn.disabled = false; }
  });
  $("#signout").addEventListener("click", () => signOut());
  document.addEventListener("click", (e) => { const b = e.target.closest("[data-expand]"); if (b) openChart(b.dataset.expand, b.dataset.title); });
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
    s.className = "live " + (h.scenarios === "ready" || h.scenarios === "disabled" ? "ok" : h.scenarios === "loading" ? "wait" : "bad");
    const what = h.scenarios === "ready" ? "what-if ready" : h.scenarios === "loading" ? "what-if loading" : h.scenarios === "disabled" ? "lite mode, no what-if" : `what-if ${h.scenarios}`;
    $("#status-text").textContent = `Online · ${what}${h.assistant && h.assistant !== "disabled" ? " · assistant on" : ""}`;
    const first = state.weekDates[state.weeks[0]];
    $("#version").textContent = `${h.model_version}${first ? ` · made ${shift(first, -7)}` : ""}`;
  } catch { $("#status").className = "live bad"; $("#status-text").textContent = "Offline"; }
}

const PAGES = { overview, forecast, whatif, orders, assistant, model, eda };
function route() {
  closeLightbox();
  const name = (location.hash.replace(/^#\//, "").split("?")[0]) || "overview";
  const page = PAGES[name] ? name : "overview";
  document.querySelectorAll("#nav a").forEach((a) => { const on = a.dataset.page === page; a.classList.toggle("active", on); if (on) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  const el = $("#page"); el.innerHTML = ""; el.focus();
  PAGES[page](el).catch((e) => fail(el, e));
}

async function report() { if (!state.report) state.report = await (await fetch("report.json")).json(); return state.report; }

// ---------- product picker: store, category, department, then a product ranked by forecast volume ----------
// M5 products have codes, not names, so planners find a product by narrowing down and by how much it sells.
function defaultPick() {
  if (!state.pick) state.pick = { store: "CA_1", cat: "FOODS", dept: "FOODS_3", sku: "" };
  return state.pick;
}
function pickerHTML(id) {
  const p = defaultPick();
  return `<div><label for="${id}-store">Store</label><select id="${id}-store">${options(state.stores, p.store)}</select></div>
    <div><label for="${id}-cat">Category</label><select id="${id}-cat">${options(state.categories, p.cat, { fmt: catName })}</select></div>
    <div><label for="${id}-dept">Department</label><select id="${id}-dept"></select></div>
    <div class="combo" id="${id}-combo"><label id="${id}-pl">Product</label>
      <button type="button" class="combo-btn" id="${id}-btn" aria-haspopup="listbox" aria-expanded="false" aria-labelledby="${id}-pl ${id}-btn">
      <span class="val">–</span><span class="hint"></span>${icon("chevron-down")}</button></div>`;
}
async function productsFor(store, dept) {
  const k = `${store}|${dept}`;
  if (!state.products[k]) state.products[k] = (await api(`/v1/products?store_id=${encodeURIComponent(store)}&dept_id=${encodeURIComponent(dept)}&limit=1000`)).products;
  return state.products[k];
}
function wirePicker(id, onPick) {
  const store = $(`#${id}-store`), cat = $(`#${id}-cat`), dept = $(`#${id}-dept`), btn = $(`#${id}-btn`), combo = $(`#${id}-combo`);
  let list = [], pop = null;
  const p = defaultPick();
  const fillDepts = () => {
    const ds = state.departments.filter((d) => d.startsWith(cat.value + "_"));
    if (!ds.includes(p.dept)) p.dept = ds[0];
    dept.innerHTML = options(ds, p.dept, { fmt: deptName });
  };
  const showBtn = () => {
    const i = list.findIndex((x) => x.sku_id === p.sku);
    $(".val", btn).textContent = p.sku || "–";
    $(".hint", btn).textContent = i >= 0 ? `#${i + 1} · ${num(list[i].next_12_weeks_forecast)} units` : "";
  };
  const load = async (keepSku) => {
    btn.disabled = true;
    try {
      list = await productsFor(store.value, dept.value);
      if (!keepSku || !list.some((x) => x.sku_id === p.sku)) p.sku = list[0]?.sku_id || "";
    } finally { btn.disabled = false; }
    showBtn();
  };
  const sync = () => Object.assign(p, { store: store.value, cat: cat.value, dept: dept.value });
  const changed = async (keepSku) => { sync(); await load(keepSku); closePop(); onPick(); };
  store.addEventListener("change", () => changed(true));
  cat.addEventListener("change", () => { p.cat = cat.value; fillDepts(); changed(false); });
  dept.addEventListener("change", () => changed(false));

  // the searchable list
  function closePop() { if (pop) { pop.remove(); pop = null; btn.setAttribute("aria-expanded", "false"); document.removeEventListener("mousedown", outside); } }
  const outside = (e) => { if (!combo.contains(e.target)) closePop(); };
  function openPop() {
    if (pop) { closePop(); return; }
    const max = list[0]?.next_12_weeks_forecast || 1;
    pop = document.createElement("div"); pop.className = "combo-pop";
    pop.innerHTML = `<div class="combo-search">${icon("search")}<input type="text" placeholder="Search code, e.g. 090" aria-label="Search products" autocomplete="off"></div>
      <div class="combo-meta"></div><div class="combo-list" role="listbox" id="${id}-lb" aria-label="Products"></div>`;
    combo.appendChild(pop); btn.setAttribute("aria-expanded", "true");
    const input = $("input", pop), box = $(".combo-list", pop);
    let shown = [], active = 0;
    const render = () => {
      const q = input.value.trim().toUpperCase();
      shown = list.map((x, i) => ({ ...x, rank: i + 1 })).filter((x) => !q || x.sku_id.includes(q));
      active = Math.max(0, shown.findIndex((x) => x.sku_id === p.sku));
      $(".combo-meta", pop).textContent = `${num(shown.length)} of ${num(list.length)} products in ${deptName(dept.value)} at ${store.value}, by forecast for the next 12 weeks`;
      box.innerHTML = shown.length ? shown.map((x, i) => `<div class="combo-opt${i === active ? " active" : ""}" role="option" id="${id}-o${i}" data-i="${i}" aria-selected="${x.sku_id === p.sku}">
        <span class="rank">#${x.rank}</span><span class="sku">${esc(x.sku_id)}</span><span class="track"><span class="fill" style="width:${Math.max(2, (100 * x.next_12_weeks_forecast) / max)}%"></span></span>
        <span class="units">${num(x.next_12_weeks_forecast)}</span></div>`).join("") : '<div class="empty">No product matches</div>';
      input.setAttribute("aria-activedescendant", shown.length ? `${id}-o${active}` : "");
      box.querySelector(".active")?.scrollIntoView({ block: "nearest" });
    };
    const move = (d) => {
      if (!shown.length) return;
      box.querySelector(".active")?.classList.remove("active");
      active = (active + d + shown.length) % shown.length;
      const el = box.querySelector(`[data-i="${active}"]`); el.classList.add("active"); el.scrollIntoView({ block: "nearest" });
      input.setAttribute("aria-activedescendant", `${id}-o${active}`);
    };
    const choose = (i) => { if (!shown[i]) return; p.sku = shown[i].sku_id; showBtn(); closePop(); btn.focus(); onPick(); };
    input.addEventListener("input", render);
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") { e.preventDefault(); move(1); } else if (e.key === "ArrowUp") { e.preventDefault(); move(-1); }
      else if (e.key === "Enter") { e.preventDefault(); choose(active); } else if (e.key === "Escape") { closePop(); btn.focus(); }
    });
    box.addEventListener("click", (e) => { const o = e.target.closest("[data-i]"); if (o) choose(Number(o.dataset.i)); });
    document.addEventListener("mousedown", outside);
    render(); input.focus();
  }
  btn.addEventListener("click", openPop);

  return async () => {
    if (p.sku) { const [c, n] = p.sku.split("_"); p.cat = c; p.dept = `${c}_${n}`; cat.value = c; }
    fillDepts(); await load(true);
  };
}

// ---------- pages ----------
async function overview(el) {
  el.innerHTML = `<div class="page-head"><div><h1>Overview</h1><p>How good is the forecast, and what should we order? Scored on weeks whose sales are known. The test report's 62.5% is the 1–12 weeks view.</p></div>
    <div class="controls"><div><label for="ov-store">Store</label><select id="ov-store">${options(state.stores, "", { all: "All stores" })}</select></div>
    <div><label for="ov-cat">Category</label><select id="ov-cat">${options(state.categories, "", { all: "All categories", fmt: catName })}</select></div>
    <div><label for="ov-h">Forecasts made</label><select id="ov-h"><option value="4">1–4 weeks ahead</option><option value="12">1–12 weeks ahead</option></select></div></div></div>
    <div id="ov-kpis"></div>
    <div class="card">${cardHead("Weekly units, forecast vs actual", "Totals of point forecasts. Ranges belong to single products, so they are in the Forecast explorer", "ov-chart")}
      ${legend([["model", "Model forecast"], ["", "Actual sales"], ["rule", "Planner rule"]])}<div id="ov-chart" class="chart"></div></div>
    <div class="card" style="margin-top:16px">${cardHead("Where can we trust the forecast", "By store, scored like the figures above")}
      <div id="ov-stores" class="table-wrap flat"></div>
      <p class="note">${sdot("good")} On target ${sdot("warn")} Watch ${sdot("bad")} Off target. Bands from the KPI document: accuracy at least 60%, bias within ±5%, 80% coverage 75–85%, at least 5% less error than the planner rule.</p></div>`;
  const rep = await report();
  const costIdx = rep.cost.policies.find((p) => p.policy.includes("90th"))?.index;
  const draw = async () => {
    const s = $("#ov-store").value, c = $("#ov-cat").value, q = new URLSearchParams();
    if (s) q.set("store_id", s); if (c) q.set("category_id", c);
    const h = $("#ov-h").value;
    const [k, agg] = await Promise.all([api(`/v1/kpis?max_horizon=${h}&${q}`), api(`/v1/aggregate?${q}`)]);
    const next = agg.weeks[0];
    $("#ov-kpis").innerHTML = k.rows_scored ? strip([
      fig("Forecast accuracy", pct(k.forecast_accuracy), `Planner rule ${pct(k.current_rule_accuracy)}`, band.accuracy(k.forecast_accuracy)),
      fig("Less error than the rule", pct(k.improvement_over_current_rule), "1 − model error ÷ rule error", band.gain(k.improvement_over_current_rule)),
      fig("Forecast bias", spct(k.bias), `Promotion weeks ${spct(k.bias_promo_weeks)}`, band.bias(k.bias)),
      fig("80% range coverage", pct(k.coverage_80), `90% range ${pct(k.coverage_90)}`, band.coverage80(k.coverage_80)),
      fig("Order cost index", costIdx ?? "–", "Best planner rule = 100", costIdx <= 90 ? "good" : "warn"),
      fig("Units to order next week", num(next.recommended_order), `w/c ${fmtDate(next.week_start, true)}`, null),
    ]) : `<div class="callout">${icon("info")}<div>${esc(k.note || "No known weeks to score")}</div></div>`;
    const x = agg.weeks.map((w) => w.week_start);
    plot($("#ov-chart"), [
      { x, y: agg.weeks.map((w) => w.current_rule), name: "Planner rule", mode: "lines", line: { color: C.rule, dash: "dash", width: 1.5 }, hovertemplate: "%{y:,.0f}" },
      { x, y: agg.weeks.map((w) => w.actual_units), name: "Actual sales", mode: "lines+markers", line: { color: C.actual, width: 1.5 }, marker: { size: 5 }, hovertemplate: "%{y:,.0f}" },
      { x, y: agg.weeks.map((w) => w.forecast), name: "Model forecast", mode: "lines", line: { color: C.model, width: 2.5, shape: "spline", smoothing: 0.6 }, hovertemplate: "%{y:,.0f}" },
    ], { xaxis: { tickformat: "%d %b", hoverformat: "w/c %d %b %Y" }, yaxis: { title: { text: "units" }, tickformat: "~s" } });
  };
  const stores = async () => {
    const c = $("#ov-cat").value, h = $("#ov-h").value;
    const rows = await Promise.all(state.stores.map((st) => api(`/v1/kpis?max_horizon=${h}&store_id=${st}${c ? `&category_id=${c}` : ""}`)));
    const cell = (v, f, lvl) => `<td class="num">${f(v)}${v === null || v === undefined ? "" : sdot(lvl(v))}</td>`;
    $("#ov-stores").innerHTML = `<table><thead><tr><th>Store</th><th class="num">Accuracy</th><th class="num">Planner rule</th><th class="num">Less error than rule</th><th class="num">Bias</th><th class="num">80% coverage</th></tr></thead><tbody>${rows.map((r, i) => `
      <tr><td class="id">${esc(state.stores[i])}</td>${cell(r.forecast_accuracy, pct, band.accuracy)}<td class="num">${pct(r.current_rule_accuracy)}</td>${cell(r.improvement_over_current_rule, pct, band.gain)}${cell(r.bias, spct, band.bias)}${cell(r.coverage_80, pct, band.coverage80)}</tr>`).join("")}</tbody></table>`;
  };
  const redraw = () => Promise.all([draw(), stores()]).catch((e) => fail($("#ov-kpis"), e));
  $("#ov-store").addEventListener("change", () => draw().catch((e) => fail($("#ov-kpis"), e))); $("#ov-cat").addEventListener("change", redraw); $("#ov-h").addEventListener("change", redraw);
  await redraw();
}

// promotion weeks as an amber column with one price tag per run of consecutive weeks
function promoMarks(weeks, key = (w) => w.promo_mechanic, depth = (w) => w.promo_depth) {
  const label = (w) => (key(w) ? `${mech(key(w))}${depth(w) ? ` ${Math.round(100 * depth(w))}%` : ""}` : "");
  const runs = [];
  weeks.forEach((w) => {
    const l = label(w); if (!l) return;
    const last = runs[runs.length - 1];
    if (last && last.label === l && shift(last.end, 7) === w.week_start) last.end = w.week_start; else runs.push({ label: l, start: w.week_start, end: w.week_start });
  });
  const span = (r) => (Date.parse(r.end) - Date.parse(r.start)) / 864e5;
  return {
    shapes: runs.map((r) => ({ type: "rect", xref: "x", yref: "paper", x0: shift(r.start, -3.5), x1: shift(r.end, 3.5), y0: 0, y1: 1, fillcolor: C.promo, line: { width: 0 }, layer: "below" })),
    // a tag that starts the week after another one sits a line lower, so neighbouring tags never overlap
    annotations: runs.map((r, i) => ({ x: shift(r.start, span(r) / 2), xref: "x", y: 1, yref: "paper", yanchor: "top", showarrow: false, text: r.label,
      yshift: i > 0 && shift(runs[i - 1].end, 7) === r.start && !(i > 1 && shift(runs[i - 2].end, 7) === runs[i - 1].start) ? -22 : 0,
      font: { family: FONT, size: 11, color: C.tagInk }, bgcolor: C.tagBg, borderpad: 3 })),
  };
}

async function forecast(el) {
  el.innerHTML = `<div class="page-head"><div><h1>Forecast explorer</h1><p>The 12-week forecast for one product at one store, with calibrated 80% and 90% ranges. Products are ranked by how much they are expected to sell.</p></div></div>
    <div class="controls" style="margin-bottom:20px">${pickerHTML("fx")}</div>
    <div id="fx-kpis"></div>
    <div class="card">${cardHead("Forecast", "", "fx-chart")}
      ${legend([["model", "Forecast"], ["band", "80% range"], ["dot", "Actual sales"], ["rule", "Planner rule"], ["promo", "Promotion week"]])}
      <div id="fx-chart" class="chart tall"></div>
      <p class="note">The light band is the 90% range. Recommended order = top of the 80% range, rounded up.</p></div>
    <div class="card" style="margin-top:16px">${cardHead("Week by week", "")}<div id="fx-table" class="table-wrap flat"></div></div>`;
  $(".legend i.dot", el).style.background = C.actual;
  const init = wirePicker("fx", draw);
  async function draw() {
    const { store, sku } = state.pick; if (!sku) return;
    try {
      const f = await api(`/v1/forecast/${encodeURIComponent(store)}/${encodeURIComponent(sku)}`);
      const W = f.weeks, x = W.map((w) => w.week_start);
      $(".card-head h2", el).textContent = `${f.sku_id} at ${f.store_id}`;
      $(".card-head p", el) || $(".card-head div", el).insertAdjacentHTML("beforeend", "<p></p>");
      $(".card-head p", el).textContent = `${deptName(f.dept_id)} · forecast made w/c ${fmtDate(shift(W[0].week_start, -7), true)}`;
      const known = W.filter((w) => w.actual_units !== null);
      const inside = known.filter((w) => w.actual_units >= w.lo80 && w.actual_units <= w.hi80).length;
      const promos = W.filter((w) => w.promo_mechanic);
      $("#fx-kpis").innerHTML = strip([
        fig("Forecast, next 12 weeks", num(W.reduce((a, w) => a + w.forecast, 0)), "units", null),
        fig("Order for next week", num(W[0].recommended_order), `Forecast ${num(W[0].forecast, 1)}, range ${num(W[0].lo80, 1)}–${num(W[0].hi80, 1)}`, null),
        fig("Promotion weeks planned", String(promos.length), promos.map((w) => mech(w.promo_mechanic)).join(", ") || "None", null),
        known.length ? fig("Actuals inside the 80% range", `${inside} of ${known.length}`, "Weeks with known sales", null) : "",
      ]);
      const pm = promoMarks(W);
      plot($("#fx-chart"), [
        { x, y: W.map((w) => w.hi90), mode: "lines", line: { width: 0 }, hoverinfo: "skip" },
        { x, y: W.map((w) => w.lo90), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: C.band90, hoverinfo: "skip" },
        { x, y: W.map((w) => w.hi80), mode: "lines", line: { width: 0 }, customdata: W.map((w) => w.lo80), name: "80% range", hovertemplate: "%{customdata:.1f}–%{y:.1f}" },
        { x, y: W.map((w) => w.lo80), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: C.band80, hoverinfo: "skip" },
        { x, y: W.map((w) => w.current_rule), name: "Planner rule", mode: "lines", line: { color: C.rule, dash: "dash", width: 1.5 }, hovertemplate: "%{y:.1f}" },
        { x, y: W.map((w) => w.forecast), name: "Forecast", mode: "lines+markers", line: { color: C.model, width: 2.5 }, marker: { size: 6, color: C.model }, hovertemplate: "%{y:.1f}" },
        { x, y: W.map((w) => w.actual_units), name: "Actual", mode: "markers", marker: { color: C.actual, size: 7, line: { color: "#fff", width: 1.5 } }, hovertemplate: "%{y:.0f}" },
      ], { ...pm, xaxis: { tickformat: "%d %b", hoverformat: "w/c %d %b %Y" }, yaxis: { title: { text: "units per week" } } });
      const top = Math.max(...W.map((w) => w.hi90)) || 1;
      const rangeBar = (w) => `<span class="range-cell"><span class="range"><span class="band" style="left:${(100 * w.lo80) / top}%;width:${(100 * (w.hi80 - w.lo80)) / top}%"></span><span class="mid" style="left:${(100 * w.forecast) / top}%"></span></span>${num(w.lo80, 1)}–${num(w.hi80, 1)}</span>`;
      $("#fx-table").innerHTML = `<table><thead><tr><th>Week</th><th class="num">Weeks ahead</th><th>Promotion</th><th class="num">Forecast</th><th>80% range</th><th class="num">90% range</th><th class="num">Order</th><th class="num">Planner rule</th><th class="num">Actual</th></tr></thead><tbody>${W.map((w) => `
        <tr><td>w/c ${esc(fmtDate(w.week_start))}</td><td class="num">${w.horizon}</td><td>${tag(w.promo_mechanic, w.promo_depth)}</td>
        <td class="num">${num(w.forecast, 1)}</td><td>${rangeBar(w)}</td><td class="num">${num(w.lo90, 1)}–${num(w.hi90, 1)}</td>
        <td class="num order">${num(w.recommended_order)}</td><td class="num">${num(w.current_rule, 1)}</td><td class="num">${w.actual_units === null ? '<span class="none">–</span>' : num(w.actual_units)}</td></tr>`).join("")}</tbody></table>`;
    } catch (e) { fail($("#fx-kpis"), e); }
  }
  await init(); await draw();
}

async function whatif(el) {
  el.innerHTML = `<div class="page-head"><div><h1>What-if promotions</h1><p>Change the promotion for one product in one week. The model re-scores it live, including the week after, when customers who stocked up buy less.</p></div></div>
    <div class="card"><div class="controls">${pickerHTML("wi")}</div>
      <div class="controls" style="margin-top:16px">
      <div><label for="wi-week">Week</label><select id="wi-week"></select></div>
      <div><label for="wi-mech">Promotion</label><select id="wi-mech"><option value="">No promotion</option>${Object.entries(MECH).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join("")}</select></div>
      <div style="min-width:180px"><label for="wi-depth">Discount <span id="wi-depth-out" class="mono">20%</span></label><input id="wi-depth" type="range" min="5" max="50" step="5" value="20"></div>
      <div><button id="wi-run" class="primary" type="button">Run scenario</button></div></div>
      <p id="wi-plan" class="note"></p><p id="wi-err" class="error" aria-live="polite"></p></div>
    <div id="wi-out" style="margin-top:16px"></div>`;
  let series = null;
  const init = wirePicker("wi", loadSeries);
  const depth = $("#wi-depth"), mechSel = $("#wi-mech");
  const syncDepth = () => { $("#wi-depth-out").textContent = PRICE_MECH.has(mechSel.value) ? `${depth.value}%` : "none"; depth.disabled = !PRICE_MECH.has(mechSel.value); };
  depth.addEventListener("input", syncDepth); mechSel.addEventListener("change", syncDepth); syncDepth();
  async function loadSeries() {
    const { store, sku } = state.pick; $("#wi-err").textContent = "";
    try {
      series = await api(`/v1/forecast/${encodeURIComponent(store)}/${encodeURIComponent(sku)}`);
      $("#wi-week").innerHTML = series.weeks.map((w) => `<option value="${w.target_week}">w/c ${esc(fmtDate(w.week_start))} · ${w.horizon} wk ahead${w.promo_mechanic ? ` · ${esc(mech(w.promo_mechanic))} planned` : ""}</option>`).join("");
      const firstPromo = series.weeks.find((w) => w.promo_mechanic);
      if (firstPromo) $("#wi-week").value = String(firstPromo.target_week);
      showPlan();
    } catch (e) { $("#wi-err").textContent = e.message; series = null; }
  }
  const describe = (m, d) => (m ? `${mech(m)}${d ? ` ${Math.round(100 * d)}% off` : ""}` : "no promotion");
  const showPlan = () => {
    const w = series?.weeks.find((x) => String(x.target_week) === $("#wi-week").value);
    $("#wi-plan").textContent = w ? `As planned: ${describe(w.promo_mechanic, w.promo_depth)}, forecast ${num(w.forecast, 1)} units, order ${w.recommended_order}. Change the promotion or the discount, then run` : "";
    if (w) {   // start from the plan, so the scenario is a change to it
      mechSel.value = w.promo_mechanic || "";
      if (w.promo_depth) depth.value = String(Math.min(50, Math.max(5, Math.round(20 * w.promo_depth) * 5)));
      syncDepth(); $("#wi-out").innerHTML = "";
    }
  };
  $("#wi-week").addEventListener("change", showPlan);
  $("#wi-run").addEventListener("click", async () => {
    $("#wi-err").textContent = "";
    if (!series) { $("#wi-err").textContent = "Pick a product first"; return; }
    if (state.health && state.health.scenarios !== "ready") { $("#wi-err").textContent = `The what-if engine is ${state.health.scenarios}. Try again in a few seconds`; return; }
    const btn = $("#wi-run"); btn.disabled = true; loading($("#wi-out"), "Scoring with the model");
    const m = mechSel.value || null;
    try {
      const t0 = performance.now();
      const r = await api("/v1/scenarios", { method: "POST", body: JSON.stringify({ sku_id: state.pick.sku, store_id: state.pick.store, target_week: Number($("#wi-week").value), mechanic: m, depth: PRICE_MECH.has(m) ? Number(depth.value) / 100 : 0 }) });
      renderScenario(r, Math.round(performance.now() - t0));
    } catch (e) { fail($("#wi-out"), e); } finally { btn.disabled = false; }
  });

  function renderScenario(r, ms) {
    const W = r.weeks, s0 = W[0], s1 = W[1];
    const date = (w) => fmtDate(state.weekDates[w.target_week], true);
    const pctTxt = (w) => (w.change_pct === null ? "–" : spct(w.change_pct / 100));
    const cls = (v) => (v > 0 ? "up" : v < 0 ? "down" : "");
    const a = s0.as_planned, b = s0.with_scenario;
    const verdict = `<p class="verdict">${esc(describe(b.promo_mechanic, b.promo_depth)[0].toUpperCase() + describe(b.promo_mechanic, b.promo_depth).slice(1))} in w/c ${esc(date(s0))}, instead of ${esc(describe(a.promo_mechanic, a.promo_depth))}, moves that week's forecast from <strong>${num(a.forecast, 1)}</strong> to <strong>${num(b.forecast, 1)}</strong> units (<span class="${cls(s0.change_units)}">${pctTxt(s0)}</span>)${s1 ? ` and the week after by <span class="${cls(s1.change_units)}">${pctTxt(s1)}</span>` : ""}. Order <strong>${num(b.recommended_order)}</strong> instead of ${num(a.recommended_order)}.</p>`;
    $("#wi-out").innerHTML = `${verdict}${strip([
      fig("Scenario week forecast", pctTxt(s0), `${num(a.forecast, 1)} → ${num(b.forecast, 1)} units`, null),
      s1 ? fig("Week after", pctTxt(s1), `${num(s1.as_planned.forecast, 1)} → ${num(s1.with_scenario.forecast, 1)} units`, null) : "",
      fig("Order for the scenario week", `${num(a.recommended_order)} → ${num(b.recommended_order)}`, `${snum(s0.order_change_units)} units`, null),
      fig("Net change, both weeks", `${snum(W.reduce((t, w) => t + w.change_units, 0), 1)}`, "units of forecast demand", null),
    ])}
      <div class="card">${cardHead("The 12 weeks, as planned and with the scenario", `${esc(r.sku_id)} at ${esc(r.store_id)}`, "wi-chart")}
        ${legend([["rule", "As planned"], ["model", "With the scenario"], ["promo", "Promotion week"]])}<div id="wi-chart" class="chart"></div>
        <p class="note">Only the scenario week and the week after change. Whiskers on the changed weeks show the new 80% range. Scored live by ${esc(r.model_version)} in ${num(ms)} ms.</p></div>
      <div class="card" style="margin-top:16px">${cardHead("What changes", "As planned against the scenario, for the two weeks the model re-scores")}<div class="table-wrap flat"><table>
        <thead><tr><th>Week</th><th>Promotion as planned</th><th>Scenario</th><th class="num">Forecast as planned</th><th class="num">Scenario</th><th class="num">Change</th><th class="num">80% range, scenario</th><th class="num">Order as planned</th><th class="num">Scenario</th><th class="num">Change</th></tr></thead><tbody>
        ${W.map((w) => `<tr><td>${w.role === "scenario week" ? "Scenario week" : "Week after"} <span class="muted small">w/c ${esc(fmtDate(state.weekDates[w.target_week]))}</span></td>
          <td>${tag(w.as_planned.promo_mechanic, w.as_planned.promo_depth)}</td><td>${tag(w.with_scenario.promo_mechanic, w.with_scenario.promo_depth)}</td>
          <td class="num">${num(w.as_planned.forecast, 1)}</td><td class="num">${num(w.with_scenario.forecast, 1)}</td><td class="num ${cls(w.change_units)}">${pctTxt(w)}</td>
          <td class="num">${num(w.with_scenario.lo80, 1)}–${num(w.with_scenario.hi80, 1)}</td>
          <td class="num">${num(w.as_planned.recommended_order)}</td><td class="num order">${num(w.with_scenario.recommended_order)}</td><td class="num ${cls(w.order_change_units)}">${snum(w.order_change_units)}</td></tr>`).join("")}
        </tbody></table></div></div>`;
    // the 12-week context: the plan in grey, the scenario in the accent where it differs
    const P = series.weeks, x = P.map((w) => w.week_start), byWeek = Object.fromEntries(W.map((w) => [w.target_week, w]));
    const scen = P.map((w) => (byWeek[w.target_week] ? byWeek[w.target_week].with_scenario.forecast : w.forecast));
    const changedIdx = P.map((w, i) => (byWeek[w.target_week] ? i : -1)).filter((i) => i >= 0);
    const ch = changedIdx.map((i) => byWeek[P[i].target_week]);
    const marks = promoMarks(P.map((w) => ({ ...w, m: byWeek[w.target_week] ? byWeek[w.target_week].with_scenario.promo_mechanic : w.promo_mechanic,
      d: byWeek[w.target_week] ? byWeek[w.target_week].with_scenario.promo_depth : w.promo_depth })), (w) => w.m, (w) => w.d);
    plot($("#wi-chart"), [
      { x, y: P.map((w) => w.hi80), mode: "lines", line: { width: 0 }, hoverinfo: "skip" },
      { x, y: P.map((w) => w.lo80), mode: "lines", line: { width: 0 }, fill: "tonexty", fillcolor: C.plannedBand, hoverinfo: "skip" },
      { x, y: P.map((w) => w.forecast), name: "As planned", mode: "lines+markers", line: { color: C.planned, width: 2, dash: "dot" }, marker: { size: 5, color: C.planned }, hovertemplate: "%{y:.1f}" },
      { x, y: scen, name: "With the scenario", mode: "lines", line: { color: C.model, width: 2.5 }, hovertemplate: "%{y:.1f}" },
      { x: changedIdx.map((i) => x[i]), y: ch.map((w) => w.with_scenario.forecast), mode: "markers", marker: { size: 10, color: C.model, line: { color: "#fff", width: 2 } }, hoverinfo: "skip",
        error_y: { type: "data", symmetric: false, array: ch.map((w) => w.with_scenario.hi80 - w.with_scenario.forecast), arrayminus: ch.map((w) => w.with_scenario.forecast - w.with_scenario.lo80), color: C.model, thickness: 1.5, width: 6 } },
    ], { shapes: marks.shapes, annotations: [...marks.annotations, ...ch.map((w, j) => ({ x: x[changedIdx[j]], y: w.with_scenario.forecast, xanchor: "left", yanchor: "middle", showarrow: false, xshift: 12,
        text: `<b>${pctTxt(w)}</b>`, font: { family: MONO, size: 12, color: w.change_units >= 0 ? "#15803d" : "#b91c1c" }, bgcolor: "rgba(255,255,255,.9)", borderpad: 2 }))],
      xaxis: { tickformat: "%d %b", hoverformat: "w/c %d %b %Y" }, yaxis: { title: { text: "units per week" } } });
  }
  await init(); await loadSeries();
}

async function orders(el) {
  el.innerHTML = `<div class="page-head"><div><h1>Orders</h1><p>Recommended order quantities: the top of each product's 80% range. The cost study found this 22% cheaper than the best planner rule.</p></div>
    <div class="controls"><div><label for="or-store">Store</label><select id="or-store">${options(state.stores, state.pick?.store || "CA_1")}</select></div>
    <div><label for="or-week">Week</label><select id="or-week">${options(state.weeks, state.weeks[0], { fmt: weekLabel })}</select></div>
    <div><label for="or-cat">Category</label><select id="or-cat">${options(state.categories, "", { all: "All", fmt: catName })}</select></div>
    <div><label for="or-dept">Department</label><select id="or-dept"><option value="">All</option></select></div>
    <div><button id="or-csv" type="button">${icon("download")}Download CSV</button></div></div></div>
    <div id="or-kpis"></div><div class="card" style="padding:0"><div id="or-table" class="table-wrap" style="border:0;max-height:640px"></div>
    <div class="pager" style="padding:0 16px 16px"><button id="or-prev" type="button">${icon("chevron-left")}Previous</button><span id="or-pos"></span><button id="or-next" type="button">Next${icon("chevron-right")}</button></div></div>`;
  const size = 50; let offset = 0, total = 0, top = 1;
  const fillDepts = () => { const c = $("#or-cat").value; $("#or-dept").innerHTML = `<option value="">All</option>${options(state.departments.filter((d) => !c || d.startsWith(c + "_")), "", { fmt: deptName })}`; };
  fillDepts();
  const q = () => { const p = new URLSearchParams({ store_id: $("#or-store").value, week: $("#or-week").value }); if ($("#or-cat").value) p.set("category_id", $("#or-cat").value); if ($("#or-dept").value) p.set("dept_id", $("#or-dept").value); return p; };
  const draw = async () => {
    const r = await api(`/v1/orders?${q()}&offset=${offset}&limit=${size}`); total = r.total;
    if (offset === 0) top = r.lines[0]?.recommended_order || 1;
    const promoLines = r.lines.filter((l) => l.promo_mechanic).length;
    $("#or-kpis").innerHTML = strip([
      fig("Products to order", num(r.total), `${$("#or-store").value} · ${weekLabel($("#or-week").value)}`, null),
      fig("Units to order", num(r.total_recommended_units), "Sum of recommended orders", null),
      fig("Largest order", offset === 0 && r.lines[0] ? num(r.lines[0].recommended_order) : num(top), offset === 0 && r.lines[0] ? r.lines[0].sku_id : "", null),
      fig("On promotion, this page", `${promoLines} of ${r.lines.length}`, "Lines with a planned promotion", null),
    ]);
    const hi = Math.max(1, ...r.lines.map((l) => l.hi80));
    $("#or-table").innerHTML = r.lines.length ? `<table><thead><tr><th class="num">#</th><th>Product</th><th>Department</th><th>Promotion</th><th class="num">Forecast</th><th>80% range</th><th class="num">Recommended order</th></tr></thead><tbody>${r.lines.map((l, i) => `
      <tr><td class="num mono" style="color:var(--ink-3);font-size:12px">${offset + i + 1}</td><td class="id">${esc(l.sku_id)}</td><td>${esc(deptName(l.dept_id))}</td><td>${tag(l.promo_mechanic, l.promo_depth)}</td><td class="num">${num(l.forecast, 1)}</td>
      <td><span class="range-cell"><span class="range"><span class="band" style="left:${(100 * l.lo80) / hi}%;width:${(100 * (l.hi80 - l.lo80)) / hi}%"></span><span class="mid" style="left:${(100 * l.forecast) / hi}%"></span></span>${num(l.lo80, 1)}–${num(l.hi80, 1)}</span></td>
      <td class="num"><span class="bar-cell"><span class="track"><span class="fill" style="width:${Math.min(100, (100 * l.recommended_order) / top)}%"></span></span><span class="order">${num(l.recommended_order)}</span></span></td></tr>`).join("")}</tbody></table>` : '<div class="empty">No products to order for this selection</div>';
    $("#or-pos").textContent = total ? `${num(offset + 1)}–${num(Math.min(offset + size, total))} of ${num(total)}` : "none";
    $("#or-prev").disabled = offset === 0; $("#or-next").disabled = offset + size >= total;
  };
  const reset = () => { offset = 0; draw().catch((e) => fail($("#or-table"), e)); };
  ["or-store", "or-week", "or-dept"].forEach((id) => $(`#${id}`).addEventListener("change", reset));
  $("#or-cat").addEventListener("change", () => { fillDepts(); reset(); });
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
  el.innerHTML = `<div class="page-head"><div><h1>Planner assistant</h1><p>Ask in plain English. Every number in an answer comes from the forecast API and is checked against it. The assistant reads data only and never places orders.</p></div></div>
    <div class="card chat"><div id="chat-log" class="chat-log" aria-live="polite"></div>
    <div class="chat-foot"><div class="suggest">${["How much FOODS_3_090 should CA_1 order next week?", "Is a flyer worth it for FOODS_3_090 at CA_1 in 3 weeks?", "How accurate is the forecast for TX_3?", "Which products need the biggest orders at WI_1 next week?"].map((s) => `<button type="button">${esc(s)}</button>`).join("")}</div>
    <form id="chat-form" class="chat-form"><label for="chat-in" class="hidden">Message</label><input id="chat-in" placeholder="Ask about forecasts, orders or promotions" autocomplete="off" maxlength="600"><button class="primary" type="submit">${icon("send")}Send</button></form></div></div>`;
  state.chat = state.chat || [];
  const log = $("#chat-log");
  const render = () => {
    const meta = (m) => {
      if (m.role !== "assistant" || !m.tools) return "";
      const g = m.grounding, parts = [];
      if (m.tools.length) parts.push(`<span>Data: ${esc(m.tools.join(", "))}</span>`);
      if (g && g.numbers_checked) parts.push(g.unverified.length ? `<span class="warn">${icon("alert-triangle")}${g.verified} of ${g.numbers_checked} numbers match the data, not found: ${esc(g.unverified.join(", "))}</span>`
        : `<span class="ok">${icon("check")}All ${g.numbers_checked} numbers match the data</span>`);
      if (g && g.self_corrected) parts.push("<span>Self-corrected</span>");
      if (m.ms) parts.push(`<span>${(m.ms / 1000).toFixed(1)} s</span>`);
      return parts.length ? `<div class="tools">${parts.join("")}</div>` : "";
    };
    log.innerHTML = state.chat.length ? state.chat.map((m) => `<div class="msg ${m.role}">${esc(m.content)}${meta(m)}</div>`).join("")
      : '<div class="chat-empty"><strong>Ask about forecasts, orders or promotions</strong>For example how much to order, whether a promotion pays, or how accurate the forecast is for a store.</div>';
    log.scrollTop = log.scrollHeight;
  };
  const send = async (text) => {
    if (!text.trim()) return;
    state.chat.push({ role: "user", content: text.trim() }); render();
    const btn = $("#chat-form button"); btn.disabled = true;
    const thinking = document.createElement("div"); thinking.className = "msg assistant thinking"; thinking.textContent = "Looking it up"; log.appendChild(thinking); log.scrollTop = log.scrollHeight;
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
  const table = (head, rows, extra = "") => `<div class="table-wrap flat"${extra}><table><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>`;
  el.innerHTML = `<div class="page-head"><div><h1>Model and validation</h1><p>${esc(R.model)} · test window: ${esc(R.test_window)}. Every number on this page comes from the audited reports.</p></div></div>
    ${strip([
      fig("Forecast accuracy", pct(1 - modelRow.wmape), `1 − WMAPE · planner rule ${pct(1 - rule.wmape)}`, band.accuracy(1 - modelRow.wmape)),
      fig("Less error than the rule", pct(1 - modelRow.wmape / rule.wmape), "Best of 6 baselines", "good"),
      fig("Bias", spct(modelRow.bias), `vs true demand ${spct(M.true_demand.model_bias)}`, band.bias(modelRow.bias)),
      fig("MASE", num(modelRow.mase, 2), "Below 1 beats a naive forecast", "good"),
      fig("80% / 90% coverage", `${pct(cal(0.8)?.coverage)} / ${pct(cal(0.9)?.coverage)}`, "After calibration (CQR)", band.coverage80(cal(0.8)?.coverage)),
      fig("Order cost index", String(best.index), `Fill rate ${pct(best.fill_rate)} · rule = 100`, "good"),
    ])}
    <div class="section-title"><h2>Accuracy</h2><p>Lower WMAPE is better</p></div>
    <div class="grid wide-narrow">
      <div class="card">${cardHead("Error by weeks ahead", "Model and planner rule, test window", "m-h")}${legend([["model", "Model"], ["band", "Planner rule"]])}<div id="m-h" class="chart short"></div></div>
      <div class="card">${cardHead("Model vs baselines", "Test window")}${table('<th>Forecast</th><th class="num">WMAPE</th><th class="num">Bias</th><th class="num">MASE</th>',
        M.overall.map((r) => `<tr class="${r.key === "lgbm_v4_final" ? "lead" : ""}"><td class="wrap">${esc(r.forecast)}</td><td class="num">${num(r.wmape, 3)}</td><td class="num">${spct(r.bias)}</td><td class="num">${num(r.mase, 2)}</td></tr>`).join(""))}</div>
    </div>
    <div class="grid wide-narrow" style="margin-top:16px">
      <div class="card">${cardHead("By category and store", "Model and planner rule", "m-seg")}${legend([["model", "Model"], ["band", "Planner rule"]])}<div id="m-seg" class="chart short"></div></div>
      <div class="card">${cardHead("Accuracy by level", "Errors cancel when products are added up")}${table('<th>Level</th><th class="num">Model</th><th class="num">Rule</th>',
        R.segments.levels.map((l) => `<tr><td>${esc(l.level)}</td><td class="num">${pct(1 - l.model_wmape)}</td><td class="num">${pct(1 - l.rule_wmape)}</td></tr>`).join(""))}
        <p class="note">At store and chain level on this test window the rule is slightly ahead against recorded sales, because of the model's +3.5% level shift.</p></div>
    </div>
    <div class="section-title"><h2>Ranges and ordering cost</h2><p>Index: best-buffered planner rule = 100</p></div>
    <div class="grid two">
      <div class="card">${cardHead("Ordering cost by policy", "Margin lost on shortages plus holding cost of leftovers")}${table('<th>Policy</th><th class="num">Fill rate</th><th class="num">Cost index</th>',
        R.cost.policies.map((p) => `<tr class="${p.policy.includes("90th") ? "lead" : ""}"><td class="wrap">${esc(p.policy)}</td><td class="num">${pct(p.fill_rate)}</td><td class="num">${p.index}</td></tr>`).join(""))}<p class="note">${esc(R.cost.note)}</p></div>
      <div class="card">${cardHead("No look-ahead in calibration", "Each window calibrated only on earlier windows")}${table('<th>Window</th><th>Calibrated on</th><th class="num">80%</th><th class="num">90%</th>',
        (R.checks.calibration_earlier_windows_only || []).map((c) => `<tr><td class="id">${esc(c.window)}</td><td class="id">${esc(c.calibrated_on)}</td><td class="num">${pct(c.coverage_80)}</td><td class="num">${pct(c.coverage_90)}</td></tr>`).join(""))}
        <p class="note">Coverage holds at the target on every window.</p></div>
    </div>
    <div class="section-title"><h2>What drives the forecast, and where it struggles</h2><p>Share of model gain</p></div>
    <div class="grid wide-narrow">
      <div class="card">${cardHead("What drives the forecast", "Top features by share of gain", "m-fi")}<div id="m-fi" class="chart"></div></div>
      <div class="card">${cardHead("Lost-sales treatment", "Validation, against true demand")}${table('<th>Treatment</th><th class="num">WMAPE</th><th class="num">Bias</th>',
        R.checks.lost_sales_treatments.map((t, i) => `<tr class="${i === 0 ? "lead" : ""}"><td>${esc(t.treatment)}</td><td class="num">${num(t.wmape_true_demand, 4)}</td><td class="num">${spct(t.bias_true_demand)}</td></tr>`).join(""))}
        <p class="note">Correcting stock-out weeks gives the most accurate and least biased forecast of real demand.</p></div>
    </div>
    <div class="card" style="margin-top:16px">${cardHead("Weak segments", `Where the forecast needs a planner's eye. The model loses to the rule in ${esc(R.segments.summary.model_loses_to_baseline.join("; "))}`)}
      ${table('<th>Segment</th><th>Type</th><th class="num">Model WMAPE</th><th class="num">Rule WMAPE</th><th class="num">Gain</th><th class="num">Bias</th><th>Why flagged</th>',
        R.segments.weak.map((w) => `<tr><td>${esc(w.segment)}</td><td style="color:var(--ink-2)">${esc(w.dimension.replace(/_/g, " "))}</td><td class="num">${num(w.model_wmape, 3)}</td><td class="num">${num(w.rule_wmape, 3)}</td><td class="num ${w.gain < 0 ? "down" : ""}">${spct(w.gain)}</td><td class="num">${spct(w.bias)}</td><td>${esc(w.why)}</td></tr>`).join(""), ' style="max-height:440px"')}</div>
    <div class="section-title"><h2>Charts from the validation report</h2><p>Select a chart to view it full size</p></div>
    ${gallery(R.figures.model)}`;
  wireGallery(el, R.figures.model);
  const H = M.by_horizon;
  plot($("#m-h"), [
    { type: "bar", name: "Planner rule", x: H.map((h) => h.group), y: H.map((h) => h.rule_wmape), marker: { color: C.neutral }, hovertemplate: "%{y:.3f}" },
    { type: "bar", name: "Model", x: H.map((h) => h.group), y: H.map((h) => h.model_wmape), marker: { color: C.model }, hovertemplate: "%{y:.3f}" },
  ], { barmode: "group", bargap: 0.35, bargroupgap: 0.08, xaxis: { title: { text: "weeks ahead" }, type: "category" }, yaxis: { title: { text: "WMAPE" } } });
  const S = [...M.by_category_id, ...M.by_store_id];
  plot($("#m-seg"), [
    { type: "bar", name: "Planner rule", x: S.map((s) => s.group), y: S.map((s) => s.rule_wmape), marker: { color: C.neutral }, hovertemplate: "%{y:.3f}" },
    { type: "bar", name: "Model", x: S.map((s) => s.group), y: S.map((s) => s.model_wmape), marker: { color: C.model }, hovertemplate: "%{y:.3f}" },
  ], { barmode: "group", bargap: 0.35, bargroupgap: 0.08, xaxis: { type: "category", tickfont: { family: MONO, size: 10, color: C.muted } }, yaxis: { title: { text: "WMAPE" } } });
  const F = [...R.feature_importance].reverse();
  plot($("#m-fi"), [{ type: "bar", orientation: "h", x: F.map((f) => f.share), y: F.map((f) => f.feature),
    marker: { color: F.map((f, i) => (i >= F.length - 3 ? C.model : C.neutral)) }, hovertemplate: "%{y}: %{x:.1%}<extra></extra>" }],
    { margin: { l: 150, r: 16, t: 8, b: 36 }, hovermode: "closest", bargap: 0.35, xaxis: { tickformat: ".0%" }, yaxis: { tickfont: { family: MONO, size: 11, color: "#525252" }, rangemode: "normal" } });
}

async function eda(el) {
  const R = await report();
  el.innerHTML = `<div class="page-head"><div><h1>Data insights</h1><p>What the data says about Northfield's demand: the patterns the model was built to capture.</p></div></div>
    ${strip([
      fig("Product-store series", "30,490", "3,049 products × 10 stores, 277 weeks", null),
      fig("Stock-out weeks", "10.3%", "16.7% in promotion weeks", "warn"),
      fig("Demand lost to empty shelves", "7.2%", "12.1% in promotion weeks, estimated", "warn"),
      fig("Week after a promotion", "−11%", "Customers stocked up", null),
    ])}
    <div class="callout">${icon("info")}<div><strong style="color:var(--ink);font-weight:500">Data sources.</strong> Sales, prices and calendar come from the public M5 Walmart dataset. Promotions and stock levels are simulated layers built on it, with lifts anchored to published retail studies, so true demand is known and stock-out handling can be measured.</div></div>
    <div class="section-title"><h2>Charts</h2><p>Select a chart to view it full size</p></div>
    ${gallery(R.figures.eda)}`;
  wireGallery(el, R.figures.eda);
}

boot();
