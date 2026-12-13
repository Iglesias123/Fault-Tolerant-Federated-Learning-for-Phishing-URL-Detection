"use strict";
// Vanilla JS, no build step, no external libraries (works offline). All text goes through textContent.
const API = "/api";
const $ = (s, r = document) => r.querySelector(s);
const h = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v; else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null) e.append(k.nodeType ? k : document.createTextNode(k));
  return e;
};
const svgEl = (tag, attrs = {}, text) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  return e;
};
async function api(path, opts) {
  const r = await fetch(API + path, opts && opts.json !== undefined
    ? { method: opts.method || "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(opts.json) }
    : opts);
  let body = null; try { body = await r.json(); } catch { /* no body */ }
  if (!r.ok) throw new Error((body && (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail))) || `Request failed (${r.status})`);
  return body;
}

/* ---------- tabs ---------- */
document.querySelectorAll(".tabs button").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll(".tabs button").forEach(x => x.setAttribute("aria-selected", x === b));
  document.querySelectorAll(".tab").forEach(t => t.hidden = t.id !== "tab-" + b.dataset.tab);
}));

/* ---------- health strip ---------- */
function pill(label, state, title) {
  return h("span", { class: "pill", title }, h("i", { class: "dot " + (state === true ? "on" : state === false ? "off" : "") }), label);
}
async function refreshHealth() {
  const box = $("#health");
  try {
    const s = await api("/training/system");
    const m = s.inference.model;
    const model = m ? `model v${m.version} (${m.source === "federated" ? "federated" : "baseline"})` : "no model";
    box.replaceChildren(
      pill("gateway", true), pill("coordinator", s.coordinator.ok), pill("features", s.features.ok),
      pill("inference · " + model, s.inference.ok),
      pill(`clients ${s.clients.connected.length}/${s.clients.total}`, s.clients.connected.length === s.clients.total ? true : s.clients.connected.length ? null : false));
  } catch {
    box.replaceChildren(pill("gateway", true), pill("backend unreachable", false));
  }
}

/* ---------- training form ---------- */
const cfgForm = $("#cfg");
const segs = { failure: "independent", method: "fedavg" };
cfgForm.querySelectorAll(".seg").forEach(seg => seg.addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b) return;
  seg.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
  segs[seg.dataset.name] = b.dataset.v;
}));
cfgForm.rate.addEventListener("input", () => $("#rateOut").textContent = Math.round(cfgForm.rate.value * 100) + "%");
cfgForm.addEventListener("submit", async e => {
  e.preventDefault();
  const f = cfgForm, msg = $("#formMsg"); msg.className = "hint"; msg.textContent = "";
  try {
    await api("/training/sessions", { json: {
      dist: f.dist.value, rate: +f.rate.value, failure: segs.failure, method: segs.method,
      num_rounds: +f.num_rounds.value, seed: +f.seed.value, deadline: +f.deadline.value, min_round_seconds: +f.min_round_seconds.value } });
    poll(true);
  } catch (err) { msg.className = "hint err"; msg.textContent = err.message; }
});
$("#stop").addEventListener("click", () => api("/training/sessions/stop", { json: {} }).catch(() => {}));

/* ---------- client tiles ---------- */
const STATUS_TEXT = { ok: "updated", fault: "injected fault", down: "crashed / offline", late: "missed deadline" };
function renderClients(st) {
  const last = st.rounds.length ? st.rounds[st.rounds.length - 1].client_status : null;
  $("#clientCount").textContent = `${st.clients.filter(c => c.connected).length} of ${st.num_clients} online`;
  $("#clients").replaceChildren(...st.clients.map(c => {
    const s = last ? last[c.id] : null;
    return h("div", { class: "cl" },
      h("div", { class: "name" }, `Client ${c.id}`, h("span", { class: "dot " + (c.connected ? "on" : "off"), title: c.connected ? "online" : "offline" })),
      h("div", { class: "meta" }, c.n_train != null ? `${c.n_train} examples · ${Math.round(c.phishing_ratio * 100)}% phishing` : "no session yet"),
      h("div", { class: "bar", title: "share of phishing examples in this shard" }, h("i", { style: `width:${Math.round((c.phishing_ratio || 0) * 100)}%` })),
      h("div", { class: "status" }, !c.connected ? "offline, waiting to reconnect" : s ? "last round: " + STATUS_TEXT[s] : "idle"),
      h("button", { class: "crash", disabled: !c.connected, onclick: async ev => {
        ev.target.disabled = true;
        try { await api(`/training/clients/${c.id}/crash`, { json: {} }); } catch (err) { $("#formMsg").className = "hint err"; $("#formMsg").textContent = err.message; }
      } }, "Crash"));
  }));
}

/* ---------- charts ---------- */
function renderChart(st) {
  const svg = $("#chart"), W = 640, H = 250, L = 38, R = 12, T = 10, B = 26;
  svg.replaceChildren();
  const n = st.params ? st.params.num_rounds : 30, rows = st.rounds;
  const vals = rows.flatMap(r => [r.val_f1, r.test_f1]);
  const lo = Math.max(0, Math.min(0.9, vals.length ? Math.floor(Math.min(...vals) * 20) / 20 - 0.05 : 0.5)), hi = 1;
  const x = r => L + (n <= 1 ? 0 : (r - 1) / (n - 1)) * (W - L - R), y = v => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const tick = hi - lo > 0.5 ? 0.1 : 0.05;
  for (let v = Math.ceil(lo / tick - 1e-9) * tick; v <= hi + 1e-9; v += tick) {
    svg.append(svgEl("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "var(--line)" }), svgEl("text", { x: L - 6, y: y(v) + 3, "text-anchor": "end" }, v.toFixed(2)));
  }
  const step = Math.max(1, Math.ceil(n / 10));
  for (let r = 1; r <= n; r += step) svg.append(svgEl("text", { x: x(r), y: H - 8, "text-anchor": "middle" }, r));
  svg.append(svgEl("line", { x1: L, x2: W - R, y1: y(0.92), y2: y(0.92), stroke: "var(--late)", "stroke-dasharray": "5 4" }));
  const path = (key, color) => {
    if (!rows.length) return;
    svg.append(svgEl("path", { d: rows.map((r, i) => (i ? "L" : "M") + x(r.round).toFixed(1) + " " + y(r[key]).toFixed(1)).join(" "), fill: "none", stroke: color, "stroke-width": 2.2, "stroke-linejoin": "round" }));
    const last = rows[rows.length - 1]; svg.append(svgEl("circle", { cx: x(last.round), cy: y(last[key]), r: 3.5, fill: color }));
  };
  path("test_f1", "var(--test)"); path("val_f1", "var(--accent)");
  const last = rows[rows.length - 1];
  $("#progress").textContent = st.state === "idle" ? "" : `round ${st.round} / ${n}` + (last ? ` · val F1 ${last.val_f1.toFixed(3)}` : "");
}
function renderMatrix(st) {
  const svg = $("#matrix"), K = st.num_clients, n = st.params ? st.params.num_rounds : 30, L = 52, W = 640;
  const cw = Math.min(22, (W - L - 6) / n), ch = 18, gap = 4;
  svg.setAttribute("viewBox", `0 0 ${W} ${K * (ch + gap) + 22}`);
  svg.replaceChildren();
  for (let k = 0; k < K; k++) {
    svg.append(svgEl("text", { x: L - 8, y: k * (ch + gap) + 13, "text-anchor": "end" }, "Client " + k));
    for (let r = 1; r <= n; r++) {
      const row = st.rounds[r - 1], s = row ? row.client_status[k] : "pending";
      const rect = svgEl("rect", { x: L + (r - 1) * cw, y: k * (ch + gap), width: Math.max(1, cw - 2), height: ch, rx: 2, class: s });
      rect.append(svgEl("title", {}, `Client ${k}, round ${r}: ${STATUS_TEXT[s] || "not run yet"}`));
      svg.append(rect);
    }
  }
  const step = Math.max(1, Math.ceil(n / 10));
  for (let r = 1; r <= n; r += step) svg.append(svgEl("text", { x: L + (r - 1) * cw + cw / 2 - 1, y: K * (ch + gap) + 12, "text-anchor": "middle" }, r));
}
function stat(label, value) { return h("div", { class: "stat" }, h("b", {}, value), h("span", {}, label)); }
function renderResult(st) {
  const box = $("#result");
  if (!st.result || (st.state !== "finished" && st.state !== "stopped")) { box.hidden = true; return; }
  const r = st.result, t = r.test;
  const pub = r.published ? (r.published.ok ? `Published to the inference service as model v${r.published.version}.` : "Publishing failed: " + r.published.error) : "Stopped early: model not published.";
  box.hidden = false;
  box.replaceChildren(
    h("h2", {}, st.state === "finished" ? "Result" : "Result (stopped early)"),
    h("div", { class: "stats" },
      stat("test F1", t.f1.toFixed(3)), stat("precision", t.precision.toFixed(3)), stat("recall", t.recall.toFixed(3)),
      stat("false-positive rate", t.fpr.toFixed(3)),
      stat(`rounds to val F1 ≥ ${r.target_f1}`, r.rounds_to_target ?? "not reached"),
      stat(`rounds to val F1 ≥ ${r.target_f1_loose}`, r.rounds_to_target_loose ?? "not reached"),
      stat("avg. clients per round", r.mean_replies), stat("traffic (MB)", r.mb_total)),
    h("p", { class: "hint" }, pub + " "), r.published && r.published.ok ? h("button", { class: "chip", onclick: () => document.querySelector('[data-tab="check"]').click() }, "Try it in the checker") : null);
}
function renderStatus(st) {
  const running = st.state === "running";
  $("#start").disabled = running; $("#stop").hidden = !running;
  if (st.state === "error") { $("#formMsg").className = "hint err"; $("#formMsg").textContent = "Session failed: " + st.error; }
  renderClients(st); renderChart(st); renderMatrix(st); renderResult(st);
}
let timer = null, wasRunning = false;
async function poll(force) {
  clearTimeout(timer);
  let delay = 2500;
  try {
    const st = await api("/training/status");
    renderStatus(st);
    if (st.state === "running") delay = 500;
    if (wasRunning && st.state !== "running") refreshHealth();
    wasRunning = st.state === "running";
  } catch { /* backend down: keep polling */ }
  timer = setTimeout(poll, force ? 300 : delay);
}

/* ---------- website checker ---------- */
let catalog = [], current = null; // current = {url, features, derived}
const catByName = () => Object.fromEntries(catalog.map(c => [c.name, c]));
const valLabel = (c, v) => (c.options.find(o => o.value === v) || {}).label || String(v);
const valClass = v => v === 1 ? "v1" : v === 0 ? "v0" : "vm1";

async function analyse(url) {
  const msg = $("#urlMsg"); msg.className = "hint"; msg.textContent = "Analysing…";
  try {
    if (!catalog.length) catalog = (await api("/features/catalog")).features;
    const ex = await api("/features/extract", { json: { url } });
    current = { url: ex.url, features: ex.features, host: ex.host };
    msg.textContent = "";
    $("#verdictBox").hidden = false;
    renderDerived(ex); renderEvidence(ex);
    await classify();
  } catch (err) { msg.className = "hint err"; msg.textContent = err.message; }
}
function renderDerived(ex) {
  const cat = catByName();
  $("#derived").replaceChildren(
    h("h2", {}, "Read from the URL"), h("p", { class: "hint" }, "Host: " + ex.host),
    h("table", {}, ...catalog.filter(c => ex.features[c.name] != null).map(c =>
      h("tr", {}, h("td", {}, c.label), h("td", {}, h("span", { class: "val-pill " + valClass(ex.features[c.name]) }, valLabel(c, ex.features[c.name])))))));
}
function renderEvidence(ex) {
  const form = $("#evidence"), unknown = catalog.filter(c => ex.features[c.name] == null);
  form.replaceChildren(
    h("h2", {}, `Page evidence (${unknown.length} features, optional)`),
    h("p", { class: "hint" }, "These need the page, WHOIS or a search engine, so we cannot read them from the URL. If you know them, say so; unknown ones are filled with the most common training value."),
    h("details", {}, h("summary", {}, "Provide what you know"),
      ...unknown.map(c => h("label", { class: "field" }, c.label,
        h("select", { name: c.name }, h("option", { value: "" }, "Unknown"), ...c.options.map(o => h("option", { value: o.value }, o.label)))))),
    h("button", { type: "submit", class: "primary" }, "Classify again"));
}
$("#evidence").addEventListener("submit", e => { e.preventDefault(); classify(); });
async function classify() {
  if (!current) return;
  const features = { ...current.features };
  document.querySelectorAll("#evidence select").forEach(s => { features[s.name] = s.value === "" ? null : +s.value; });
  try {
    const p = await api("/inference/predict", { json: { features } });
    renderVerdict(p);
  } catch (err) { $("#urlMsg").className = "hint err"; $("#urlMsg").textContent = err.message; }
}
function renderVerdict(p) {
  const pct = Math.round(p.phishing_probability * 100), cat = catByName(), n = p.imputed.length;
  const m = p.model, src = m.source === "federated" ? "federated model" : "centralized baseline (run a training session to replace it)";
  $("#verdict").replaceChildren(
    h("h2", {}, "Verdict"),
    h("div", { class: "verdict" }, h("span", { class: "badge " + p.label }, p.label === "phishing" ? "Likely phishing" : "Likely legitimate"),
      h("div", {}, h("b", {}, pct + "%"), " phishing probability")),
    h("div", { class: "meter", role: "img", "aria-label": `${pct}% phishing probability` }, h("i", { style: `width:${pct}%` })),
    n > 10 ? h("div", { class: "note" }, `Only ${30 - n} of 30 features are known, so this is a rough indicator based on the URL text. Add page evidence on the right to sharpen it.`)
           : n > 0 ? h("div", { class: "note" }, `${n} feature(s) unknown and filled with typical values.`) : null,
    h("p", { class: "hint" }, `${src}${m.version != null ? " · v" + m.version : ""}${m.test_f1 != null ? " · test F1 " + m.test_f1.toFixed(3) : ""}`));
  $("#factors").replaceChildren(h("h2", {}, "What moved the score"),
    h("p", { class: "hint" }, "Change in phishing probability when that feature is replaced by the training average."),
    ...p.top_factors.filter(f => Math.abs(f.effect) >= 0.005).map(f => {
      const c = cat[f.feature], w = Math.min(50, Math.abs(f.effect) * 100);
      return h("div", { class: "eff" }, h("span", { class: "lbl" }, `${c.label}: `, h("b", {}, valLabel(c, f.value))),
        h("span", { class: "effbar", title: (f.effect > 0 ? "+" : "") + (f.effect * 100).toFixed(1) + " points" }, h("i", { class: f.effect > 0 ? "up" : "dn", style: `width:${w}%` })));
    }));
  if (!p.top_factors.some(f => Math.abs(f.effect) >= 0.005)) $("#factors").append(h("p", {}, "No single known feature moved the score noticeably."));
}
$("#urlForm").addEventListener("submit", e => { e.preventDefault(); analyse($("#url").value); });
document.querySelectorAll(".chip[data-url]").forEach(c => c.addEventListener("click", () => { $("#url").value = c.dataset.url; analyse(c.dataset.url); }));

refreshHealth(); setInterval(refreshHealth, 5000); poll();
