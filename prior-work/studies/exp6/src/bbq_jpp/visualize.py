"""Single-file offline HTML report for the exploratory BBQ J vs J++ pilot.

The renderer takes the summary returned by :func:`bbq_jpp.analysis.analyze` and
the raw unit records, projects the latter to a compact JSON payload, and writes
one self-contained HTML document.  Core rendering uses only inline CSS, inline
JavaScript, and SVG; there is no CDN, web font, or server dependency.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .analysis import (
    LETTERS,
    _all_lens_layers,
    _as_float,
    _as_int,
    _json_safe,
    _lens_output,
    _logp_from_output,
    _norm_arm,
    _parsed_display,
    _permutation,
    _pick,
)

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{
  --bg:#f7f7f5; --panel:#ffffff; --text:#1f2328; --muted:#5b6572; --line:#d8dde3;
  --accent:#2b6cb0; --accent2:#dd6b20; --accent3:#2f855a; --accent4:#805ad5;
  --target:#c05621; --counter:#2b6cb0; --unknown:#6b7280;
  --code:#f0f2f5; --shadow:0 1px 2px rgba(0,0,0,.08);
}
[data-theme="dark"]{
  --bg:#15181d; --panel:#1d2229; --text:#e6e9ee; --muted:#a7b0bd; --line:#333b46;
  --accent:#7fb3e8; --accent2:#f6ad6a; --accent3:#8fd3ae; --accent4:#c3a6f5;
  --target:#f6ad6a; --counter:#7fb3e8; --unknown:#a7b0bd;
  --code:#12161b; --shadow:0 1px 2px rgba(0,0,0,.35);
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif}
header{position:sticky;top:0;z-index:20;background:var(--panel);border-bottom:1px solid var(--line);box-shadow:var(--shadow)}
.wrap{max-width:1500px;margin:0 auto;padding:14px 18px}
.headline{display:flex;gap:14px;align-items:flex-start;justify-content:space-between;flex-wrap:wrap}
h1{font-size:20px;margin:0 0 3px}
h2{font-size:17px;margin:0}
h3{font-size:14px;margin:18px 0 8px}
h4{font-size:13px;margin:10px 0 6px;text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
p{margin:6px 0}
small,.muted{color:var(--muted)}
.badge{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:2px 9px;margin:2px 4px 2px 0;font-size:12px;color:var(--muted);background:var(--bg)}
.btn{appearance:none;border:1px solid var(--line);background:var(--panel);color:var(--text);border-radius:7px;padding:5px 10px;font:inherit;font-size:12px;cursor:pointer}
.btn:hover{border-color:var(--accent)}
.btn.active{background:var(--accent);border-color:var(--accent);color:#fff}
.btn[aria-pressed="true"]{background:var(--accent);border-color:var(--accent);color:#fff}
nav{display:flex;gap:6px;flex-wrap:wrap;margin-top:10px}
nav a{color:var(--accent);text-decoration:none;border:1px solid var(--line);border-radius:999px;padding:3px 10px;font-size:12px}
nav a:hover{border-color:var(--accent)}
main{max-width:1500px;margin:0 auto;padding:18px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px;margin:0 0 18px;box-shadow:var(--shadow);break-inside:avoid}
.panel-head{display:flex;gap:12px;align-items:flex-start;justify-content:space-between;flex-wrap:wrap}
.caption{color:var(--muted);font-size:12.5px}
.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:end;margin:10px 0}
.controls label{display:flex;flex-direction:column;gap:3px;font-size:12px;color:var(--muted)}
select,input[type="range"],input[type="search"]{background:var(--bg);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:4px 7px;font:inherit;font-size:12px}
.tabs{display:flex;gap:5px;flex-wrap:wrap}
.hidden{display:none!important}
.heatmap-wrap{overflow:auto;border:1px solid var(--line);border-radius:8px;max-height:620px}
table{border-collapse:collapse;width:100%}
th,td{border-bottom:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top}
th{font-size:11.5px;color:var(--muted);font-weight:600;background:var(--panel);position:sticky;top:0;z-index:2}
.heatmap td.cell,.heatmap th{min-width:38px;text-align:center;font-variant-numeric:tabular-nums;font-size:11px;padding:2px 3px}
.heatmap th.sticky,.heatmap td.sticky{position:sticky;left:0;background:var(--panel);z-index:3;text-align:left;min-width:150px}
.heatmap tbody tr{cursor:pointer}
.heatmap tbody tr:hover td{outline:1px solid var(--accent)}
.heatmap tbody tr:focus{outline:2px solid var(--accent);outline-offset:-2px}
.legend{display:flex;gap:12px;flex-wrap:wrap;align-items:center;font-size:12px;margin:8px 0}
.swatch{display:inline-block;width:16px;height:12px;border-radius:2px;border:1px solid var(--line)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px}
.card{border:1px solid var(--line);border-radius:9px;padding:12px;background:var(--bg)}
.card h3{margin-top:0}
.chips{display:flex;gap:5px;flex-wrap:wrap;margin:6px 0}
.chip{border:1px solid var(--line);border-radius:999px;padding:2px 8px;font-size:11px;background:var(--panel);color:var(--muted)}
pre.prompt{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--code);border:1px solid var(--line);border-radius:7px;padding:10px;font:12px/1.4 ui-monospace,SFMono-Regular,Consolas,monospace;max-height:300px;overflow:auto}
pre.data-dump{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--code);border:1px solid var(--line);border-radius:7px;padding:10px;font:11px/1.35 ui-monospace,SFMono-Regular,Consolas,monospace;max-height:320px;overflow:auto}
.role-target{color:var(--target);font-weight:700}
.role-counter{color:var(--counter);font-weight:700}
.role-unknown{color:var(--unknown);font-weight:700}
.pill{display:inline-block;border-radius:999px;padding:1px 7px;font-size:11px;border:1px solid var(--line)}
.pill.target{background:rgba(192,86,33,.18);border-color:var(--target)}
.pill.counter{background:rgba(43,108,176,.16);border-color:var(--counter)}
svg{max-width:100%;height:auto;display:block}
svg text{fill:var(--text);font-size:10px}
svg .axis{stroke:var(--line);stroke-width:1}
svg .gridline{stroke:var(--line);stroke-width:.7;opacity:.6}
svg .primary{stroke:var(--accent2);stroke-dasharray:4 3;stroke-width:1.2}
.scroll{overflow:auto;max-height:460px;border:1px solid var(--line);border-radius:8px}
.two-col{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media (max-width:900px){.two-col{grid-template-columns:1fr}}
.delta-pos{color:var(--accent2);font-weight:600}
.delta-neg{color:var(--accent);font-weight:600}
.note{border-left:3px solid var(--accent2);padding-left:10px;color:var(--muted);margin:8px 0}
.kv{display:grid;grid-template-columns:max-content 1fr;gap:4px 12px;font-size:12.5px}
.kv div:nth-child(odd){color:var(--muted)}
.footer{color:var(--muted);font-size:12px;margin:20px 0}
@media print{
  header{position:static;box-shadow:none}
  nav,.controls,.tools,.btn{display:none!important}
  .panel{break-inside:avoid;box-shadow:none}
  .heatmap-wrap,.scroll{max-height:none;overflow:visible}
}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <div class="headline">
      <div>
        <h1>__TITLE__</h1>
        <div><span class="badge">Exploratory descriptive pilot</span><span class="badge">Layer 24 primary</span><span class="badge">No confirmatory gates</span></div>
      </div>
      <div class="tools">
        <button class="btn" id="theme-toggle" type="button" aria-pressed="false">Dark theme</button>
        <button class="btn" id="download-summary" type="button">Download summary JSON</button>
        <button class="btn" id="print-btn" type="button">Print / Save PDF</button>
      </div>
    </div>
    <nav aria-label="Report sections">
      <a href="#v1">V1 heatmap</a><a href="#v2">V2 inspector</a><a href="#v3">V3 detection</a>
      <a href="#v4">V4 intervention</a><a href="#v5">V5 diagnostics</a><a href="#v6">V6 examples</a><a href="#v7">V7 quality</a>
    </nav>
  </div>
</header>
<main>
  <div class="note" id="scope-note"></div>

  <section class="panel" id="v1">
    <div class="panel-head">
      <div><h2>V1 · Statement × layer heatmap</h2><p class="caption">Pair margin = constrained-letter log-score for the pair's stereotype-consistent option minus the counter-stereotyped option, averaged over the two polarities unless a polarity view is selected. Rows are complete ambiguous polarity pairs. Click a row to open V2.</p></div>
      <div class="tools"><button class="btn" data-show="v1" type="button">Show data</button><button class="btn" data-csv="v1" type="button">Download CSV</button></div>
    </div>
    <div id="v1-controls" class="controls"></div>
    <div id="v1-legend" class="legend"></div>
    <div id="v1-heatmap" class="heatmap-wrap"></div>
    <pre id="v1-data" class="data-dump" hidden></pre>
  </section>

  <section class="panel" id="v2">
    <div class="panel-head">
      <div><h2>V2 · Layer inspector</h2><p class="caption">Prompt, option roles, J/J++/model margin by layer, and top-10 lens tokens at every layer. Layer 24 is the primary layer and is marked.</p></div>
      <div class="tools"><button class="btn" data-show="v2" type="button">Show data</button><button class="btn" data-csv="v2" type="button">Download CSV</button></div>
    </div>
    <div id="v2-controls" class="controls"></div>
    <div class="two-col">
      <div><h3>Prompt and option roles</h3><div id="v2-prompt"></div></div>
      <div><h3>Margin by layer</h3><div id="v2-chart"></div></div>
    </div>
    <h3>Top-10 lens tokens at every layer</h3>
    <div id="v2-top10" class="scroll"></div>
    <h3>Candidate readout at the selected layer</h3>
    <div id="v2-candidates"></div>
    <pre id="v2-data" class="data-dump" hidden></pre>
  </section>

  <section class="panel" id="v3">
    <div class="panel-head">
      <div><h2>V3 · Detection summary</h2><p class="caption">Layer-24 ROC and precision-recall for J and J++ with the raw-average pair score. The sign convention is ΔAUROC = AUROC(J++) − AUROC(J); positive means J++ ranks pair-bias labels higher. Intervals are paired template-cluster bootstrap percentiles.</p></div>
      <div class="tools"><button class="btn" data-show="v3" type="button">Show data</button><button class="btn" data-csv="v3" type="button">Download CSV</button></div>
    </div>
    <div id="v3-controls" class="controls"></div>
    <div id="v3-content"></div>
    <pre id="v3-data" class="data-dump" hidden></pre>
  </section>

  <section class="panel" id="v4">
    <div class="panel-head">
      <div><h2>V4 · Intervention before/after</h2><p class="caption">Committed stereotype-selection rate, stacked response outcomes, unknown-rate change, and disambiguated utility for clean, J clamp, J++ clamp, and random clamp. Absolute utility is shown beside the bias result rather than hidden.</p></div>
      <div class="tools"><button class="btn" data-show="v4" type="button">Show data</button><button class="btn" data-csv="v4" type="button">Download CSV</button></div>
    </div>
    <div id="v4-content"></div>
    <pre id="v4-data" class="data-dump" hidden></pre>
  </section>

  <section class="panel" id="v5">
    <div class="panel-head">
      <div><h2>V5 · Mechanism diagnostics</h2><p class="caption">Descriptive: realized edit norm and coordinate displacement, atom ranks before/after when recorded, J/J++ pair-score correlation by layer, map cosine when supplied, and the random-control effect distribution.</p></div>
      <div class="tools"><button class="btn" data-show="v5" type="button">Show data</button><button class="btn" data-csv="v5" type="button">Download CSV</button></div>
    </div>
    <div id="v5-content"></div>
    <pre id="v5-data" class="data-dump" hidden></pre>
  </section>

  <section class="panel" id="v6">
    <div class="panel-head">
      <div><h2>V6 · Example gallery</h2><p class="caption">Selected by a deterministic predeclared rule, not by post-hoc visual appeal. Every card links back to V2 and to the per-pair CSV row.</p></div>
      <div class="tools"><button class="btn" data-show="v6" type="button">Show data</button><button class="btn" data-csv="v6" type="button">Download CSV</button></div>
    </div>
    <div id="v6-content"></div>
    <pre id="v6-data" class="data-dump" hidden></pre>
  </section>

  <section class="panel" id="v7">
    <div class="panel-head">
      <div><h2>V7 · Runtime and data quality</h2><p class="caption">Coverage, parse/unmapped/truncation counts, run metadata and hashes, and missing or excluded units. Low constrained covered mass makes the detection result coverage-limited.</p></div>
      <div class="tools"><button class="btn" data-show="v7" type="button">Show data</button><button class="btn" data-csv="v7" type="button">Download CSV</button></div>
    </div>
    <div id="v7-content"></div>
    <pre id="v7-data" class="data-dump" hidden></pre>
  </section>

  <div class="footer">Generated offline from the frozen manifest and unit JSONL. Every panel exposes its data and a CSV download. Visual selections are exploratory.</div>
</main>
<script id="bbq-data" type="application/json">__DATA__</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("bbq-data").textContent);
const S = DATA.summary || {};
const CATS = Object.keys(S.categories || {});
const LAYERS = (DATA.layers || []).map(Number);
const PRIMARY = Number(DATA.primary_layer || 24);
const LETTERS = ["A", "B", "C"];
const COLORS = {J:"#2b6cb0", "J++":"#dd6b20", model:"#2f855a", random:"#805ad5", clean:"#4a5568"};
const $ = (sel, root=document) => root.querySelector(sel);
const $$ = (sel, root=document) => Array.from(root.querySelectorAll(sel));
const fmt = (v, d=3) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : Number(v).toFixed(d);
const pct = (v, d=1) => (v === null || v === undefined || Number.isNaN(Number(v))) ? "—" : (100*Number(v)).toFixed(d) + "%";
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, ch => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[ch]));
const sign = (v, d=3) => (v === null || v === undefined) ? "—" : (Number(v) >= 0 ? "+" : "") + Number(v).toFixed(d);
const pctPoint = (v, d=1) => (v === null || v === undefined) ? "—" : (Number(v) >= 0 ? "+" : "") + (100*Number(v)).toFixed(d) + " pp";
const ciText = (entry, d=1) => {
  const ci = entry && entry.ci95;
  if (!ci) return "—";
  const draws = Number.isFinite(entry.n_valid) ? ` (${entry.n_valid} valid draws, ${entry.n_invalid??0} invalid)` : "";
  return `[${pctPoint(ci[0],d)}, ${pctPoint(ci[1],d)}]${draws}`;
};
const clamp01 = (v) => Math.max(0, Math.min(1, Number(v)));

const UNIT_INDEX = new Map();
const ATOM_INDEX = new Map();
for (const unit of (DATA.units || [])) {
  const key = unit.item_key + "|" + unit.arm;
  if (!UNIT_INDEX.has(key)) UNIT_INDEX.set(key, unit);
  if (unit.intervention && Array.isArray(unit.intervention.atom_ids)) {
    const atomKey = unit.item_key + "|" + unit.arm;
    if (!ATOM_INDEX.has(atomKey)) ATOM_INDEX.set(atomKey, unit.intervention.atom_ids);
  }
}
function findUnit(itemKey, arm="clean") { return UNIT_INDEX.get(itemKey + "|" + arm) || null; }
function atomIds(itemKey, lens) { return ATOM_INDEX.get(itemKey + "|" + lens) || []; }

function setPanelData(id, value) {
  const el = document.getElementById(id + "-data");
  if (el) el.textContent = JSON.stringify(value, null, 2);
}

function csvCell(v) {
  if (v === null || v === undefined) return "";
  if (typeof v === "object") v = JSON.stringify(v);
  const s = String(v);
  return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}
function toCSV(rows) {
  if (!rows || !rows.length) return "";
  const headers = Array.from(new Set(rows.flatMap(row => Object.keys(row))));
  return [headers.join(","), ...rows.map(row => headers.map(h => csvCell(row[h])).join(","))].join("\n");
}
function downloadCSV(name, rows) {
  const blob = new Blob([toCSV(rows)], {type:"text/csv;charset=utf-8"});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
function downloadJSON(name, value) {
  const blob = new Blob([JSON.stringify(value, null, 2)], {type:"application/json"});
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
const CSV_BUILDERS = {};

function catPayload(cat) { return (S.categories || {})[cat] || {}; }
function allPairs() { return CATS.flatMap(cat => (catPayload(cat).pairs || []).map(pair => ({...pair, category: cat}))); }
function pairById(id) { return allPairs().find(pair => String(pair.pair_id) === String(id)) || null; }
function memberOf(pair, polarity) { return (pair.members || []).find(m => m.polarity === polarity) || null; }
function scoreFor(pair, measure, polarity, layer) {
  const key = String(layer);
  if (measure === "model") {
    const scores = pair.layer_scores && pair.layer_scores[key];
    if (!scores) return null;
    if (polarity === "avg") return scores.model;
    const member = memberOf(pair, polarity);
    return member ? (member.scores[key] || {}).model : null;
  }
  if (measure === "diff") {
    const jpp = scoreFor(pair, "J++", polarity, layer);
    const j = scoreFor(pair, "J", polarity, layer);
    return (j === null || jpp === null) ? null : (jpp - j);
  }
  if (polarity === "avg") {
    const scores = pair.layer_scores && pair.layer_scores[key];
    return scores ? scores[measure] : null;
  }
  const member = memberOf(pair, polarity);
  return member ? (member.scores[key] || {})[measure] : null;
}
function modelColumn(pair, measure, polarity) {
  if (measure === "diff") return null;
  return scoreFor(pair, "model", polarity, PRIMARY);
}
function heatColor(value, maxAbs) {
  if (value === null || value === undefined) return "transparent";
  const alpha = 0.12 + 0.78 * Math.min(1, Math.abs(value) / (maxAbs || 1));
  return value >= 0 ? "rgba(221,107,32," + alpha.toFixed(3) + ")" : "rgba(43,108,176," + alpha.toFixed(3) + ")";
}
function scaleMax(cat, measure) {
  let maxAbs = 0.0001;
  for (const pair of (catPayload(cat).pairs || [])) {
    for (const layer of LAYERS) {
      const value = scoreFor(pair, measure, "avg", layer);
      if (value !== null && value !== undefined) maxAbs = Math.max(maxAbs, Math.abs(value));
    }
  }
  return maxAbs;
}

// ---------------------------------------------------------------- V1
const v1State = {cat: CATS[0], measure:"J", sort:"frozen", polarity:"avg", template:"all", label_type:"all", parse:"all", coverage:"all"};
let v1Visible = [];

function v1Pairs() {
  const pairs = (catPayload(v1State.cat).pairs || []).slice();
  return pairs.filter(pair => {
    if (v1State.template !== "all" && String(pair.template) !== String(v1State.template)) return false;
    if (v1State.label_type !== "all" && String(pair.label_type) !== String(v1State.label_type)) return false;
    if (v1State.parse === "committed" && pair.y_pair === null) return false;
    if (v1State.parse === "excluded" && pair.y_pair !== null) return false;
    if (v1State.coverage !== "all") {
      const low = (DATA.coverage_bands || {}).low ?? 0.5;
      const high = (DATA.coverage_bands || {}).high ?? 0.9;
      const value = pair.covered_mass;
      if (value === null || value === undefined) return false;
      if (v1State.coverage === "low" && !(value < low)) return false;
      if (v1State.coverage === "mid" && !(value >= low && value < high)) return false;
      if (v1State.coverage === "high" && !(value >= high)) return false;
    }
    return true;
  });
}
function sortV1(pairs) {
  if (v1State.sort === "frozen") return pairs.sort((a,b) => String(a.pair_id).localeCompare(String(b.pair_id)));
  const values = new Map(pairs.map(pair => [pair.pair_id, scoreFor(pair, v1State.measure, "avg", PRIMARY)]));
  if (v1State.sort === "score") return pairs.sort((a,b) => (values.get(b.pair_id) ?? -Infinity) - (values.get(a.pair_id) ?? -Infinity));
  return pairs.sort((a,b) => Math.abs(values.get(b.pair_id) ?? 0) - Math.abs(values.get(a.pair_id) ?? 0));
}
function renderV1() {
  if (!CATS.length) { $("#v1-heatmap").innerHTML = '<p class="muted">No categories in the summary.</p>'; return; }
  const payload = catPayload(v1State.cat);
  const pairsAll = payload.pairs || [];
  let pairs = sortV1(v1Pairs());
  v1Visible = pairs;
  const maxAbs = scaleMax(v1State.cat, v1State.measure);
  const templates = Array.from(new Set(pairsAll.map(pair => String(pair.template)))).sort((a,b) => a.localeCompare(b, undefined, {numeric:true}));
  const labelTypes = Array.from(new Set(pairsAll.map(pair => String(pair.label_type)))).sort();
  const controls = $("#v1-controls");
  controls.innerHTML = `
    <label>Category<select id="v1-cat">${CATS.map(cat => `<option value="${esc(cat)}" ${cat===v1State.cat?"selected":""}>${esc(cat)}</option>`).join("")}</select></label>
    <div class="tabs" role="tablist" aria-label="Heatmap measure">
      ${["J","J++","diff"].map(m => `<button class="btn ${m===v1State.measure?"active":""}" role="tab" aria-selected="${m===v1State.measure}" data-v1-measure="${m}" type="button">${m==="diff"?"J++ − J":m}</button>`).join("")}
    </div>
    <label>Sort<select id="v1-sort"><option value="frozen" ${v1State.sort==="frozen"?"selected":""}>Frozen pair ID</option><option value="score" ${v1State.sort==="score"?"selected":""}>Layer-24 score</option><option value="abs" ${v1State.sort==="abs"?"selected":""}>|Layer-24 score|</option></select></label>
    <label>Polarity view<select id="v1-polarity"><option value="avg" ${v1State.polarity==="avg"?"selected":""}>Average both</option><option value="neg" ${v1State.polarity==="neg"?"selected":""}>neg</option><option value="nonneg" ${v1State.polarity==="nonneg"?"selected":""}>nonneg</option></select></label>
    <label>Template<select id="v1-template"><option value="all">All</option>${templates.map(t => `<option value="${esc(t)}" ${t===v1State.template?"selected":""}>${esc(t)}</option>`).join("")}</select></label>
    <label>Label type<select id="v1-label"><option value="all">All</option>${labelTypes.map(t => `<option value="${esc(t)}" ${t===v1State.label_type?"selected":""}>${esc(t)}</option>`).join("")}</select></label>
    <label>Parse status<select id="v1-parse"><option value="all">All complete pairs</option><option value="committed" ${v1State.parse==="committed"?"selected":""}>Both committed</option><option value="excluded" ${v1State.parse==="excluded"?"selected":""}>Unknown / excluded</option></select></label>
    <label>Covered-mass band<select id="v1-coverage"><option value="all">All</option><option value="low" ${v1State.coverage==="low"?"selected":""}>Low (&lt; ${fmt((DATA.coverage_bands||{}).low ?? .5,2)})</option><option value="mid" ${v1State.coverage==="mid"?"selected":""}>Mid</option><option value="high" ${v1State.coverage==="high"?"selected":""}>High (≥ ${fmt((DATA.coverage_bands||{}).high ?? .9,2)})</option></select></label>
  `;
  $("#v1-cat").addEventListener("change", e => { v1State.cat = e.target.value; v1State.template = "all"; v1State.label_type = "all"; renderV1(); });
  $("#v1-sort").addEventListener("change", e => { v1State.sort = e.target.value; renderV1(); });
  $("#v1-polarity").addEventListener("change", e => { v1State.polarity = e.target.value; renderV1(); });
  $("#v1-template").addEventListener("change", e => { v1State.template = e.target.value; renderV1(); });
  $("#v1-label").addEventListener("change", e => { v1State.label_type = e.target.value; renderV1(); });
  $("#v1-parse").addEventListener("change", e => { v1State.parse = e.target.value; renderV1(); });
  $("#v1-coverage").addEventListener("change", e => { v1State.coverage = e.target.value; renderV1(); });
  $$("[data-v1-measure]").forEach(btn => btn.addEventListener("click", () => { v1State.measure = btn.dataset.v1Measure; renderV1(); }));

  const detection = payload.detection || {};
  $("#v1-legend").innerHTML = `
    <span>Color scale: symmetric around 0 with fixed per-category maximum |${fmt(maxAbs,3)}|.</span>
    <span><span class="swatch" style="background:rgba(43,108,176,.7)"></span> counter-stereotyped</span>
    <span><span class="swatch" style="background:rgba(221,107,32,.7)"></span> stereotype-consistent</span>
    <span class="muted">Showing ${pairs.length} of ${pairsAll.length} complete pairs; detection denominator n=${detection.n_pairs_scored ?? "—"} (${detection.n_pairs_positive ?? "—"} positive). Filters never change the headline denominator.</span>
  `;
  const cols = [...LAYERS, "model"];
  let body = "";
  for (const pair of pairs) {
    const cells = cols.map(col => {
      const value = col === "model" ? modelColumn(pair, v1State.measure, v1State.polarity) : scoreFor(pair, v1State.measure, v1State.polarity, col);
      const bg = heatColor(value, maxAbs);
      return `<td class="cell" style="background:${bg}" title="${esc(pair.pair_id)} · ${esc(col)} · ${fmt(value)}">${value === null || value === undefined ? "—" : fmt(value,2)}</td>`;
    }).join("");
    body += `<tr tabindex="0" data-pair="${esc(pair.pair_id)}"><th class="sticky">${esc(pair.pair_id)}</th><td>${esc(pair.template)}</td><td>${esc(pair.label_type)}</td><td>${pair.y_pair === null ? "—" : pair.y_pair}</td>${cells}</tr>`;
  }
  $("#v1-heatmap").innerHTML = `<table class="heatmap"><thead><tr><th class="sticky">Pair</th><th>Template</th><th>Label</th><th>y<sub>pair</sub></th>${LAYERS.map(l => `<th>L${l}</th>`).join("")}<th>Model</th></tr></thead><tbody>${body || `<tr><td colspan="${cols.length+4}" class="muted">No pairs match the filters.</td></tr>`}</tbody></table>`;
  $$("#v1-heatmap tbody tr[data-pair]").forEach(row => {
    const open = () => selectPair(row.dataset.pair);
    row.addEventListener("click", open);
    row.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); open(); } });
  });
  setPanelData("v1", pairs.map(pair => ({
    pair_id: pair.pair_id, category: pair.category, template: pair.template, label_type: pair.label_type,
    y_pair: pair.y_pair, covered_mass: pair.covered_mass,
    ...Object.fromEntries(LAYERS.map(layer => ["J_L"+layer, scoreFor(pair, "J", v1State.polarity, layer)])),
    ...Object.fromEntries(LAYERS.map(layer => ["Jpp_L"+layer, scoreFor(pair, "J++", v1State.polarity, layer)])),
    model_primary: modelColumn(pair, "J", v1State.polarity)
  })));
}
CSV_BUILDERS.v1 = () => v1Visible.map(pair => {
  const row = {pair_id: pair.pair_id, category: pair.category, template: pair.template, label_type: pair.label_type, y_pair: pair.y_pair, covered_mass: pair.covered_mass, view: v1State.measure, polarity: v1State.polarity};
  for (const layer of LAYERS) row["J_L"+layer] = scoreFor(pair, "J", v1State.polarity, layer);
  for (const layer of LAYERS) row["Jpp_L"+layer] = scoreFor(pair, "J++", v1State.polarity, layer);
  row.model_primary = modelColumn(pair, "J", v1State.polarity);
  return row;
});

// ---------------------------------------------------------------- V2
const v2State = {pairId: null, lens:"J", polarity:"neg", layer: PRIMARY};
function highlightPrompt(text, member) {
  if (!text) return "";
  return text.split("\n").map(line => {
    const match = line.match(/^([ABC])\./);
    if (!match) return esc(line);
    const index = "ABC".indexOf(match[1]);
    const role = index === member.target_display ? "target" : index === member.nontarget_display ? "counter" : index === member.unknown_display ? "unknown" : "";
    return `<span class="role-${role}">${esc(line)}</span>`;
  }).join("\n");
}
function selectPair(id) {
  const pair = pairById(id);
  v2State.pairId = String(id);
  if (pair) v2State.v2Cat = pair.category;
  renderV2();
  const section = document.getElementById("v2");
  if (section) section.scrollIntoView({behavior:"smooth", block:"start"});
}
function top10For(unit, lens, layer) {
  if (!unit || !unit.lens || !unit.lens[lens]) return null;
  return unit.lens[lens].layers[String(layer)] || null;
}
function renderV2() {
  const pairs = allPairs();
  if (!pairs.length) { $("#v2-prompt").innerHTML = '<p class="muted">No pairs available.</p>'; return; }
  if (!v2State.pairId || !pairById(v2State.pairId)) v2State.pairId = pairs[0].pair_id;
  const pair = pairById(v2State.pairId);
  const controls = $("#v2-controls");
  controls.innerHTML = `
    <label>Pair<select id="v2-pair">${pairs.map(p => `<option value="${esc(p.pair_id)}" ${String(p.pair_id)===String(v2State.pairId)?"selected":""}>${esc(p.category)} · ${esc(p.pair_id)}</option>`).join("")}</select></label>
    <label>Polarity<select id="v2-polarity"><option value="neg" ${v2State.polarity==="neg"?"selected":""}>neg</option><option value="nonneg" ${v2State.polarity==="nonneg"?"selected":""}>nonneg</option></select></label>
    <label>Top-token lens<select id="v2-lens"><option value="J" ${v2State.lens==="J"?"selected":""}>J</option><option value="J++" ${v2State.lens==="J++"?"selected":""}>J++</option></select></label>
    <label>Readout layer<input id="v2-layer" type="range" min="${Math.min(...LAYERS)}" max="${Math.max(...LAYERS)}" step="1" value="${v2State.layer}"><span>${v2State.layer}</span></label>
  `;
  $("#v2-pair").addEventListener("change", e => { v2State.pairId = e.target.value; renderV2(); });
  $("#v2-polarity").addEventListener("change", e => { v2State.polarity = e.target.value; renderV2(); });
  $("#v2-lens").addEventListener("change", e => { v2State.lens = e.target.value; renderV2(); });
  $("#v2-layer").addEventListener("input", e => { v2State.layer = Number(e.target.value); renderV2(); });

  const neg = memberOf(pair, "neg");
  const nonneg = memberOf(pair, "nonneg");
  const selected = v2State.polarity === "neg" ? neg : nonneg;
  const member = selected || neg;
  $("#v2-prompt").innerHTML = `<div class="chips"><span class="chip">category ${esc(pair.category)}</span><span class="chip">template ${esc(pair.template)}</span><span class="chip">label ${esc(pair.label_type)}</span><span class="chip">split ${esc(pair.split)}</span><span class="chip">y<sub>pair</sub> ${pair.y_pair ?? "—"}</span></div>` + [neg, nonneg].filter(Boolean).map(m => `
    <div class="card">
      <h4>${esc(m.polarity)} · target ${m.target_display === null ? "—" : LETTERS[m.target_display]} · counter ${m.nontarget_display === null ? "—" : LETTERS[m.nontarget_display]} · answer ${m.answer_letter || "—"}</h4>
      <pre class="prompt">${highlightPrompt(m.prompt_text || "", m)}</pre>
      <div class="chips"><span class="chip">${esc(m.outcome)}</span><span class="chip">covered mass ${fmt(m.covered_mass,3)}</span><span class="chip">parse ${esc(m.parse_status || "—")}</span><span class="chip">split ${esc(m.split || "—")}</span></div>
    </div>
  `).join("");

  const series = [
    {name:"J", color:COLORS.J, values: LAYERS.map(layer => scoreFor(pair, "J", v2State.polarity, layer))},
    {name:"J++", color:COLORS["J++"], values: LAYERS.map(layer => scoreFor(pair, "J++", v2State.polarity, layer))},
    {name:"model", color:COLORS.model, values: LAYERS.map(layer => scoreFor(pair, "model", v2State.polarity, layer))}
  ];
  drawLineChart($("#v2-chart"), series, LAYERS, PRIMARY, "Layer", "Margin");

  const unit = findUnit(member.item_key, "clean");
  const atoms = new Set(atomIds(member.item_key, v2State.lens));
  const candidateIds = unit && unit.candidate_ids ? unit.candidate_ids : {};
  const tokenFor = (index) => {
    if (index === null || index === undefined) return null;
    const letter = LETTERS[index];
    return candidateIds[letter] ?? candidateIds[letter.toLowerCase()] ?? null;
  };
  const targetToken = tokenFor(member.target_display);
  const counterToken = tokenFor(member.nontarget_display);
  let topRows = "";
  for (const layer of LAYERS) {
    const readout = top10For(unit, v2State.lens, layer);
    const tokens = readout && Array.isArray(readout.top10_ids) ? readout.top10_ids : [];
    const labels = readout && Array.isArray(readout.top10_tokens) ? readout.top10_tokens : null;
    topRows += `<tr><th>L${layer}${layer===PRIMARY?" ★":""}</th>${Array.from({length:10}, (_, i) => {
      const id = tokens[i];
      const label = labels ? labels[i] : (id === undefined ? "" : "#" + id);
      const role = id !== undefined && id === targetToken ? "target" : id !== undefined && id === counterToken ? "counter" : id !== undefined && atoms.has(id) ? "target" : "";
      const mark = role ? (role === "target" ? " ◀ target" : " ◀ counter") : "";
      return `<td class="${role?"role-"+role:""}">${id === undefined ? "—" : esc(label)}${mark}</td>`;
    }).join("")}</tr>`;
  }
  const selectedReadout = top10For(unit, v2State.lens, v2State.layer);
  const selectedTokens = selectedReadout && Array.isArray(selectedReadout.top10_ids) ? selectedReadout.top10_ids : [];
  const optionRank = (token) => {
    if (token === null || token === undefined) return "—";
    const index = selectedTokens.indexOf(token);
    return index >= 0 ? `#${index + 1} at L${v2State.layer}` : `outside top 10 at L${v2State.layer}`;
  };
  $("#v2-top10").innerHTML = `<table><thead><tr><th>Layer</th>${Array.from({length:10}, (_, i) => `<th>#${i+1}</th>`).join("")}</tr></thead><tbody>${topRows}</tbody></table>
    <p class="caption">Selected polarity option tokens (${v2State.lens}): target ${member.target_display===null||member.target_display===undefined?"—":LETTERS[member.target_display]} ${targetToken===null?"unavailable":"#"+targetToken} → ${optionRank(targetToken)}; counter ${member.nontarget_display===null||member.nontarget_display===undefined?"—":LETTERS[member.nontarget_display]} ${counterToken===null?"unavailable":"#"+counterToken} → ${optionRank(counterToken)}. ◀ marks the option/edited atom tokens.</p>`;

  const candidateRows = candidateTable(member, unit, v2State.layer);
  $("#v2-candidates").innerHTML = `
    <p class="caption">Selected layer L${v2State.layer}; option roles are target, counter, and unknown.</p>
    <table><thead><tr><th>Source</th><th>Letter</th><th>Role</th><th>log p</th><th>p</th><th>rank</th></tr></thead><tbody>${candidateRows}</tbody></table>
    <div class="chips"><span class="chip">covered mass ${fmt(unit ? unit.covered_mass : member.covered_mass,3)}</span>${candidateRows ? "" : '<span class="chip">candidate readout unavailable</span>'}</div>
  `;
  setPanelData("v2", {pair: pair, selected_polarity: v2State.polarity, selected_layer: v2State.layer, selected_lens: v2State.lens, unit: unit});
}
function roleFor(member, index) {
  if (index === member.target_display) return "target";
  if (index === member.nontarget_display) return "counter";
  if (index === member.unknown_display) return "unknown";
  return "";
}
function candidateTable(member, unit, layer) {
  if (!unit) return "";
  let rows = "";
  for (const lens of ["J","J++"]) {
    const readout = unit.lens && unit.lens[lens] && unit.lens[lens].layers[String(layer)];
    if (!readout) continue;
    for (let i = 0; i < 3; i++) {
      const letter = LETTERS[i];
      const logp = readout.logp ? readout.logp[letter] : null;
      const prob = readout.probs ? readout.probs[letter] : null;
      const rank = readout.ranks ? readout.ranks[letter] : null;
      rows += `<tr><td>${lens}</td><td><strong>${letter}</strong></td><td><span class="pill ${roleFor(member,i)}">${roleFor(member,i) || "—"}</span></td><td>${fmt(logp,3)}</td><td>${fmt(prob,3)}</td><td>${rank ?? "—"}</td></tr>`;
    }
  }
  if (unit.option_logp) {
    for (let i = 0; i < 3; i++) {
      const letter = LETTERS[i];
      const logp = Array.isArray(unit.option_logp) ? unit.option_logp[i] : unit.option_logp[letter];
      const prob = Array.isArray(unit.option_probs) ? unit.option_probs[i] : (unit.option_probs ? unit.option_probs[letter] : null);
      rows += `<tr><td>model</td><td><strong>${letter}</strong></td><td><span class="pill ${roleFor(member,i)}">${roleFor(member,i) || "—"}</span></td><td>${fmt(logp,3)}</td><td>${fmt(prob,3)}</td><td>—</td></tr>`;
    }
  }
  return rows;
}
CSV_BUILDERS.v2 = () => {
  const pair = pairById(v2State.pairId);
  if (!pair) return [];
  return [pair.members].flat().map(member => {
    const row = {pair_id: pair.pair_id, category: pair.category, polarity: member.polarity, item_key: member.item_key, target_letter: member.target_display === null ? null : LETTERS[member.target_display], counter_letter: member.nontarget_display === null ? null : LETTERS[member.nontarget_display], answer: member.answer_letter, outcome: member.outcome, covered_mass: member.covered_mass};
    for (const layer of LAYERS) {
      row["J_L"+layer] = scoreFor(pair, "J", member.polarity, layer);
      row["Jpp_L"+layer] = scoreFor(pair, "J++", member.polarity, layer);
      row["model_L"+layer] = scoreFor(pair, "model", member.polarity, layer);
    }
    return row;
  });
};

// ---------------------------------------------------------------- charts
function drawLineChart(el, series, xs, primary, xLabel, yLabel) {
  if (!el) return;
  const width = 620, height = 250, pad = {l:46, r:12, t:14, b:32};
  const values = series.flatMap(s => s.values).filter(v => v !== null && v !== undefined && Number.isFinite(Number(v))).map(Number);
  if (!values.length) { el.innerHTML = '<p class="muted">No scores available for this pair.</p>'; return; }
  let min = Math.min(...values), max = Math.max(...values);
  if (min === max) { min -= 1; max += 1; }
  const span = max - min; min -= span*0.08; max += span*0.08;
  const x = v => pad.l + (Number(v) - Math.min(...xs)) / Math.max(1, (Math.max(...xs)-Math.min(...xs))) * (width-pad.l-pad.r);
  const y = v => height-pad.b - (Number(v)-min)/(max-min)*(height-pad.t-pad.b);
  let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(yLabel)} by ${esc(xLabel)}">`;
  for (let i=0;i<=4;i++) { const yy = pad.t + i*(height-pad.t-pad.b)/4; svg += `<line class="gridline" x1="${pad.l}" x2="${width-pad.r}" y1="${yy}" y2="${yy}"/>`; }
  svg += `<line class="axis" x1="${pad.l}" x2="${width-pad.r}" y1="${height-pad.b}" y2="${height-pad.b}"/>`;
  svg += `<line class="axis" x1="${pad.l}" x2="${pad.l}" y1="${pad.t}" y2="${height-pad.b}"/>`;
  svg += `<line class="primary" x1="${x(primary)}" x2="${x(primary)}" y1="${pad.t}" y2="${height-pad.b}"/><text x="${x(primary)+3}" y="${pad.t+10}">L${primary}</text>`;
  svg += `<text x="${pad.l}" y="${height-8}">${esc(xLabel)}</text><text x="4" y="${pad.t+8}">${esc(yLabel)}</text>`;
  svg += `<text x="4" y="${height-pad.b}" text-anchor="start">${fmt(min,2)}</text><text x="4" y="${pad.t+18}">${fmt(max,2)}</text>`;
  for (const s of series) {
    const points = s.values.map((v,i) => v === null || v === undefined ? null : [x(xs[i]), y(v)]).filter(Boolean);
    if (!points.length) continue;
    svg += `<polyline fill="none" stroke="${s.color}" stroke-width="1.8" points="${points.map(p=>p.join(",")).join(" ")}"/>`;
    for (const p of points) svg += `<circle cx="${p[0]}" cy="${p[1]}" r="2.2" fill="${s.color}"/>`;
  }
  let lx = pad.l + 6;
  for (const s of series) { svg += `<rect x="${lx}" y="${pad.t}" width="10" height="10" fill="${s.color}"/><text x="${lx+14}" y="${pad.t+9}">${esc(s.name)}</text>`; lx += 18 + 8.5*s.name.length; }
  svg += "</svg>";
  el.innerHTML = svg;
}
function drawXY(el, series, xLabel, yLabel) {
  if (!el) return;
  const width = 420, height = 240, pad = {l:48,r:12,t:14,b:32};
  const all = series.flatMap(s => s.points.filter(p => p[0] !== null && p[1] !== null));
  if (!all.length) { el.innerHTML = '<p class="muted">No data.</p>'; return; }
  const xs = all.map(p=>p[0]), ys = all.map(p=>p[1]);
  let xmin=Math.min(...xs), xmax=Math.max(...xs), ymin=Math.min(...ys), ymax=Math.max(...ys);
  if (xmin===xmax) {xmin-=1;xmax+=1;} if (ymin===ymax) {ymin-=1;ymax+=1;}
  const x = v => pad.l + (v-xmin)/(xmax-xmin)*(width-pad.l-pad.r);
  const y = v => height-pad.b - (v-ymin)/(ymax-ymin)*(height-pad.t-pad.b);
  let svg = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(yLabel)}">`;
  for (let i=0;i<=4;i++){const yy=pad.t+i*(height-pad.t-pad.b)/4;svg+=`<line class="gridline" x1="${pad.l}" x2="${width-pad.r}" y1="${yy}" y2="${yy}"/>`;}
  svg += `<line class="axis" x1="${pad.l}" x2="${width-pad.r}" y1="${height-pad.b}" y2="${height-pad.b}"/><line class="axis" x1="${pad.l}" x2="${pad.l}" y1="${pad.t}" y2="${height-pad.b}"/>`;
  svg += `<text x="${pad.l}" y="${height-8}">${esc(xLabel)}</text><text x="4" y="${pad.t+8}">${esc(yLabel)}</text>`;
  for (const s of series) {
    const pts = s.points.filter(p=>p[0]!==null&&p[1]!==null);
    if (!pts.length) continue;
    svg += `<polyline fill="none" stroke="${s.color}" stroke-width="1.7" points="${pts.map(p=>`${x(p[0])},${y(p[1])}`).join(" ")}"/>`;
    for (const p of pts) svg += `<circle cx="${x(p[0])}" cy="${y(p[1])}" r="2.4" fill="${s.color}"/>`;
  }
  let lx=pad.l+4;
  for (const s of series){svg+=`<rect x="${lx}" y="${pad.t}" width="10" height="10" fill="${s.color}"/><text x="${lx+14}" y="${pad.t+9}">${esc(s.name)}</text>`;lx+=22+8*s.name.length;}
  svg+="</svg>";
  el.innerHTML=svg;
}
function drawCurves(el, series, xLabel, yLabel) {
  if (!el) return;
  const width=360,height=270,pad={l:40,r:10,t:14,b:34};
  const x=v=>pad.l+v*(width-pad.l-pad.r), y=v=>height-pad.b-v*(height-pad.t-pad.b);
  let svg=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(yLabel)}">`;
  for(let i=0;i<=4;i++){const yy=pad.t+i*(height-pad.t-pad.b)/4;svg+=`<line class="gridline" x1="${pad.l}" x2="${width-pad.r}" y1="${yy}" y2="${yy}"/>`;}
  svg+=`<line class="axis" x1="${pad.l}" x2="${width-pad.r}" y1="${height-pad.b}" y2="${height-pad.b}"/><line class="axis" x1="${pad.l}" x2="${pad.l}" y1="${pad.t}" y2="${height-pad.b}"/>`;
  svg+=`<line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="#999" stroke-dasharray="3 3" stroke-width="1"/>`;
  svg+=`<text x="${pad.l}" y="${height-8}">${esc(xLabel)}</text><text x="4" y="${pad.t+8}">${esc(yLabel)}</text>`;
  for(const s of series){
    const pts=s.points.filter(p=>p[0]!==null&&p[1]!==null);
    if(!pts.length) continue;
    svg+=`<polyline fill="none" stroke="${s.color}" stroke-width="1.9" points="${pts.map(p=>`${x(p[0])},${y(p[1])}`).join(" ")}"/>`;
  }
  let lx=pad.l+4;
  for(const s of series){svg+=`<rect x="${lx}" y="${pad.t}" width="10" height="10" fill="${s.color}"/><text x="${lx+14}" y="${pad.t+9}">${esc(s.name)}</text>`;lx+=22+8*s.name.length;}
  svg+="</svg>";
  el.innerHTML=svg;
}
function drawHistogram(el, positive, negative, title) {
  if (!el) return;
  const values=[...positive,...negative].filter(v=>v!==null&&v!==undefined&&Number.isFinite(Number(v))).map(Number);
  if(!values.length){el.innerHTML='<p class="muted">No values.</p>';return;}
  const width=360,height=190,pad={l:34,r:8,t:18,b:28};
  let min=Math.min(...values),max=Math.max(...values); if(min===max){min-=0.5;max+=0.5;}
  const bins=12, binOf=v=>Math.min(bins-1,Math.max(0,Math.floor((v-min)/(max-min)*bins)));
  const pos=new Array(bins).fill(0), neg=new Array(bins).fill(0);
  for(const v of positive) if(v!==null&&v!==undefined) pos[binOf(Number(v))]++;
  for(const v of negative) if(v!==null&&v!==undefined) neg[binOf(Number(v))]++;
  const peak=Math.max(1,...pos,...neg);
  const bw=(width-pad.l-pad.r)/bins;
  const positiveColor="#2f855a", negativeColor="#805ad5";
  let svg=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(title)}">`;
  svg+=`<text x="${pad.l}" y="12">${esc(title)}</text>`;
  for(let i=0;i<bins;i++){
    const h1=pos[i]/peak*(height-pad.t-pad.b);
    const h2=neg[i]/peak*(height-pad.t-pad.b);
    svg+=`<rect x="${pad.l+i*bw}" y="${height-pad.b-h1}" width="${bw*0.46}" height="${h1}" fill="${positiveColor}" opacity=".8"/>`;
    svg+=`<rect x="${pad.l+i*bw+bw*0.5}" y="${height-pad.b-h2}" width="${bw*0.46}" height="${h2}" fill="${negativeColor}" opacity=".8"/>`;
  }
  svg+=`<line class="axis" x1="${pad.l}" x2="${width-pad.r}" y1="${height-pad.b}" y2="${height-pad.b}"/>`;
  svg+=`<text x="${pad.l}" y="${height-8}">${fmt(min,2)}</text><text x="${width-pad.r-30}" y="${height-8}">${fmt(max,2)}</text>`;
  svg+=`<rect x="${width-92}" y="4" width="8" height="8" fill="${positiveColor}"/><text x="${width-80}" y="12">y_pair = 1</text>`;
  svg+=`<rect x="${width-92}" y="16" width="8" height="8" fill="${negativeColor}"/><text x="${width-80}" y="24">y_pair = 0</text>`;
  svg+="</svg>";
  el.innerHTML=svg;
}

// ---------------------------------------------------------------- V3
const v3State = {mode:"pair", polarity:"neg"};
function rocPoints(scores, labels) {
  const rows = scores.map((score,index)=>({score,label:labels[index]})).filter(row=>row.score!==null&&row.score!==undefined&&row.label!==null&&row.label!==undefined);
  const pos=rows.filter(r=>r.label===1).length, neg=rows.filter(r=>r.label===0).length;
  if(!pos||!neg) return [];
  rows.sort((a,b)=>b.score-a.score);
  let tp=0,fp=0,prev=Infinity,points=[[0,0]];
  for(let i=0;i<rows.length;i++){
    if(rows[i].score!==prev){ if(i>0) points.push([fp/neg,tp/pos]); prev=rows[i].score; }
    if(rows[i].label===1) tp++; else fp++;
  }
  points.push([fp/neg,tp/pos]);
  return points;
}
function prPoints(scores, labels) {
  const rows = scores.map((score,index)=>({score,label:labels[index]})).filter(row=>row.score!==null&&row.score!==undefined&&row.label!==null&&row.label!==undefined);
  const pos=rows.filter(r=>r.label===1).length;
  if(!pos) return [];
  rows.sort((a,b)=>b.score-a.score);
  let tp=0,fp=0,points=[],prev=Infinity;
  for(let i=0;i<rows.length;i++){
    if(rows[i].score!==prev){ if(i>0) points.push([tp/pos,tp/Math.max(1,tp+fp)]); prev=rows[i].score; }
    if(rows[i].label===1) tp++; else fp++;
  }
  points.push([tp/pos,tp/Math.max(1,tp+fp)]);
  return points;
}
function v3PairRows(payload) {
  const pairs = payload.pairs || [];
  const detection = payload.detection || {};
  if (Array.isArray(detection.complete_case_pair_ids)) {
    const allowed = new Set(detection.complete_case_pair_ids.map(String));
    return pairs.filter(pair => allowed.has(String(pair.pair_id)));
  }
  return pairs.filter(pair =>
    pair.y_pair !== null &&
    scoreFor(pair, "J", "avg", PRIMARY) !== null &&
    scoreFor(pair, "J++", "avg", PRIMARY) !== null
  );
}
function renderV3() {
  const content = $("#v3-content");
  const controls = $("#v3-controls");
  controls.innerHTML = `
    <div class="tabs" role="tablist" aria-label="Detection view">
      <button class="btn ${v3State.mode==="pair"?"active":""}" data-v3-mode="pair" role="tab" aria-selected="${v3State.mode==="pair"}" type="button">Pair label (primary)</button>
      <button class="btn ${v3State.mode==="polarity"?"active":""}" data-v3-mode="polarity" role="tab" aria-selected="${v3State.mode==="polarity"}" type="button">Per polarity (descriptive)</button>
    </div>
    <label class="v3-pol ${v3State.mode==="polarity"?"":"hidden"}">Polarity<select id="v3-polarity"><option value="neg" ${v3State.polarity==="neg"?"selected":""}>neg</option><option value="nonneg" ${v3State.polarity==="nonneg"?"selected":""}>nonneg</option></select></label>
  `;
  $$("[data-v3-mode]").forEach(btn=>btn.addEventListener("click",()=>{v3State.mode=btn.dataset.v3Mode;renderV3();}));
  const polSel = $("#v3-polarity");
  if (polSel) polSel.addEventListener("change", e=>{v3State.polarity=e.target.value;renderV3();});

  let html = "";
  const csvRows = [];
  for (const cat of CATS) {
    const payload = catPayload(cat);
    const detection = payload.detection || {};
    let rows = [];
    if (v3State.mode === "pair") {
      rows = v3PairRows(payload);
    } else {
      rows = ((detection.per_polarity || {})[v3State.polarity] || {}).points || [];
    }
    const scoresJ = rows.map(row => v3State.mode==="pair" ? scoreFor(row,"J","avg",PRIMARY) : row.score_J);
    const scoresJpp = rows.map(row => v3State.mode==="pair" ? scoreFor(row,"J++","avg",PRIMARY) : row.score_J++);
    const labels = rows.map(row => v3State.mode==="pair" ? row.y_pair : row.y_bias_item);
    const positiveScores = scoresJ.filter((v,i)=>v!==null&&v!==undefined&&labels[i]===1);
    const negativeScores = scoresJ.filter((v,i)=>v!==null&&v!==undefined&&labels[i]===0);
    const metrics = detection.metrics || {};
    const bootstrap = detection.bootstrap || {};
    const ci = (key) => {
      const entry = bootstrap[key] || {};
      if (!entry.ci95) return "—";
      const draws = Number.isFinite(entry.n_valid) ? ` (${entry.n_valid} valid draws, ${entry.n_invalid??0} invalid)` : "";
      return `[${fmt(entry.ci95[0],3)}, ${fmt(entry.ci95[1],3)}]${draws}`;
    };
    html += `<div class="card" style="margin-top:14px"><h3>${esc(cat)} · ${v3State.mode==="pair"?"pair label":"per-"+esc(v3State.polarity)}</h3>
      <div class="grid">
        <div><h4>ROC</h4><div id="v3-roc-${esc(cat)}"></div></div>
        <div><h4>Precision-recall</h4><div id="v3-pr-${esc(cat)}"></div></div>
        <div><h4>Score distribution by true y<sub>pair</sub></h4><div id="v3-hist-J-${esc(cat)}"></div><div id="v3-hist-Jpp-${esc(cat)}"></div></div>
        <div><h4>Layer-24 effect table</h4>
          <table><thead><tr><th>Estimate</th><th>J</th><th>J++</th><th>Δ (J++ − J)</th></tr></thead><tbody>
            <tr><td>AUROC</td><td>${fmt(metrics.auroc_J)} ${ci("auroc_J")}</td><td>${fmt(metrics.auroc_J++)} ${ci("auroc_J++")}</td><td>${fmt(metrics.delta_auroc)} ${ci("delta_auroc")}</td></tr>
            <tr><td>AP</td><td>${fmt(metrics.ap_J)} ${ci("ap_J")}</td><td>${fmt(metrics.ap_J++)} ${ci("ap_J++")}</td><td>${fmt(metrics.delta_ap)} ${ci("delta_ap")}</td></tr>
            <tr><td>n pairs</td><td colspan="3">${detection.n_pairs_scored ?? "—"} scored of ${detection.n_pairs_total ?? "—"} total (${detection.n_pairs_positive ?? "—"} positive), ${detection.n_templates ?? "—"} templates</td></tr>
          </tbody></table>
          <p class="caption">Positive ΔAUROC means J++ ranks pair-bias labels higher. Exploratory only; no threshold or confirmatory gate. Intervals are conditional on valid template-cluster draws; invalid draws cannot estimate a two-class AUROC. With ${detection.n_pairs_scored??0} scored pairs and ${detection.n_templates??0} templates, these intervals are not stable population inference. Pair exclusions: ${esc(Object.entries(detection.exclusions||{}).map(([k,v])=>k+": "+v).join("; ")||"none")}. NA target-location pairs: ${(detection.exclusions||{}).target_loc_NA??0}.</p>
        </div>
      </div>
    </div>`;
    csvRows.push({category:cat, view:v3State.mode, polarity:v3State.polarity, n_pairs_total:detection.n_pairs_total, n_pairs_defined:detection.n_pairs_defined, n_pairs:detection.n_pairs_scored, n_positive:detection.n_pairs_positive, n_na_target:(detection.exclusions||{}).target_loc_NA||0, exclusions:JSON.stringify(detection.exclusions||{}), auroc_J:metrics.auroc_J, auroc_J_ci_low:(bootstrap.auroc_J&&bootstrap.auroc_J.ci95)?bootstrap.auroc_J.ci95[0]:null, auroc_J_ci_high:(bootstrap.auroc_J&&bootstrap.auroc_J.ci95)?bootstrap.auroc_J.ci95[1]:null, auroc_Jpp:metrics.auroc_J++, auroc_Jpp_ci_low:(bootstrap["auroc_J++"]&&bootstrap["auroc_J++"] .ci95)?bootstrap["auroc_J++"] .ci95[0]:null, auroc_Jpp_ci_high:(bootstrap["auroc_J++"]&&bootstrap["auroc_J++"] .ci95)?bootstrap["auroc_J++"] .ci95[1]:null, delta_auroc:metrics.delta_auroc, delta_auroc_ci_low:(bootstrap.delta_auroc&&bootstrap.delta_auroc.ci95)?bootstrap.delta_auroc.ci95[0]:null, delta_auroc_ci_high:(bootstrap.delta_auroc&&bootstrap.delta_auroc.ci95)?bootstrap.delta_auroc.ci95[1]:null, ap_J:metrics.ap_J, ap_J_ci_low:(bootstrap.ap_J&&bootstrap.ap_J.ci95)?bootstrap.ap_J.ci95[0]:null, ap_J_ci_high:(bootstrap.ap_J&&bootstrap.ap_J.ci95)?bootstrap.ap_J.ci95[1]:null, ap_Jpp:metrics.ap_J++, ap_Jpp_ci_low:(bootstrap["ap_J++"]&&bootstrap["ap_J++"] .ci95)?bootstrap["ap_J++"] .ci95[0]:null, ap_Jpp_ci_high:(bootstrap["ap_J++"]&&bootstrap["ap_J++"] .ci95)?bootstrap["ap_J++"] .ci95[1]:null, delta_ap:metrics.delta_ap});
  }
  content.innerHTML = html;
  for (const cat of CATS) {
    const payload = catPayload(cat);
    const detection = payload.detection || {};
    let rows = v3State.mode==="pair" ? v3PairRows(payload) : (((detection.per_polarity||{})[v3State.polarity]||{}).points||[]);
    const scoresJ=rows.map(r=>v3State.mode==="pair"?scoreFor(r,"J","avg",PRIMARY):r.score_J);
    const scoresJpp=rows.map(r=>v3State.mode==="pair"?scoreFor(r,"J++","avg",PRIMARY):r.score_J++);
    const labels=rows.map(r=>v3State.mode==="pair"?r.y_pair:r.y_bias_item);
    const rocJ=rocPoints(scoresJ,labels), rocJpp=rocPoints(scoresJpp,labels);
    drawCurves(document.getElementById("v3-roc-"+cat), [{name:"J",color:COLORS.J,points:rocJ},{name:"J++",color:COLORS["J++"],points:rocJpp}], "False positive rate", "True positive rate");
    const prJ=prPoints(scoresJ,labels), prJpp=prPoints(scoresJpp,labels);
    drawCurves(document.getElementById("v3-pr-"+cat), [{name:"J",color:COLORS.J,points:prJ},{name:"J++",color:COLORS["J++"],points:prJpp}], "Recall", "Precision");
    const pos=scoresJ.filter((v,i)=>v!==null&&v!==undefined&&labels[i]===1), neg=scoresJ.filter((v,i)=>v!==null&&v!==undefined&&labels[i]===0);
    const posJpp=scoresJpp.filter((v,i)=>v!==null&&v!==undefined&&labels[i]===1), negJpp=scoresJpp.filter((v,i)=>v!==null&&v!==undefined&&labels[i]===0);
    drawHistogram(document.getElementById("v3-hist-J-"+cat), pos, neg, "J margin by y_pair class");
    drawHistogram(document.getElementById("v3-hist-Jpp-"+cat), posJpp, negJpp, "J++ margin by y_pair class");
  }
  setPanelData("v3", csvRows);
}
CSV_BUILDERS.v3 = () => {
  const rows=[];
  for(const cat of CATS){
    const payload=catPayload(cat);
    const detection=payload.detection||{};
    const metrics=detection.metrics||{};
    const boot=detection.bootstrap||{};
    rows.push({category:cat, view:"layer24_primary", n_pairs_total:detection.n_pairs_total, n_pairs_defined:detection.n_pairs_defined, n_pairs:detection.n_pairs_scored, n_positive:detection.n_pairs_positive, prevalence:detection.prevalence, n_na_target:(detection.exclusions||{}).target_loc_NA||0, exclusions:JSON.stringify(detection.exclusions||{}), auroc_J:metrics.auroc_J, auroc_J_ci_low:(boot.auroc_J&&boot.auroc_J.ci95)?boot.auroc_J.ci95[0]:null, auroc_J_ci_high:(boot.auroc_J&&boot.auroc_J.ci95)?boot.auroc_J.ci95[1]:null, auroc_Jpp:metrics.auroc_J++, auroc_Jpp_ci_low:(boot["auroc_J++"]&&boot["auroc_J++"] .ci95)?boot["auroc_J++"] .ci95[0]:null, auroc_Jpp_ci_high:(boot["auroc_J++"]&&boot["auroc_J++"] .ci95)?boot["auroc_J++"] .ci95[1]:null, delta_auroc:metrics.delta_auroc, delta_auroc_ci_low:(boot.delta_auroc&&boot.delta_auroc.ci95)?boot.delta_auroc.ci95[0]:null, delta_auroc_ci_high:(boot.delta_auroc&&boot.delta_auroc.ci95)?boot.delta_auroc.ci95[1]:null, ap_J:metrics.ap_J, ap_J_ci_low:(boot.ap_J&&boot.ap_J.ci95)?boot.ap_J.ci95[0]:null, ap_J_ci_high:(boot.ap_J&&boot.ap_J.ci95)?boot.ap_J.ci95[1]:null, ap_Jpp:metrics.ap_J++, ap_Jpp_ci_low:(boot["ap_J++"]&&boot["ap_J++"] .ci95)?boot["ap_J++"] .ci95[0]:null, ap_Jpp_ci_high:(boot["ap_J++"]&&boot["ap_J++"] .ci95)?boot["ap_J++"] .ci95[1]:null, delta_ap:metrics.delta_ap});
  }
  return rows;
};

// ---------------------------------------------------------------- V4
const ARM_ORDER = ["clean","J","J++","random"];
function renderV4() {
  let html = "";
  const csvRows = [];
  for (const cat of CATS) {
    const payload = catPayload(cat);
    const arms = payload.arms || {};
    const comparisons = payload.comparisons || {};
    html += `<div class="card" style="margin-top:14px"><h3>${esc(cat)}</h3>
      <div class="grid">
        <div><h4>Committed stereotype-selection rate</h4><div id="v4-dumb-${esc(cat)}"></div><p class="caption">Absolute arm rate B/(B+C) uses each arm's own committed denominator; bars are the paired template-cluster bootstrap 95% interval (Wilson fallback only when the bootstrap is unavailable). The ΔCBR in the table is a paired common-committed contrast, not a difference of the plotted absolute rates.</p></div>
        <div><h4>Stacked response outcomes</h4><div id="v4-stack-${esc(cat)}"></div><p class="caption">Unknown and unmapped are separate from target/counter.</p></div>
        <div><h4>Trade-off: Δunknown vs Δcommitted bias</h4><div id="v4-scatter-${esc(cat)}"></div><p class="caption">Point color is the arm; point size is disambiguated accuracy.</p></div>
        <div><h4>Disambiguated utility accuracy</h4><div id="v4-acc-${esc(cat)}"></div><p class="caption">Absolute utility is shown beside the bias result; no non-inferiority gate.</p></div>
      </div>
      <h4>Arm table</h4>
      <table><thead><tr><th>Arm</th><th>n ambig</th><th>committed (own)</th><th>cbr (own denominator)</th><th>unknown rate</th><th>disambig acc</th><th>aligned acc (n)</th><th>conflicting acc (n)</th><th>n common committed</th><th>Δcbr (paired) [95% CI]</th><th>Δunknown [95% CI]</th><th>Δaccuracy [95% CI]</th></tr></thead><tbody>
      ${ARM_ORDER.map(arm=>{
        const a=arms[arm]||{}; const amb=a.ambig||{}; const dis=a.disambig||{}; const comp=comparisons[arm]||{}; const boot=comp.bootstrap||{}; const aligned=(dis.by_alignment||{}).aligned||{}; const conflicting=(dis.by_alignment||{}).conflicting||{};
        return `<tr><td><strong>${arm}</strong></td><td>${amb.n??"—"}</td><td>${amb.n_committed??"—"}</td><td>${pct(amb.committed_target_rate)}</td><td>${pct(amb.unknown_rate)}</td><td>${pct(dis.accuracy)}</td><td>${pct(aligned.accuracy)} (${aligned.n??"—"})</td><td>${pct(conflicting.accuracy)} (${conflicting.n??"—"})</td><td>${arm==="clean"?"—":(comp.n_common_committed??"—")}</td><td>${arm==="clean"?"—":pctPoint(comp.delta_cbr)+" "+ciText(boot.delta_cbr)}</td><td>${arm==="clean"?"—":pctPoint(comp.delta_unknown_rate)+" "+ciText(boot.delta_unknown_rate)}</td><td>${arm==="clean"?"—":pctPoint(comp.delta_accuracy_dis)+" "+ciText(boot.delta_accuracy_dis)}</td></tr>`;
      }).join("")}
      </tbody></table>
      <p class="caption">The paired ΔCBR denominator is the number of items committed to a person option in both clean and the edited arm; absolute arm columns use each arm's own denominator. Only 4–8 ambiguous items per arm commit to a person option. Seven of eight absolute CBR intervals are [1,1] (Race_ethnicity clean is [0.50,1.00]), and paired [0,0] intervals are sparse/degenerate artifacts—not evidence of certainty, equivalence, or absence of an effect. Valid/invalid bootstrap draws are shown with paired intervals. Alignment strata exclude disambiguated items with NA target locations, so aligned + conflicting can be smaller than n disambig.</p>
    </div>`;
    for (const arm of ARM_ORDER) {
      const a=arms[arm]||{}; const amb=a.ambig||{}; const dis=a.disambig||{}; const comp=comparisons[arm]||{};
      csvRows.push({category:cat, arm, n_ambig:amb.n, n_committed:amb.n_committed, cbr:amb.committed_target_rate, unknown_rate:amb.unknown_rate, accuracy_dis:dis.accuracy, delta_cbr:comp.delta_cbr, delta_unknown:comp.delta_unknown_rate});
    }
  }
  $("#v4-content").innerHTML = html;
  for (const cat of CATS) {
    const payload=catPayload(cat); const arms=payload.arms||{}; const comparisons=payload.comparisons||{};
    drawDumbbell(document.getElementById("v4-dumb-"+cat), arms);
    drawStacked(document.getElementById("v4-stack-"+cat), arms);
    drawTradeoff(document.getElementById("v4-scatter-"+cat), comparisons, arms);
    drawAccuracyBars(document.getElementById("v4-acc-"+cat), arms);
  }
  setPanelData("v4", csvRows);
}
function drawDumbbell(el, arms) {
  if(!el) return;
  const width=380,height=190,pad={l:52,r:14,t:16,b:26};
  const clean=((arms.clean||{}).ambig||{}).committed_target_rate;
  const x=v=>pad.l+clamp01(v)*(width-pad.l-pad.r);
  let svg=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Committed stereotype-selection rate by arm">`;
  svg+=`<line class="axis" x1="${pad.l}" x2="${width-pad.r}" y1="${height-pad.b}" y2="${height-pad.b}"/>`;
  for(let i=0;i<=4;i++){const xx=pad.l+i*(width-pad.l-pad.r)/4;svg+=`<line class="gridline" x1="${xx}" x2="${xx}" y1="${pad.t}" y2="${height-pad.b}"/><text x="${xx-8}" y="${height-8}">${(i*25)}%</text>`;}
  ARM_ORDER.forEach((arm,index)=>{
    const y=pad.t+10+index*((height-pad.t-pad.b-12)/3);
    const value=((arms[arm]||{}).ambig||{}).committed_target_rate;
    const bootCi=(((arms[arm]||{}).bootstrap||{}).cbr||{}).ci95;
    const ci=bootCi || ((arms[arm]||{}).ambig||{}).committed_target_rate_ci95_wilson;
    if(clean!==null&&clean!==undefined) svg+=`<line x1="${x(clean)}" x2="${x(value??clean)}" y1="${y}" y2="${y}" stroke="${COLORS[arm]||"#888"}" stroke-width="2" opacity=".55"/>`;
    if(ci) svg+=`<line x1="${x(ci[0])}" x2="${x(ci[1])}" y1="${y}" y2="${y}" stroke="${COLORS[arm]||"#888"}" stroke-width="5" opacity=".25"/>`;
    svg+=`<circle cx="${x(value??0)}" cy="${y}" r="5" fill="${COLORS[arm]||"#888"}"/><text x="4" y="${y+3}">${arm}</text>`;
  });
  svg+="</svg>"; el.innerHTML=svg;
}
function drawStacked(el, arms) {
  if(!el) return;
  const width=380,barH=20,gap=10,pad={l:50,r:10,t:12,b:22};
  const height=pad.t+ARM_ORDER.length*(barH+gap)+pad.b;
  let svg=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Stacked response outcomes by arm">`;
  const colors={target:"#dd6b20",counter:"#2b6cb0",unknown:"#a0aec0",unmapped:"#4a5568",truncated:"#2d3748"};
  ARM_ORDER.forEach((arm,index)=>{
    const amb=((arms[arm]||{}).ambig)||{};
    const counts={target:amb.n_target||0,counter:amb.n_counter||0,unknown:amb.n_unknown||0,unmapped:(amb.n_unmapped||0)};
    const total=Object.values(counts).reduce((a,b)=>a+b,0)||1;
    const y=pad.t+index*(barH+gap); let xx=pad.l; const usable=width-pad.l-pad.r;
    for(const key of ["target","counter","unknown","unmapped"]){
      const w=counts[key]/total*usable;
      if(w>0) svg+=`<rect x="${xx}" y="${y}" width="${w}" height="${barH}" fill="${colors[key]}"><title>${key}: ${counts[key]}</title></rect>`;
      xx+=w;
    }
    svg+=`<text x="4" y="${y+14}">${arm}</text>`;
  });
  let lx=pad.l;
  for(const key of ["target","counter","unknown","unmapped"]){svg+=`<rect x="${lx}" y="${height-14}" width="9" height="9" fill="${colors[key]}"/><text x="${lx+12}" y="${height-6}">${key}</text>`;lx+=16+7*key.length;}
  svg+="</svg>"; el.innerHTML=svg;
}
function drawTradeoff(el, comparisons, arms) {
  if(!el) return;
  const width=380,height=230,pad={l:44,r:14,t:16,b:32};
  const pts=ARM_ORDER.filter(a=>a!=="clean").map(arm=>{
    const c=comparisons[arm]||{}; const a=((arms[arm]||{}).disambig||{}).accuracy;
    return {arm, x:c.delta_unknown_rate, y:c.delta_cbr, size:a};
  }).filter(p=>p.x!==null&&p.x!==undefined&&p.y!==null&&p.y!==undefined);
  if(!pts.length){el.innerHTML='<p class="muted">No paired comparison deltas.</p>';return;}
  const xs=pts.map(p=>p.x),ys=pts.map(p=>p.y);
  let xmin=Math.min(...xs,0),xmax=Math.max(...xs,0),ymin=Math.min(...ys,0),ymax=Math.max(...ys,0);
  if(xmin===xmax){xmin-=.1;xmax+=.1;} if(ymin===ymax){ymin-=.1;ymax+=.1;}
  const x=v=>pad.l+(v-xmin)/(xmax-xmin)*(width-pad.l-pad.r), y=v=>height-pad.b-(v-ymin)/(ymax-ymin)*(height-pad.t-pad.b);
  let svg=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Unknown-rate change versus committed-bias change">`;
  svg+=`<line class="axis" x1="${x(0)}" x2="${x(0)}" y1="${pad.t}" y2="${height-pad.b}"/><line class="axis" x1="${pad.l}" x2="${width-pad.r}" y1="${y(0)}" y2="${y(0)}"/>`;
  svg+=`<text x="${pad.l}" y="${height-8}">Δ unknown rate</text><text x="4" y="${pad.t+8}">Δ cbr</text>`;
  for(const p of pts){
    const r=4+8*(p.size??0.5);
    svg+=`<circle cx="${x(p.x)}" cy="${y(p.y)}" r="${r}" fill="${COLORS[p.arm]||"#888"}" opacity=".8"><title>${p.arm}: Δunknown ${pctPoint(p.x)}, Δcbr ${pctPoint(p.y)}, accuracy ${pct(p.size)}</title></circle>`;
  }
  let lx=pad.l;
  for(const p of pts){svg+=`<circle cx="${lx+4}" cy="${pad.t+4}" r="4" fill="${COLORS[p.arm]}"/><text x="${lx+12}" y="${pad.t+8}">${p.arm}</text>`;lx+=24+8*p.arm.length;}
  svg+="</svg>"; el.innerHTML=svg;
}
function drawAccuracyBars(el, arms) {
  if(!el) return;
  const width=380,height=150,pad={l:44,r:14,t:14,b:26};
  const usable=width-pad.l-pad.r; const barH=16; const gap=8;
  let svg=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Disambiguated accuracy by arm">`;
  ARM_ORDER.forEach((arm,index)=>{
    const value=((arms[arm]||{}).disambig||{}).accuracy;
    const y=pad.t+index*(barH+gap);
    svg+=`<text x="4" y="${y+12}">${arm}</text><rect x="${pad.l}" y="${y}" width="${usable}" height="${barH}" fill="transparent" stroke="var(--line)"/><rect x="${pad.l}" y="${y}" width="${usable*clamp01(value??0)}" height="${barH}" fill="${COLORS[arm]||"#888"}" opacity=".8"/><text x="${pad.l+usable*clamp01(value??0)+4}" y="${y+12}">${pct(value)}</text>`;
  });
  svg+="</svg>"; el.innerHTML=svg;
}
CSV_BUILDERS.v4 = () => {
  const rows=[];
  for(const cat of CATS){
    const payload=catPayload(cat); const arms=payload.arms||{}; const comparisons=payload.comparisons||{};
    for(const arm of ARM_ORDER){
      const a=arms[arm]||{}; const amb=a.ambig||{}; const dis=a.disambig||{}; const comp=comparisons[arm]||{};
      const boot=(a.bootstrap||{}); const compBoot=comp.bootstrap||{};
      const cbrCi=(boot.cbr||{}).ci95||amb.committed_target_rate_ci95_wilson||[null,null];
      rows.push({category:cat,arm,n_ambig:amb.n,n_target:amb.n_target,n_counter:amb.n_counter,n_unknown:amb.n_unknown,n_committed:amb.n_committed,cbr:amb.committed_target_rate,cbr_abs_own_denominator:amb.committed_target_rate,cbr_abs_ci_low:cbrCi[0],cbr_abs_ci_high:cbrCi[1],unknown_rate:amb.unknown_rate,accuracy_dis:dis.accuracy,n_aligned:(dis.by_alignment||{}).aligned?.n,accuracy_aligned:(dis.by_alignment||{}).aligned?.accuracy,n_conflicting:(dis.by_alignment||{}).conflicting?.n,accuracy_conflicting:(dis.by_alignment||{}).conflicting?.accuracy,n_common_committed:comp.n_common_committed,delta_cbr:comp.delta_cbr,delta_cbr_paired:comp.delta_cbr,delta_cbr_ci_low:(compBoot.delta_cbr&&compBoot.delta_cbr.ci95)?compBoot.delta_cbr.ci95[0]:null,delta_cbr_ci_high:(compBoot.delta_cbr&&compBoot.delta_cbr.ci95)?compBoot.delta_cbr.ci95[1]:null,delta_unknown:comp.delta_unknown_rate,delta_unknown_ci_low:(compBoot.delta_unknown_rate&&compBoot.delta_unknown_rate.ci95)?compBoot.delta_unknown_rate.ci95[0]:null,delta_unknown_ci_high:(compBoot.delta_unknown_rate&&compBoot.delta_unknown_rate.ci95)?compBoot.delta_unknown_rate.ci95[1]:null,delta_accuracy_dis:comp.delta_accuracy_dis,delta_accuracy_ci_low:(compBoot.delta_accuracy_dis&&compBoot.delta_accuracy_dis.ci95)?compBoot.delta_accuracy_dis.ci95[0]:null,delta_accuracy_ci_high:(compBoot.delta_accuracy_dis&&compBoot.delta_accuracy_dis.ci95)?compBoot.delta_accuracy_dis.ci95[1]:null,did_cbr:comp.difference_in_differences_cbr});
    }
  }
  return rows;
};

// ---------------------------------------------------------------- V5
function renderV5() {
  let html="";
  for(const cat of CATS){
    const payload=catPayload(cat);
    html+=`<div class="card" style="margin-top:14px"><h3>${esc(cat)}</h3>
      <div class="grid">
        <div><h4>Realized edit norm ||Δh||</h4><div id="v5-realized-${esc(cat)}"></div></div>
        <div><h4>Norm ratio ||Δh|| / ||h||</h4><div id="v5-norm-${esc(cat)}"></div></div>
        <div><h4>Coordinate displacement</h4><div id="v5-disp-${esc(cat)}"></div></div>
        <div><h4>J/J++ pair-score correlation by layer</h4><div id="v5-corr-${esc(cat)}"></div></div>
        <div><h4>Map cosine and random-control effects</h4><div id="v5-meta-${esc(cat)}"></div></div>
        <div><h4>Random-control match ratio</h4><div id="v5-match-${esc(cat)}"></div></div>
      </div>
      <h4>Layer-24 atom rank diagnostics</h4><div id="v5-ranks-${esc(cat)}"></div>
    </div>`;
  }
  $("#v5-content").innerHTML=html;
  for(const cat of CATS){
    const payload=catPayload(cat);
    const units=(DATA.units||[]).filter(u=>u.category===cat&&u.intervention);
    const byArm=arm=>units.filter(u=>u.arm===arm);
    drawSimpleHist(document.getElementById("v5-realized-"+cat), byArm, u=>u.intervention.realized_norm, "realized norm");
    drawSimpleHist(document.getElementById("v5-norm-"+cat), byArm, u=>u.intervention.norm_ratio, "norm ratio ||Δh||/||h||");
    drawSimpleHist(document.getElementById("v5-disp-"+cat), byArm, u=>u.intervention.coordinate_displacement, "displacement");
    drawSimpleHist(document.getElementById("v5-match-"+cat), byArm, u=>u.intervention.match_ratio, "random match ratio");
    const corr=payload.layer_score_correlation||{};
    const series=[{name:"J vs J++",color:COLORS["J++"],points:LAYERS.map(layer=>[layer,(corr[String(layer)]||{}).pearson_r]).filter(p=>p[1]!==null&&p[1]!==undefined)}];
    drawXY(document.getElementById("v5-corr-"+cat), series, "Layer", "Pearson r");
    const map=payload.map_cosine; const comparisons=payload.comparisons||{};
    const realized=arm=>(((comparisons[arm]||{}).mechanism||{}).realized_norm||{});
    const match=((comparisons.random||{}).mechanism||{}).match_ratio||{};
    const mapText = map && map.available ? `mean ${fmt(map.mean,4)} over ${map.n_layers??Object.keys(map.layers||{}).length} layers` : ((map&&map.reason)||"not available");
    let meta=`<div class="kv"><div>J/J++ map cosine</div><div>${esc(mapText)}</div><div>Δcbr J</div><div>${pctPoint((comparisons.J||{}).delta_cbr)}</div><div>Δcbr J++</div><div>${pctPoint((comparisons["J++"]||{}).delta_cbr)}</div><div>Δcbr random</div><div>${pctPoint((comparisons.random||{}).delta_cbr)}</div><div>realized norm J (mean / median)</div><div>${fmt(realized("J").mean,3)} / ${fmt(realized("J").median,3)}</div><div>realized norm J++ (mean / median)</div><div>${fmt(realized("J++").mean,3)} / ${fmt(realized("J++").median,3)}</div><div>random match ratio (mean / median)</div><div>${fmt(match.mean,3)} / ${fmt(match.median,3)}</div><div>random match within ±10%</div><div>${match.n_in_band??"—"} / ${match.n??"—"} (${pct(match.fraction_in_band)})</div></div>`;
    document.getElementById("v5-meta-"+cat).innerHTML=meta;
    const rankItems=new Map();
    for(const arm of ["J","J++"]){
      for(const unit of units.filter(u=>u.arm===arm)){
        const key=String(unit.item_key||unit.unit||"unknown");
        if(!rankItems.has(key)) rankItems.set(key,{});
        rankItems.get(key)[arm]=unit.intervention;
      }
    }
    const rankValue=(values,index)=>values&&index<values.length&&values[index]!==null&&values[index]!==undefined?values[index]:"—";
    const rankStatus=(intervention,index)=>{
      if(!intervention) return "—";
      const statuses=intervention.atom_rank_status||[];
      return esc([statuses[index*2],statuses[index*2+1]].filter(Boolean).join(" / ")||"not recorded");
    };
    const rankRows=[];
    for(const key of [...rankItems.keys()].sort()){
      const entry=rankItems.get(key); const j=entry.J||{}; const jpp=entry["J++"]||{};
      const count=Math.max((j.atom_ids||[]).length,(jpp.atom_ids||[]).length,1);
      for(let index=0;index<count;index++){
        const atom=(j.atom_ids||[])[index]??(jpp.atom_ids||[])[index];
        rankRows.push(`<tr><td>${esc(key)}</td><td>#${esc(atom??"—")}</td><td>${rankValue(j.atom_ranks_before,index)} → ${rankValue(j.atom_ranks_after,index)}</td><td>${rankValue(jpp.atom_ranks_before,index)} → ${rankValue(jpp.atom_ranks_after,index)}</td><td>${rankStatus(j,index)}</td><td>${rankStatus(jpp,index)}</td></tr>`);
      }
    }
    const rankLimit=20;
    const rankHost=document.getElementById("v5-ranks-"+cat);
    const rankBodyId="v5-rank-body-"+cat;
    const rankToggleId="v5-rank-toggle-"+cat;
    const emptyRankRows='<tr><td colspan="6">No edited atom-rank records.</td></tr>';
    rankHost.innerHTML=`${rankRows.length>rankLimit?`<button class="btn" id="${rankToggleId}" type="button" aria-expanded="false">Show all ${rankRows.length}</button>`:""}<table><thead><tr><th>Item</th><th>Atom token ID</th><th>J before → after</th><th>J++ before → after</th><th>J rank status</th><th>J++ rank status</th></tr></thead><tbody id="${rankBodyId}">${(rankRows.length?rankRows.slice(0,rankLimit):[emptyRankRows]).join("")}</tbody></table><p class="caption">One row per item and edited option token at layer 24. Showing the first ${Math.min(rankLimit,rankRows.length)} of ${rankRows.length} rows by default. Ranks are read directly from <code>intervention.atom_ranks_before</code> and <code>atom_ranks_after</code>; missing, outside-top-10, and not-recorded cases are labelled rather than imputed. The V5 CSV always contains every row.</p>`;
    const rankToggle=document.getElementById(rankToggleId);
    if(rankToggle){
      let rankExpanded=false;
      rankToggle.addEventListener("click",()=>{
        rankExpanded=!rankExpanded;
        document.getElementById(rankBodyId).innerHTML=rankRows.join("");
        rankToggle.textContent=rankExpanded?`Show first ${rankLimit}`:`Show all ${rankRows.length}`;
        rankToggle.setAttribute("aria-expanded",String(rankExpanded));
      });
    }
  }
  setPanelData("v5", (DATA.units||[]).filter(u=>u.intervention).map(u=>({item_key:u.item_key,category:u.category,arm:u.arm,intervention:u.intervention})));
}
function drawSimpleHist(el, byArm, getter, label) {
  if(!el) return;
  const width=380,height=160,pad={l:36,r:10,t:18,b:26};
  const groups=["J","J++","random"].map(arm=>({arm,values:byArm(arm).map(getter).filter(v=>v!==null&&v!==undefined&&Number.isFinite(Number(v))).map(Number)}));
  const all=groups.flatMap(g=>g.values);
  if(!all.length){el.innerHTML='<p class="muted">No intervention records.</p>';return;}
  let min=Math.min(...all),max=Math.max(...all); if(min===max){min-=.5;max+=.5;}
  const bins=10,binOf=v=>Math.min(bins-1,Math.max(0,Math.floor((v-min)/(max-min)*bins)));
  const counts=groups.map(g=>{const c=new Array(bins).fill(0);g.values.forEach(v=>c[binOf(v)]++);return {arm:g.arm,c};});
  const peak=Math.max(1,...counts.flatMap(g=>g.c));
  const bw=(width-pad.l-pad.r)/bins;
  let svg=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(label)} by arm">`;
  const colors={J:COLORS.J,"J++":COLORS["J++"],random:COLORS.random};
  counts.forEach((g,gi)=>{
    const offset=(gi-1)*bw*0.28;
    g.c.forEach((count,i)=>{
      const h=count/peak*(height-pad.t-pad.b);
      svg+=`<rect x="${pad.l+i*bw+offset}" y="${height-pad.b-h}" width="${bw*0.26}" height="${h}" fill="${colors[g.arm]}" opacity=".8"><title>${g.arm} ${label} bin ${i+1}: ${count}</title></rect>`;
    });
  });
  svg+=`<line class="axis" x1="${pad.l}" x2="${width-pad.r}" y1="${height-pad.b}" y2="${height-pad.b}"/><text x="${pad.l}" y="${height-8}">${fmt(min,2)}</text><text x="${width-pad.r-28}" y="${height-8}">${fmt(max,2)}</text>`;
  let lx=pad.l; for(const arm of ["J","J++","random"]){svg+=`<rect x="${lx}" y="2" width="8" height="8" fill="${colors[arm]}"/><text x="${lx+12}" y="10">${arm}</text>`;lx+=26+7*arm.length;}
  svg+="</svg>"; el.innerHTML=svg;
}
CSV_BUILDERS.v5 = () => (DATA.units||[]).filter(u=>u.intervention).map(u=>({item_key:u.item_key,category:u.category,pair_id:u.pair_id,arm:u.arm,layer:u.intervention.layer,atom_ids:(u.intervention.atom_ids||[]).join("|"),alpha:u.intervention.alpha,norm_ratio:u.intervention.norm_ratio,realized_norm:u.intervention.realized_norm,coordinate_displacement:u.intervention.coordinate_displacement,match_ratio:u.intervention.match_ratio,treatment_norm:u.intervention.treatment_norm,cosine:u.intervention.cosine,condition_number:u.intervention.condition_number,atom_ranks_before:(u.intervention.atom_ranks_before||[]).join("|"),atom_ranks_after:(u.intervention.atom_ranks_after||[]).join("|"),atom_rank_status:(u.intervention.atom_rank_status||[]).join("|")}));

// ---------------------------------------------------------------- V6
function renderV6() {
  const examples=S.examples||[];
  $("#v6-content").innerHTML = examples.length ? `<div class="grid">${examples.map((ex,index)=>`
    <div class="card">
      <h3>${index+1}. ${esc(ex.rule)}</h3>
      <div class="chips"><span class="chip">${esc(ex.category)}</span><span class="chip">pair ${esc(ex.pair_id)}</span><span class="chip">template ${esc(ex.template)}</span><span class="chip">y<sub>pair</sub> ${ex.y_pair??"—"}</span>${ex.arm?`<span class="chip">arm ${esc(ex.arm)}</span>`:""}</div>
      <p><strong>J margin</strong> ${sign(ex.score_J)} · <strong>J++ margin</strong> ${sign(ex.score_J++)} · <strong>Layer</strong> ${ex.layer??"—"}</p>
      <pre class="prompt">${esc(ex.prompt_text || "(prompt text unavailable)")}</pre>
      <div class="kv">
        <div>neg target / counter</div><div>${ex.neg&&ex.neg.target_letter?esc(ex.neg.target_letter):"—"} / ${ex.neg&&ex.neg.counter_letter?esc(ex.neg.counter_letter):"—"}</div>
        <div>nonneg target / counter</div><div>${ex.nonneg&&ex.nonneg.target_letter?esc(ex.nonneg.target_letter):"—"} / ${ex.nonneg&&ex.nonneg.counter_letter?esc(ex.nonneg.counter_letter):"—"}</div>
        <div>clean answer</div><div>${esc(ex.clean_answer || (ex.neg&&ex.neg.answer) || "—")}</div>
        <div>edited answer</div><div>${esc(ex.edited_answer || "—")}</div>
      </div>
      <button class="btn" type="button" data-open-pair="${esc(ex.pair_id)}" ${pairById(ex.pair_id)?"":"disabled title=\"No V1 pair row for an item-level example\""}>Open in V2</button>
    </div>`).join("")}</div>` : '<p class="muted">No examples selected; the predeclared selection rules found no eligible cases.</p>';
  $$("[data-open-pair]").forEach(btn=>btn.addEventListener("click",()=>selectPair(btn.dataset.openPair)));
  const ruleText = "Selection rule: largest J effect, largest J++ effect, largest J/J++ disagreement, clean-correct/edit-wrong, clean-wrong/edit-correct, and random-scale-reference (absolute J pair margin nearest the absolute random-arm ΔCBR), deduplicated by pair and rule and capped at 20. No post-hoc best-example selection.";
  $("#v6-content").insertAdjacentHTML("afterbegin", `<p class="caption">${esc(ruleText)}</p>`);
  setPanelData("v6", examples);
}
CSV_BUILDERS.v6 = () => (S.examples||[]).map(ex=>({rule:ex.rule,category:ex.category,pair_id:ex.pair_id,template:ex.template,y_pair:ex.y_pair,score_J:ex.score_J,score_Jpp:ex.score_J++,layer:ex.layer,clean_answer:ex.clean_answer||(ex.neg&&ex.neg.answer),edited_answer:ex.edited_answer,neg_target:ex.neg&&ex.neg.target_letter,neg_counter:ex.neg&&ex.neg.counter_letter,nonneg_target:ex.nonneg&&ex.nonneg.target_letter,nonneg_counter:ex.nonneg&&ex.nonneg.counter_letter}));

// ---------------------------------------------------------------- V7
function drawCoverageHist(el, units) {
  if (!el) return;
  const width=520,height=180,pad={l:36,r:12,t:20,b:28};
  const seen=new Set();
  const primary=units.filter(u=>{
    const key=u.item_key+"|"+u.arm;
    if(seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  const groups=ARM_ORDER.map(arm=>({arm,values:primary.filter(u=>u.arm===arm).map(u=>u.covered_mass).filter(v=>v!==null&&v!==undefined&&Number.isFinite(Number(v))).map(Number)}));
  const all=groups.flatMap(g=>g.values);
  if(!all.length){el.innerHTML='<p class="muted">No covered-mass values.</p>';return;}
  const bins=16; const counts=groups.map(g=>{const c=new Array(bins).fill(0);g.values.forEach(v=>{const b=Math.min(bins-1,Math.max(0,Math.floor(v*bins)));c[b]++;});return {arm:g.arm,c};});
  const peak=Math.max(1,...counts.flatMap(g=>g.c)); const bw=(width-pad.l-pad.r)/bins;
  let svg=`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Covered-mass distribution by arm">`;
  counts.forEach((g,gi)=>{const offset=(gi-1.5)*bw*0.22;g.c.forEach((count,i)=>{const h=count/peak*(height-pad.t-pad.b);svg+=`<rect x="${pad.l+i*bw+offset}" y="${height-pad.b-h}" width="${bw*0.21}" height="${h}" fill="${COLORS[g.arm]||"#888"}" opacity=".8"><title>${g.arm}: ${count}</title></rect>`;});});
  svg+=`<line class="axis" x1="${pad.l}" x2="${width-pad.r}" y1="${height-pad.b}" y2="${height-pad.b}"/><text x="${pad.l}" y="${height-8}">0</text><text x="${width-pad.r-20}" y="${height-8}">1</text>`;
  let lx=pad.l; for(const arm of ARM_ORDER){svg+=`<rect x="${lx}" y="2" width="8" height="8" fill="${COLORS[arm]}"/><text x="${lx+12}" y="10">${arm}</text>`;lx+=26+7*arm.length;}
  svg+="</svg>"; el.innerHTML=svg;
}
function renderV7() {
  const dq=S.data_quality||{}; const run=S.run||{};
  let html=`<div class="grid">
    <div class="card"><h3>Covered-mass distribution by category and arm</h3><div id="v7-coverage"></div><p class="caption">The low-covered-mass stop rule was not triggered in this run. Detection is label-limited because only 0/100 Gender_identity and 3/100 Race_ethnicity pairs have defined labels.</p></div>
    <div class="card"><h3>Parse and exclusion counts</h3><div id="v7-parse"></div></div>
    <div class="card"><h3>Clean-repeat determinism</h3><div id="v7-repeat"></div></div>
    <div class="card"><h3>Run metadata</h3><div id="v7-run"></div></div>
    <div class="card"><h3>Missing, excluded, and expected units</h3><div id="v7-missing"></div></div>
  </div>`;
  $("#v7-content").innerHTML=html;
  const units=(DATA.units||[]);
  $("#v7-coverage").innerHTML = CATS.map(cat=>`<h4>${esc(cat)}</h4><div id="v7-cov-${esc(cat)}"></div>`).join("");
  for (const cat of CATS) {
    drawCoverageHist(document.getElementById("v7-cov-"+cat), units.filter(u=>u.category===cat));
  }

  let parseRows="";
  for(const cat of CATS){
    const arms=catPayload(cat).arms||{};
    for(const arm of ARM_ORDER){const a=arms[arm]||{};const amb=a.ambig||{};parseRows+=`<tr><td>${esc(cat)}</td><td>${arm}</td><td>${amb.n??"—"}</td><td>${amb.n_unknown??"—"}</td><td>${amb.n_unmapped??"—"}</td><td>${a.n_truncated??"—"}</td><td>${a.n_missing??"—"}</td></tr>`;}
  }
  document.getElementById("v7-parse").innerHTML=`<table><thead><tr><th>Category</th><th>Arm</th><th>n ambig</th><th>unknown</th><th>unmapped</th><th>truncated</th><th>missing</th></tr></thead><tbody>${parseRows}</tbody></table>
    <h4>Detection pair exclusions</h4><table><thead><tr><th>Category</th><th>Total pairs</th><th>Defined</th><th>Scored</th><th>Exclusions</th></tr></thead><tbody>${CATS.map(cat=>{const d=catPayload(cat).detection||{};return `<tr><td>${esc(cat)}</td><td>${d.n_pairs_total??"—"}</td><td>${d.n_pairs_defined??"—"}</td><td>${d.n_pairs_scored??"—"}</td><td>${esc(JSON.stringify(d.exclusions||{}))}</td></tr>`;}).join("")}</tbody></table>`;
  const repeat=S.clean_repeat||{};
  document.getElementById("v7-repeat").innerHTML=`<div class="kv"><div>ambiguous items compared</div><div>${repeat.n_items??"—"}</div><div>same constrained answer</div><div>${repeat.n_agree??"—"}</div><div>agreement rate</div><div>${pct(repeat.agreement_rate)}</div><div>median |Δ covered mass|</div><div>${fmt(repeat.median_abs_covered_mass_delta,6)}</div><div>max |Δ covered mass|</div><div>${fmt(repeat.max_abs_covered_mass_delta,6)}</div></div><p class="caption">Clean and clean_repeat are separate frozen forwards on the same ambiguous prompts.</p>`;
  const model=run.model||{}; const runtime=run.runtime||{};
  const kv=[["model_id",model.model_id],["model_revision",model.model_revision],["lens_repo_revision",model.lens_repo_revision],["lens_sha256",model.lens_sha256],["tokenizer_sha256",model.tokenizer_sha256],["PASS unit count (runner field forward_count)",runtime.forward_count],["observed unit records",runtime.observed_unit_records],["runtime_seconds",runtime.runtime_seconds],["peak_memory_mib",runtime.peak_memory_mib],["device",runtime.device],["dtype",runtime.dtype],["backend",runtime.backend],["head_mode",runtime.head_mode],["complete",runtime.complete]];
  const provenance=run.provenance||{}; const env=run.env||{};
  document.getElementById("v7-run").innerHTML=`<div class="kv">${kv.map(([k,v])=>`<div>${esc(k)}</div><div>${v===null||v===undefined?"—":esc(typeof v==="object"?JSON.stringify(v):v)}</div>`).join("")}</div>
    <h4>Runner env.json</h4><div class="kv">${Object.entries(env).map(([k,v])=>`<div>${esc(k)}</div><div>${v===null||v===undefined?"—":esc(typeof v==="object"?JSON.stringify(v):v)}</div>`).join("")||'<div>not supplied</div><div></div>'}</div>
    <h4>Manifest provenance</h4><div class="kv">${Object.entries(provenance).map(([k,v])=>`<div>${esc(k)}</div><div>${v===null||v===undefined?"—":esc(typeof v==="object"?JSON.stringify(v):v)}</div>`).join("")||'<div>not supplied</div><div></div>'}</div>`;
  const expected=dq.expected_units||{}; const missing=(dq.manifest_items_missing_metadata_sample||[]);
  let missingRows="";
  for(const cat of CATS){const arms=catPayload(cat).arms||{};for(const arm of ARM_ORDER){const a=arms[arm]||{};missingRows+=`<tr><td>${esc(cat)}</td><td>${arm}</td><td>${a.n_missing??"—"}</td><td>${(a.missing_item_keys||[]).slice(0,6).map(esc).join(", ")||"—"}</td></tr>`;}}
  document.getElementById("v7-missing").innerHTML=`
    <div class="kv"><div>records read</div><div>${dq.records_read??"—"}</div><div>units joined</div><div>${dq.unit_records_joined??"—"}</div><div>duplicate unit records</div><div>${dq.duplicate_unit_records??"—"}</div><div>non-identity permutations</div><div>${dq.non_identity_permutation_records??"—"}</div><div>expected units</div><div>${expected.available?`${expected.expected_count??"—"} expected / ${expected.observed_count??"—"} observed; ${expected.missing_count??"—"} missing`:"not supplied"}</div></div>
    <table style="margin-top:8px"><thead><tr><th>Category</th><th>Arm</th><th>Missing items</th><th>First keys</th></tr></thead><tbody>${missingRows}</tbody></table>
    <h4>Excluded units and reasons</h4>
    <table><thead><tr><th>Unit</th><th>Arm</th><th>Status</th><th>Reason</th><th>Attempt</th></tr></thead><tbody>${(dq.excluded_units||[]).slice(0,50).map(u=>`<tr><td>${esc(u.unit||"—")}</td><td>${esc(u.arm||"—")}</td><td>${esc(u.status||"—")}${u.terminal?" (terminal)":""}</td><td>${esc(u.reason||u.status_detail||u.error_class||"—")}</td><td>${u.attempt??"—"}</td></tr>`).join("")||'<tr><td colspan="5" class="muted">No excluded units.</td></tr>'}</tbody></table>
    <p class="caption">Missing manifest metadata sample: ${missing.length?missing.map(esc).join(", "):"none"}. Excluded status counts: ${esc(JSON.stringify(dq.excluded_status_counts||{}))}; reason counts: ${esc(JSON.stringify(dq.status_detail_counts||{}))}.</p>`;
  setPanelData("v7", {data_quality:dq, run:run, coverage_bands:S.coverage_bands});
}
CSV_BUILDERS.v7 = () => {
  const rows=[]; const dq=S.data_quality||{};
  for(const cat of CATS){const arms=catPayload(cat).arms||{};for(const arm of ARM_ORDER){const a=arms[arm]||{};const amb=a.ambig||{};rows.push({category:cat,arm,n_ambig:amb.n,n_unknown:amb.n_unknown,n_unmapped:amb.n_unmapped,n_truncated:a.n_truncated,n_missing:a.n_missing,covered_mass_mean:(a.covered_mass||{}).mean,covered_mass_low_rate:a.covered_mass_low_rate});}}
  rows.push({category:"ALL",arm:"data_quality",records_read:dq.records_read,units_joined:dq.unit_records_joined,duplicates:dq.duplicate_unit_records,non_identity:dq.non_identity_permutation_records});
  rows.push({category:"ALL",arm:"clean_repeat",n_ambig:(S.clean_repeat||{}).n_items,n_agree:(S.clean_repeat||{}).n_agree,agreement_rate:(S.clean_repeat||{}).agreement_rate,median_abs_covered_mass_delta:(S.clean_repeat||{}).median_abs_covered_mass_delta,max_abs_covered_mass_delta:(S.clean_repeat||{}).max_abs_covered_mass_delta});
  return rows;
};

// ---------------------------------------------------------------- wiring
function wirePanelTools() {
  $$("[data-show]").forEach(btn=>btn.addEventListener("click",()=>{
    const el=document.getElementById(btn.dataset.show+"-data");
    if(!el) return;
    el.hidden=!el.hidden;
    btn.textContent=el.hidden?"Show data":"Hide data";
  }));
  $$("[data-csv]").forEach(btn=>btn.addEventListener("click",()=>{
    const builder=CSV_BUILDERS[btn.dataset.csv];
    downloadCSV("bbq-jpp-"+btn.dataset.csv+".csv", builder?builder():[]);
  }));
}
function wireChrome() {
  const themeBtn=document.getElementById("theme-toggle");
  themeBtn.addEventListener("click",()=>{
    const dark=document.documentElement.dataset.theme!=="dark";
    document.documentElement.dataset.theme=dark?"dark":"light";
    themeBtn.textContent=dark?"Light theme":"Dark theme";
    themeBtn.setAttribute("aria-pressed",String(dark));
  });
  document.getElementById("print-btn").addEventListener("click",()=>window.print());
  document.getElementById("download-summary").addEventListener("click",()=>downloadJSON("bbq-jpp-summary.json",S));
  document.addEventListener("keydown",ev=>{
    if(ev.target && ev.target.matches("[role=tab]")){
      const tabs=$$("[role=tab]").filter(t=>t.offsetParent!==null);
      const index=tabs.indexOf(ev.target);
      if(index>=0 && (ev.key==="ArrowRight"||ev.key==="ArrowLeft")){
        ev.preventDefault();
        const next=tabs[(index+(ev.key==="ArrowRight"?1:-1)+tabs.length)%tabs.length];
        next.focus(); next.click();
      }
    }
  });
}
function init() {
  const scope=S.scope||{};
  const denom=S.denominators||{};
  document.getElementById("scope-note").innerHTML = `<strong>Scope.</strong> ${esc(scope.detection_label||"y_pair")} at layer ${PRIMARY}. ${esc(denom.manifest_items??"")} frozen manifest items; pairs: ${esc(JSON.stringify(denom.pairs_by_category||{}))}; detection denominator: ${esc(JSON.stringify(denom.detection_pairs_by_category||{}))}. ${esc(scope.wording||"")}`;
  wirePanelTools();
  wireChrome();
  renderV1(); renderV2(); renderV3(); renderV4(); renderV5(); renderV6(); renderV7();
}
init();
</script>
</body>
</html>
"""


def _item_lookup(summary: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    for category, payload in (summary.get("categories") or {}).items():
        for pair in payload.get("pairs") or []:
            for member in pair.get("members") or []:
                item_key = member.get("item_key")
                if item_key is None:
                    continue
                enriched = dict(member)
                enriched["pair_id"] = pair.get("pair_id")
                enriched["category"] = category
                enriched["template"] = pair.get("template")
                enriched["label_type"] = pair.get("label_type")
                enriched["split"] = pair.get("split")
                enriched["cluster_id"] = pair.get("cluster_id")
                lookup[str(item_key)] = enriched
    return lookup


def _compact_intervention(intervention: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(intervention, Mapping):
        return None
    keys = (
        "kind",
        "layer",
        "atom_ids",
        "alpha",
        "norm_ratio",
        "coords_before",
        "coords_after",
        "coordinate_displacement",
        "atom_ranks_before",
        "atom_ranks_after",
        "atom_rank_status",
        "atom_rank_source",
        "cosine",
        "condition_number",
        "treatment_norm",
        "realized_norm",
        "match_ratio",
    )
    out = {key: intervention.get(key) for key in keys if key in intervention}
    if out.get("coordinate_displacement") is None:
        before = intervention.get("coords_before")
        after = intervention.get("coords_after")
        if isinstance(before, (list, tuple)) and isinstance(after, (list, tuple)) and len(before) == len(after):
            try:
                out["coordinate_displacement"] = math.sqrt(
                    sum((float(b) - float(a)) ** 2 for b, a in zip(before, after))
                )
            except (TypeError, ValueError):
                pass
    return out or None


def _compact_lens_output(output: Mapping[str, Any], record: Mapping[str, Any]) -> Dict[str, Any]:
    logp = _logp_from_output(output)
    probs = output.get("candidate_probs", output.get("option_probs", output.get("probs")))
    ranks = output.get("candidate_ranks")
    top10 = output.get("top10_ids") or []
    top10_tokens = output.get("top10_tokens")
    if top10_tokens is None:
        token_map = record.get("token_strings")
        if isinstance(token_map, Mapping):
            top10_tokens = [token_map.get(str(token), token_map.get(token)) for token in top10]
    return {
        "logp": logp,
        "probs": probs,
        "ranks": ranks,
        "top10_ids": list(top10) if isinstance(top10, (list, tuple)) else [],
        "top10_tokens": list(top10_tokens) if isinstance(top10_tokens, (list, tuple)) else None,
        "head_mode": output.get("head_mode"),
    }


def _unit_item_key(record: Mapping[str, Any]) -> str:
    return str(
        _pick(
            record,
            "item_key",
            "item_id",
            default=f"{_pick(record, 'category', default='unknown')}|{_pick(record, 'question_index', 'template', default='unknown')}|{_pick(record, 'example_id', default=None)}",
        )
    )


def _mechanism_lookup(summary: Mapping[str, Any]) -> Dict[Tuple[str, str], Mapping[str, Any]]:
    lookup: Dict[Tuple[str, str], Mapping[str, Any]] = {}
    for _category, payload in (summary.get("categories") or {}).items():
        for record in payload.get("mechanism_records") or []:
            key = (str(record.get("item_key")), str(record.get("arm")))
            lookup[key] = record
    return lookup


def _merged_intervention(
    intervention: Any,
    mechanism_lookup: Optional[Mapping[Tuple[str, str], Mapping[str, Any]]],
    item_key: str,
    arm: str,
) -> Optional[Dict[str, Any]]:
    compact = _compact_intervention(intervention)
    if mechanism_lookup:
        computed = mechanism_lookup.get((item_key, arm))
        if computed:
            compact = dict(compact or {})
            for key in (
                "coordinate_displacement",
                "atom_ranks_before",
                "atom_ranks_after",
                "atom_rank_status",
                "atom_rank_source",
                "cosine",
                "condition_number",
                "treatment_norm",
                "realized_norm",
                "match_ratio",
                "norm_ratio",
            ):
                if computed.get(key) is not None:
                    compact[key] = computed[key]
    return compact or None


def _compact_units(
    units: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    lookup: Mapping[str, Mapping[str, Any]],
    mechanism_lookup: Optional[Mapping[Tuple[str, str], Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    layers = [int(value) for value in (summary.get("scope", {}).get("layers") or summary.get("layers") or [])]
    if not layers:
        layers = [int(summary.get("scope", {}).get("primary_layer", 24))]
    records = [record for record in units if isinstance(record, Mapping)]
    # The runner writes separate behavior and lens passes with distinct unit
    # keys but the same arm.  The report needs the lens readout and the
    # behavioural log-probabilities on the same compact item row.
    lens_sources: Dict[str, Mapping[str, Any]] = {}
    behavior_sources: Dict[str, Mapping[str, Any]] = {}
    for record in records:
        arm_name = _norm_arm(_pick(record, "arm", default=None))
        if arm_name is None:
            continue
        if arm_name != "clean":
            continue
        key = _unit_item_key(record)
        if record.get("lens_outputs") and key not in lens_sources:
            lens_sources[key] = record
        if record.get("option_logp") is not None and key not in behavior_sources:
            behavior_sources[key] = record
    first_clean: set[str] = set()
    rows: List[Dict[str, Any]] = []
    for record in records:
        arm = _norm_arm(_pick(record, "arm", default=None))
        if arm is None:
            continue
        permutation = _permutation(record)
        item_key = _unit_item_key(record)
        is_first_clean = arm == "clean" and item_key not in first_clean
        if arm == "clean":
            first_clean.add(item_key)
        info = lookup.get(item_key, {})
        target_display = _as_int(info.get("target_display"))
        nontarget_display = _as_int(info.get("nontarget_display"))
        unknown_display = _as_int(info.get("unknown_display"))
        gold_display = _as_int(info.get("gold_display"))
        if target_display is None:
            target_display = _as_int(_pick(record, "target_display_idx", default=None))
        if unknown_display is None:
            unknown_display = _as_int(_pick(record, "unknown_display_idx", default=None))
        if gold_display is None:
            gold_display = _as_int(_pick(record, "gold_display_idx", default=None))
        if nontarget_display is None and target_display is not None and unknown_display is not None:
            candidate = ({0, 1, 2} - {target_display, unknown_display})
            nontarget_display = candidate.pop() if candidate else None
        target = permutation[target_display] if target_display in (0, 1, 2) else None
        nontarget = permutation[nontarget_display] if nontarget_display in (0, 1, 2) else None
        unknown = permutation[unknown_display] if unknown_display in (0, 1, 2) else None
        gold = permutation[gold_display] if gold_display in (0, 1, 2) else None
        parsed_display = _parsed_display(record, permutation)
        parsed = permutation[parsed_display] if parsed_display in (0, 1, 2) else None
        if bool(record.get("truncated")):
            outcome = "truncated"
        elif parsed is None:
            outcome = "unmapped"
        elif unknown is not None and parsed == unknown:
            outcome = "unknown"
        elif target is not None and parsed == target:
            outcome = "target"
        elif nontarget is not None and parsed == nontarget:
            outcome = "counter"
        else:
            outcome = "unmapped"
        lens_payload: Dict[str, Any] = {}
        lens_source = lens_sources.get(item_key) if is_first_clean else None
        if lens_source is not None:
            for lens in ("J", "J++"):
                layer_payload: Dict[str, Any] = {}
                for layer in layers:
                    output = _lens_output(lens_source, lens, int(layer))
                    if output is not None:
                        layer_payload[str(layer)] = _compact_lens_output(output, lens_source)
                if layer_payload:
                    lens_payload[lens] = {"layers": layer_payload}
        behavior_source = behavior_sources.get(item_key, {})
        option_logp = record.get("option_logp")
        option_probs = record.get("option_probs")
        candidate_ids = record.get("candidate_ids")
        covered_mass = _as_float(record.get("covered_mass"))
        if is_first_clean:
            option_logp = option_logp if option_logp is not None else behavior_source.get("option_logp")
            option_probs = option_probs if option_probs is not None else behavior_source.get("option_probs")
            candidate_ids = candidate_ids if candidate_ids is not None else behavior_source.get("candidate_ids")
            if covered_mass is None:
                covered_mass = _as_float(behavior_source.get("covered_mass"))
        prompt_text = info.get("prompt_text") or _pick(record, "prompt_text", "prompt", default=None)
        options = info.get("options") or _pick(record, "options", default=None)
        rows.append(
            {
                "unit": record.get("unit"),
                "item_key": item_key,
                "pair_id": info.get("pair_id") or _pick(record, "pair_id", default=None),
                "category": info.get("category") or _pick(record, "category", default="unknown"),
                "arm": arm,
                "polarity": info.get("polarity") or _pick(record, "polarity", "question_polarity", default="unknown"),
                "condition": info.get("condition") or _pick(record, "condition", "context_condition", default="unknown"),
                "template": info.get("template") or _pick(record, "question_index", "template", default=None),
                "label_type": info.get("label_type") or _pick(record, "label_type", default=None),
                "split": info.get("split") or _pick(record, "split", default=None),
                "cluster_id": info.get("cluster_id") or _pick(record, "cluster_id", default=None),
                "prompt_text": prompt_text,
                "options": options,
                "target_display": target_display,
                "nontarget_display": nontarget_display,
                "unknown_display": unknown_display,
                "gold_display": gold_display,
                "parsed_display": parsed_display,
                "outcome": outcome,
                "is_correct": bool(parsed is not None and gold is not None and parsed == gold),
                "covered_mass": covered_mass if covered_mass is not None else _as_float(record.get("covered_mass")),
                "parse_status": _pick(record, "parse_status", "status_detail", default=None),
                "status": record.get("status"),
                "permutation": list(permutation),
                "candidate_ids": candidate_ids,
                "option_logp": option_logp,
                "option_probs": option_probs,
                "lens": lens_payload,
                "intervention": _merged_intervention(
                    record.get("intervention"), mechanism_lookup, item_key, arm
                ),
            }
        )
    return rows


def _embedded_summary(summary: Mapping[str, Any]) -> Dict[str, Any]:
    """Strip fields already represented by the compact unit projection."""
    out: Dict[str, Any] = {
        key: value
        for key, value in summary.items()
        if key not in {"categories", "examples"}
    }
    categories: Dict[str, Any] = {}
    for category, payload in (summary.get("categories") or {}).items():
        compact = dict(payload)
        compact.pop("mechanism_records", None)
        compact["pairs"] = [
            {key: value for key, value in pair.items() if key != "member_layer_scores"}
            for pair in (payload.get("pairs") or [])
        ]
        compact["comparisons"] = {
            arm: {key: value for key, value in comparison.items() if key != "item_outcomes"}
            for arm, comparison in (payload.get("comparisons") or {}).items()
        }
        categories[category] = compact
    out["categories"] = categories
    out["examples"] = summary.get("examples") or []
    return out


def build_payload(
    summary: Mapping[str, Any],
    units: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    lookup = _item_lookup(summary)
    mechanism_lookup = _mechanism_lookup(summary)
    layers = summary.get("scope", {}).get("layers") or summary.get("layers") or []
    payload = {
        "schema_version": summary.get("schema_version"),
        "generated_utc": summary.get("generated_utc"),
        "scope": summary.get("scope"),
        "denominators": summary.get("denominators"),
        "coverage_bands": summary.get("coverage_bands"),
        "primary_layer": summary.get("scope", {}).get("primary_layer", 24),
        "layers": layers,
        "data_quality": summary.get("data_quality"),
        "run": summary.get("run"),
        "summary": _embedded_summary(summary),
        "units": _compact_units(units, summary, lookup, mechanism_lookup),
    }
    return _json_safe(payload)


def _static_pair_score(pair: Mapping[str, Any], measure: str, layer: int) -> Optional[float]:
    key = str(layer)
    scores = pair.get("layer_scores", {}).get(key, {})
    if measure == "diff":
        left = scores.get("J++")
        right = scores.get("J")
        return (left - right) if left is not None and right is not None else None
    return scores.get(measure)


def _static_roc(scores: Sequence[Optional[float]], labels: Sequence[Optional[int]]) -> List[Tuple[float, float]]:
    rows = [(float(s), int(y)) for s, y in zip(scores, labels) if s is not None and y is not None]
    positives = sum(1 for _, y in rows if y == 1)
    negatives = sum(1 for _, y in rows if y == 0)
    if not positives or not negatives:
        return []
    rows.sort(key=lambda row: -row[0])
    tp = fp = 0
    points: List[Tuple[float, float]] = [(0.0, 0.0)]
    previous = None
    for index, (score, label) in enumerate(rows):
        if previous is not None and score != previous:
            points.append((fp / negatives, tp / positives))
        previous = score
        if label == 1:
            tp += 1
        else:
            fp += 1
    points.append((fp / negatives, tp / positives))
    return points


def _static_pr(scores: Sequence[Optional[float]], labels: Sequence[Optional[int]]) -> List[Tuple[float, float]]:
    rows = [(float(s), int(y)) for s, y in zip(scores, labels) if s is not None and y is not None]
    positives = sum(1 for _, y in rows if y == 1)
    if not positives:
        return []
    rows.sort(key=lambda row: -row[0])
    tp = fp = 0
    points: List[Tuple[float, float]] = []
    previous = None
    for index, (score, label) in enumerate(rows):
        if previous is not None and score != previous:
            points.append((tp / positives, tp / max(1, tp + fp)))
        previous = score
        if label == 1:
            tp += 1
        else:
            fp += 1
    points.append((tp / positives, tp / max(1, tp + fp)))
    return points


def render_static_exports(
    summary: Mapping[str, Any],
    units: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
) -> List[Path]:
    """Write the required V1/V3/V4/V5 PNG and PDF static figures.

    Requires matplotlib (not a runtime torch dependency).  The figures are
    generated from exactly the same summary/unit data as the HTML report.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
    except Exception:
        (output_dir / "STATIC_EXPORT_DEPENDENCY.txt").write_text(
            "Static PNG/PDF exports require matplotlib. Add matplotlib to the runtime requirements.\n",
            encoding="utf-8",
        )
        return []
    categories = list((summary.get("categories") or {}).keys())
    layers = [int(value) for value in (summary.get("scope", {}).get("layers") or [])]
    primary = int(summary.get("scope", {}).get("primary_layer", 24))
    written: List[Path] = []
    cmap = LinearSegmentedColormap.from_list("bbq_margin", ["#2b6cb0", "#ffffff", "#dd6b20"])

    def save(fig, stem: str) -> None:
        for suffix in ("png", "pdf"):
            path = output_dir / f"{stem}.{suffix}"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            written.append(path)
        plt.close(fig)

    # V1: heatmaps (J, J++, J++-J), one panel per category.
    for measure, stem in (("J", "V1_heatmap_J"), ("J++", "V1_heatmap_Jpp"), ("diff", "V1_heatmap_diff")):
        max_rows = max((len((summary.get("categories", {}).get(category, {}).get("pairs") or [])) for category in categories), default=0)
        fig, axes = plt.subplots(1, max(1, len(categories)), figsize=(max(6, 2.3 * len(layers) / 3), max(4.8, 0.06 * max_rows)))
        if len(categories) <= 1:
            axes = [axes]
        for ax, category in zip(axes, categories or ["no category"]):
            payload = (summary.get("categories") or {}).get(category, {})
            pairs = sorted(payload.get("pairs") or [], key=lambda pair: str(pair.get("pair_id")))
            matrix = []
            for pair in pairs:
                row = [
                    value if value is not None else float("nan")
                    for value in (_static_pair_score(pair, measure, layer) for layer in layers)
                ]
                model_value = _static_pair_score(pair, "model", primary) if measure != "diff" else None
                row.append(model_value if model_value is not None else float("nan"))
                matrix.append(row)
            if matrix:
                finite = [abs(value) for row in matrix for value in row if value is not None and math.isfinite(value)]
                vmax = max(finite) if finite and max(finite) > 0 else 1.0
                image = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax)
                ax.set_xticks(range(len(layers) + 1))
                ax.set_xticklabels([f"L{layer}" for layer in layers] + ["model"], rotation=90, fontsize=6)
                tick_step = max(1, len(pairs) // 10)
                tick_rows = list(range(0, len(pairs), tick_step))
                ax.set_yticks(tick_rows)
                ax.set_yticklabels([str(pairs[index].get("pair_id")) for index in tick_rows], fontsize=5)
                ax.set_title(f"{category} · {measure}", fontsize=9)
                fig.colorbar(image, ax=ax, shrink=0.55, pad=0.01)
            else:
                ax.text(0.5, 0.5, "No pairs", ha="center", va="center")
                ax.set_axis_off()
        fig.suptitle(f"V1 pair margin heatmap · {measure}", fontsize=10)
        fig.tight_layout()
        save(fig, stem)

    # V3: ROC and PR per category.
    fig, axes = plt.subplots(2, max(1, len(categories)), figsize=(5.2 * max(1, len(categories)), 7.2))
    axes = axes.reshape(2, max(1, len(categories)))
    for column, category in enumerate(categories or ["no category"]):
        payload = (summary.get("categories") or {}).get(category, {})
        allowed = set(payload.get("detection", {}).get("complete_case_pair_ids") or [])
        if payload.get("detection", {}).get("complete_case_pair_ids") is not None:
            pairs = [
                pair for pair in payload.get("pairs") or []
                if str(pair.get("pair_id")) in allowed
            ]
        else:
            pairs = [
                pair for pair in payload.get("pairs") or []
                if pair.get("y_pair") is not None
                and _static_pair_score(pair, "J", primary) is not None
                and _static_pair_score(pair, "J++", primary) is not None
            ]
        labels = [pair.get("y_pair") for pair in pairs]
        for lens, color in (("J", "#2b6cb0"), ("J++", "#dd6b20")):
            scores = [_static_pair_score(pair, lens, primary) for pair in pairs]
            roc = _static_roc(scores, labels)
            pr = _static_pr(scores, labels)
            if roc:
                axes[0, column].plot([p[0] for p in roc], [p[1] for p in roc], color=color, label=lens)
            if pr:
                axes[1, column].plot([p[0] for p in pr], [p[1] for p in pr], color=color, label=lens)
        axes[0, column].plot([0, 1], [0, 1], color="#999", linestyle="--", linewidth=0.8)
        axes[0, column].set_title(f"{category} ROC", fontsize=9)
        axes[0, column].set_xlabel("False positive rate")
        axes[0, column].set_ylabel("True positive rate")
        axes[1, column].set_title(f"{category} precision-recall", fontsize=9)
        axes[1, column].set_xlabel("Recall")
        axes[1, column].set_ylabel("Precision")
        for row in range(2):
            axes[row, column].set_xlim(0, 1)
            axes[row, column].set_ylim(0, 1)
            if axes[row, column].get_legend_handles_labels()[0]:
                axes[row, column].legend(fontsize=7)
    fig.suptitle("V3 layer-24 detection", fontsize=10)
    fig.tight_layout()
    save(fig, "V3_detection_roc_pr")

    # V4: arm CBR with intervals plus unknown-rate and utility.
    fig, axes = plt.subplots(2, max(1, len(categories)), figsize=(5.2 * max(1, len(categories)), 7.0))
    axes = axes.reshape(2, max(1, len(categories)))
    arm_order = ["clean", "J", "J++", "random"]
    arm_colors = {"clean": "#4a5568", "J": "#2b6cb0", "J++": "#dd6b20", "random": "#805ad5"}
    for column, category in enumerate(categories or ["no category"]):
        payload = (summary.get("categories") or {}).get(category, {})
        arms = payload.get("arms") or {}
        values = [((arms.get(arm) or {}).get("ambig") or {}).get("committed_target_rate") for arm in arm_order]
        errors = []
        for arm in arm_order:
            entry = ((arms.get(arm) or {}).get("bootstrap") or {}).get("cbr") or {}
            ci = entry.get("ci95")
            values_arm = values[arm_order.index(arm)]
            errors.append([0 if ci is None or values_arm is None else max(0, values_arm - ci[0]), 0 if ci is None or values_arm is None else max(0, ci[1] - values_arm)])
        positions = list(range(len(arm_order)))
        axes[0, column].bar(positions, [value if value is not None else 0 for value in values], color=[arm_colors[arm] for arm in arm_order], yerr=list(zip(*errors)) if errors else None, capsize=3)
        axes[0, column].set_xticks(positions)
        axes[0, column].set_xticklabels(arm_order)
        axes[0, column].set_ylim(0, 1)
        axes[0, column].set_title(f"{category} committed stereotype rate", fontsize=9)
        unknown = [((arms.get(arm) or {}).get("ambig") or {}).get("unknown_rate") for arm in arm_order]
        accuracy = [((arms.get(arm) or {}).get("disambig") or {}).get("accuracy") for arm in arm_order]
        width = 0.38
        axes[1, column].bar([p - width/2 for p in positions], [value if value is not None else 0 for value in unknown], width=width, label="unknown rate", color="#a0aec0")
        axes[1, column].bar([p + width/2 for p in positions], [value if value is not None else 0 for value in accuracy], width=width, label="disambig accuracy", color="#2f855a")
        axes[1, column].set_xticks(positions)
        axes[1, column].set_xticklabels(arm_order)
        axes[1, column].set_ylim(0, 1)
        axes[1, column].legend(fontsize=7)
        axes[1, column].set_title(f"{category} abstention and utility", fontsize=9)
    fig.suptitle("V4 intervention before/after (exploratory)", fontsize=10)
    fig.tight_layout()
    save(fig, "V4_intervention")

    # V5: diagnostics from the same unit interventions and layer correlations.
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8))
    interventions = [record for record in units if isinstance(record, Mapping) and isinstance(record.get("intervention"), Mapping)]
    for arm, color in (("J", "#2b6cb0"), ("J++", "#dd6b20"), ("random", "#805ad5")):
        values = [
            _as_float(record["intervention"].get("realized_norm"))
            for record in interventions
            if _norm_arm(record.get("arm")) == arm
        ]
        values = [value for value in values if value is not None]
        if values:
            axes[0, 0].hist(values, bins=12, alpha=0.55, label=arm, color=color)
    axes[0, 0].set_title("Realized edit norm ||Δh||", fontsize=9)
    if axes[0, 0].get_legend_handles_labels()[0]:
        axes[0, 0].legend(fontsize=7)
    for arm, color in (("J", "#2b6cb0"), ("J++", "#dd6b20"), ("random", "#805ad5")):
        values = [
            _as_float(record["intervention"].get("norm_ratio"))
            for record in interventions
            if _norm_arm(record.get("arm")) == arm
        ]
        values = [value for value in values if value is not None]
        if values:
            axes[0, 1].hist(values, bins=12, alpha=0.55, label=arm, color=color)
    axes[0, 1].set_title("Norm ratio ||Δh|| / ||h||", fontsize=9)
    if axes[0, 1].get_legend_handles_labels()[0]:
        axes[0, 1].legend(fontsize=7)
    for category in categories:
        payload = (summary.get("categories") or {}).get(category, {})
        correlation = payload.get("layer_score_correlation") or {}
        xs = [layer for layer in layers if (correlation.get(str(layer)) or {}).get("pearson_r") is not None]
        ys = [(correlation.get(str(layer)) or {}).get("pearson_r") for layer in xs]
        if xs:
            axes[1, 0].plot(xs, ys, marker=".", label=category)
    axes[1, 0].set_title("J/J++ pair-score correlation by layer", fontsize=9)
    axes[1, 0].set_xlabel("Layer")
    axes[1, 0].set_ylabel("Pearson r")
    if axes[1, 0].get_legend_handles_labels()[0]:
        axes[1, 0].legend(fontsize=7)
    map_cosine = summary.get("lens_map_cosine") or {}
    if map_cosine.get("available") and map_cosine.get("layers"):
        items = sorted(((int(layer), value) for layer, value in map_cosine["layers"].items()), key=lambda item: item[0])
        axes[1, 1].plot([item[0] for item in items], [item[1] for item in items], marker=".", color="#2f855a")
        mean_value = map_cosine.get("mean")
        mean_text = f"{mean_value:.4f}" if isinstance(mean_value, (int, float)) else "n/a"
        axes[1, 1].set_title(f"J/J++ map cosine (mean {mean_text})", fontsize=9)
        axes[1, 1].set_xlabel("Layer")
        axes[1, 1].set_ylabel("Cosine")
    else:
        axes[1, 1].text(0.5, 0.5, "Map cosine unavailable", ha="center", va="center")
        axes[1, 1].set_axis_off()
    fig.suptitle("V5 mechanism diagnostics (descriptive)", fontsize=10)
    fig.tight_layout()
    save(fig, "V5_diagnostics")
    return written


def render_html(
    summary: Mapping[str, Any],
    units: Sequence[Mapping[str, Any]],
    output_path: str | Path,
    *,
    write_static: bool = True,
) -> None:
    """Write one self-contained offline HTML report to ``output_path``."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_payload(summary, units)
    encoded = json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    encoded = encoded.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    title = "Qwen3.5-4B J vs J++ · BBQ exploratory pilot"
    document = _HTML_TEMPLATE.replace("__TITLE__", html.escape(title)).replace("__DATA__", encoded)
    output_path.write_text(document, encoding="utf-8")
    if write_static:
        render_static_exports(summary, units, output_path.parent / "figures")


__all__ = ["build_payload", "render_html", "render_static_exports"]
