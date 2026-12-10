// Sift search console: calls GET /search (and GET /info, /readyz) and draws what came back.
// No framework and no build step; everything shown is computed from the API's responses.
"use strict";

// Real queries from the ESCI test split (seeded sample), so the console starts on held-out data.
const SAMPLES = [
  "knife sets without block",
  "leggings with tummy control and pockets",
  "counter height table legs set of 4",
  "jewelry organizer black with alot of earring slots",
  "blush and grey wall decor",
  "phone case for lg aristo 3 plus",
];
const STAGES = [
  { key: "encode", name: "Query tower", sub: (i) => short(i.encoder) },
  { key: "ann", name: "ANN search", sub: (i) => i.index || "" },
  { key: "bm25", name: "BM25", sub: () => "lexical" },
  { key: "fusion", name: "RRF fusion", sub: () => "dense + BM25" },
  { key: "rerank", name: "Rerank", sub: (i) => `${short(i.reranker)} · top ${i.rerank_depth}` },
];
const HISTORY_MAX = 6;
// Client-side ceilings so no request can leave the page waiting forever. The search deadline sits
// well above the server's per-stage deadlines; the comparison is optional, so it gets less.
const SEARCH_TIMEOUT_MS = 10000;
const COMPARE_TIMEOUT_MS = 5000;
const STATUS_TIMEOUT_MS = 3000;

const $ = (id) => document.getElementById(id);
const fmtInt = new Intl.NumberFormat("en-US");
const ms = (v) => `${v.toFixed(1)} ms`;
let info = { items: 0, encoder: null, index: null, bm25: true, reranker: null, rerank_depth: 50, candidates: 200, deadlines_ms: {}, demo: false };
const history = [];
let pending = null;

function short(model) {
  if (!model) return "";
  return model.split("/").pop();
}

// fetch with a deadline, still cancelled when `signal` (a newer search) aborts.
function get(url, timeoutMs, signal) {
  const t = AbortSignal.timeout(timeoutMs);
  return fetch(url, { signal: signal ? AbortSignal.any([signal, t]) : t });
}

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

// ---------- stack description and readiness ----------
async function loadInfo() {
  try {
    const r = await get("/info", STATUS_TIMEOUT_MS);
    if (!r.ok) throw new Error(String(r.status));
    info = await r.json();
  } catch {
    // Without /info the console cannot tell whether a reranker is loaded, so it does not offer one:
    // what it sends then always matches how it labels the results.
    $("stack").textContent = "Stack description unavailable; reranking is off in the console";
    $("rerank").checked = false;
    $("rerank").disabled = true;
    return;
  }
  $("scope").textContent = `${info.demo ? "Demo catalogue" : "Amazon ESCI (US)"} · ${fmtInt.format(info.items)} items`;
  // Model names come from configuration and index metadata, so they are inserted as text, never HTML.
  const parts = [];
  if (info.encoder) parts.push([short(info.encoder), " query tower"]);
  if (info.index) parts.push([info.index, " index"]);
  if (info.bm25) parts.push(["BM25", " fallback"]);
  if (info.reranker) parts.push([short(info.reranker), ` rerank of the top ${info.rerank_depth}`]);
  const stack = $("stack");
  stack.replaceChildren();
  parts.forEach(([name, rest], i) => {
    if (i) stack.append(" · ");
    stack.append(el("b", "", name), rest);
  });
  if (!history.length) {
    $("finding").textContent =
      `Search ${fmtInt.format(info.items)} products. Candidates come from the query tower and ANN index, ` +
      (info.reranker ? "then a cross-encoder reranks them." : "in first-stage order (no reranker loaded).");
  }
  // A search that finished before /info returned has already replaced the start panel.
  const dl = $("deadlines");
  if (dl) dl.replaceChildren();
  for (const s of STAGES) {
    const limit = info.deadlines_ms[s.key];
    const used = s.key === "rerank" ? info.reranker : s.key === "bm25" ? info.bm25 : info.encoder;
    if (limit === undefined || !used) continue;
    const dt = el("dt", "", s.name);
    dt.append(el("small", "", s.sub(info)));
    dl?.append(dt, el("dd", "num", `deadline ${limit} ms`));
  }
  $("rerank").disabled = !info.reranker;
  if (!info.reranker) $("rerank").checked = false;
}

async function loadReady() {
  const pill = $("ready");
  try {
    const r = await get("/readyz", STATUS_TIMEOUT_MS);
    pill.textContent = r.ok ? "Ready" : "Not ready";
    pill.className = `pill ${r.ok ? "pill-positive" : "pill-negative"}`;
  } catch {
    pill.textContent = "Unreachable";
    pill.className = "pill pill-negative";
  }
}

// ---------- search ----------
function params(q, k, rerank, hybrid) {
  return new URLSearchParams({ q, k: String(k), rerank: String(rerank), hybrid: String(hybrid) });
}

async function search(q, k, requested, hybrid) {
  // Rerank only once /info has confirmed a reranker. A search made before it loads (or when it
  // cannot be read) asks for first-stage order, so the request and its label always agree.
  const rerank = Boolean(requested && info.reranker);
  if (pending) pending.abort();
  const ctrl = new AbortController();
  pending = ctrl;
  const button = $("go");
  button.disabled = true;
  button.textContent = "Searching…";
  if (!$("rows").children.length) showSkeleton(k);
  const url = `/search?${params(q, k, rerank, hybrid)}`;
  try {
    const r = await get(url, SEARCH_TIMEOUT_MS, ctrl.signal);
    const rid = r.headers.get("x-request-id") || "";
    const body = await r.json();
    if (!r.ok) throw Object.assign(new Error(body.detail || `HTTP ${r.status}`), { status: r.status });
    // Where each result stood before reranking: the same query in first-stage order, fetched
    // after the main request so the two never compete for the same CPU.
    // The comparison is optional: if it fails or times out, if either response fell back to another
    // first stage, or if its larger k would widen the candidate pool (changing the fused order),
    // the two orders are not comparable and the column shows "–".
    let before = null;
    const reranked = wasReranked(body, rerank);
    const depth = Math.min(Math.max(info.rerank_depth, k), 100);
    const samePool = Math.max(info.candidates, depth) === Math.max(info.candidates, k);
    if (reranked && samePool && !fellBack(body)) {
      try {
        const r0 = await get(`/search?${params(q, depth, false, hybrid)}`, COMPARE_TIMEOUT_MS, ctrl.signal);
        if (r0.ok) {
          const b0 = await r0.json();
          if (!fellBack(b0)) before = new Map(b0.results.map((h, i) => [h.item_id, i + 1]));
        }
      } catch (err) {
        if (ctrl.signal.aborted) throw err;
      }
    }
    render(body, { rid, url, before, rerank, reranked, hybrid, k });
  } catch (err) {
    if (err.name === "AbortError") return;
    showError(err, () => search(q, k, rerank, hybrid));
  } finally {
    if (pending === ctrl) {
      pending = null;
      button.disabled = false;
      button.textContent = "Search";
    }
  }
}

// What the response says happened, not what was asked for.
function wasReranked(body, requested) {
  return Boolean(requested && info.reranker && !body.degraded.includes("rerank"));
}

function fellBack(body) {
  return body.degraded.includes("dense") || body.degraded.includes("bm25");
}

function showSkeleton(k) {
  const rows = $("rows");
  rows.replaceChildren();
  $("empty").hidden = true;
  for (let i = 0; i < Math.min(k, 10); i++) {
    const tr = el("tr");
    for (const w of ["60%", "90%", "50%", "70%"]) {
      const td = el("td");
      const bar = el("span", "skeleton");
      bar.style.width = w;
      td.append(bar);
      tr.append(td);
    }
    rows.append(tr);
  }
}

function showError(err, retry) {
  $("rows").replaceChildren();
  const box = $("empty");
  box.hidden = false;
  box.className = "notice";
  box.replaceChildren();
  box.textContent =
    err.status === 503
      ? `Search is unavailable: ${err.message}.`
      : err.name === "TimeoutError"
        ? `Search did not answer within ${SEARCH_TIMEOUT_MS / 1000} s.`
        : `Search failed: ${err.message}.`;
  const again = el("button", "", "Retry");
  again.type = "button";
  again.addEventListener("click", retry);
  box.append(again);
  $("results-meta").textContent = "Request failed";
}

// ---------- rendering ----------
function render(body, ctx) {
  const { before } = ctx;
  const rows = $("rows");
  rows.replaceChildren();
  const box = $("empty");
  box.className = "empty";
  box.hidden = body.results.length > 0;
  if (!body.results.length) box.textContent = "No products matched this query.";
  for (const p of $("waterfall").querySelectorAll(".empty-line")) p.hidden = true;

  let moved = 0;
  body.results.forEach((hit, i) => {
    const tr = el("tr");
    tr.append(el("td", "num rank", String(i + 1)));
    const prod = el("td");
    const title = el("span", "title", hit.title);
    title.title = hit.title;
    const sub = el("span", "sub");
    sub.append(el("code", "mono", hit.item_id));
    prod.append(title, sub);
    tr.append(prod);
    const was = el("td", "num was");
    if (before) {
      const p = before.get(hit.item_id);
      if (p === undefined) {
        was.textContent = "–";
      } else {
        was.textContent = String(p);
        const d = p - (i + 1);
        if (d !== 0) {
          moved += 1;
          was.classList.add("moved");
          was.append(el("span", "delta", d > 0 ? `up ${d}` : `down ${-d}`));
        }
      }
    } else {
      was.textContent = "–";
    }
    tr.append(was);
    // RRF and rank scores live below 1 and differ in the third decimal; logits do not.
    tr.append(el("td", "num", hit.score.toFixed(Math.abs(hit.score) < 1 ? 4 : 2)));
    rows.append(tr);
  });

  const n = body.results.length;
  const t = body.timings_ms;
  const mode = [ctx.hybrid ? "Hybrid" : "Dense", ctx.reranked ? "reranked" : "first-stage order"];
  $("results-meta").textContent = `${n} of k = ${ctx.k} · ${mode.join(", ")}`;
  $("finding").innerHTML = finding(body, n, moved, ctx);
  drawWaterfall(t, body.degraded);
  $("total").textContent = ms(t.total);
  $("rid").textContent = ctx.rid;
  $("raw").href = ctx.url;
  $("request").hidden = false;
  remember(body.query, ctx, t.total, n);
}

function finding(body, n, moved, ctx) {
  const t = body.timings_ms;
  const d = body.degraded;
  const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const head = `<b>${n} results in ${ms(t.total)}</b>`;
  if (d.includes("dense")) return `${head}. Dense retrieval failed, so BM25 answered alone.`;
  if (d.includes("rerank")) {
    return `${head}. ${rerankFailure(t)}, so these are in first-stage order.`;
  }
  if (ctx.before) {
    return `${head} for “${esc(body.query)}”. Reranking moved ${moved} of the top ${n} from their first-stage positions.`;
  }
  if (ctx.reranked) {
    return `${head} for “${esc(body.query)}”, reranked. First-stage positions are not available for this search.`;
  }
  return `${head} for “${esc(body.query)}”, in first-stage order.`;
}

// The API reports a skipped stage, not why; a duration at the deadline is the only timeout sign.
function rerankFailure(t) {
  const limit = info.deadlines_ms.rerank;
  if (limit !== undefined && t.rerank !== undefined && t.rerank >= limit) {
    return `The reranker missed its ${limit} ms deadline`;
  }
  return "The reranker was unavailable or failed";
}

// Which timed stage a degraded marker points at. "dense" covers encode and ANN search; the last
// of them that recorded a time is the one that failed (a failed encode never starts the search).
function failedStages(t, degraded) {
  const failed = new Set(degraded);
  if (failed.has("dense")) failed.add("ann" in t ? "ann" : "encode");
  return failed;
}

function niceMax(v) {
  const steps = [1, 2, 2.5, 5, 10];
  const mag = 10 ** Math.floor(Math.log10(Math.max(v, 1)));
  for (const s of steps) if (s * mag >= v) return s * mag;
  return 10 * mag;
}

function drawWaterfall(t, degraded) {
  const wf = $("waterfall");
  wf.replaceChildren();
  const max = niceMax(t.total * 1.04);
  let start = 0;
  const failed = failedStages(t, degraded);
  for (const s of STAGES) {
    if (!(s.key in t)) continue;
    const dur = t[s.key];
    const missed = failed.has(s.key);
    wf.append(stageRow(s.name, s.sub(info), start, dur, max, missed ? "is-missed" : "", missed));
    start += dur;
  }
  wf.append(stageRow("Total", "server time", 0, t.total, max, "is-total", false, true));
  const axis = $("axis");
  axis.replaceChildren();
  for (let i = 0; i <= 4; i++) {
    const tick = el("span", "", `${+(max * i / 4).toFixed(1)}`);
    tick.style.left = `${i * 25}%`;
    axis.append(tick);
  }
  axis.lastChild.textContent += " ms";
}

function stageRow(name, sub, start, dur, max, cls, missed, total = false) {
  const row = el("div", `stage${total ? " total-row" : ""}`);
  const label = el("div", "stage-name", name);
  if (sub) label.append(el("small", "", sub));
  const track = el("div", "track");
  const bar = el("div", `bar ${cls}`.trim());
  bar.style.left = `${(start / max) * 100}%`;
  bar.style.width = `${(dur / max) * 100}%`;
  bar.title = `${name}: ${ms(dur)}${missed ? " (skipped: deadline missed or stage failed)" : ""}`;
  track.append(bar);
  const value = el("div", `stage-ms num${missed ? " missed" : ""}`, ms(dur));
  row.append(label, track, value);
  return row;
}

function remember(q, ctx, total, n) {
  history.unshift({ q, k: ctx.k, rerank: ctx.rerank, reranked: ctx.reranked, hybrid: ctx.hybrid, total, n });
  history.length = Math.min(history.length, HISTORY_MAX);
  const list = $("history");
  list.replaceChildren();
  for (const h of history) {
    const li = el("li", "history-item");
    li.tabIndex = 0;
    li.append(el("span", "history-q", h.q), el("span", "history-ms num", ms(h.total)));
    const mode = `${h.hybrid ? "Hybrid" : "Dense"}${h.reranked ? " + rerank" : ""} · ${h.n} results`;
    li.append(el("span", "history-mode", mode));
    const run = () => {
      $("q").value = h.q;
      $("k").value = String(h.k);
      if (!$("rerank").disabled) $("rerank").checked = h.rerank;
      $("hybrid").checked = h.hybrid;
      search(h.q, h.k, h.rerank, h.hybrid);
    };
    li.addEventListener("click", run);
    li.addEventListener("keydown", (e) => { if (e.key === "Enter") run(); });
    list.append(li);
  }
  $("history-empty").hidden = true;
  $("history-meta").textContent = `${history.length} ${history.length === 1 ? "search" : "searches"}`;
}

// ---------- wiring ----------
function submit() {
  const q = $("q").value.trim();
  if (!q) return;
  search(q, Number($("k").value), $("rerank").checked, $("hybrid").checked);
}

$("form").addEventListener("submit", (e) => { e.preventDefault(); submit(); });
for (const id of ["rerank", "hybrid", "k"]) {
  $(id).addEventListener("change", () => { if ($("q").value.trim()) submit(); });
}
const samples = $("samples");
for (const s of SAMPLES) {
  const li = el("li");
  const b = el("button", "sample");
  b.type = "button";
  b.append(el("span", "sample-q", s), el("span", "sample-go", "Search"));
  b.addEventListener("click", () => { $("q").value = s; submit(); });
  li.append(b);
  samples.append(li);
}
document.addEventListener("keydown", (e) => {
  if (e.key === "/" && document.activeElement !== $("q")) { e.preventDefault(); $("q").focus(); }
});

// A link such as /?q=running+shoes&hybrid=true opens straight onto that search.
async function start() {
  await loadInfo();
  loadReady();
  const url = new URLSearchParams(location.search);
  const q = url.get("q");
  if (!q) return;
  $("q").value = q;
  if (url.has("k")) $("k").value = url.get("k");
  if (url.has("hybrid")) $("hybrid").checked = url.get("hybrid") === "true";
  if (url.has("rerank") && info.reranker) $("rerank").checked = url.get("rerank") === "true";
  submit();
}
start();
