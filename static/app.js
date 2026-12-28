const PAGE_SIZE = 5;
const METHOD_COLORS = {
  GET: "#28a745",
  POST: "#007bff",
  PUT: "#fd7e14",
  PATCH: "#6f42c1",
  DELETE: "#dc3545",
};

const state = {
  baseline: [],
  qos: [],
  baselinePage: 0,
  qosPage: 0,
};

const els = {
  query: document.getElementById("query"),
  topK: document.getElementById("top-k"),
  topKValue: document.getElementById("top-k-value"),
  category: document.getElementById("category"),
  search: document.getElementById("search"),
  llmStatus: document.getElementById("llm-status"),
  message: document.getElementById("message"),
  welcome: document.getElementById("welcome"),
  results: document.getElementById("results"),
  baselineList: document.getElementById("baseline-list"),
  qosList: document.getElementById("qos-list"),
  baselinePage: document.getElementById("baseline-page"),
  qosPage: document.getElementById("qos-page"),
  baselineExplanation: document.getElementById("baseline-explanation"),
  qosExplanation: document.getElementById("qos-explanation"),
  baselineModel: document.getElementById("baseline-model"),
  qosModel: document.getElementById("qos-model"),
  activeModel: document.getElementById("active-model"),
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function showMessage(text) {
  els.message.hidden = !text;
  els.message.textContent = text || "";
}

function pageCount(items) {
  return Math.max(1, Math.ceil(items.length / PAGE_SIZE));
}

function scoreBar(score, label) {
  const pct = Math.max(0, Math.min(100, score * 100));
  return `<div class="bar-label">${escapeHtml(label)}: ${Number(score).toFixed(4)}</div>
    <div class="bar"><span style="width:${pct.toFixed(0)}%"></span></div>`;
}

function methodBadge(method) {
  const color = METHOD_COLORS[method] || "#6c757d";
  return `<span class="badge" style="background:${color}">${escapeHtml(method)}</span>`;
}

function renderBaselineCard(item) {
  return `<article class="card">
    <div class="card-title"><strong>#${item.rank}</strong> ${escapeHtml(item.name)} ${methodBadge(item.method)} <span class="category">${escapeHtml(item.category)}</span></div>
    ${scoreBar(item.similarity_score, "Similarity")}
    <details><summary>Details</summary>
      <p><strong>Description:</strong> ${escapeHtml(item.description)}</p>
      <p><strong>URL:</strong> <code>${escapeHtml(item.url)}</code></p>
      <p><strong>API ID:</strong> <code>${escapeHtml(item.api_id)}</code></p>
    </details>
    <hr />
  </article>`;
}

function renderQosCard(item) {
  const latency = item.rt_ms == null ? "N/A" : `${Number(item.rt_ms).toFixed(2)} ms`;
  const throughput = item.tp_rps == null ? "N/A" : `${Number(item.tp_rps).toFixed(2)} rps`;
  const availability = item.availability == null ? "N/A" : `${(Number(item.availability) * 100).toFixed(1)}%`;
  return `<article class="card">
    <div class="card-title"><strong>#${item.rank}</strong> ${escapeHtml(item.name)} ${methodBadge(item.method)} <span class="category">${escapeHtml(item.category)}</span></div>
    ${scoreBar(item.topsis_score, "TOPSIS Score")}
    ${scoreBar(item.similarity_score, "Similarity")}
    <div class="metrics">
      <div class="metric"><small>Latency</small>${latency}</div>
      <div class="metric"><small>Throughput</small>${throughput}</div>
      <div class="metric"><small>Availability</small>${availability}</div>
    </div>
    ${item.valid_qos ? "" : "<p class='caption'>*QoS data may be incomplete for this API</p>"}
    <details><summary>Details</summary>
      <p><strong>Description:</strong> ${escapeHtml(item.description)}</p>
      <p><strong>URL:</strong> <code>${escapeHtml(item.url)}</code></p>
      <p><strong>API ID:</strong> <code>${escapeHtml(item.api_id)}</code></p>
    </details>
    <hr />
  </article>`;
}

function renderPages() {
  const baselinePages = pageCount(state.baseline);
  const qosPages = pageCount(state.qos);
  state.baselinePage = Math.min(state.baselinePage, baselinePages - 1);
  state.qosPage = Math.min(state.qosPage, qosPages - 1);
  const baselineSlice = state.baseline.slice(state.baselinePage * PAGE_SIZE, state.baselinePage * PAGE_SIZE + PAGE_SIZE);
  const qosSlice = state.qos.slice(state.qosPage * PAGE_SIZE, state.qosPage * PAGE_SIZE + PAGE_SIZE);
  els.baselineList.innerHTML = baselineSlice.map(renderBaselineCard).join("");
  els.qosList.innerHTML = qosSlice.map(renderQosCard).join("");
  els.baselinePage.textContent = `Page ${state.baselinePage + 1} of ${baselinePages}`;
  els.qosPage.textContent = `Page ${state.qosPage + 1} of ${qosPages}`;
  document.getElementById("baseline-prev").disabled = state.baselinePage === 0;
  document.getElementById("baseline-next").disabled = state.baselinePage >= baselinePages - 1;
  document.getElementById("qos-prev").disabled = state.qosPage === 0;
  document.getElementById("qos-next").disabled = state.qosPage >= qosPages - 1;
}

async function loadMeta() {
  const [health, categories] = await Promise.all([
    fetch("/health").then((res) => res.json()),
    fetch("/categories").then((res) => res.json()),
  ]);
  els.llmStatus.textContent = health.llm.reason;
  for (const category of categories.categories) {
    const option = document.createElement("option");
    option.value = category;
    option.textContent = category;
    els.category.appendChild(option);
  }
}

async function runSearch() {
  const query = els.query.value.trim();
  if (!query) {
    showMessage("Please enter a search query.");
    return;
  }
  showMessage("Searching and ranking APIs...");
  try {
    const response = await fetch("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: Number(els.topK.value),
        category: els.category.value || null,
        include_explanations: true,
      }),
    });
    if (!response.ok) throw new Error(`Search failed (${response.status})`);
    const payload = await response.json();
    state.baseline = payload.baseline_results || [];
    state.qos = payload.qos_results || [];
    state.baselinePage = 0;
    state.qosPage = 0;
    const model = payload.model_id || "retrieval-only";
    els.baselineExplanation.textContent = payload.baseline_explanation || "";
    els.qosExplanation.textContent = payload.qos_explanation || "";
    els.baselineModel.textContent = `Powered by ${model}`;
    els.qosModel.textContent = `Powered by ${model}`;
    els.activeModel.textContent = `Active Model: ${model}`;
    els.welcome.hidden = true;
    els.results.hidden = false;
    renderPages();
    showMessage(state.baseline.length || state.qos.length ? "" : "No APIs found matching your query. Try a different search term or remove the category filter.");
  } catch (error) {
    showMessage(error.message);
  }
}

els.topK.addEventListener("input", () => {
  els.topKValue.textContent = els.topK.value;
});
els.search.addEventListener("click", runSearch);
els.query.addEventListener("keydown", (event) => {
  if (event.key === "Enter") runSearch();
});
document.getElementById("baseline-prev").addEventListener("click", () => {
  state.baselinePage = Math.max(0, state.baselinePage - 1);
  renderPages();
});
document.getElementById("baseline-next").addEventListener("click", () => {
  state.baselinePage = Math.min(pageCount(state.baseline) - 1, state.baselinePage + 1);
  renderPages();
});
document.getElementById("qos-prev").addEventListener("click", () => {
  state.qosPage = Math.max(0, state.qosPage - 1);
  renderPages();
});
document.getElementById("qos-next").addEventListener("click", () => {
  state.qosPage = Math.min(pageCount(state.qos) - 1, state.qosPage + 1);
  renderPages();
});

loadMeta().catch((error) => {
  els.llmStatus.textContent = "Could not load catalog status.";
  showMessage(error.message);
});
