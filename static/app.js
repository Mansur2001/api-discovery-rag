const PAGE_SIZE = 5;
const state = {
  baseline: [],
  qos: [],
  baselinePage: 0,
  qosPage: 0,
};

const els = {
  form: document.getElementById("search-form"),
  query: document.getElementById("query"),
  category: document.getElementById("category"),
  topK: document.getElementById("top-k"),
  backend: document.getElementById("backend"),
  status: document.getElementById("status"),
  message: document.getElementById("message"),
  results: document.getElementById("results"),
  baselineList: document.getElementById("baseline-list"),
  qosList: document.getElementById("qos-list"),
  baselinePage: document.getElementById("baseline-page"),
  qosPage: document.getElementById("qos-page"),
  baselineExplanation: document.getElementById("baseline-explanation"),
  qosExplanation: document.getElementById("qos-explanation"),
};

function showMessage(text) {
  els.message.hidden = !text;
  els.message.textContent = text || "";
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function pageCount(items) {
  return Math.max(1, Math.ceil(items.length / PAGE_SIZE));
}

function renderCards(items, page, kind) {
  const start = page * PAGE_SIZE;
  const slice = items.slice(start, start + PAGE_SIZE);
  if (!slice.length) {
    return "<p class='details'>No APIs on this page.</p>";
  }
  return slice.map((item) => {
    const qos = kind === "qos"
      ? `<div class="metrics">
          <span>TOPSIS ${Number(item.topsis_score).toFixed(4)}</span>
          <span>Latency ${item.rt_ms == null ? "N/A" : `${Number(item.rt_ms).toFixed(2)} ms`}</span>
          <span>Throughput ${item.tp_rps == null ? "N/A" : `${Number(item.tp_rps).toFixed(2)} rps`}</span>
          <span>Availability ${item.availability == null ? "N/A" : `${(Number(item.availability) * 100).toFixed(1)}%`}</span>
        </div>`
      : "";
    return `<article class="card">
      <div class="meta">
        <h3>#${item.rank} ${escapeHtml(item.name)}</h3>
        <span class="chip">${escapeHtml(item.method)}</span>
      </div>
      <div class="metrics">
        <span class="chip">${escapeHtml(item.category)}</span>
        <span>Similarity ${Number(item.similarity_score).toFixed(4)}</span>
      </div>
      ${qos}
      <p class="details">${escapeHtml(item.description)}</p>
      <p class="details">${escapeHtml(item.url)}</p>
    </article>`;
  }).join("");
}

function renderPages() {
  const baselinePages = pageCount(state.baseline);
  const qosPages = pageCount(state.qos);
  state.baselinePage = Math.min(state.baselinePage, baselinePages - 1);
  state.qosPage = Math.min(state.qosPage, qosPages - 1);
  els.baselineList.innerHTML = renderCards(state.baseline, state.baselinePage, "baseline");
  els.qosList.innerHTML = renderCards(state.qos, state.qosPage, "qos");
  els.baselinePage.textContent = `Page ${state.baselinePage + 1} of ${baselinePages}`;
  els.qosPage.textContent = `Page ${state.qosPage + 1} of ${qosPages}`;
}

async function loadMeta() {
  const [health, categories, backends] = await Promise.all([
    fetch("/health").then((res) => res.json()),
    fetch("/categories").then((res) => res.json()),
    fetch("/backends").then((res) => res.json()),
  ]);
  els.status.textContent = `${health.dataset_size} APIs · ${health.retrieval_backend} · ${health.llm.mode}`;
  for (const category of categories.categories) {
    const option = document.createElement("option");
    option.value = category;
    option.textContent = category;
    els.category.appendChild(option);
  }
  els.backend.innerHTML = "";
  for (const backend of backends.backends) {
    const option = document.createElement("option");
    option.value = backend;
    option.textContent = backend === "bm25" ? "BM25" : "Chroma";
    els.backend.appendChild(option);
  }
}

els.form.addEventListener("submit", async (event) => {
  event.preventDefault();
  showMessage("Searching…");
  try {
    const response = await fetch("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: els.query.value.trim(),
        top_k: Number(els.topK.value),
        category: els.category.value || null,
        retrieval_backend: els.backend.value,
        include_explanations: true,
      }),
    });
    if (!response.ok) {
      throw new Error(`Search failed (${response.status})`);
    }
    const payload = await response.json();
    state.baseline = payload.baseline_results || [];
    state.qos = payload.qos_results || [];
    state.baselinePage = 0;
    state.qosPage = 0;
    els.baselineExplanation.textContent = payload.baseline_explanation || "";
    els.qosExplanation.textContent = payload.qos_explanation || "";
    els.results.hidden = false;
    renderPages();
    showMessage(state.baseline.length ? "" : "No APIs matched that query.");
  } catch (error) {
    showMessage(error.message);
  }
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
  els.status.textContent = "Catalog failed to load";
  showMessage(error.message);
});
