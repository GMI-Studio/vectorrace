"use strict";

const byId = (id) => document.getElementById(id);
const state = {
  csrf: "",
  datasets: [],
  models: [],
  rows: [],
  view: "model",
  loading: null,
  starting: false,
  job: null,
  importBusy: false,
  comparison: 0,
  plotRows: [],
};
const maxArtifactBytes = 16 * 1024 * 1024;
const score = new Intl.NumberFormat(undefined, {maximumFractionDigits: 3, minimumFractionDigits: 3});
const percent = new Intl.NumberFormat(undefined, {style: "percent", maximumFractionDigits: 1});
const whole = new Intl.NumberFormat(undefined, {maximumFractionDigits: 0});
const decimal = new Intl.NumberFormat(undefined, {maximumFractionDigits: 2});
const milliseconds = new Intl.NumberFormat(undefined, {maximumSignificantDigits: 3});
const signed = new Intl.NumberFormat(undefined, {
  maximumFractionDigits: 3, minimumFractionDigits: 3, signDisplay: "exceptZero",
});
const missing = "—";

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function format(number, formatter) {
  return Number.isFinite(number) ? formatter.format(number) : missing;
}

function latency(micros) {
  return Number.isFinite(micros) ? milliseconds.format(micros / 1000) : missing;
}

function indexSize(bytes) {
  if (!Number.isFinite(bytes)) return missing;
  if (bytes < 1024) return whole.format(bytes) + " B";
  if (bytes < 1024 ** 2) return decimal.format(bytes / 1024) + " KiB";
  return decimal.format(bytes / 1024 ** 2) + " MiB";
}

function datasetLabel(id) {
  return state.datasets.find((dataset) => dataset.id === id)?.label || id;
}

function modelLabel(id) {
  return state.models.find((model) => model.id === id)?.label || id;
}

function configuration(row) {
  if (row.view === "model") return modelLabel(row.model);
  const config = row.setting === "" || row.setting == null ? row.algorithm : row.algorithm + " · " + row.setting;
  return config + " · " + modelLabel(row.model);
}

function option(value, label, disabled = false) {
  const node = element("option", label);
  node.value = value;
  node.disabled = disabled;
  return node;
}

function fillSelect(select, placeholder, options, preferred = select.value) {
  select.replaceChildren(option("", placeholder), ...options);
  if (options.some((candidate) => candidate.value === preferred && !candidate.disabled)) {
    select.value = preferred;
  }
}

function status(id, message) {
  const node = byId(id);
  if (node.textContent !== message) node.textContent = message;
}

async function request(path, body) {
  const headers = {"Accept": "application/json"};
  const init = {headers, credentials: "same-origin", cache: "no-store", redirect: "error"};
  if (body !== undefined) {
    init.method = "POST";
    headers["Content-Type"] = "application/json";
    headers["X-VectorRace-CSRF"] = state.csrf;
    init.body = JSON.stringify(body);
  }
  const response = await fetch(path, init);
  if (!response.ok) {
    const error = new Error("Request failed");
    error.status = response.status;
    throw error;
  }
  return response.json();
}

function failureText(error, fallback) {
  if (error.status === 403) return "The lab session changed. Refresh the lab and try again.";
  if (error.status === 413) return "The request exceeds the server’s size limit.";
  if (error.status === 409 || error.status === 429) return "The lab is busy. Try again in a moment.";
  return fallback;
}

function updateForms() {
  const active = Boolean(state.csrf) && !state.loading;
  const runBusy = state.starting || Boolean(state.job);
  const hasDataset = Boolean(byId("run-dataset").value);
  const anyModel = Array.from(byId("run-models").querySelectorAll("input:checked")).some((input) => !input.disabled);
  byId("run-dataset").disabled = !active || runBusy || !state.datasets.some((dataset) => dataset.available);
  byId("model-fieldset").disabled = !active || runBusy || !state.models.some((model) => model.available);
  byId("run-button").disabled = !active || runBusy || !hasDataset || !anyModel;
  byId("artifact-file").disabled = !active || state.importBusy;
  byId("import-button").disabled = !active || state.importBusy || !byId("artifact-file").files.length;
  const selected = state.datasets.find((dataset) => dataset.id === byId("run-dataset").value);
  const available = state.datasets.some((dataset) => dataset.available);
  status("dataset-note", selected?.note || (available ? "" : "No datasets are ready."));
}

function renderRegistry() {
  const datasetSelect = byId("run-dataset");
  const selected = datasetSelect.value || state.datasets.find((dataset) => dataset.available)?.id;
  fillSelect(datasetSelect, "Choose a dataset", state.datasets.map((dataset) =>
    option(dataset.id, dataset.label + (dataset.available ? "" : " (unavailable)"), !dataset.available)
  ), selected);
  const unavailableNotes = state.datasets.filter((dataset) => !dataset.available && dataset.note)
    .map((dataset) => dataset.label + " — " + dataset.note);
  if (unavailableNotes.length && !byId("dataset-availability")) {
    const notes = element("p", undefined, "help field-note");
    notes.id = "dataset-availability";
    byId("dataset-note").after(notes);
  }
  if (byId("dataset-availability")) status("dataset-availability", unavailableNotes.join(" · "));

  const modelList = byId("run-models");
  const alreadyRendered = modelList.querySelector("input") !== null;
  const checked = new Set(Array.from(modelList.querySelectorAll("input:checked"), (input) => input.value));
  const first = state.models.find((model) => model.available);
  modelList.replaceChildren();
  for (const model of state.models) {
    const label = element("label", undefined, "model-option");
    const check = element("input");
    check.type = "checkbox";
    check.name = "models";
    check.value = model.id;
    check.disabled = !model.available;
    check.checked = model.available && (alreadyRendered ? checked.has(model.id) : model.id === first?.id);
    const detail = element("span", model.label);
    const note = [model.available ? "" : "Unavailable", model.note].filter(Boolean).join(" · ");
    if (note) detail.append(element("span", note));
    label.append(check, detail);
    modelList.append(label);
  }
  if (!state.models.length) modelList.append(element("p", "No models are registered.", "help"));
  updateForms();
}

function loadLab() {
  const next = (state.loading || Promise.resolve()).then(refreshLab);
  state.loading = next;
  byId("retry-load").disabled = true;
  updateForms();
  return next.finally(() => {
    if (state.loading !== next) return;
    state.loading = null;
    byId("retry-load").disabled = false;
    updateForms();
  });
}

async function refreshLab() {
  try {
    const data = await request("/api/lab");
    if (typeof data.csrf !== "string" || !Array.isArray(data.datasets) ||
        !Array.isArray(data.models) || !Array.isArray(data.rows)) throw new Error("Invalid lab response");
    state.csrf = data.csrf;
    state.datasets = data.datasets;
    state.models = data.models;
    state.rows = data.rows;
    byId("connection-error").hidden = true;
    renderRegistry();
    renderResults();
    return true;
  } catch {
    byId("connection-error").hidden = false;
    status("connection-message", "Couldn’t refresh the lab. Check the local server and try again.");
    if (!state.csrf) status("result-status", "Benchmark results are unavailable.");
    return false;
  }
}

function appendDetail(list, label, value) {
  if (value === undefined || value === null || value === "") return;
  list.append(element("dt", label), element("dd", value));
}

function manifestValue(value) {
  if (typeof value === "boolean") return value ? "Yes" : "No";
  if (Number.isFinite(value)) return String(value);
  // Only render identifier-like scalar fields. URLs, paths and arbitrary metadata stay out.
  return typeof value === "string" && /^[a-zA-Z0-9][a-zA-Z0-9 ._:+-]{0,127}$/.test(value) ? value : undefined;
}

function provenance(row) {
  const details = element("details", undefined, "provenance");
  details.append(element("summary", row.source === "external" ? "External" : "Local"));
  const list = element("dl");
  appendDetail(list, "Row ID", row.id);
  const m = row.manifest || {};
  const fields = [
    ["Cohort fingerprint", row.cohort],
    ["Dataset fingerprint", m.dataset_digest],
    ["Workload fingerprint", m.workload],
    ["Model source", m.model?.repo],
    ["Model revision", m.model?.revision],
    ["ONNX SHA-256", m.model?.sha256?.["model.onnx"]],
    ["Tokenizer SHA-256", m.model?.sha256?.["tokenizer.json"]],
    ["Token cap", m.encoding?.max_tokens],
    ["Truncated documents", m.encoding?.documents_truncated],
    ["Truncated queries", m.encoding?.queries_truncated],
    ["Metric", m.protocol?.metric],
    ["Top k", m.protocol?.k],
    ["Seed", m.protocol?.seed],
    ["Timed repeats", m.protocol?.repeats],
    ["Hardware", m.hardware?.cpu],
    ["Runtime", m.runtime?.onnxruntime ? "ONNX Runtime " + m.runtime.onnxruntime : undefined],
    ["Tie-aware fidelity", format(row.metrics?.fidelity, percent)],
    ["Strict ID fidelity", format(row.metrics?.strict_fidelity, percent)],
    ["Underfilled queries", row.metrics?.underfilled],
    ["Timing", row.source === "external" ? "External timings excluded" : "Recorded by the local runner"],
    ["Dataset selection", m.dataset_recipe?.selection],
    ["Dataset license", m.dataset_recipe?.license],
  ];
  for (const [label, value] of fields) appendDetail(list, label, value);
  details.append(list);
  return details;
}

let tableHintCount = 0;

function dataTable(caption, headers) {
  const region = element("div", undefined, "table-scroll");
  region.tabIndex = 0;
  region.setAttribute("role", "region");
  region.setAttribute("aria-label", caption);
  const table = element("table");
  const head = table.createTHead().insertRow();
  table.createCaption().textContent = caption;
  for (const [label, numeric] of headers) {
    const cell = element("th", label, numeric ? "numeric" : undefined);
    cell.scope = "col";
    head.append(cell);
  }
  const body = table.createTBody();
  region.append(table);
  const wrapper = element("div", undefined, "table-wrap");
  const hint = element("p", "Scroll sideways for more columns.", "help table-hint");
  hint.id = "table-scroll-hint-" + (++tableHintCount);
  region.setAttribute("aria-describedby", hint.id);
  wrapper.append(hint, region);
  return {region: wrapper, body};
}

function rowHeading(row, label) {
  const cell = element("th", label);
  cell.scope = "row";
  row.append(cell);
}

function numericCells(row, values) {
  row.append(...values.map((value) => element("td", value, "numeric")));
}

function renderTable(rows, caption, view) {
  const cost = view === "algorithm";
  const headers = [[cost ? "Configuration" : "Model"], ["nDCG", true], ["Recall", true], ["MRR", true]];
  if (cost) headers.push(["Tie-aware fidelity", true], ["Strict fidelity", true], ["p50 (ms)", true], ["p95 (ms)", true], ["Queries/s", true],
    ["Build (ms)", true], ["Index size", true]);
  headers.push(["Judged / queries", true], ["Source"]);
  const {region, body} = dataTable(caption, headers);
  for (const result of rows) {
    const row = body.insertRow();
    const metrics = result.metrics || {};
    rowHeading(row, configuration(result));
    numericCells(row, [format(metrics.ndcg, score), format(metrics.recall, score), format(metrics.mrr, score)]);
    if (cost) numericCells(row, [
      format(metrics.fidelity, percent), format(metrics.strict_fidelity, percent), latency(metrics.p50_us), latency(metrics.p95_us),
      format(metrics.qps, decimal), format(metrics.build_ms, decimal), indexSize(metrics.index_bytes),
    ]);
    numericCells(row, [format(metrics.judged, whole) + " / " + format(metrics.queries, whole)]);
    const cell = row.insertCell();
    cell.className = "provenance-cell";
    cell.append(provenance(result));
  }
  return region;
}

function groupKey(row) {
  return JSON.stringify([row.dataset, row.cohort]);
}

function groupRows(rows) {
  const groups = new Map();
  for (const row of rows) {
    const key = groupKey(row);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  }
  return [...groups.values()];
}

function sortModels(rows) {
  const key = byId("sort-models").value;
  const ndcg = (row) => Number.isFinite(row.metrics?.[key]) ? row.metrics[key] : -1;
  return rows.sort((a, b) => ndcg(b) - ndcg(a) || configuration(a).localeCompare(configuration(b)));
}

function renderGroup(rows) {
  const {dataset, cohort, view} = rows[0];
  const group = element("section", undefined, "result-group");
  const heading = element("div", undefined, "group-heading");
  const label = datasetLabel(dataset);
  heading.append(element("h3", label), element("span", "Cohort " + cohort.slice(0, 10), "cohort"));
  group.append(heading);
  if (view === "algorithm") {
    const configurations = [...rows].sort((a, b) => configuration(a).localeCompare(configuration(b)));
    group.append(renderTable(configurations, "Fixed-vector search · " + label, view));
  } else {
    const models = sortModels(rows.filter((row) => !row.lexical));
    const lexical = rows.filter((row) => row.lexical);
    if (models.length) group.append(renderTable(models, "Exact embedding ranking · " + label, view));
    if (lexical.length) group.append(renderTable(lexical, "Lexical baseline · " + label, view));
  }
  return group;
}

function renderResults() {
  const datasetFilter = byId("filter-dataset");
  const cohortFilter = byId("filter-cohort");
  const inView = state.rows.filter((row) => row.view === state.view);
  const datasets = [...new Set(inView.map((row) => row.dataset))]
    .sort((a, b) => datasetLabel(a).localeCompare(datasetLabel(b)));
  fillSelect(datasetFilter, "All datasets", datasets.map((id) => option(id, datasetLabel(id))));
  const inDataset = inView.filter((row) => !datasetFilter.value || row.dataset === datasetFilter.value);
  const cohortLabels = new Map();
  for (const row of inDataset) {
    const dataset = datasetLabel(row.dataset);
    const model = row.view === "algorithm" ? modelLabel(row.model) : "Exact model comparison";
    cohortLabels.set(row.cohort, dataset + " · " + model + " · " + row.cohort.slice(0, 10));
  }
  const cohorts = [...cohortLabels]
    .sort((a, b) => a[1].localeCompare(b[1]));
  fillSelect(cohortFilter, "All cohorts", cohorts.map(([id, label]) => option(id, label)));
  datasetFilter.disabled = !datasets.length;
  cohortFilter.disabled = !cohorts.length;

  const matches = inDataset.filter((row) => !cohortFilter.value || row.cohort === cohortFilter.value);
  const isModel = state.view === "model";
  byId("sort-models-label").hidden = !isModel;
  const rows = matches.filter((row) => row.latest !== false);
  const groups = groupRows(rows);
  byId("result-content").hidden = false;
  status("result-status", rows.length
    ? whole.format(rows.length) + (rows.length === 1 ? " result" : " results") + " across " +
      whole.format(groups.length) + (groups.length === 1 ? " cohort" : " cohorts")
    : "No " + (isModel ? "embedding" : "algorithm") + " results yet. Run an experiment or import a result.");
  status("view-description", isModel
    ? "Exact search scores measured against held-out relevance judgments. The latest run per model is ranked within its cohort. Earlier runs remain available for comparison."
    : "Compare search configurations on fixed vectors. Fidelity measures agreement with exact search.");
  byId("result-groups").replaceChildren(...groups.map(renderGroup));
  renderPlot(isModel ? [] : groups);
  byId("tradeoff").hidden = isModel;
  renderComparisonPicker(groupRows(matches));
}

function renderPlot(groups) {
  const canvas = byId("cost-plot");
  const metric = byId("plot-metric").value;
  const quality = metric === "ndcg" ? "nDCG" : "fidelity";
  status("plot-title", (metric === "ndcg" ? "nDCG" : "Fidelity") + " vs. latency");
  state.plotRows = groups.length === 1 ? groups[0].filter((row) =>
    row.source === "local" && Number.isFinite(row.metrics?.p95_us) && row.metrics.p95_us >= 0 &&
    Number.isFinite(row.metrics?.[metric]) && row.metrics[metric] >= 0 && row.metrics[metric] <= 1
  ) : [];
  canvas.hidden = !state.plotRows.length;
  byId("plot-key").hidden = canvas.hidden;
  let description = "Run an experiment to plot local latency and fidelity.";
  if (groups.length > 1) description = "Filter to one dataset and cohort to plot comparable runs.";
  if (groups.length === 1 && !state.plotRows.length) {
    description = "This cohort has no local results with both latency and " + quality + " measurements.";
  }
  if (state.plotRows.length) {
    description = whole.format(state.plotRows.length) + (state.plotRows.length === 1 ? " local result" : " local results") +
      " plotted. Higher and farther left means higher " + quality + " and lower p95 latency. Exact values are in the table.";
  }
  status("plot-description", description);
  requestAnimationFrame(drawPlot);
}

function drawPlot() {
  const canvas = byId("cost-plot");
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (canvas.hidden || !width || !height) return;
  const pixelRatio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * pixelRatio);
  canvas.height = Math.round(height * pixelRatio);
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  ctx.scale(pixelRatio, pixelRatio);

  const left = 46;
  const top = 13;
  const right = width - 18;
  const bottom = height - 43;
  const max = Math.max(...state.plotRows.map((row) => row.metrics.p95_us / 1000), .001);
  const scale = 10 ** Math.floor(Math.log10(max));
  const tickCount = width < 420 ? 3 : 4;
  const tickSize = Math.ceil(max / scale * 1.1 / tickCount) * scale;
  const x = (value) => left + value / (tickCount * tickSize) * (right - left);
  const y = (value) => bottom - value * (bottom - top);
  const style = getComputedStyle(canvas);
  const rule = style.getPropertyValue("--rule").trim();
  const muted = style.getPropertyValue("--muted").trim();
  const accent = style.getPropertyValue("--accent").trim();

  function gridLine(fromX, fromY, toX, toY) {
    ctx.beginPath();
    ctx.moveTo(fromX, fromY);
    ctx.lineTo(toX, toY);
    ctx.stroke();
  }
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = muted;
  ctx.strokeStyle = rule;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const fidelity of [0, .25, .5, .75, 1]) {
    gridLine(left, y(fidelity), right, y(fidelity));
    ctx.fillText(percent.format(fidelity), left - 7, y(fidelity));
  }
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let tick = 0; tick <= tickCount; tick += 1) {
    const value = tick * tickSize;
    gridLine(x(value), top, x(value), bottom);
    ctx.fillText(milliseconds.format(value), x(value), bottom + 7);
  }
  ctx.font = "600 11px system-ui, sans-serif";
  ctx.fillText("p95 latency (ms)", (left + right) / 2, bottom + 24);
  ctx.fillStyle = accent;
  ctx.strokeStyle = style.getPropertyValue("--surface").trim();
  ctx.lineWidth = 1.5;
  const metric = byId("plot-metric").value;
  for (const {metrics, algorithm} of state.plotRows) {
    const px = x(metrics.p95_us / 1000);
    const py = y(metrics[metric]);
    ctx.beginPath();
    if (algorithm === "exact") {
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
    } else if (algorithm === "ivf") {
      ctx.rect(px - 4, py - 4, 8, 8);
    } else {
      ctx.moveTo(px, py - 5);
      ctx.lineTo(px + 5, py);
      ctx.lineTo(px, py + 5);
      ctx.lineTo(px - 5, py);
      ctx.closePath();
    }
    ctx.fill();
    ctx.stroke();
  }
}

function comparisonLabel(row) {
  return configuration(row) + " · " + (row.source === "external" ? "External" : "Local") + " · " + row.id.slice(0, 10);
}

function clearComparison() {
  state.comparison += 1;
  status("compare-status", "");
  status("compare-error", "");
  byId("compare-output").replaceChildren();
}

function renderComparisonPicker(groups) {
  clearComparison();
  const comparable = groups.filter((group) => group.length > 1).flat();
  const baseline = byId("compare-baseline");
  const candidate = byId("compare-candidate");
  fillSelect(baseline, "Choose a baseline", comparable.map((row) =>
    option(row.id, datasetLabel(row.dataset) + " · " + comparisonLabel(row))
  ));
  const first = comparable.find((row) => row.id === baseline.value);
  const compatible = first ? comparable.filter((row) =>
    row.id !== first.id && row.view === first.view && groupKey(row) === groupKey(first)
  ) : [];
  fillSelect(candidate, "Choose a candidate", compatible.map((row) => option(row.id, comparisonLabel(row))));
  candidate.disabled = !compatible.length;
  byId("compare-panel").hidden = !comparable.length;
  byId("compare-button").disabled = !baseline.value || !candidate.value;
}

function currentGroups() {
  const dataset = byId("filter-dataset").value;
  const cohort = byId("filter-cohort").value;
  return groupRows(state.rows.filter((row) => row.view === state.view &&
    (!dataset || row.dataset === dataset) && (!cohort || row.cohort === cohort)));
}

function renderQueryResults(queries, baseline, candidate) {
  if (!queries.length) {
    status("compare-status", "These results have no comparable queries.");
    return;
  }
  status("compare-status", whole.format(queries.length) + (queries.length === 1 ? " query compared." : " queries compared."));
  const output = byId("compare-output");
  output.append(element("p", "Baseline · " + comparisonLabel(baseline) + "   /   Candidate · " +
    comparisonLabel(candidate), "compare-caption"));
  const {region, body} = dataTable("Held-out query comparison", [
    ["Query"], ["nDCG B → C", true], ["Recall B → C", true], ["MRR B → C", true],
    ["Fidelity B → C", true], ["Δ nDCG", true], ["Returned documents"],
  ]);
  const pair = (a, b, formatter) => format(a, formatter) + " → " + format(b, formatter);
  const ids = (values, empty) => Array.isArray(values) ? (values.join(", ") || empty) : missing;
  for (const query of queries) {
    const row = body.insertRow();
    rowHeading(row, query.query);
    const a = query.baseline || {};
    const b = query.candidate || {};
    numericCells(row, [
      pair(a.ndcg, b.ndcg, score), pair(a.recall, b.recall, score), pair(a.mrr, b.mrr, score),
      pair(a.fidelity, b.fidelity, percent), format(query.delta, signed),
    ]);
    const details = element("details", undefined, "query-results");
    const lost = Array.isArray(query.missing) ? query.missing.length : null;
    details.append(element("summary", lost === null ? "View IDs" : whole.format(lost) + " missing"));
    const list = element("dl");
    appendDetail(list, "Returned positions", pair(a.returned_count, b.returned_count, whole));
    appendDetail(list, "Strict ID fidelity", pair(a.strict_fidelity, b.strict_fidelity, percent));
    appendDetail(list, "Missing from candidate", ids(query.missing, "None"));
    appendDetail(list, "Baseline IDs in rank order", ids(a.ids, "None"));
    appendDetail(list, "Candidate IDs in rank order", ids(b.ids, "None"));
    details.append(list);
    row.insertCell().append(details);
  }
  output.append(region);
}

async function compare(event) {
  event.preventDefault();
  const baseline = state.rows.find((row) => row.id === byId("compare-baseline").value && row.view === state.view);
  const candidate = state.rows.find((row) => row.id === byId("compare-candidate").value && row.view === state.view);
  if (!baseline || !candidate || baseline.id === candidate.id || groupKey(baseline) !== groupKey(candidate)) return;

  clearComparison();
  const version = state.comparison;
  const params = new URLSearchParams({baseline: baseline.id, candidate: candidate.id});
  status("compare-status", "Comparing queries…");
  byId("compare-button").disabled = true;
  try {
    const result = await request("/api/lab/compare?" + params);
    if (version === state.comparison) renderQueryResults(result.queries, baseline, candidate);
  } catch (error) {
    if (version === state.comparison) {
      status("compare-status", "");
      status("compare-error", failureText(error, "Couldn’t compare these rows. Try again or choose another pair."));
    }
  } finally {
    if (version === state.comparison) byId("compare-button").disabled = false;
  }
}

async function checkJob() {
  const job = state.job;
  if (!job) return;
  const retry = byId("retry-job");
  retry.hidden = true;
  status("run-error", "");
  try {
    const result = await request("/api/lab/jobs/" + encodeURIComponent(job.id));
    if (result.status === "done") {
      status("run-status", "Experiment complete. Refreshing results…");
      const loaded = await loadLab();
      state.job = null;
      status("run-status", loaded ? "Experiment complete. Find its dataset in Benchmark results."
        : "Experiment complete. Refresh the lab to see the results.");
    } else if (result.status === "error") {
      state.job = null;
      status("run-status", "");
      status("run-error", result.error || "The experiment failed. Check the local dataset and model setup.");
    } else if (result.status === "queued" || result.status === "running") {
      const message = result.status === "queued" ? "Experiment queued" : "Experiment running";
      const stage = manifestValue(result.stage);
      status("run-status", stage ? message + " · " + stage : message + "…");
      setTimeout(checkJob, 900);
    } else {
      throw new Error("Unknown job state");
    }
  } catch (error) {
    status("run-status", "");
    if (error.status === 404) {
      state.job = null;
      status("run-error", "The local server no longer has this job. Refresh the lab to check for results.");
    } else {
      status("run-error", "Couldn’t check the experiment status. Check the local server and try again.");
      retry.hidden = false;
    }
  } finally {
    updateForms();
  }
}

async function run(event) {
  event.preventDefault();
  if (byId("run-button").disabled) return;
  const dataset = byId("run-dataset").value;
  const models = Array.from(byId("run-models").querySelectorAll("input:checked:not(:disabled)"),
    (input) => input.value);
  if (!dataset || !models.length) return;
  state.starting = true;
  updateForms();
  status("run-status", "Submitting experiment…");
  status("run-error", "");
  try {
    const accepted = await request("/api/lab/run", {dataset, models});
    if (typeof accepted.id !== "string" || !accepted.id) throw new Error("Missing job ID");
    state.job = {id: accepted.id};
    status("run-status", "Experiment queued…");
    void checkJob();
  } catch (error) {
    status("run-status", "");
    status("run-error", failureText(error, "Couldn’t start the experiment. Refresh the lab and check your selections."));
  } finally {
    state.starting = false;
    updateForms();
  }
}

async function importResult(event) {
  event.preventDefault();
  if (byId("import-button").disabled) return;
  const fileInput = byId("artifact-file");
  const file = fileInput.files[0];
  status("import-status", "");
  status("import-error", "");
  if (file.size === 0 || file.size > maxArtifactBytes) {
    status("import-error", "Choose a nonempty JSON artifact no larger than 16 MiB.");
    return;
  }

  state.importBusy = true;
  updateForms();
  let artifact;
  try {
    artifact = JSON.parse(await file.text());
  } catch {
    status("import-error", "This file isn’t valid JSON. Choose one benchmark result artifact.");
  }
  if (artifact && typeof artifact === "object" && !Array.isArray(artifact)) {
    try {
      status("import-status", "Importing result…");
      const registered = await request("/api/lab/import", artifact);
      fileInput.value = "";
      const loaded = await loadLab();
      status("import-status", loaded ? (registered.source === "local"
        ? "Result imported with a local timing receipt."
        : "Result imported. External timings were excluded.")
        : "Result imported. Refresh the lab to see it.");
    } catch (error) {
      status("import-status", "");
      status("import-error", failureText(error, "Couldn’t import this artifact. Check that it matches a prepared benchmark cohort."));
    }
  } else if (!byId("import-error").textContent) {
    status("import-error", "Choose a benchmark artifact containing one JSON object.");
  }
  state.importBusy = false;
  updateForms();
}

for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => {
    if (state.view === button.dataset.view) return;
    state.view = button.dataset.view;
    for (const choice of document.querySelectorAll("[data-view]")) {
      choice.setAttribute("aria-pressed", String(choice === button));
    }
    if (state.csrf) renderResults();
  });
}
byId("retry-load").addEventListener("click", loadLab);
byId("run-form").addEventListener("change", updateForms);
byId("run-form").addEventListener("submit", run);
byId("retry-job").addEventListener("click", checkJob);
byId("artifact-file").addEventListener("change", () => {
  status("import-error", "");
  status("import-status", "");
  updateForms();
});
byId("import-form").addEventListener("submit", importResult);
byId("filter-dataset").addEventListener("change", () => {
  byId("filter-cohort").value = "";
  renderResults();
});
byId("filter-cohort").addEventListener("change", renderResults);
byId("sort-models").addEventListener("change", renderResults);
byId("plot-metric").addEventListener("change", renderResults);
byId("compare-baseline").addEventListener("change", () => {
  byId("compare-candidate").value = "";
  renderComparisonPicker(currentGroups());
});
byId("compare-candidate").addEventListener("change", () => {
  clearComparison();
  byId("compare-button").disabled = !byId("compare-candidate").value;
});
byId("compare-form").addEventListener("submit", compare);
new ResizeObserver(drawPlot).observe(byId("cost-plot"));
void loadLab();
