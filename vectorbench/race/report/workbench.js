"use strict";

const maxPayloadBytes = 16 * 1024 * 1024;
const byId = (id) => document.getElementById(id);
const form = byId("run-form");
const submit = byId("submit");
const model = byId("model");
const modeLabels = { demo: "Synthetic demo", vectors: "Precomputed vectors", text: "Text + model" };
const statusLabels = { queued: "Queued", running: "Running", done: "Completed", error: "Failed" };
const jsonlFields = {
  vectors: ["baseline-documents", "baseline-queries", "candidate-documents", "candidate-queries"],
  text: ["documents", "queries"],
};
const history = new Map();
let csrf = "";
let submitting = false;
let readingFiles = 0;
let activeRun = null;
let statusRequest = null;
let pollTimer = null;

function node(tag, value, className) {
  const element = document.createElement(tag);
  if (value !== undefined) element.textContent = value;
  if (className) element.className = className;
  return element;
}

function setMessage(id, message) {
  const element = byId(id);
  element.hidden = !message;
  if (element.textContent !== message) element.textContent = message;
}

async function api(path, options = {}) {
  const response = await fetch(path, { ...options, credentials: "same-origin", mode: "same-origin", cache: "no-store" });
  const body = await response.json().catch(() => null);
  if (!response.ok || !body) {
    const error = new Error(body?.error || `The local server could not complete the request (HTTP ${response.status}).`);
    error.status = response.status;
    throw error;
  }
  return body;
}

function mode() {
  return form.elements.mode.value;
}

function updateSubmit() {
  const selected = mode();
  submit.disabled = !csrf || submitting || readingFiles > 0 || (selected === "text" && !model.value);
  submit.textContent = submitting ? "Submitting…" : selected === "demo" ? "Run synthetic demo" : "Run comparison";
}

function updateMode() {
  for (const name of Object.keys(modeLabels)) byId(`mode-${name}`).hidden = name !== mode();
  setMessage("form-error", "");
  byId("input-status").textContent = "";
  updateSubmit();
}

function updateSettingsSummary() {
  const metric = form.elements.metric.selectedOptions[0].textContent;
  const { k, lists } = form.elements;
  byId("settings-summary").textContent = `${metric} · top ${k.value || "—"} · ${lists.value || "—"} lists`;
}

function addDataset(parent, key, label) {
  const field = byId("jsonl-input").content.cloneNode(true);
  const editor = field.querySelector("textarea");
  const fileInput = field.querySelector('input[type="file"]');
  const caption = field.querySelector("label");
  caption.htmlFor = key;
  caption.textContent = label;
  editor.id = key;
  editor.placeholder = "Paste JSONL here or choose a file";
  fileInput.setAttribute("aria-label", `Load ${label.toLowerCase()} from a JSONL file`);
  fileInput.addEventListener("change", async () => {
    const [file] = fileInput.files;
    if (!file) return;
    if (file.size > maxPayloadBytes) {
      setMessage("form-error", "The selected JSONL file exceeds the 16 MiB request limit.");
      fileInput.value = "";
      return;
    }
    readingFiles += 1;
    updateSubmit();
    fileInput.disabled = true;
    try {
      editor.value = await file.text();
      editor.removeAttribute("aria-invalid");
      setMessage("form-error", "");
      byId("input-status").textContent = `${label} loaded from file.`;
    } catch {
      setMessage("form-error", `Could not read the ${label.toLowerCase()} file. Choose it again or paste its JSONL.`);
    } finally {
      fileInput.value = "";
      fileInput.disabled = false;
      readingFiles -= 1;
      updateSubmit();
    }
  });
  parent.append(field);
}

function initializeDatasets() {
  const vectors = byId("vector-inputs");
  for (const side of ["Baseline", "Candidate"]) {
    const group = node("fieldset", undefined, "dataset-side");
    group.append(node("legend", side));
    addDataset(group, `${side.toLowerCase()}-documents`, `${side} document vectors`);
    addDataset(group, `${side.toLowerCase()}-queries`, `${side} query vectors`);
    vectors.append(group);
  }
  addDataset(byId("text-inputs"), "documents", "Documents");
  addDataset(byId("text-inputs"), "queries", "Queries");
}

function fillExample(name) {
  const lines = (rows) => rows.map((row) => JSON.stringify(row)).join("\n");
  const descriptions = [
    "Build a search index for project notes.", "Tag notes by project and owner.",
    "Restore a note from a backup.", "Set up a new team workspace.",
    "Find a note by searching for keywords.", "Archive an old project.",
    "Export a project as a zip file.", "Invite a teammate to a project.",
  ];
  const vectors = [[1, 0], [.8, .2], [-1, 0], [-.8, .2], [0, 1], [0, -1], [.2, -.8], [-.2, .8]];
  const alternate = [[1, .1], [.6, .4], [-1, .1], [-.7, .3], [.7, .6], [.1, -1], [.3, -.7], [-.1, .8]];
  const expected = { id: "q1", expected: ["d1", "d5"], split: "test" };
  const ids = (values, key) => values.map((value, index) => ({ id: `d${index + 1}`, [key]: value }));
  const example = name === "text"
    ? [lines(ids(descriptions, "text")), lines([{ ...expected, text: "How do I index and search project notes?" }])]
    : [lines(ids(vectors, "vector")), lines([{ ...expected, vector: [1, .3] }]),
      lines(ids(alternate, "vector")), lines([{ ...expected, vector: [.9, .3] }])];
  let filled = 0;
  jsonlFields[name].forEach((key, index) => {
    const editor = byId(key);
    if (!editor.value.trim()) {
      editor.value = example[index];
      editor.removeAttribute("aria-invalid");
      filled += 1;
    }
  });
  setMessage("form-error", "");
  byId("input-status").textContent = filled ? "Synthetic sample added to the empty inputs." : "All inputs already contain data.";
}

function invalid(field, message) {
  field.closest("details")?.setAttribute("open", "");
  field.setAttribute("aria-invalid", "true");
  field.focus();
  throw new Error(message);
}

function readJSONL(key) {
  const field = byId(key);
  const label = field.labels[0].textContent;
  if (!field.value.trim()) invalid(field, `Paste ${label.toLowerCase()} or choose a file.`);
  for (const [index, line] of field.value.split(/\r?\n/).entries()) {
    if (!line.trim()) continue;
    let row;
    try { row = JSON.parse(line); } catch { /* Report the field and line below. */ }
    if (!row || typeof row !== "object" || Array.isArray(row)) {
      invalid(field, `${label}, line ${index + 1}, must be a JSON object.`);
    }
  }
  return field.value;
}

function payload() {
  const { elements } = form;
  const { probes, critical, qrels } = elements;
  const probeValues = probes.value.trim().split(",").map((value) => Number(value.trim()));
  const config = {
    metric: elements.metric.value,
    probes: probeValues,
    critical: critical.value.split(/\r?\n/).map((value) => value.trim()).filter(Boolean),
  };
  for (const key of ["k", "lists", "repeats", "base_probes", "candidate_probes"]) {
    config[key] = elements[key].valueAsNumber;
    if (!Number.isSafeInteger(config[key]) || config[key] < 1) {
      invalid(elements[key], `${elements[key].labels[0].textContent} must be a positive integer.`);
    }
  }
  if (!/^\d+(\s*,\s*\d+)*$/.test(probes.value.trim()) || probeValues.some((value, index) =>
    !Number.isSafeInteger(value) || value < 1 || value > config.lists || (index > 0 && value <= probeValues[index - 1]))) {
    invalid(probes, "Enter increasing, comma-separated probe counts from 1 up to the number of IVF lists.");
  }
  for (const key of ["base_probes", "candidate_probes"]) {
    if (!probeValues.includes(config[key])) {
      invalid(elements[key], `${elements[key].labels[0].textContent} must be included in the probe sweep.`);
    }
  }
  for (const key of ["min_mean", "min_worst", "max_relative_mean_drop"]) {
    if (elements[key].value !== "") config[key] = elements[key].valueAsNumber;
  }
  if (new Set(config.critical).size !== config.critical.length) invalid(critical, "Each critical query ID can appear once.");

  const body = { mode: mode(), config };
  if (qrels.value.trim()) {
    try { body.qrels = JSON.parse(qrels.value); } catch { /* Report the invalid object below. */ }
    if (!body.qrels || typeof body.qrels !== "object" || Array.isArray(body.qrels) || !Object.keys(body.qrels).length) {
      invalid(qrels, "Enter a nonempty JSON object mapping query IDs to lists of relevant document IDs or labels.");
    }
  }
  if (body.mode === "vectors") {
    body.baseline = { documents: readJSONL("baseline-documents"), queries: readJSONL("baseline-queries") };
    body.candidate = { documents: readJSONL("candidate-documents"), queries: readJSONL("candidate-queries") };
  } else if (body.mode === "text") {
    body.model = model.value;
    body.documents = readJSONL("documents");
    body.queries = readJSONL("queries");
  }
  return body;
}

function rememberRun(run, prepend = false) {
  let entry = history.get(run.id);
  if (!entry) {
    const button = node("button");
    button.type = "button";
    const name = node("span", undefined, "history-name");
    const label = node("span");
    const status = node("span", undefined, "history-status");
    const id = node("span", run.id, "run-id");
    name.append(label, status);
    button.append(name, id);
    button.addEventListener("click", () => openRun(run.id));
    const row = node("li");
    row.append(button);
    if (prepend) byId("history-list").prepend(row);
    else byId("history-list").append(row);
    entry = { button, label, status };
    history.set(run.id, entry);
  }
  entry.run = run;
  entry.label.textContent = modeLabels[run.mode] || "Comparison";
  if (entry.status.dataset.status !== run.status) {
    entry.status.dataset.status = run.status;
    entry.status.textContent = statusLabels[run.status] || "Unknown";
  }
  byId("history-empty").hidden = true;
}

async function loadSession() {
  const retry = byId("retry-session");
  retry.disabled = true;
  byId("session-error").hidden = true;
  try {
    const session = await api("/api/session");
    const selectedModel = model.value;
    model.replaceChildren();
    for (const item of session.models) model.add(new Option(item.label, item.id));
    if (session.models.some((item) => item.id === selectedModel)) model.value = selectedModel;
    model.disabled = !model.options.length;
    if (model.disabled) model.add(new Option("No registered models", ""));
    for (const run of session.runs) rememberRun(run);
    byId("history-empty").hidden = history.size > 0;
    byId("history-empty").textContent = "Submitted comparisons appear here.";
    csrf = session.csrf;
  } catch (error) {
    byId("session-error").hidden = false;
    byId("session-error-text").textContent = `Could not start the workbench session. ${error.message}`;
    byId("history-empty").textContent = "Run history unavailable.";
  } finally {
    retry.disabled = false;
    updateSubmit();
  }
}

function markCurrent() {
  const current = (button, selected) => {
    if (selected) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  };
  current(byId("new-run"), activeRun === null);
  for (const [id, entry] of history) current(entry.button, id === activeRun);
}

function cancelPoll() {
  statusRequest?.abort();
  clearTimeout(pollTimer);
}

function showSetup() {
  cancelPoll();
  activeRun = null;
  markCurrent();
  byId("run-view").hidden = true;
  byId("setup").hidden = false;
  byId("setup-heading").focus();
}

function openRun(id) {
  cancelPoll();
  activeRun = id;
  markCurrent();
  byId("setup").hidden = true;
  byId("run-view").hidden = false;
  byId("run-result").replaceChildren();
  byId("run-error").hidden = true;
  const run = history.get(id).run;
  byId("run-heading").textContent = modeLabels[run.mode] || "Run details";
  byId("run-meta").textContent = `Run ${run.id}`;
  byId("run-status").textContent = "Loading run details…";
  byId("run-heading").focus();
  pollRun(id);
}

function runError(message, retry) {
  byId("run-status").textContent = "";
  byId("run-error-text").textContent = message;
  byId("run-error").hidden = false;
  byId("retry-run").hidden = !retry;
  byId("edit-setup").hidden = retry;
}

async function pollRun(id) {
  const controller = new AbortController();
  statusRequest = controller;
  try {
    const run = await api(`/api/runs/${encodeURIComponent(id)}`, { signal: controller.signal });
    if (controller.signal.aborted || id !== activeRun) return;
    rememberRun(run);
    if (run.status === "done" && run.result) {
      renderResult(run.result);
      byId("run-status").textContent = "Comparison complete.";
    } else if (run.status === "error") {
      runError(run.error || "The comparison failed. Review the inputs and settings, then submit a new run.", false);
    } else if (run.status === "queued" || run.status === "running") {
      const stage = run.stage ? ` · ${run.stage.replaceAll("_", " ")}` : "";
      const message = `${statusLabels[run.status]}${stage}`;
      if (byId("run-status").textContent !== message) byId("run-status").textContent = message;
      pollTimer = setTimeout(() => pollRun(id), 900);
    } else {
      runError("The server returned incomplete run details. Check the status again.", true);
    }
  } catch (error) {
    if (!controller.signal.aborted && id === activeRun) runError(`Could not load this run. ${error.message}`, true);
  }
}

async function submitRun(event) {
  event.preventDefault();
  if (submit.disabled) return;
  setMessage("form-error", "");
  try {
    const request = payload();
    const body = JSON.stringify(request);
    if (new TextEncoder().encode(body).byteLength > maxPayloadBytes) {
      throw new Error("The combined request exceeds 16 MiB. Reduce the workload and try again.");
    }
    submitting = true;
    updateSubmit();
    const { id } = await api("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-VectorRace-CSRF": csrf },
      body,
    });
    rememberRun({ id, mode: request.mode, status: "queued" }, true);
    openRun(id);
  } catch (error) {
    setMessage("form-error", error.message);
    if (error.status === 403) await loadSession();
  } finally {
    submitting = false;
    updateSubmit();
  }
}

const percent = new Intl.NumberFormat(undefined, { style: "percent", maximumFractionDigits: 1 });
const decimal = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const pct = (value) => Number.isFinite(value) ? percent.format(value) : "—";
const time = (value) => Number.isFinite(value) ? decimal.format(value) : "—";
const delta = (value) => Number.isFinite(value)
  ? `${value > 0 ? "+" : value < 0 ? "−" : ""}${decimal.format(Math.abs(value) * 100)} pp` : "—";

function section(title, className) {
  const region = node("section", undefined, `result-section${className ? ` ${className}` : ""}`);
  region.append(node("h2", title));
  return region;
}

function table(caption, columns, rows) {
  const view = node("div", undefined, "table-scroll");
  const element = node("table");
  const head = element.createTHead().insertRow();
  for (const column of columns) {
    const cell = node("th", column);
    cell.scope = "col";
    head.append(cell);
  }
  const body = element.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    const first = node("th");
    first.scope = "row";
    row.append(first);
    values.forEach((value, index) => {
      const cell = index === 0 ? first : row.insertCell();
      if (value instanceof Node) cell.append(value);
      else cell.textContent = value;
    });
  }
  element.createCaption().textContent = caption;
  view.setAttribute("role", "region");
  view.setAttribute("aria-label", caption);
  view.tabIndex = 0;
  view.append(element);
  return view;
}

function queryLink(panel, label) {
  const link = node("a", label);
  link.href = `#${panel.id}`;
  link.addEventListener("click", () => {
    panel.open = true;
    panel.querySelector("summary").focus();
  });
  return link;
}

function gateVerdict(diff, identity, exitCode, panels) {
  const gate = diff.gate || {};
  const heading = gate.pass === false ? "Release gate failed" : gate.pass === true ? "Release gate passed" : "No release gate configured";
  const region = section(heading, "verdict");
  region.dataset.gate = gate.pass === false ? "fail" : gate.pass === true ? "pass" : "none";
  const line = node("div", undefined, "verdict-heading");
  line.append(region.firstElementChild);
  if (Number.isInteger(exitCode)) line.append(node("span", `Exit ${exitCode}`, "exit"));
  region.append(line);

  const details = node("ul", undefined, "gate-list");
  const thresholds = {
    min_mean: "Mean candidate recall",
    min_worst: "Worst-query candidate recall",
    max_relative_mean_drop: "Relative mean recall drop",
  };
  for (const failure of gate.failures || []) {
    const item = node("li");
    const panel = panels.get(failure.query_id);
    if (failure.gate === "critical") {
      item.append("Critical query ", panel ? queryLink(panel, failure.query_id) : failure.query_id);
      if (failure.own_exact_ann_recall_delta < 0) item.append(` lost ${delta(-failure.own_exact_ann_recall_delta).replace("+", "")} of own-exact recall.`);
      if (failure.newly_missed_expected_ids?.length) item.append(` Newly missed judged IDs · ${failure.newly_missed_expected_ids.join(", ")}.`);
    } else if (Object.hasOwn(thresholds, failure.gate)) {
      const limit = failure.minimum != null ? `minimum ${pct(failure.minimum)}` : `maximum ${pct(failure.maximum)}`;
      item.textContent = `${thresholds[failure.gate]} · measured ${pct(failure.observed)}, ${limit}.`;
    }
    if (item.textContent) details.append(item);
  }
  if (details.children.length) region.append(details);
  const rules = [
    Number.isFinite(gate.minimum_mean) && `Mean recall ≥ ${pct(gate.minimum_mean)}`,
    Number.isFinite(gate.minimum_worst) && `Worst-query recall ≥ ${pct(gate.minimum_worst)}`,
    Number.isFinite(gate.maximum_relative_mean_drop) && `Relative mean drop ≤ ${pct(gate.maximum_relative_mean_drop)}`,
    gate.critical_queries?.length && `Critical queries · ${gate.critical_queries.join(", ")}`,
  ].filter(Boolean);
  if (rules.length) region.append(node("p", rules.join(" · "), "help model-line"));
  const provenance = node("div", undefined, "identity-note");
  const identityStatus = identity?.verified ? "Content identity verified" : "Content identity unverified";
  provenance.append(node("strong", identityStatus), node("p", identity?.note || diff.identity_note || "", "help"));
  region.append(provenance);
  return region;
}

function recallSummary(diff, panels) {
  const summary = diff.summary || {};
  const region = section("Own-exact ANN recall");
  region.append(node("p", `${summary.queries ?? panels.size} paired ${diff.split || "test"} queries · ${diff.metric || "—"} · top ${diff.k ?? "—"}. Each ANN run is scored against its model’s exact ranking.`, "help"));
  const runs = node("details", undefined, "run-provenance");
  const specs = ["baseline", "candidate"].map((side) => {
    const run = diff[side] || {};
    const id = run.model || "Unspecified model";
    const short = id.split("@")[0].replace(/^sentence-transformers\//, "") || id;
    const probes = run.probes === 1 ? "1 probe" : (run.probes ?? "—") + " probes";
    return { label: side === "baseline" ? "Baseline" : "Candidate", id, short, probes, dimensions: run.dimensions };
  });
  runs.append(node("summary", specs.map((entry) => entry.short + " · " + entry.probes).join(" → ")));
  for (const entry of specs) {
    const size = entry.dimensions ? " · " + entry.dimensions + " dimensions" : "";
    runs.append(node("p", entry.label + " · " + entry.id + size, "help"));
  }
  region.append(runs);
  const metrics = [["Mean recall", "mean"], ["Worst-query recall", "worst"]];
  region.append(table("Recall at the selected probe budgets", ["Measure", "Baseline", "Candidate", "Change"],
    metrics.map(([label, key]) => {
      const baseline = summary[`baseline_${key}_own_exact_ann_recall`];
      const candidate = summary[`candidate_${key}_own_exact_ann_recall`];
      const change = candidate - baseline;
      return [label, pct(baseline), pct(candidate), node("strong", delta(change), change < 0 ? "loss" : change > 0 ? "gain" : "")];
    })));
  const regressions = summary.regressed_queries?.length ?? 0;
  const missed = summary.queries_with_newly_missed_expected?.length ?? 0;
  const note = node("p", undefined, "model-line help");
  note.append(`Mean exact top-k overlap ${pct(summary.mean_exact_top_k_overlap)} · ${regressions} with lower recall · ${missed} with newly missed judged IDs.`);
  const first = summary.queries_with_newly_missed_expected?.[0] ?? summary.regressed_queries?.[0];
  if (panels.has(first)) note.append(queryLink(panels.get(first), "Inspect a regression"));
  region.append(note);
  return region;
}

function relevanceSummary(diff) {
  const relevance = diff.summary?.relevance;
  const count = diff.summary?.queries ?? diff.queries?.length ?? 0;
  const region = section("Judged relevance");
  if (!relevance) {
    region.append(node("p", `Judgment coverage · 0 of ${count} queries. Add expected IDs or qrels to measure relevance.`));
    return region;
  }
  region.append(node("p", `Judgment coverage · ${relevance.labeled_queries} of ${count} queries (${pct(relevance.labeled_queries / count)}).`, "help"));
  region.append(table("Recall on labeled queries", ["Ranking", "Baseline", "Candidate", "Change"], [
    ["Exact", pct(relevance.baseline_exact_recall), pct(relevance.candidate_exact_recall), delta(relevance.exact_ranking_effect)],
    ["ANN", pct(relevance.baseline_ann_recall), pct(relevance.candidate_ann_recall), delta(relevance.observed_ann_relevance_delta)],
  ]));
  region.append(node("p", `Observed ANN relevance change ${delta(relevance.observed_ann_relevance_delta)} = exact-ranking change ${delta(relevance.exact_ranking_effect)} + change in the ANN-to-exact gap ${delta(relevance.ann_approximation_effect)}.`, "model-line help"));
  if (diff.relevance_note) region.append(node("p", diff.relevance_note, "help"));
  return region;
}

const svgNS = "http://www.w3.org/2000/svg";
function svgElement(tag, attributes, value) {
  const element = document.createElementNS(svgNS, tag);
  for (const [key, attribute] of Object.entries(attributes)) element.setAttribute(key, attribute);
  if (value !== undefined) element.textContent = value;
  return element;
}

function paretoChart(series) {
  const width = 460;
  const height = 245;
  const left = 55;
  const right = width - 16;
  const top = 13;
  const bottom = height - 46;
  const max = Math.max(...series.map((point) => point.p95)) || 1;
  const x = (value) => left + (value / max) * (right - left);
  const y = (value) => bottom - value * (bottom - top);
  const chart = svgElement("svg", {
    viewBox: `0 0 ${width} ${height}`, class: "pareto", role: "img", "aria-labelledby": "pareto-title pareto-desc",
  });
  chart.append(svgElement("title", { id: "pareto-title" }, "Recall versus p95 latency for both probe sweeps"));
  chart.append(svgElement("desc", { id: "pareto-desc" }, "Higher recall and lower latency are better. The probe measurements table gives the values for every point."));
  for (const fraction of [0, .25, .5, .75, 1]) {
    const row = y(fraction);
    const column = x(fraction * max);
    chart.append(svgElement("line", { x1: left, y1: row, x2: right, y2: row, class: "gridline" }));
    chart.append(svgElement("line", { x1: column, y1: top, x2: column, y2: bottom, class: "gridline" }));
    chart.append(svgElement("text", { x: left - 7, y: row + 4, "text-anchor": "end" }, pct(fraction)));
    chart.append(svgElement("text", { x: column, y: bottom + 16, "text-anchor": "middle" }, time(fraction * max)));
  }
  chart.append(svgElement("path", { d: `M${left},${top}V${bottom}H${right}`, class: "axis", fill: "none" }));
  chart.append(svgElement("text", { x: (left + right) / 2, y: height - 6, "text-anchor": "middle" }, "p95 latency (µs)"));
  chart.append(svgElement("text", { transform: `translate(12 ${(top + bottom) / 2}) rotate(-90)`, "text-anchor": "middle" }, "Mean recall"));
  for (const side of ["baseline", "candidate"]) {
    const points = series.filter((point) => point.side === side);
    const frontier = points.filter((point) => point.frontier).sort((a, b) => a.p95 - b.p95);
    chart.append(svgElement("polyline", {
      points: frontier.map((point) => `${x(point.p95)},${y(point.recall)}`).join(" "), class: `frontier ${side}`,
    }));
    for (const point of points) {
      const px = x(point.p95);
      const py = y(point.recall);
      const attributes = side === "baseline" ? { cx: px, cy: py, r: 5 } : { x: px - 4, y: py - 4, width: 8, height: 8 };
      const marker = svgElement(side === "baseline" ? "circle" : "rect", {
        ...attributes, class: `point ${side}${point.selected ? " selected" : ""}`,
      });
      marker.append(svgElement("title", {}, `${side} · ${point.probes} probes · ${pct(point.recall)} · ${time(point.p95)} µs`));
      chart.append(marker);
    }
  }
  return chart;
}

function sweepSummary(diff, sweeps) {
  const region = section("Recall–latency trade-off");
  const series = [];
  for (const side of ["baseline", "candidate"]) {
    const points = (sweeps?.[side] || []).filter((point) =>
      Number.isFinite(point.p95) && point.p95 >= 0 && Number.isFinite(point.recall) && point.recall >= 0 && point.recall <= 1);
    for (const point of points) {
      const frontier = !points.some((other) => other.p95 <= point.p95 && other.recall >= point.recall
        && (other.p95 < point.p95 || other.recall > point.recall));
      series.push({ ...point, side, frontier, selected: point.probes === diff[side]?.probes });
    }
  }
  if (!series.length) {
    region.append(node("p", "No probe sweep measurements were returned.", "help"));
    return region;
  }
  region.append(node("p", "Native IVF test queries. Connected points form each run’s Pareto frontier. The outlined points mark the selected probe budgets.", "help"));
  const key = node("ul", undefined, "chart-key");
  for (const [label, side] of [["Baseline", "baseline"], ["Candidate", "candidate"]]) {
    const entry = node("li");
    entry.append(node("span", undefined, `key-mark ${side}`), label);
    key.append(entry);
  }
  const measurements = node("details", undefined, "chart-data");
  measurements.append(node("summary", "View probe measurements"), table("Probe measurements", [
    "Run", "Probes", "Recall", "p50 (µs)", "p95 (µs)", "Pareto frontier",
  ], series.map((point) => [
    point.side === "baseline" ? "Baseline" : "Candidate", `${point.probes}${point.selected ? " (selected)" : ""}`,
    pct(point.recall), time(point.p50), time(point.p95), point.frontier ? "On frontier" : "Dominated",
  ])));
  region.append(key, paretoChart(series), measurements);
  return region;
}

function candidateRecovery(candidate, selected) {
  if (candidate?.recovery_status === "recovered") {
    const observed = candidate.probe_observations?.find((point) => point.probes > selected && Number.isInteger(point.ann_rank));
    if (observed) return `${observed.probes} probes · rank ${observed.ann_rank} · ${time(observed.median_us)} µs`;
    return "Recovered at higher probes";
  }
  return {
    present_at_selected_probe: "Present at selected budget",
    measured_no_recovery: "Absent at higher measured probes",
    no_higher_probe_measured: "No higher probe measured",
  }[candidate?.recovery_status] || "—";
}

function allowedArtifact(artifact) {
  if (!artifact) return null;
  try {
    const url = new URL(artifact.url, window.location.href);
    if (url.origin === window.location.origin && !url.username && !url.password &&
        /^\/api\/runs\/[a-f0-9]{24}\/artifacts\/[a-z.-]+$/.test(url.pathname)) return url;
  } catch { /* A malformed artifact is unavailable. */ }
  return null;
}

function artifactLink(label, url) {
  const link = node("a", label);
  link.href = url.href;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  return link;
}

function queryEvidence(diff, artifacts = []) {
  const region = section("Query evidence");
  const panels = new Map();
  const blocked = new Set((diff.gate?.failures || []).filter((failure) => failure.gate === "critical").map((failure) => failure.query_id));
  const critical = new Set(diff.gate?.critical_queries || []);
  const ordered = [...(diff.queries || [])].sort((a, b) =>
    Number(blocked.has(b.query_id)) - Number(blocked.has(a.query_id)) ||
    Number(critical.has(b.query_id)) - Number(critical.has(a.query_id)) ||
    a.own_exact_ann_recall_delta - b.own_exact_ann_recall_delta || a.query_id.localeCompare(b.query_id));
  if (!ordered.length) {
    region.append(node("p", "Open the exported reports for available query evidence.", "help"));
    return { region, panels };
  }
  region.append(node("p", "Expand a query to compare exact and ANN ranks, reviewed documents, and recovery at higher probe counts. A dash marks a missing top-k rank.", "help"));
  const list = node("div", undefined, "query-list");
  for (const [index, query] of ordered.entries()) {
    const details = node("details", undefined, "query");
    details.id = `query-evidence-${index + 1}`;
    panels.set(query.query_id, details);
    const title = node("summary");
    const label = query.query_label && query.query_label !== query.query_id ? `${query.query_id} · ${query.query_label}` : query.query_id;
    const change = query.own_exact_ann_recall_delta;
    const marker = blocked.has(query.query_id) ? "Gate failure · " : critical.has(query.query_id) ? "Critical · " : "";
    title.append(node("strong", label), node("small", `${marker}${delta(change)} recall`, change < 0 ? "loss" : "muted"));
    const evidence = node("div", undefined, "query-body");
    const baseline = query.baseline || {};
    const candidate = query.candidate || {};
    evidence.append(node("p", `Own-exact ANN recall · baseline ${pct(baseline.own_exact_ann_recall)} → candidate ${pct(candidate.own_exact_ann_recall)}. Exact top-k overlap ${pct(query.exact_top_k_overlap)}.`, "help"));
    evidence.append(node("p", `Local median ANN latency · baseline ${time(baseline.ann_median_us)} µs → candidate ${time(candidate.ann_median_us)} µs.`, "help"));
    if (query.newly_missed_expected_ids?.length) {
      evidence.append(node("p", `Newly missed judged IDs · ${query.newly_missed_expected_ids.join(", ")}`, "loss"));
    }
    const relevance = query.relevance;
    if (relevance) {
      evidence.append(node("p", `Judged recall (exact, ANN) · baseline ${pct(relevance.baseline_exact_recall)}, ${pct(relevance.baseline_ann_recall)} · candidate ${pct(relevance.candidate_exact_recall)}, ${pct(relevance.candidate_ann_recall)}.`, "help"));
    } else {
      evidence.append(node("p", "No judgments for this query.", "help"));
    }
    if (query.targets?.length) {
      evidence.append(node("p", "Scroll sideways to see candidate ranks and recovery.", "help query-scroll-hint"));
      evidence.append(table(`Ranked documents for ${query.query_id}`, [
        "Document", "Baseline exact", "Baseline ANN", "Candidate exact", "Candidate ANN", "Candidate recovery",
      ], query.targets.map((target) => {
        const label = node("span", target.document_label || target.document_id);
        const qualifiers = [];
        if (target.document_label && target.document_label !== target.document_id) qualifiers.push(target.document_id);
        if (target.expected) qualifiers.push("Judged relevant");
        if (qualifiers.length) label.append(node("small", qualifiers.join(" · ")));
        return [label, target.baseline?.exact_rank ?? "—", target.baseline?.selected_ann_rank ?? "—",
          target.candidate?.exact_rank ?? "—", target.candidate?.selected_ann_rank ?? "—",
          candidateRecovery(target.candidate, diff.candidate?.probes)];
      })));
    }
    const routing = node("div", undefined, "query-routing");
    for (const side of ["baseline", "candidate"]) {
      const url = allowedArtifact(artifacts.find((item) => item.name === side + ".html"));
      if (!url) continue;
      url.hash = new URLSearchParams({query: query.query_id, probes: diff[side].probes});
      routing.append(artifactLink("Inspect " + side + " routing", url));
    }
    if (routing.children.length) evidence.append(routing);
    details.append(title, evidence);
    list.append(details);
  }
  region.append(list);
  return { region, panels };
}

function artifactSection(artifacts) {
  const region = section("Reports and exports");
  const list = node("ul", undefined, "artifact-list");
  for (const artifact of artifacts || []) {
    const url = allowedArtifact(artifact);
    if (!url) continue;
    const link = artifactLink(artifact.label || artifact.name || "Run artifact", url);
    const item = node("li");
    item.append(link);
    list.append(item);
  }
  if (list.children.length) {
    region.append(node("p", "Reports and exports open in a new tab. Review visible IDs and labels before sharing.", "help"), list);
  } else {
    region.append(node("p", "No report artifacts were returned.", "help"));
  }
  return region;
}

function renderResult(result) {
  const diff = result.diff || {};
  const queries = queryEvidence(diff, result.artifacts);
  const content = node("div", undefined, "results");
  content.append(gateVerdict(diff, result.identity, result.exit_code, queries.panels), recallSummary(diff, queries.panels),
    sweepSummary(diff, result.sweeps), relevanceSummary(diff), queries.region, artifactSection(result.artifacts));
  byId("run-result").replaceChildren(content);
}

initializeDatasets();
form.addEventListener("submit", submitRun);
form.addEventListener("input", (event) => {
  event.target.removeAttribute("aria-invalid");
  setMessage("form-error", "");
  updateSettingsSummary();
});
form.addEventListener("invalid", (event) => {
  event.target.closest("details")?.setAttribute("open", "");
}, true);
for (const radio of form.elements.mode) radio.addEventListener("change", updateMode);
model.addEventListener("change", updateSubmit);
for (const button of form.querySelectorAll("[data-example]")) {
  button.addEventListener("click", () => fillExample(button.dataset.example));
}
byId("new-run").addEventListener("click", showSetup);
byId("edit-setup").addEventListener("click", showSetup);
byId("retry-session").addEventListener("click", loadSession);
byId("retry-run").addEventListener("click", () => openRun(activeRun));
updateMode();
loadSession();
