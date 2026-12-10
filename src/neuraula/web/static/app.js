/* NeurAula Visual Node-Graph Studio Frontend */

const STAGE_WIDTH = 1300;
const STAGE_HEIGHT = 780;
const SCHEMA_VERSION = "1.1";

const state = {
  presets: [],
  graph: { name: "MLP XOR", nodes: [], edges: [] },
  selectedNodeIds: new Set(),
  selectedEdgeId: null,
  sessionId: null,
  sessionData: null,
  datasetTable: null,
  isPlaying: false,
  playTimer: null,
  wiring: null,
  draftPathEl: null,
  nodeCounter: 1,
  theme: localStorage.getItem("neuraula_theme") || "dark",
  leftPanelWidth: Number(localStorage.getItem("neuraula_left_panel_width")) || 194,
  zoom: 1.0,
  scrollZoomEnabled: localStorage.getItem("neuraula_scroll_zoom") !== "false",
  chartViews: {},
  auth: {
    signedIn: false,
    email: null,
  },
  autoSaveTimer: null,
};

// Palette templates: unified Neurons + reusable algorithmic operators
const PALETTE_TEMPLATES = {
  neuron_bag: {
    type: "neuron",
    label: "Neurons",
    params: { units: 6, activation: "tanh" },
  },
  pattern_matcher: {
    type: "pattern_matcher",
    label: "Pattern Matcher",
    params: { metric: "euclidean", competition: "wta", learning_rate: 0.5 },
  },
  neighborhood: {
    type: "neighborhood",
    label: "Neighborhood",
    params: { neighborhood: "gaussian", learning_rate: 0.5 },
  },
  hebbian_rule: {
    type: "hebbian_rule",
    label: "Hebbian Rule",
    params: { rule: "outer_product", initial_noise: 0.24, seed: 42 },
  },
  backprop_rule: {
    type: "backprop_rule",
    label: "Error / Backprop",
    params: { loss: "mse", learning_rate: 0.45, momentum: 0.5 },
  },
  dataset: {
    type: "dataset",
    label: "Dataset",
    params: { dataset: "xor", n_samples: 120, noise: 0.08, seed: 42 },
  },
};

const NODE_IO = {
  dataset: { hasIn: false, hasOut: true, label: "Dataset" },
  pattern_bank: { hasIn: false, hasOut: true, label: "Dataset" },
  neuron: { hasIn: true, hasOut: true, label: "Neuron" },
  pattern_matcher: { hasIn: true, hasOut: true, label: "Pattern Matcher", icon: "⌖" },
  neighborhood: { hasIn: true, hasOut: true, label: "Neighborhood", icon: "◎" },
  hebbian_rule: { hasIn: true, hasOut: true, label: "Hebbian Rule", icon: "⇄" },
  backprop_rule: { hasIn: true, hasOut: true, label: "Error / Backprop", icon: "∇" },
  input_layer: { hasIn: true, hasOut: true, label: "Bag" },
  dense_layer: { hasIn: true, hasOut: true, label: "Bag" },
  output_layer: { hasIn: true, hasOut: true, label: "Neuron" },
  kohonen_grid: { hasIn: true, hasOut: true, label: "Bag" },
  hopfield_memory: { hasIn: true, hasOut: true, label: "Bag" },
  visualizer: { hasIn: true, hasOut: false, label: "Visualizer" },
};

// DOM references
const presetSelect = document.getElementById("preset-select");
const globalSeedSelect = document.getElementById("global-seed");
const projectNameInput = document.getElementById("project-name");
const btnClear = document.getElementById("btn-clear");
const btnSaveWeights = document.getElementById("btn-save-weights");
const btnOpenFiles = document.getElementById("btn-open-files");
const btnGoogleAuth = document.getElementById("btn-google-auth");
const driveStatusEl = document.getElementById("drive-status");
const btnBuild = document.getElementById("btn-build");
const btnStep = document.getElementById("btn-step");
const btnPlay = document.getElementById("btn-play");
const btnReset = document.getElementById("btn-reset");
const btnTheme = document.getElementById("btn-theme");
const statusBadge = document.getElementById("status-badge");
const errorBanner = document.getElementById("error-banner");

const chkScrollZoom = document.getElementById("chk-scroll-zoom");
const btnZoomIn = document.getElementById("btn-zoom-in");
const btnZoomOut = document.getElementById("btn-zoom-out");
const btnZoomReset = document.getElementById("btn-zoom-reset");

const graphCanvas = document.getElementById("graph-canvas");
const workspaceEl = document.querySelector(".workspace");
const leftResizerEl = document.getElementById("left-resizer");
const graphStageSizer = document.getElementById("graph-stage-sizer");
const graphStage = document.getElementById("graph-stage");
const edgeLayer = document.getElementById("edge-layer");
const nodeLayer = document.getElementById("node-layer");

const inspectorEl = document.getElementById("inspector");
const selectionCountTag = document.getElementById("selection-count-tag");
const datasetDimTag = document.getElementById("dataset-dim-tag");
const datasetTableWrap = document.getElementById("dataset-table-wrap");
const btnDsAddRow = document.getElementById("btn-ds-add-row");
const btnDsDelRow = document.getElementById("btn-ds-del-row");
const btnDsReset = document.getElementById("btn-ds-reset");

const metricsBar = document.getElementById("metrics-bar");
const vizContent = document.getElementById("viz-content");
const vizKindTag = document.getElementById("viz-kind-tag");

const driveModal = document.getElementById("drive-modal");
const modalTitle = document.getElementById("modal-title");
const modalBody = document.getElementById("modal-body");
const btnModalClose = document.getElementById("btn-modal-close");

// ---------- Theme & High-Contrast Helpers ----------

function getThemeColors() {
  const isLight = state.theme === "light";
  return {
    isLight,
    canvasBg: isLight ? "#ffffff" : "#000000",
    gridLine: isLight ? "#cbd5e1" : "#243047",
    axisText: isLight ? "#090d16" : "#f1f5f9",
    pointStroke: isLight ? "#090d16" : "#050811",
    neuronStroke: isLight ? "#0f172a" : "#f8fafc",
    dataScatter: isLight ? "rgba(15, 23, 42, 0.58)" : "rgba(226, 232, 240, 0.62)",
  };
}

function applyLeftPanelWidth(widthPx, persist = false) {
  const clamped = Math.max(150, Math.min(420, Math.round(Number(widthPx) || 194)));
  state.leftPanelWidth = clamped;
  if (workspaceEl) {
    workspaceEl.style.setProperty("--left-panel-width", `${clamped}px`);
  }
  if (persist && !state.auth.signedIn) {
    try {
      localStorage.setItem("neuraula_left_panel_width", String(clamped));
    } catch (_e) {
      // Ignore storage limits
    }
  }
}

function applyTheme(theme) {
  state.theme = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", state.theme);
  localStorage.setItem("neuraula_theme", state.theme);
  btnTheme.textContent = state.theme === "dark" ? "Light Theme" : "Dark Theme";
  renderEdges();
  if (state.sessionData) {
    renderVisualization(state.sessionData);
  }
}

function showError(msg) {
  if (!msg) {
    errorBanner.classList.add("hidden");
    errorBanner.textContent = "";
    return;
  }
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function setStatus(text, cls = "") {
  statusBadge.textContent = text;
  statusBadge.className = "status-badge" + (cls ? ` ${cls}` : "");
}

function setDriveStatus(text, cls = "") {
  driveStatusEl.textContent = text;
  driveStatusEl.className = "status-badge" + (cls ? ` ${cls}` : "");
}

function stopPlayback() {
  state.isPlaying = false;
  if (state.playTimer) {
    clearTimeout(state.playTimer);
    state.playTimer = null;
  }
  btnPlay.textContent = "Train";
  if (state.sessionData) {
    setStatus(`Ready · ${state.sessionData.kind.toUpperCase()}`, "ok");
  }
}

async function api(url, method = "GET", body = null) {
  const opts = { method, headers: {} };
  if (body !== null) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(url, opts);
  let data = {};
  try {
    data = await res.json();
  } catch (_e) {
    data = {};
  }
  if (!res.ok) {
    const err = new Error(data.detail || `Request failed (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return data;
}

// ---------- Node Type Classification ----------

function isNeuralType(type) {
  return (
    type === "neuron" ||
    type === "input_layer" ||
    type === "dense_layer" ||
    type === "output_layer" ||
    type === "kohonen_grid" ||
    type === "hopfield_memory"
  );
}

function isOperatorType(type) {
  return (
    type === "pattern_matcher" ||
    type === "neighborhood" ||
    type === "hebbian_rule" ||
    type === "backprop_rule"
  );
}

// Non-data algorithmic control inputs enter/exit via top or bottom edge rather than left/right sides
function isControlOperatorType(type) {
  return type === "neighborhood" || type === "hebbian_rule";
}

function getSelectedGlobalSeed() {
  const val = globalSeedSelect?.value;
  if (!val || val === "random") return null;
  const num = Number(val);
  return Number.isNaN(num) ? null : num;
}

function syncGlobalSeedDropdown(seedVal) {
  if (!globalSeedSelect) return;
  if (seedVal === null || seedVal === undefined || seedVal === "random") {
    globalSeedSelect.value = "random";
  } else {
    const s = String(seedVal);
    if (!Array.from(globalSeedSelect.options).some((o) => o.value === s)) {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = `Seed ${s}`;
      globalSeedSelect.appendChild(opt);
    }
    globalSeedSelect.value = s;
  }
}

function getNodeUnits(node) {
  if (node.params?.units != null) return Math.max(1, Number(node.params.units) || 1);
  if (node.type === "kohonen_grid") return (node.params?.rows || 8) * (node.params?.cols || 8);
  if (node.type === "hopfield_memory") return (node.params?.rows || 5) * (node.params?.cols || 5);
  if (node.type === "dense_layer") return 6;
  if (node.type === "input_layer") return 2;
  return 1;
}

function getOperatorSubtitle(node) {
  const p = node.params || {};
  if (node.type === "pattern_matcher") {
    return `${p.metric || "euclidean"} · ${(p.competition || "wta").toUpperCase()}`;
  }
  if (node.type === "neighborhood") {
    return `${p.neighborhood || "gaussian"} · lr=${p.learning_rate ?? 0.5}`;
  }
  if (node.type === "hebbian_rule") {
    return `ΔW ∝ x·yᵀ`;
  }
  if (node.type === "backprop_rule") {
    return `${(p.loss || "mse").toUpperCase()} · lr=${p.learning_rate ?? 0.45}`;
  }
  return "";
}

// ---------- Coordinate & Zoom Management ----------

function clientToStage(clientX, clientY) {
  const rect = graphCanvas.getBoundingClientRect();
  return {
    x: (clientX - rect.left + graphCanvas.scrollLeft) / state.zoom,
    y: (clientY - rect.top + graphCanvas.scrollTop) / state.zoom,
  };
}

function setGraphZoom(nextZoom, pivotClientX = null, pivotClientY = null) {
  const clamped = Math.max(0.35, Math.min(2.5, Math.round(nextZoom * 100) / 100));
  const prevZoom = state.zoom;
  if (clamped === prevZoom) return;

  const rect = graphCanvas.getBoundingClientRect();
  const px = pivotClientX != null ? pivotClientX - rect.left : rect.width / 2;
  const py = pivotClientY != null ? pivotClientY - rect.top : rect.height / 2;
  const stageX = (graphCanvas.scrollLeft + px) / prevZoom;
  const stageY = (graphCanvas.scrollTop + py) / prevZoom;

  state.zoom = clamped;
  graphStage.style.width = `${STAGE_WIDTH}px`;
  graphStage.style.height = `${STAGE_HEIGHT}px`;
  graphStage.style.transform = `scale(${clamped})`;
  graphStageSizer.style.width = `${Math.round(STAGE_WIDTH * clamped)}px`;
  graphStageSizer.style.height = `${Math.round(STAGE_HEIGHT * clamped)}px`;
  btnZoomReset.textContent = `${Math.round(clamped * 100)}%`;

  graphCanvas.scrollLeft = Math.max(0, stageX * clamped - px);
  graphCanvas.scrollTop = Math.max(0, stageY * clamped - py);
}

// ---------- Graph Rendering ----------

function activationStyle(val) {
  if (val == null || Number.isNaN(val)) return "";
  const norm = Math.max(0, Math.min(1, (val + 1) / 2));
  const r = Math.round(30 + 25 * norm);
  const g = Math.round(70 + 150 * norm);
  const b = Math.round(145 + 100 * norm);
  return `background: rgb(${r}, ${g}, ${b}); box-shadow: 0 0 10px rgba(${r}, ${g}, ${b}, 0.75);`;
}

function weightVisualStyle(wv) {
  const mag = Math.min(1, Math.abs(wv) / 2.5);
  const color = wv >= 0 ? "#10b981" : "#f43f5e";
  const opacity = 0.25 + 0.75 * mag;
  const width = 0.9 + 2.2 * mag;
  const rgba =
    wv >= 0
      ? `rgba(16, 185, 129, ${opacity.toFixed(2)})`
      : `rgba(244, 63, 94, ${opacity.toFixed(2)})`;
  return { color, opacity, width, rgba };
}

function getLayerIndexInMlp(nodeId) {
  if (state.sessionData?.kind !== "mlp") return -1;
  const layerMap = state.sessionData?.meta?.node_layer_map;
  if (layerMap && Object.prototype.hasOwnProperty.call(layerMap, nodeId)) {
    return layerMap[nodeId];
  }
  const ds = state.graph.nodes.find((n) => n.type === "dataset" || n.type === "pattern_bank");
  if (!ds) return -1;
  const depth = { [ds.id]: 0 };
  const q = [ds.id];
  const seen = new Set();
  while (q.length) {
    const cur = q.shift();
    if (seen.has(cur)) continue;
    seen.add(cur);
    for (const e of state.graph.edges) {
      if (e.source === cur && e.source !== e.target) {
        const dst = state.graph.nodes.find((n) => n.id === e.target);
        if (dst && !isOperatorType(dst.type)) {
          depth[e.target] = Math.max(depth[e.target] || 0, (depth[cur] || 0) + 1);
          q.push(e.target);
        }
      }
    }
  }
  const comp = state.graph.nodes.filter((n) => isNeuralType(n.type) && depth[n.id] != null);
  const depths = Array.from(new Set(comp.map((n) => depth[n.id]))).sort((a, b) => a - b);
  return depths.indexOf(depth[nodeId]);
}

function getNodeActivityMean(node) {
  const kind = state.sessionData?.kind;
  const m = state.sessionData?.model;
  if (!m) return null;
  if (kind === "mlp") {
    const idx = getLayerIndexInMlp(node.id);
    const allActs = idx >= 0 && m.neuron_activations ? m.neuron_activations[idx] || [] : [];
    const offset = state.sessionData?.meta?.node_unit_offset?.[node.id] ?? 0;
    const units = getNodeUnits(node);
    const acts = allActs.slice(offset, offset + units);
    const slice = acts.length ? acts : allActs;
    return slice.length ? slice.reduce((a, b) => a + b, 0) / slice.length : null;
  }
  if (kind === "hopfield" && Array.isArray(m.state)) {
    return m.state.reduce((a, b) => a + b, 0) / Math.max(1, m.state.length);
  }
  return null;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderDatasetCardPreview(node) {
  const tbl = node.params?.custom_table || state.datasetTable;
  const p = node.params || {};
  const dsTitle =
    node.type === "pattern_bank" || p.dataset === "hopfield_patterns"
      ? `Patterns (${(p.patterns || ["T", "X", "O"]).join(",")})`
      : p.dataset || "custom";

  if (!tbl || !Array.isArray(tbl.columns) || !Array.isArray(tbl.rows) || tbl.rows.length === 0) {
    return `<div class="node-ds-meta"><strong>${escapeHtml(dsTitle)}</strong><span>${p.n_samples ?? "—"} rows</span></div>`;
  }

  const maxCols = 4;
  const maxRows = 4;
  const totalCols = tbl.columns.length;
  const totalRows = tbl.rows.length;
  const shownCols = tbl.columns.slice(0, maxCols);
  const hasMoreCols = totalCols > maxCols;
  const shownRows = tbl.rows.slice(0, maxRows);
  const hasMoreRows = totalRows > maxRows;

  let tHtml = `<div class="node-ds-meta"><strong>${escapeHtml(dsTitle)}</strong><span>${totalRows}×${totalCols}</span></div>`;
  tHtml += `<table class="node-ds-preview"><thead><tr>`;
  for (const c of shownCols) {
    tHtml += `<th>${escapeHtml(c)}</th>`;
  }
  if (hasMoreCols) tHtml += `<th>…</th>`;
  tHtml += `</tr></thead><tbody>`;

  for (const row of shownRows) {
    tHtml += `<tr>`;
    for (let ci = 0; ci < shownCols.length; ci++) {
      const v = row[ci];
      const txt = typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toFixed(2)) : String(v ?? "");
      tHtml += `<td>${escapeHtml(txt)}</td>`;
    }
    if (hasMoreCols) tHtml += `<td>…</td>`;
    tHtml += `</tr>`;
  }
  tHtml += `</tbody></table>`;
  if (hasMoreRows) {
    tHtml += `<div class="node-ds-more">… +${totalRows - maxRows} more rows</div>`;
  }
  return tHtml;
}

function beginInlineRename(targetEl, node) {
  if (!targetEl || targetEl.querySelector("input")) return;
  const orig = node.label || "";
  const input = document.createElement("input");
  input.type = "text";
  input.className = "inline-rename-input";
  input.value = orig;
  targetEl.textContent = "";
  targetEl.appendChild(input);
  input.focus();
  input.select();

  let done = false;
  const commit = (save) => {
    if (done) return;
    done = true;
    if (save) {
      const next = input.value.trim();
      if (next && next !== orig) {
        node.label = next;
        markGraphChanged();
      }
    }
    renderGraph();
  };

  input.addEventListener("mousedown", (e) => e.stopPropagation());
  input.addEventListener("click", (e) => e.stopPropagation());
  input.addEventListener("blur", () => commit(true));
  input.addEventListener("keydown", (e) => {
    e.stopPropagation();
    if (e.key === "Enter") commit(true);
    else if (e.key === "Escape") commit(false);
  });
}

function renderGraph() {
  nodeLayer.innerHTML = "";
  const actOptions = ["linear", "tanh", "sigmoid", "relu", "sign"];

  for (const node of state.graph.nodes) {
    const io = NODE_IO[node.type] || { hasIn: true, hasOut: true, label: "Block" };
    const el = document.createElement("div");
    const isSelected = state.selectedNodeIds.has(node.id);
    const incomingEdges = state.graph.edges.filter(
      (e) => e.target === node.id && e.source !== e.target
    );
    const outgoingEdges = state.graph.edges.filter(
      (e) => e.source === node.id && e.source !== e.target
    );

    if (isNeuralType(node.type)) {
      const count = getNodeUnits(node);
      const isBagMulti = count > 1;
      el.className = `graph-node node-circle ${isBagMulti ? "node-bag" : "node-single"}${
        isSelected ? " selected" : ""
      }`;

      const actVal = getNodeActivityMean(node);
      const coreStyle = actVal != null ? activationStyle(actVal) : "";
      const actLabel = node.params?.activation || "tanh";
      const actSelectHtml = `<select class="node-act-select" title="Activation function">${actOptions
        .map((a) => `<option value="${a}" ${actLabel === a ? "selected" : ""}>${a}</option>`)
        .join("")}</select>`;
      const r = node.params?.rows;
      const c = node.params?.cols;
      const shapeOnly = isBagMulti && r && c && r * c === count ? `${r}×${c}` : "";

      const expandBtnHtml =
        isBagMulti && count <= 32
          ? `<button class="soma-expand" title="Expand into ${count} individual neurons">+</button>`
          : "";

      const innerHtml = isBagMulti
        ? `<div class="circle-count">${count}</div>${actSelectHtml}`
        : `<div class="circle-core" style="${coreStyle}"></div>`;

      const bottomControlHtml = isBagMulti
        ? shapeOnly
          ? `<span class="circle-bottom-caption">${escapeHtml(shapeOnly)}</span>`
          : ""
        : actSelectHtml;

      el.innerHTML = `
        ${expandBtnHtml}
        <button class="soma-delete" title="Delete neurons">&times;</button>
        <div class="circle-top-caption node-editable-label" title="Click to rename">${escapeHtml(node.label || "Neurons")}</div>
        ${innerHtml}
        <div class="circle-bottom-controls">
          ${bottomControlHtml}
          <div class="layer-stepper">
            <button class="mini-btn" data-step-units="-1" title="Decrease neurons">−</button>
            <button class="mini-btn" data-step-units="1" title="Increase neurons">+</button>
          </div>
        </div>
      `;
    } else if (isOperatorType(node.type)) {
      el.className = `graph-node node-operator op-${node.type}${isSelected ? " selected" : ""}`;
      el.innerHTML = `
        <button class="soma-delete" title="Delete element">&times;</button>
        <span class="op-icon">${io.icon || "◈"}</span>
        <div class="op-text">
          <span class="op-title node-editable-label" title="Click to rename">${escapeHtml(node.label || io.label)}</span>
          <span class="op-sub">${escapeHtml(getOperatorSubtitle(node))}</span>
        </div>
      `;
    } else {
      const isDs = node.type === "dataset" || node.type === "pattern_bank";
      el.className = `graph-node node-card${isDs ? " node-dataset" : ""}${isSelected ? " selected" : ""}`;
      const body = isDs ? renderDatasetCardPreview(node) : "Live plots &amp; metrics";

      el.innerHTML = `
        <div class="node-header type-${node.type}">
          <span class="node-editable-label" title="Click to rename">${escapeHtml(node.label || io.label)}</span>
          <button class="node-delete" title="Delete block">&times;</button>
        </div>
        <div class="node-body">${body}</div>
      `;
    }

    el.style.left = `${node.x}px`;
    el.style.top = `${node.y}px`;
    el.dataset.nodeId = node.id;

    // Non-data control elements (Neighborhood, Hebbian Rule) connect from top/bottom edges instead of sides
    if (isControlOperatorType(node.type)) {
      const hasOut = outgoingEdges.length > 0;
      for (const side of ["top", "bottom"]) {
        const pCtrl = document.createElement("div");
        pCtrl.className = `port port-${side}` + (hasOut ? " occupied" : "");
        pCtrl.title = "Control output — drag to a Neuron Bag's top or bottom edge";
        pCtrl.addEventListener("mousedown", (ev) => {
          ev.stopPropagation();
          ev.preventDefault();
          startWiring({ mode: "new", anchorNodeId: node.id });
        });
        el.appendChild(pCtrl);
      }
    } else {
      if (io.hasIn) {
        const dataInc = incomingEdges.filter((e) => {
          const s = state.graph.nodes.find((n) => n.id === e.source);
          return !s || !isControlOperatorType(s.type);
        });
        const pIn = document.createElement("div");
        const hasInc = dataInc.length > 0;
        pIn.className = "port port-in" + (hasInc ? " occupied" : "");
        pIn.title = hasInc
          ? "Input port — drag to move incoming connection tip to another block"
          : "Input port — drop connection here";
        pIn.addEventListener("mousedown", (ev) => {
          ev.stopPropagation();
          ev.preventDefault();
          if (hasInc) {
            const chosen =
              dataInc.find((e) => e.id === state.selectedEdgeId) || dataInc[dataInc.length - 1];
            startWiring({
              mode: "rewire-target",
              anchorNodeId: chosen.source,
              edgeId: chosen.id,
            });
          }
        });
        el.appendChild(pIn);
      }

      if (io.hasOut) {
        const pOut = document.createElement("div");
        const hasOut = outgoingEdges.length > 0;
        pOut.className = "port port-out" + (hasOut ? " occupied" : "");
        pOut.title = hasOut
          ? "Output port — drag to connect (or drop back onto this bag for recurrent feedback; Shift+drag to move source)"
          : "Output port — drag to connect";
        pOut.addEventListener("mousedown", (ev) => {
          ev.stopPropagation();
          ev.preventDefault();
          if (ev.shiftKey && hasOut) {
            const chosen =
              outgoingEdges.find((e) => e.id === state.selectedEdgeId) ||
              outgoingEdges[outgoingEdges.length - 1];
            startWiring({
              mode: "rewire-source",
              anchorNodeId: chosen.target,
              edgeId: chosen.id,
            });
          } else {
            startWiring({ mode: "new", anchorNodeId: node.id });
          }
        });
        el.appendChild(pOut);
      }
    }

    const delBtn = el.querySelector(".node-delete, .soma-delete");
    if (delBtn) {
      delBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        deleteNodes([node.id]);
      });
    }

    const expBtn = el.querySelector(".soma-expand");
    if (expBtn) {
      expBtn.addEventListener("mousedown", (ev) => ev.stopPropagation());
      expBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        expandBagNode(node);
      });
    }

    const actSel = el.querySelector(".node-act-select");
    if (actSel) {
      actSel.addEventListener("mousedown", (ev) => ev.stopPropagation());
      actSel.addEventListener("click", (ev) => ev.stopPropagation());
      actSel.addEventListener("change", (ev) => {
        ev.stopPropagation();
        node.params.activation = actSel.value;
        renderGraph();
        markGraphChanged();
      });
    }

    const lblEl = el.querySelector(".node-editable-label");
    if (lblEl) {
      lblEl.addEventListener("mousedown", (ev) => ev.stopPropagation());
      lblEl.addEventListener("click", (ev) => {
        ev.stopPropagation();
        beginInlineRename(lblEl, node);
      });
    }

    el.querySelectorAll("[data-step-units]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const delta = Number(btn.dataset.stepUnits);
        const cur = getNodeUnits(node);
        const next = Math.max(1, Math.min(256, cur + delta));
        node.type = "neuron";
        node.params.units = next;
        if (node.params.rows && node.params.cols && node.params.rows * node.params.cols !== next) {
          delete node.params.rows;
          delete node.params.cols;
        }
        renderGraph();
        renderInspector();
        markGraphChanged();
      });
    });

    el.addEventListener("mousedown", (ev) => {
      if (ev.button === 2) return;
      if (
        ev.target.classList.contains("port") ||
        ev.target.classList.contains("node-delete") ||
        ev.target.classList.contains("soma-delete") ||
        ev.target.classList.contains("soma-expand") ||
        ev.target.classList.contains("mini-btn") ||
        ev.target.classList.contains("node-act-select") ||
        ev.target.classList.contains("node-editable-label") ||
        ev.target.classList.contains("inline-rename-input")
      ) {
        return;
      }
      ev.stopPropagation();
      if (ev.shiftKey) {
        if (state.selectedNodeIds.has(node.id)) state.selectedNodeIds.delete(node.id);
        else state.selectedNodeIds.add(node.id);
        updateSelectionHighlights();
        renderFloatingCollapseButton();
        renderInspector();
      } else if (!state.selectedNodeIds.has(node.id)) {
        selectNodes([node.id]);
      }
      startDragSelectedNodes(node, ev);
    });

    nodeLayer.appendChild(el);
  }

  renderFloatingCollapseButton();
  updateSelectionTag();
  renderEdges();
}

function renderFloatingCollapseButton() {
  graphStage.querySelectorAll(".floating-selection-actions, .floating-collapse-btn").forEach((el) => el.remove());
  const selectedNodes = state.graph.nodes.filter((n) => state.selectedNodeIds.has(n.id));
  if (selectedNodes.length < 2) return;

  const neuralSel = selectedNodes.filter((n) => isNeuralType(n.type));
  let maxX = -Infinity;
  let minY = Infinity;
  for (const n of selectedNodes) {
    const b = getNodeBounds(n.id);
    maxX = Math.max(maxX, b.x + b.w);
    minY = Math.min(minY, b.y);
  }

  const actions = document.createElement("div");
  actions.className = "floating-selection-actions";
  actions.style.left = `${Math.round(maxX + 12)}px`;
  actions.style.top = `${Math.max(8, Math.round(minY - 6))}px`;
  actions.addEventListener("mousedown", (ev) => ev.stopPropagation());

  if (neuralSel.length >= 2) {
    const totalUnits = neuralSel.reduce((acc, n) => acc + getNodeUnits(n), 0);
    const collapseBtn = document.createElement("button");
    collapseBtn.className = "floating-collapse-btn";
    collapseBtn.textContent = "−";
    collapseBtn.title = `Collapse ${neuralSel.length} selected neurons into 1 bag (${totalUnits})`;
    collapseBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      collapseSelectedNeurons(neuralSel);
    });
    actions.appendChild(collapseBtn);
  }

  const deleteBtn = document.createElement("button");
  deleteBtn.className = "floating-delete-btn";
  deleteBtn.textContent = "×";
  deleteBtn.title = `Delete ${selectedNodes.length} selected nodes`;
  deleteBtn.addEventListener("click", (ev) => {
    ev.stopPropagation();
    deleteNodes(selectedNodes.map((n) => n.id));
  });
  actions.appendChild(deleteBtn);

  graphStage.appendChild(actions);
}

function getNodeBounds(nodeId) {
  const node = state.graph.nodes.find((n) => n.id === nodeId);
  if (!node) return { x: 0, y: 0, w: 45, h: 45 };
  const el = nodeLayer.querySelector(`[data-node-id="${nodeId}"]`);
  const isNeural = isNeuralType(node.type);
  const isDs = node.type === "dataset" || node.type === "pattern_bank";
  const w = el ? el.offsetWidth : isNeural ? 45 : isDs ? 150 : 154;
  const h = el ? el.offsetHeight : isNeural ? (getNodeUnits(node) > 1 ? 134 : 45) : isDs ? 120 : 52;
  return { x: node.x, y: node.y, w, h };
}

function getDatasetFeatureCount(node) {
  if (!node) return 2;
  const tbl = node.params?.custom_table || state.datasetTable;
  if (tbl && Array.isArray(tbl.columns) && tbl.columns.length > 0) {
    return Math.max(1, tbl.has_target ? tbl.columns.length - 1 : tbl.columns.length);
  }
  const ds = node.params?.dataset || "";
  if (node.type === "pattern_bank" || ds === "hopfield_patterns") return 25;
  if (ds === "rgb_colors") return 3;
  return 2;
}

function getPortPosition(nodeId, kind) {
  const b = getNodeBounds(nodeId);
  if (kind === "top") return { x: b.x + b.w / 2, y: b.y };
  if (kind === "bottom") return { x: b.x + b.w / 2, y: b.y + b.h };
  return {
    x: kind === "out" ? b.x + b.w : b.x,
    y: b.y + b.h / 2,
  };
}

function getControlEdgeEndpoints(srcNode, dstNode) {
  const sb = getNodeBounds(srcNode.id);
  const db = getNodeBounds(dstNode.id);
  const srcCy = sb.y + sb.h / 2;
  const dstCy = db.y + db.h / 2;
  if (srcCy >= dstCy) {
    // Control block is below target bag -> leave top edge, enter target bag's bottom edge
    return {
      p1: { x: sb.x + sb.w / 2, y: sb.y },
      p2: { x: db.x + db.w / 2, y: db.y + db.h },
    };
  }
  // Control block is above target bag -> leave bottom edge, enter target bag's top edge
  return {
    p1: { x: sb.x + sb.w / 2, y: sb.y + sb.h },
    p2: { x: db.x + db.w / 2, y: db.y },
  };
}

function verticalBezierPath(x1, y1, x2, y2) {
  const dy = Math.max(36, Math.abs(y2 - y1) * 0.5);
  const dir = y2 >= y1 ? 1 : -1;
  return `M ${x1} ${y1} C ${x1} ${y1 + dir * dy}, ${x2} ${y2 - dir * dy}, ${x2} ${y2}`;
}

function getNeuronAnchors(nodeId, side, maxStrands = 8) {
  const node = state.graph.nodes.find((n) => n.id === nodeId);
  if (!node) return [getPortPosition(nodeId, side)];
  const b = getNodeBounds(nodeId);

  if ((node.type === "dataset" || node.type === "pattern_bank") && side === "out") {
    const fCount = getDatasetFeatureCount(node);
    const strands = Math.min(fCount, maxStrands);
    const x = b.x + b.w;
    const pad = 12;
    const yStart = b.y + pad;
    const yEnd = b.y + Math.max(pad + 4, b.h - pad);
    const anchors = [];
    for (let i = 0; i < strands; i++) {
      const t = strands === 1 ? 0.5 : i / (strands - 1);
      anchors.push({ x, y: yStart + t * (yEnd - yStart) });
    }
    return anchors;
  }

  const count = getNodeUnits(node);
  if (isNeuralType(node.type) && count > 1) {
    const x = side === "out" ? b.x + b.w : b.x;
    const capPad = 21;
    const yStart = b.y + capPad;
    const yEnd = b.y + Math.max(capPad + 4, b.h - capPad);
    const strands = Math.min(count, maxStrands);
    const anchors = [];
    for (let i = 0; i < strands; i++) {
      const t = strands === 1 ? 0.5 : i / (strands - 1);
      anchors.push({ x, y: yStart + t * (yEnd - yStart) });
    }
    return anchors;
  }
  return [getPortPosition(nodeId, side)];
}

function bezierPath(x1, y1, x2, y2) {
  const dx = Math.max(44, Math.abs(x2 - x1) * 0.5);
  return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
}

function renderEdges() {
  const defs = edgeLayer.querySelector("defs");
  const activeDraft = state.draftPathEl;
  const activeLasso = edgeLayer.querySelector(".lasso-polygon");
  edgeLayer.innerHTML = "";
  if (defs) edgeLayer.appendChild(defs);

  const mlpWeights = state.sessionData?.kind === "mlp" ? state.sessionData.model.weights : null;
  const somWeights = state.sessionData?.kind === "kohonen" ? state.sessionData.model.weights : null;

  for (const edge of state.graph.edges) {
    if (state.wiring && state.wiring.edgeId === edge.id) continue;

    const srcNode = state.graph.nodes.find((n) => n.id === edge.source);
    const dstNode = state.graph.nodes.find((n) => n.id === edge.target);
    if (!srcNode || !dstNode) continue;

    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.setAttribute("class", "edge-group" + (edge.id === state.selectedEdgeId ? " edge-selected" : ""));

    const appendDeleteBtn = (dx, dy) => {
      const del = document.createElementNS("http://www.w3.org/2000/svg", "g");
      del.setAttribute("class", "edge-delete-btn");
      del.innerHTML = `
        <title>Delete connection</title>
        <circle class="edge-delete-bg" cx="${dx}" cy="${dy}" r="9" />
        <text class="edge-delete-text" x="${dx}" y="${dy}">×</text>
      `;
      del.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.graph.edges = state.graph.edges.filter((e) => e.id !== edge.id);
        if (state.selectedEdgeId === edge.id) state.selectedEdgeId = null;
        renderGraph();
        markGraphChanged();
      });
      g.appendChild(del);
    };

    // Self-recurrent loop on any Neuron / Neuron Bag
    if (edge.source === edge.target) {
      const b = getNodeBounds(srcNode.id);
      const xOut = b.x + b.w;
      const xIn = b.x;
      const yMid = b.y + b.h * 0.34;
      const topArc = b.y - 44;
      const loopD = `M ${xOut} ${yMid} C ${xOut + 46} ${topArc}, ${xIn - 46} ${topArc}, ${xIn} ${yMid}`;

      const strand = document.createElementNS("http://www.w3.org/2000/svg", "path");
      strand.setAttribute("d", loopD);
      strand.setAttribute("class", "edge-strand");
      strand.setAttribute("stroke", "#ec4899");
      strand.setAttribute("stroke-opacity", "0.92");
      strand.setAttribute("stroke-width", "2.3");
      strand.setAttribute("marker-end", "url(#arrow)");
      g.appendChild(strand);

      const hit = document.createElementNS("http://www.w3.org/2000/svg", "path");
      hit.setAttribute("d", loopD);
      hit.setAttribute("class", "edge-hit");
      hit.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.selectedEdgeId = edge.id;
        state.selectedNodeIds.clear();
        updateSelectionHighlights();
        renderEdges();
        renderInspector();
      });
      g.appendChild(hit);

      const midX = b.x + b.w / 2;
      const midY = b.y - 31;
      const badge = document.createElementNS("http://www.w3.org/2000/svg", "g");
      badge.setAttribute("class", "edge-badge");
      badge.innerHTML = `
        <title>Recurrent synaptic feedback loop</title>
        <rect class="edge-badge-bg" x="${midX - 26}" y="${midY - 9}" width="52" height="18" rx="9" />
        <text class="edge-badge-text" x="${midX}" y="${midY}">↻ Loop</text>
      `;
      g.appendChild(badge);
      appendDeleteBtn(midX + 36, midY);
      edgeLayer.appendChild(g);
      continue;
    }

    const srcIsNeural = isNeuralType(srcNode.type);
    const dstIsNeural = isNeuralType(dstNode.type);
    const srcIsDataset = srcNode.type === "dataset" || srcNode.type === "pattern_bank";
    const isControlEdge = isControlOperatorType(srcNode.type) || isControlOperatorType(dstNode.type);
    const involvesPatternMatcher =
      srcNode.type === "pattern_matcher" || dstNode.type === "pattern_matcher";

    let p1Center;
    let p2Center;
    if (isControlEdge) {
      const ep = getControlEdgeEndpoints(srcNode, dstNode);
      p1Center = ep.p1;
      p2Center = ep.p2;
    } else {
      p1Center = getPortPosition(edge.source, "out");
      p2Center = getPortPosition(edge.target, "in");
    }
    const midX = (p1Center.x + p2Center.x) / 2;
    const midY = (p1Center.y + p2Center.y) / 2;

    // Draw multi-strand synaptic bundles for Dataset->Bag, Bag->Bag, and Bag<->PatternMatcher!
    if (
      (srcIsNeural && dstIsNeural) ||
      (srcIsDataset && (dstIsNeural || dstNode.type === "pattern_matcher")) ||
      (involvesPatternMatcher && (srcIsNeural || dstIsNeural))
    ) {
      const mTotal = srcIsDataset
        ? getDatasetFeatureCount(srcNode)
        : srcIsNeural
          ? getNodeUnits(srcNode)
          : 1;
      const nTotal = dstIsNeural ? getNodeUnits(dstNode) : 1;
      const isFanIn = mTotal > 1 && nTotal === 1;
      const isFanOut = mTotal === 1 && nTotal > 1;
      // Keep strands symmetric from top to bottom without ever dropping end anchors
      const denseBus = mTotal > 1 && nTotal > 1 && mTotal * nTotal > 36;
      const maxStrands = denseBus ? 5 : 8;
      const sList = getNeuronAnchors(edge.source, "out", maxStrands);
      const dList = getNeuronAnchors(edge.target, "in", maxStrands);

      const layerMap = state.sessionData?.meta?.node_layer_map || null;
      const offsetMap = state.sessionData?.meta?.node_unit_offset || {};
      const srcLayerIdx = layerMap
        ? (Object.prototype.hasOwnProperty.call(layerMap, srcNode.id) ? layerMap[srcNode.id] : -1)
        : (srcIsDataset ? 0 : srcIsNeural ? getLayerIndexInMlp(srcNode.id) : -1);
      const dstLayerIdx = layerMap
        ? (Object.prototype.hasOwnProperty.call(layerMap, dstNode.id) ? layerMap[dstNode.id] : -1)
        : (dstIsNeural ? getLayerIndexInMlp(dstNode.id) : -1);
      const rawWMat =
        (srcIsNeural || srcIsDataset) &&
        dstIsNeural &&
        mlpWeights &&
        srcLayerIdx >= 0 &&
        dstLayerIdx === srcLayerIdx + 1 &&
        mlpWeights[srcLayerIdx]
          ? mlpWeights[srcLayerIdx]
          : null;
      const srcOffset = offsetMap[srcNode.id] ?? 0;
      const dstOffset = offsetMap[dstNode.id] ?? 0;
      // Only apply live weight colors when compiled weight matrix covers current unit counts
      const wMat =
        rawWMat &&
        rawWMat.length >= srcOffset + mTotal &&
        (rawWMat[0]?.length ?? 0) >= dstOffset + nTotal
          ? rawWMat
          : null;
      const flatSom =
        somWeights && srcNode.type === "pattern_matcher" && dstIsNeural ? somWeights.flat() : null;

      if (mTotal * nTotal > 1) {
        const env = document.createElementNS("http://www.w3.org/2000/svg", "path");
        env.setAttribute("d", bezierPath(p1Center.x, p1Center.y, p2Center.x, p2Center.y));
        env.setAttribute("class", "edge-envelope");
        g.appendChild(env);
      }

      sList.forEach((a1, si) => {
        const srcUnitIdx =
          sList.length === 1
            ? 0
            : Math.min(mTotal - 1, Math.round((si / (sList.length - 1)) * (mTotal - 1)));
        dList.forEach((a2, di) => {
          const dstUnitIdx =
            dList.length === 1
              ? 0
              : Math.min(nTotal - 1, Math.round((di / (dList.length - 1)) * (nTotal - 1)));
          const strand = document.createElementNS("http://www.w3.org/2000/svg", "path");
          strand.setAttribute("d", bezierPath(a1.x, a1.y, a2.x, a2.y));
          strand.setAttribute("class", "edge-strand");

          let color = involvesPatternMatcher
            ? "#f59e0b"
            : srcIsDataset
              ? state.theme === "light"
                ? "#0d9488"
                : "#2dd4bf"
              : state.theme === "dark"
                ? isFanIn
                  ? "#38bdf8"
                  : isFanOut
                    ? "#a78bfa"
                    : "#818cf8"
                : isFanIn
                  ? "#0284c7"
                  : isFanOut
                    ? "#7c3aed"
                    : "#4f46e5";
          let opacity = denseBus ? 0.42 : isFanIn || isFanOut ? 0.82 : 0.6;
          let width = isFanIn || isFanOut ? 1.9 : 1.45;

          const rowW = wMat ? wMat[srcOffset + srcUnitIdx] : null;
          if (rowW && rowW[dstOffset + dstUnitIdx] != null) {
            const ws = weightVisualStyle(rowW[dstOffset + dstUnitIdx]);
            color = ws.color;
            opacity = ws.opacity;
            width = ws.width;
          } else if (flatSom && flatSom[dstUnitIdx]) {
            const vec = flatSom[dstUnitIdx];
            const mag = Math.min(1, Math.hypot(...vec) / 1.7);
            opacity = 0.38 + 0.55 * mag;
            width = 1.2 + 1.6 * mag;
          }

          strand.setAttribute("stroke", color);
          strand.setAttribute("stroke-opacity", opacity.toFixed(2));
          strand.setAttribute("stroke-width", width.toFixed(2));
          g.appendChild(strand);
        });
      });

      const hit = document.createElementNS("http://www.w3.org/2000/svg", "path");
      hit.setAttribute("d", bezierPath(p1Center.x, p1Center.y, p2Center.x, p2Center.y));
      hit.setAttribute("class", "edge-hit");
      hit.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.selectedEdgeId = edge.id;
        state.selectedNodeIds.clear();
        updateSelectionHighlights();
        renderEdges();
        renderInspector();
      });
      g.appendChild(hit);

      if (mTotal * nTotal > 1) {
        const labelText =
          nTotal === 1 ? `${mTotal}` : mTotal === 1 ? `${nTotal}` : `${mTotal}×${nTotal}`;
        const bw = labelText.length * 6.5 + 14;
        const badge = document.createElementNS("http://www.w3.org/2000/svg", "g");
        badge.setAttribute("class", "edge-badge");
        badge.innerHTML = `
          <rect class="edge-badge-bg" x="${midX - bw / 2}" y="${midY - 9}" width="${bw}" height="18" rx="9" />
          <text class="edge-badge-text" x="${midX}" y="${midY}">${labelText}</text>
        `;
        badge.addEventListener("click", (ev) => {
          ev.stopPropagation();
          state.selectedEdgeId = edge.id;
          state.selectedNodeIds.clear();
          updateSelectionHighlights();
          renderEdges();
          renderInspector();
        });
        g.appendChild(badge);
        appendDeleteBtn(midX + bw / 2 + 11, midY);
      } else {
        appendDeleteBtn(midX, midY);
      }
    } else {
      let opColor = state.theme === "light" ? "#234e52" : "#81e6d9";
      if (srcNode.type === "neighborhood" || dstNode.type === "neighborhood") opColor = "#d69e2e";
      else if (srcNode.type === "hebbian_rule" || dstNode.type === "hebbian_rule") opColor = "#d56c92";
      else if (srcNode.type === "backprop_rule" || dstNode.type === "backprop_rule") opColor = "#63a4e8";

      const pathD = isControlEdge
        ? verticalBezierPath(p1Center.x, p1Center.y, p2Center.x, p2Center.y)
        : bezierPath(p1Center.x, p1Center.y, p2Center.x, p2Center.y);

      const strand = document.createElementNS("http://www.w3.org/2000/svg", "path");
      strand.setAttribute("d", pathD);
      strand.setAttribute("class", "edge-strand");
      strand.setAttribute("stroke", opColor);
      strand.setAttribute("stroke-opacity", "0.92");
      strand.setAttribute("stroke-width", "2.2");
      strand.setAttribute("stroke-dasharray", "6 4");
      strand.setAttribute("marker-end", "url(#arrow)");
      g.appendChild(strand);

      const hit = document.createElementNS("http://www.w3.org/2000/svg", "path");
      hit.setAttribute("d", pathD);
      hit.setAttribute("class", "edge-hit");
      hit.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.selectedEdgeId = edge.id;
        state.selectedNodeIds.clear();
        updateSelectionHighlights();
        renderEdges();
        renderInspector();
      });
      g.appendChild(hit);

      appendDeleteBtn(midX, midY);
    }

    edgeLayer.appendChild(g);
  }

  if (activeDraft) edgeLayer.appendChild(activeDraft);
  if (activeLasso) edgeLayer.appendChild(activeLasso);
}

// ---------- Selection, Group Drag & Freehand Arbitrary-Region Lasso ----------

function selectNodes(ids) {
  state.selectedNodeIds = new Set(ids);
  if (ids.length > 0) state.selectedEdgeId = null;
  updateSelectionHighlights();
  renderEdges();
  renderInspector();
}

function updateSelectionHighlights() {
  nodeLayer.querySelectorAll(".graph-node").forEach((el) => {
    el.classList.toggle("selected", state.selectedNodeIds.has(el.dataset.nodeId));
  });
  renderFloatingCollapseButton();
  updateSelectionTag();
}

function updateSelectionTag() {
  const n = state.selectedNodeIds.size;
  if (n > 1) {
    selectionCountTag.textContent = `${n} selected`;
    selectionCountTag.classList.remove("hidden");
  } else {
    selectionCountTag.classList.add("hidden");
  }
}

function startDragSelectedNodes(clickedNode, startEv) {
  const startPt = clientToStage(startEv.clientX, startEv.clientY);
  const draggingIds = state.selectedNodeIds.has(clickedNode.id)
    ? Array.from(state.selectedNodeIds)
    : [clickedNode.id];
  const initialCoords = new Map();
  for (const id of draggingIds) {
    const n = state.graph.nodes.find((item) => item.id === id);
    if (n) initialCoords.set(id, { x: n.x, y: n.y });
  }
  let moved = false;

  function onMove(ev) {
    const curPt = clientToStage(ev.clientX, ev.clientY);
    const dx = curPt.x - startPt.x;
    const dy = curPt.y - startPt.y;
    if (Math.hypot(dx, dy) > 2) moved = true;

    for (const [id, orig] of initialCoords.entries()) {
      const n = state.graph.nodes.find((item) => item.id === id);
      if (!n) continue;
      n.x = Math.max(8, Math.min(STAGE_WIDTH - 60, Math.round(orig.x + dx)));
      n.y = Math.max(8, Math.min(STAGE_HEIGHT - 60, Math.round(orig.y + dy)));
      const domEl = nodeLayer.querySelector(`[data-node-id="${id}"]`);
      if (domEl) {
        domEl.style.left = `${n.x}px`;
        domEl.style.top = `${n.y}px`;
      }
    }
    renderFloatingCollapseButton();
    renderEdges();
  }

  function onUp() {
    window.removeEventListener("mousemove", onMove);
    window.removeEventListener("mouseup", onUp);
    if (moved) markGraphChanged();
  }

  window.addEventListener("mousemove", onMove);
  window.addEventListener("mouseup", onUp);
}

function pointInPolygon(px, py, polygon) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x;
    const yi = polygon[i].y;
    const xj = polygon[j].x;
    const yj = polygon[j].y;
    const intersect = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function nodeInsideLasso(nodeId, polygon) {
  if (polygon.length < 3) return false;
  const b = getNodeBounds(nodeId);
  const samplePoints = [
    { x: b.x + b.w / 2, y: b.y + b.h / 2 },
    { x: b.x + b.w / 2, y: b.y + 12 },
    { x: b.x + b.w / 2, y: b.y + b.h - 12 },
    { x: b.x + 8, y: b.y + b.h / 2 },
    { x: b.x + b.w - 8, y: b.y + b.h / 2 },
  ];
  return samplePoints.some((pt) => pointInPolygon(pt.x, pt.y, polygon));
}

function startFreehandLasso(startEv) {
  const additive = startEv.shiftKey;
  const baseSet = additive ? new Set(state.selectedNodeIds) : new Set();
  const startPt = clientToStage(startEv.clientX, startEv.clientY);
  const points = [startPt];

  const polyEl = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
  polyEl.setAttribute("class", "lasso-polygon");
  polyEl.setAttribute("points", `${startPt.x},${startPt.y}`);
  edgeLayer.appendChild(polyEl);

  function onMove(ev) {
    const pt = clientToStage(ev.clientX, ev.clientY);
    const last = points[points.length - 1];
    if (Math.hypot(pt.x - last.x, pt.y - last.y) >= 4) {
      points.push(pt);
      polyEl.setAttribute("points", points.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" "));

      const nextSet = new Set(baseSet);
      for (const n of state.graph.nodes) {
        if (nodeInsideLasso(n.id, points)) nextSet.add(n.id);
      }
      state.selectedNodeIds = nextSet;
      updateSelectionHighlights();
    }
  }

  function onUp() {
    window.removeEventListener("mousemove", onMove);
    window.removeEventListener("mouseup", onUp);
    if (polyEl.parentNode) polyEl.parentNode.removeChild(polyEl);

    if (points.length < 3 && !additive) {
      state.selectedNodeIds.clear();
      state.selectedEdgeId = null;
      updateSelectionHighlights();
      renderEdges();
    }
    renderInspector();
  }

  window.addEventListener("mousemove", onMove);
  window.addEventListener("mouseup", onUp);
}

// ---------- Snap-Aware Connection Wiring & Rewiring ----------

function findSnapTargetNode(stageX, stageY, wiringSpec) {
  const targetSide = wiringSpec.mode === "rewire-source" ? "out" : "in";
  let bestNodeId = null;
  let bestDist = Infinity;

  for (const node of state.graph.nodes) {
    const io = NODE_IO[node.type] || { hasIn: true, hasOut: true };
    if (targetSide === "in" && !io.hasIn) continue;
    if (targetSide === "out" && !io.hasOut) continue;

    // Allow self-recurrent loops on any ordinary Neuron / Neuron Bag
    if (node.id === wiringSpec.anchorNodeId && !isNeuralType(node.type)) {
      continue;
    }

    const b = getNodeBounds(node.id);
    const port = getPortPosition(node.id, targetSide);
    const pad = 24;
    const inExpandedBox =
      stageX >= b.x - pad &&
      stageX <= b.x + b.w + pad &&
      stageY >= b.y - pad &&
      stageY <= b.y + b.h + pad;
    if (!inExpandedBox) continue;

    // For self-loop, require hovering closer to the opposite port so dragging out doesn't immediately snap to self
    if (node.id === wiringSpec.anchorNodeId) {
      if (Math.hypot(stageX - port.x, stageY - port.y) > 22) continue;
    }

    const dPort = Math.hypot(stageX - port.x, stageY - port.y);
    const dCenter = Math.hypot(stageX - (b.x + b.w / 2), stageY - (b.y + b.h / 2));
    const score = Math.min(dPort, dCenter);
    if (score < bestDist) {
      bestDist = score;
      bestNodeId = node.id;
    }
  }
  return bestNodeId;
}

function setDropHighlight(nodeId, side) {
  nodeLayer.querySelectorAll(".graph-node").forEach((el) => {
    const match = el.dataset.nodeId === nodeId;
    el.classList.toggle("drop-target", match);
    el.querySelectorAll(".port").forEach((p) => {
      const sideMatch =
        match &&
        ((side === "in" && p.classList.contains("port-in")) ||
          (side === "out" && p.classList.contains("port-out")));
      p.classList.toggle("port-drop-target", sideMatch);
    });
  });
}

function startWiring(wiringSpec) {
  state.wiring = { ...wiringSpec, hoveredNodeId: null };
  const anchorSide = wiringSpec.mode === "rewire-source" ? "in" : "out";
  const targetSide = wiringSpec.mode === "rewire-source" ? "out" : "in";
  const anchorNode = state.graph.nodes.find((n) => n.id === wiringSpec.anchorNodeId);
  const anchorIsCtrl = anchorNode && isControlOperatorType(anchorNode.type);
  const pAnchor = getPortPosition(wiringSpec.anchorNodeId, anchorIsCtrl ? "top" : anchorSide);

  const draft = document.createElementNS("http://www.w3.org/2000/svg", "path");
  draft.setAttribute("class", "edge-draft");
  draft.setAttribute("d", bezierPath(pAnchor.x, pAnchor.y, pAnchor.x + 8, pAnchor.y));
  draft.setAttribute("marker-end", "url(#arrow-active)");
  state.draftPathEl = draft;
  renderEdges();

  function onMove(ev) {
    const pt = clientToStage(ev.clientX, ev.clientY);
    const snapNodeId = findSnapTargetNode(pt.x, pt.y, state.wiring);
    state.wiring.hoveredNodeId = snapNodeId;
    setDropHighlight(snapNodeId, targetSide);

    const snapNode = snapNodeId ? state.graph.nodes.find((n) => n.id === snapNodeId) : null;
    const isCtrlDraft = anchorIsCtrl || (snapNode && isControlOperatorType(snapNode.type));
    if (isCtrlDraft && anchorNode) {
      const sb = getNodeBounds(anchorNode.id);
      const tgtPt = snapNode
        ? getControlEdgeEndpoints(
            wiringSpec.mode === "rewire-source" ? snapNode : anchorNode,
            wiringSpec.mode === "rewire-source" ? anchorNode : snapNode
          )
        : {
            p1: { x: sb.x + sb.w / 2, y: pt.y <= sb.y + sb.h / 2 ? sb.y : sb.y + sb.h },
            p2: pt,
          };
      draft.setAttribute("d", verticalBezierPath(tgtPt.p1.x, tgtPt.p1.y, tgtPt.p2.x, tgtPt.p2.y));
      return;
    }

    const endPt = snapNodeId ? getPortPosition(snapNodeId, targetSide) : pt;
    if (wiringSpec.mode === "rewire-source") {
      draft.setAttribute("d", bezierPath(endPt.x, endPt.y, pAnchor.x, pAnchor.y));
    } else {
      draft.setAttribute("d", bezierPath(pAnchor.x, pAnchor.y, endPt.x, endPt.y));
    }
  }

  function onUp(ev) {
    window.removeEventListener("mousemove", onMove);
    window.removeEventListener("mouseup", onUp);
    const pt = clientToStage(ev.clientX, ev.clientY);
    const dropId = state.wiring?.hoveredNodeId || findSnapTargetNode(pt.x, pt.y, wiringSpec);
    setDropHighlight(null, targetSide);

    if (dropId) {
      completeWiringOnNode(dropId, targetSide);
    } else {
      cancelWiring();
      renderEdges();
    }
  }

  window.addEventListener("mousemove", onMove);
  window.addEventListener("mouseup", onUp);
}

function completeWiringOnNode(nodeId, droppedSide) {
  if (!state.wiring) return;
  const { mode, anchorNodeId, edgeId } = state.wiring;
  const targetNode = state.graph.nodes.find((n) => n.id === nodeId);
  const allowSelf = targetNode && isNeuralType(targetNode.type);

  if (nodeId === anchorNodeId && !allowSelf) {
    cancelWiring();
    renderEdges();
    return;
  }

  let changed = false;
  if (mode === "new" && droppedSide === "in") {
    changed = addEdge(anchorNodeId, nodeId);
  } else if (mode === "rewire-target" && droppedSide === "in") {
    const edge = state.graph.edges.find((e) => e.id === edgeId);
    if (edge && edge.target !== nodeId) {
      const dup = state.graph.edges.some(
        (e) => e.id !== edgeId && e.source === edge.source && e.target === nodeId
      );
      if (!dup) {
        edge.target = nodeId;
        changed = true;
      }
    }
  } else if (mode === "rewire-source" && droppedSide === "out") {
    const edge = state.graph.edges.find((e) => e.id === edgeId);
    if (edge && edge.source !== nodeId) {
      const dup = state.graph.edges.some(
        (e) => e.id !== edgeId && e.source === nodeId && e.target === edge.target
      );
      if (!dup) {
        edge.source = nodeId;
        changed = true;
      }
    }
  }

  cancelWiring();
  renderGraph();
  if (changed) markGraphChanged();
}

function cancelWiring() {
  state.wiring = null;
  if (state.draftPathEl && state.draftPathEl.parentNode) {
    state.draftPathEl.parentNode.removeChild(state.draftPathEl);
  }
  state.draftPathEl = null;
}

function addNodeFromTemplate(templateKey) {
  const tpl = PALETTE_TEMPLATES[templateKey];
  if (!tpl) return;
  const id = `n${Date.now().toString(36)}_${state.nodeCounter++}`;
  const offset = (state.graph.nodes.length % 7) * 28;
  const node = {
    id,
    type: tpl.type,
    label: tpl.label,
    x: Math.round(90 + offset * 2.2),
    y: Math.round(100 + offset),
    params: JSON.parse(JSON.stringify(tpl.params)),
  };
  state.graph.nodes.push(node);
  selectNodes([id]);
  renderGraph();
  if (tpl.type === "dataset") {
    refreshDatasetPreview();
  }
  markGraphChanged();
}

function deleteNodes(nodeIds) {
  const toRemove = new Set(nodeIds);
  if (!toRemove.size) return;
  state.graph.nodes = state.graph.nodes.filter((n) => !toRemove.has(n.id));
  state.graph.edges = state.graph.edges.filter(
    (e) => !toRemove.has(e.source) && !toRemove.has(e.target)
  );
  for (const id of toRemove) state.selectedNodeIds.delete(id);
  renderGraph();
  renderInspector();
  refreshDatasetPreview();
  markGraphChanged();
}

function addEdge(source, target) {
  const dstNode = state.graph.nodes.find((n) => n.id === target);
  if (source === target && (!dstNode || !isNeuralType(dstNode.type))) return false;
  const exists = state.graph.edges.some((e) => e.source === source && e.target === target);
  if (exists) return false;
  state.graph.edges.push({ id: `e_${source}_${target}_${Date.now().toString(36)}`, source, target });
  return true;
}

function getEdgeWeightInfo(edge) {
  if (!edge) return null;
  const srcNode = state.graph.nodes.find((n) => n.id === edge.source);
  const dstNode = state.graph.nodes.find((n) => n.id === edge.target);
  if (!srcNode || !dstNode) return null;

  const srcName = srcNode.label || NODE_IO[srcNode.type]?.label || srcNode.id;
  const dstName = dstNode.label || NODE_IO[dstNode.type]?.label || dstNode.id;

  const kind = state.sessionData?.kind;
  const model = state.sessionData?.model;
  if (!model) return { srcName, dstName, matrix: null, reason: "Click Build Graph to compute live weights." };

  if (kind === "mlp" && Array.isArray(model.weights)) {
    const srcIsDataset = srcNode.type === "dataset" || srcNode.type === "pattern_bank";
    const srcIsNeural = isNeuralType(srcNode.type);
    const dstIsNeural = isNeuralType(dstNode.type);
    const layerMap = state.sessionData?.meta?.node_layer_map || null;
    const offsetMap = state.sessionData?.meta?.node_unit_offset || {};
    const srcIdx = layerMap
      ? (Object.prototype.hasOwnProperty.call(layerMap, srcNode.id) ? layerMap[srcNode.id] : -1)
      : (srcIsDataset ? 0 : srcIsNeural ? getLayerIndexInMlp(srcNode.id) : -1);
    const dstIdx = layerMap
      ? (Object.prototype.hasOwnProperty.call(layerMap, dstNode.id) ? layerMap[dstNode.id] : -1)
      : (dstIsNeural ? getLayerIndexInMlp(dstNode.id) : -1);

    if ((srcIsNeural || srcIsDataset) && dstIsNeural && srcIdx >= 0 && dstIdx === srcIdx + 1) {
      const fullW = model.weights[srcIdx];
      const mTotal = srcIsDataset ? getDatasetFeatureCount(srcNode) : getNodeUnits(srcNode);
      const nTotal = getNodeUnits(dstNode);
      const sOff = offsetMap[srcNode.id] ?? 0;
      const dOff = offsetMap[dstNode.id] ?? 0;
      if (fullW && fullW.length >= sOff + mTotal && (fullW[0]?.length ?? 0) >= dOff + nTotal) {
        const sub = [];
        for (let i = 0; i < mTotal; i++) {
          sub.push(fullW[sOff + i].slice(dOff, dOff + nTotal));
        }
        return { srcName, dstName, matrix: sub, rows: mTotal, cols: nTotal };
      }
      return { srcName, dstName, matrix: null, reason: "Graph changed — click Build Graph to update weights." };
    }
    return { srcName, dstName, matrix: null, reason: "Data/control link (no trainable weight matrix)." };
  }

  if (kind === "kohonen" && Array.isArray(model.weights) && isNeuralType(dstNode.type)) {
    const flat = model.weights.flat();
    if (flat.length > 0 && Array.isArray(flat[0])) {
      const dim = flat[0].length;
      const sub = [];
      for (let d = 0; d < dim; d++) {
        sub.push(flat.map((v) => v[d]));
      }
      return { srcName, dstName, matrix: sub, rows: dim, cols: flat.length };
    }
  }

  if (kind === "hopfield" && Array.isArray(model.weights) && edge.source === edge.target) {
    return {
      srcName,
      dstName,
      matrix: model.weights,
      rows: model.weights.length,
      cols: model.weights[0]?.length || 0,
    };
  }

  return { srcName, dstName, matrix: null, reason: "No trainable weight on this link." };
}

function expandBagNode(node) {
  const count = getNodeUnits(node);
  if (count <= 1) return;
  if (count > 32) {
    showError("Cannot expand a bag larger than 32 neurons onto the canvas.");
    return;
  }
  showError(null);

  const act = node.params?.activation || "tanh";
  const baseLabel = (node.label || "n").replace(/\s+$/, "");
  const stepY = 82;
  const centerY = node.y + 75;
  const startY = Math.max(24, Math.round(centerY - ((count - 1) * stepY) / 2));

  const newNodes = [];
  for (let i = 0; i < count; i++) {
    const id = `n${Date.now().toString(36)}_${state.nodeCounter++}`;
    newNodes.push({
      id,
      type: "neuron",
      label: `${baseLabel}${i + 1}`,
      x: node.x,
      y: startY + i * stepY,
      params: { units: 1, activation: act },
    });
  }

  const oldEdges = state.graph.edges.filter((e) => e.source === node.id || e.target === node.id);
  const keptEdges = state.graph.edges.filter((e) => e.source !== node.id && e.target !== node.id);

  state.graph.nodes = state.graph.nodes.filter((n) => n.id !== node.id).concat(newNodes);
  state.graph.edges = keptEdges;

  for (const e of oldEdges) {
    if (e.source === node.id && e.target === node.id) {
      for (const nn of newNodes) addEdge(nn.id, nn.id);
    } else if (e.target === node.id) {
      for (const nn of newNodes) addEdge(e.source, nn.id);
    } else if (e.source === node.id) {
      for (const nn of newNodes) addEdge(nn.id, e.target);
    }
  }

  selectNodes(newNodes.map((n) => n.id));
  renderGraph();
  markGraphChanged();
}

function collapseSelectedNeurons(neuralNodes) {
  if (!neuralNodes || neuralNodes.length < 2) return;
  showError(null);

  const selIds = new Set(neuralNodes.map((n) => n.id));
  const totalUnits = neuralNodes.reduce((acc, n) => acc + getNodeUnits(n), 0);
  const avgX = Math.round(neuralNodes.reduce((acc, n) => acc + n.x, 0) / neuralNodes.length);
  const avgCenterY =
    neuralNodes.reduce((acc, n) => acc + n.y + (getNodeUnits(n) > 1 ? 75 : 25), 0) /
    neuralNodes.length;
  const bagY = Math.max(24, Math.round(avgCenterY - 75));
  const act = neuralNodes[0].params?.activation || "tanh";

  // Derive a clean label (strip trailing digits if all share a common stem, else "Neurons")
  const stems = neuralNodes.map((n) => (n.label || "").replace(/\d+$/, "").trim()).filter(Boolean);
  const commonStem = stems.length === neuralNodes.length && new Set(stems).size === 1 ? stems[0] : "Neurons";

  const bagId = `n${Date.now().toString(36)}_${state.nodeCounter++}`;
  const bagNode = {
    id: bagId,
    type: "neuron",
    label: commonStem || "Neurons",
    x: avgX,
    y: bagY,
    params: { units: totalUnits, activation: act },
  };

  const extSources = new Set();
  const extTargets = new Set();
  let hasRecurrent = false;

  const keptEdges = [];
  for (const e of state.graph.edges) {
    const srcIn = selIds.has(e.source);
    const dstIn = selIds.has(e.target);
    if (!srcIn && !dstIn) {
      keptEdges.push(e);
    } else if (!srcIn && dstIn) {
      extSources.add(e.source);
    } else if (srcIn && !dstIn) {
      extTargets.add(e.target);
    } else if (srcIn && dstIn) {
      hasRecurrent = true;
    }
  }

  state.graph.nodes = state.graph.nodes.filter((n) => !selIds.has(n.id));
  state.graph.nodes.push(bagNode);
  state.graph.edges = keptEdges;

  for (const src of extSources) addEdge(src, bagId);
  for (const dst of extTargets) addEdge(bagId, dst);
  if (hasRecurrent) addEdge(bagId, bagId);

  selectNodes([bagId]);
  renderGraph();
  markGraphChanged();
}

// ---------- Inspector (Uniform Neurons/Bags + Reusable Algorithmic Operators) ----------

function renderInspector() {
  const selectedNodes = state.graph.nodes.filter((n) => state.selectedNodeIds.has(n.id));
  if (selectedNodes.length === 0) {
    if (state.selectedEdgeId) {
      const edge = state.graph.edges.find((e) => e.id === state.selectedEdgeId);
      const info = getEdgeWeightInfo(edge);
      if (!info) {
        inspectorEl.classList.add("hidden");
        inspectorEl.innerHTML = "";
        return;
      }
      let weightHtml = `<div class="panel-header"><span>${escapeHtml(info.srcName)} → ${escapeHtml(info.dstName)}</span><button id="btn-close-pop" class="node-delete" title="Close">&times;</button></div>`;
      if (info.matrix) {
        if (info.rows === 1 && info.cols === 1) {
          const w = info.matrix[0][0];
          const cls = w >= 0 ? "weight-pos" : "weight-neg";
          const sign = w >= 0 ? "+" : "";
          weightHtml += `<div class="weight-value-pill ${cls}">w = ${sign}${w.toFixed(4)}</div>`;
        } else {
          const flat = info.matrix.flat();
          const wMin = Math.min(...flat);
          const wMax = Math.max(...flat);
          const maxR = Math.min(info.rows, 10);
          const maxC = Math.min(info.cols, 10);
          weightHtml += `<p class="muted">${info.rows}×${info.cols} · min ${wMin.toFixed(3)}, max ${wMax.toFixed(3)}</p>`;
          weightHtml += `<div class="weight-matrix-wrap"><table class="weight-matrix-table"><thead><tr><th></th>`;
          for (let j = 0; j < maxC; j++) weightHtml += `<th>${j + 1}</th>`;
          if (info.cols > maxC) weightHtml += `<th>…</th>`;
          weightHtml += `</tr></thead><tbody>`;
          for (let i = 0; i < maxR; i++) {
            weightHtml += `<tr><th>${i + 1}</th>`;
            for (let j = 0; j < maxC; j++) {
              const v = info.matrix[i][j];
              weightHtml += `<td class="${v >= 0 ? "w-pos" : "w-neg"}">${v.toFixed(3)}</td>`;
            }
            if (info.cols > maxC) weightHtml += `<td>…</td>`;
            weightHtml += `</tr>`;
          }
          if (info.rows > maxR) {
            weightHtml += `<tr><th colspan="${maxC + 2}">… +${info.rows - maxR} rows</th></tr>`;
          }
          weightHtml += `</tbody></table></div>`;
        }
      } else if (info.reason) {
        weightHtml += `<p class="muted">${escapeHtml(info.reason)}</p>`;
      }
      inspectorEl.innerHTML = weightHtml;
      inspectorEl.classList.remove("hidden");
      document.getElementById("btn-close-pop")?.addEventListener("click", () => {
        state.selectedEdgeId = null;
        renderEdges();
        renderInspector();
      });
      return;
    }
    inspectorEl.classList.add("hidden");
    inspectorEl.innerHTML = "";
    return;
  }

  // Neurons and multi-selections are edited directly on the graph (no redundant inspector popover)
  if (selectedNodes.length > 1 || isNeuralType(selectedNodes[0].type)) {
    inspectorEl.classList.add("hidden");
    inspectorEl.innerHTML = "";
    return;
  }

  const node = selectedNodes[0];
  const p = node.params;
  let fieldsHtml = `
    <div class="panel-header">
      <span>${escapeHtml(node.label || NODE_IO[node.type]?.label || "Element")}</span>
      <button id="btn-close-pop" class="node-delete" title="Close">&times;</button>
    </div>
  `;

  if (node.type === "dataset" || node.type === "pattern_bank") {
    const curDs = node.type === "pattern_bank" ? "hopfield_patterns" : p.dataset || "xor";
    const opts = [
      ["xor_table", "XOR Truth Table (4×3)"],
      ["xor", "XOR Clusters (2D + y)"],
      ["circles", "Concentric Circles (2D + y)"],
      ["moons", "Two Moons (2D + y)"],
      ["linear", "Linear Blobs (2D + y)"],
      ["spiral", "Two-Arm Spiral (2D + y)"],
      ["rgb_colors", "RGB Color Vectors (3D)"],
      ["blobs_2d", "2D Clusters (Unsupervised)"],
      ["ring_2d", "2D Ring (Unsupervised)"],
      ["square_2d", "2D Square (Unsupervised)"],
      ["hopfield_patterns", "5×5 Bipolar Patterns (25D)"],
    ];
    fieldsHtml += `
      <div class="field">
        <label>Dataset Preset</label>
        <select id="inp-dataset">
          ${opts.map(([v, t]) => `<option value="${v}" ${curDs === v ? "selected" : ""}>${t}</option>`).join("")}
        </select>
      </div>
    `;
    if (curDs === "hopfield_patterns") {
      const catalog = ["T", "X", "O", "H", "+", "L"];
      const selected = new Set(p.patterns || ["T", "X", "O"]);
      fieldsHtml += `
        <div class="field">
          <label>Stored Patterns</label>
          <div class="checkbox-grid">
            ${catalog
              .map(
                (ch) => `
              <label class="checkbox-chip">
                <input type="checkbox" class="pat-chk" value="${ch}" ${selected.has(ch) ? "checked" : ""} />
                <span>${ch}</span>
              </label>`
              )
              .join("")}
          </div>
        </div>
      `;
    } else if (curDs !== "xor_table") {
      fieldsHtml += `
        <div class="field-row">
          <div class="field">
            <label>Rows (Samples)</label>
            <input type="number" id="inp-samples" min="2" max="500" value="${p.n_samples ?? 120}" />
          </div>
          <div class="field">
            <label>Noise</label>
            <input type="number" id="inp-noise" min="0" max="0.5" step="0.02" value="${p.noise ?? 0.08}" />
          </div>
        </div>
      `;
    }
  } else if (isNeuralType(node.type)) {
    // Ordinary Neuron / Bag — completely uniform across all neural networks!
    const units = getNodeUnits(node);
    const act = p.activation || "tanh";
    fieldsHtml += `
      <div class="field-row">
        <div class="field">
          <label>Neurons (1 = ○)</label>
          <input type="number" id="inp-units" min="1" max="256" value="${units}" />
        </div>
        <div class="field">
          <label>Activation</label>
          <select id="inp-act">
            ${["linear", "tanh", "sigmoid", "relu", "sign"]
              .map((a) => `<option value="${a}" ${act === a ? "selected" : ""}>${a}</option>`)
              .join("")}
          </select>
        </div>
      </div>
    `;
    if (units > 1) {
      const r = p.rows || "";
      const c = p.cols || "";
      fieldsHtml += `
        <div class="field-row">
          <div class="field">
            <label>2D Rows (opt)</label>
            <input type="number" id="inp-rows" min="1" max="32" placeholder="auto" value="${r}" />
          </div>
          <div class="field">
            <label>2D Cols (opt)</label>
            <input type="number" id="inp-cols" min="1" max="32" placeholder="auto" value="${c}" />
          </div>
        </div>
      `;
    }
    const hasLoop = state.graph.edges.some((e) => e.source === node.id && e.target === node.id);
    if (units > 1) {
      fieldsHtml += `
        <button id="btn-expand-bag" class="btn btn-secondary btn-sm" ${units > 32 ? 'disabled title="Only bags up to 32 neurons can be expanded"' : ""}>
          Expand into ${units} Neurons
        </button>
      `;
    }
    fieldsHtml += `
      <button id="btn-toggle-loop" class="btn btn-ghost btn-sm">
        ${hasLoop ? "Remove Recurrent Feedback Loop" : "Add Recurrent Feedback Loop (↻)"}
      </button>
    `;
  } else if (node.type === "pattern_matcher") {
    fieldsHtml += `
      <p class="muted"><strong>How to wire:</strong> Connect <em>Dataset &rarr; Pattern Matcher &rarr; Neurons</em> for Winner-Take-All (BMU) matching. Add <em>Neighborhood &rarr; Neurons</em> for full Kohonen SOM.</p>
      <div class="field-row">
        <div class="field">
          <label>Similarity Metric</label>
          <select id="inp-metric">
            ${["euclidean", "dot", "cosine"]
              .map((m) => `<option value="${m}" ${(p.metric || "euclidean") === m ? "selected" : ""}>${m}</option>`)
              .join("")}
          </select>
        </div>
        <div class="field">
          <label>Selection</label>
          <select id="inp-comp">
            <option value="wta" ${p.competition !== "soft" ? "selected" : ""}>WTA (Best Match)</option>
            <option value="soft" ${p.competition === "soft" ? "selected" : ""}>Soft Response</option>
          </select>
        </div>
      </div>
      <div class="field">
        <label>Adaptation Rate</label>
        <input type="number" id="inp-lr" min="0.01" max="1.0" step="0.05" value="${p.learning_rate ?? 0.5}" />
      </div>
    `;
  } else if (node.type === "neighborhood") {
    fieldsHtml += `
      <p class="muted"><strong>How to wire:</strong> Connect <em>Neighborhood &rarr; Neurons</em> alongside <em>Pattern Matcher</em> so winning neurons pull topological neighbors together (Kohonen SOM).</p>
      <div class="field-row">
        <div class="field">
          <label>Lateral Kernel</label>
          <select id="inp-neigh">
            <option value="gaussian" ${p.neighborhood !== "bubble" ? "selected" : ""}>gaussian</option>
            <option value="bubble" ${p.neighborhood === "bubble" ? "selected" : ""}>bubble</option>
          </select>
        </div>
        <div class="field">
          <label>Learning Rate</label>
          <input type="number" id="inp-lr" min="0.01" max="1.0" step="0.05" value="${p.learning_rate ?? 0.5}" />
        </div>
      </div>
    `;
  } else if (node.type === "hebbian_rule") {
    fieldsHtml += `
      <p class="muted"><strong>How to wire:</strong> Connect <em>Hebbian Rule &rarr; Neurons</em> (with a recurrent loop ↻) to store &amp; recall associative patterns (Hopfield).</p>
      <div class="field">
        <label>Plasticity Rule</label>
        <select id="inp-hebb-kind">
          <option value="outer_product" ${p.rule !== "oja" ? "selected" : ""}>Outer-Product (ΔW ∝ x·yᵀ)</option>
          <option value="oja" ${p.rule === "oja" ? "selected" : ""}>Normalized Oja</option>
        </select>
      </div>
      <div class="field">
        <label>Initial Probe Noise (0–0.6)</label>
        <input type="number" id="inp-noise" min="0" max="0.6" step="0.04" value="${p.initial_noise ?? 0.24}" />
      </div>
    `;
  } else if (node.type === "backprop_rule") {
    fieldsHtml += `
      <p class="muted"><strong>How to wire:</strong> Connect <em>Output Neuron &rarr; Error / Backprop</em> to set the supervised loss, learning rate, and momentum for MLP / Perceptron training.</p>
      <div class="field">
        <label>Objective Loss</label>
        <select id="inp-loss">
          <option value="mse" ${p.loss !== "bce" ? "selected" : ""}>MSE (Mean Squared Error)</option>
          <option value="bce" ${p.loss === "bce" ? "selected" : ""}>Cross-Entropy</option>
        </select>
      </div>
      <div class="field-row">
        <div class="field">
          <label>Learning Rate</label>
          <input type="number" id="inp-lr" min="0.005" max="2" step="0.05" value="${p.learning_rate ?? 0.45}" />
        </div>
        <div class="field">
          <label>Momentum</label>
          <input type="number" id="inp-mom" min="0" max="0.95" step="0.05" value="${p.momentum ?? 0.5}" />
        </div>
      </div>
    `;
  }

  inspectorEl.innerHTML = fieldsHtml;
  inspectorEl.classList.remove("hidden");

  document.getElementById("btn-close-pop")?.addEventListener("click", () => {
    inspectorEl.classList.add("hidden");
  });

  const bind = (id, evName, fn) => {
    const el = document.getElementById(id);
    if (el) {
      el.addEventListener(evName, () => {
        fn(el.value);
        renderGraph();
        markGraphChanged();
      });
    }
  };

  bind("inp-label", "input", (v) => (node.label = v));
  bind("inp-dataset", "change", (v) => {
    node.type = "dataset";
    p.dataset = v;
    if (v === "xor_table") p.n_samples = 4;
    if (v === "hopfield_patterns" && !p.patterns) p.patterns = ["T", "X", "O"];
    delete p.custom_table;
    renderInspector();
    refreshDatasetPreview();
  });
  bind("inp-samples", "change", (v) => {
    p.n_samples = Math.max(2, Number(v) || 120);
    delete p.custom_table;
    refreshDatasetPreview();
  });
  bind("inp-noise", "change", (v) => {
    if (node.type === "hebbian_rule") {
      p.initial_noise = Number(v);
    } else {
      p.noise = Number(v);
      delete p.custom_table;
      refreshDatasetPreview();
    }
  });
  bind("inp-units", "input", (v) => {
    node.type = "neuron";
    const u = Math.max(1, Number(v) || 1);
    p.units = u;
    if (p.rows && p.cols && p.rows * p.cols !== u) {
      delete p.rows;
      delete p.cols;
    }
  });
  bind("inp-act", "change", (v) => (p.activation = v));
  bind("inp-rows", "change", (v) => {
    const r = Number(v);
    if (!r) {
      delete p.rows;
      delete p.cols;
      return;
    }
    const c = Math.max(1, Number(p.cols) || Math.round(getNodeUnits(node) / r) || 1);
    p.rows = r;
    p.cols = c;
    p.units = r * c;
    renderInspector();
  });
  bind("inp-cols", "change", (v) => {
    const c = Number(v);
    if (!c) {
      delete p.rows;
      delete p.cols;
      return;
    }
    const r = Math.max(1, Number(p.rows) || Math.round(getNodeUnits(node) / c) || 1);
    p.rows = r;
    p.cols = c;
    p.units = r * c;
    renderInspector();
  });
  bind("inp-metric", "change", (v) => (p.metric = v));
  bind("inp-comp", "change", (v) => (p.competition = v));
  bind("inp-neigh", "change", (v) => (p.neighborhood = v));
  bind("inp-hebb-kind", "change", (v) => (p.rule = v));
  bind("inp-loss", "change", (v) => (p.loss = v));
  bind("inp-lr", "input", (v) => (p.learning_rate = Number(v) || 0.1));
  bind("inp-mom", "input", (v) => (p.momentum = Number(v) || 0));

  document.getElementById("btn-expand-bag")?.addEventListener("click", () => {
    expandBagNode(node);
  });

  document.getElementById("btn-toggle-loop")?.addEventListener("click", () => {
    const existing = state.graph.edges.find((e) => e.source === node.id && e.target === node.id);
    if (existing) {
      state.graph.edges = state.graph.edges.filter((e) => e.id !== existing.id);
    } else {
      state.graph.edges.push({ id: `e_rec_${node.id}`, source: node.id, target: node.id });
    }
    renderGraph();
    renderInspector();
    markGraphChanged();
  });

  inspectorEl.querySelectorAll(".pat-chk").forEach((chk) => {
    chk.addEventListener("change", () => {
      const vals = Array.from(inspectorEl.querySelectorAll(".pat-chk:checked")).map((c) => c.value);
      p.patterns = vals.length ? vals : ["T"];
      delete p.custom_table;
      renderGraph();
      refreshDatasetPreview();
      markGraphChanged();
    });
  });
}

// ---------- Scrollable Editable Dataset Table ----------

function findActiveDataNode() {
  for (const id of state.selectedNodeIds) {
    const n = state.graph.nodes.find((item) => item.id === id);
    if (n && (n.type === "dataset" || n.type === "pattern_bank")) return n;
  }
  return state.graph.nodes.find((n) => n.type === "dataset" || n.type === "pattern_bank") || null;
}

async function refreshDatasetPreview() {
  const dataNode = findActiveDataNode();
  if (!dataNode) {
    state.datasetTable = null;
    datasetDimTag.textContent = "—";
    datasetTableWrap.innerHTML = `<p class="muted" style="padding:8px;">Add a Dataset block to view and edit cells.</p>`;
    return;
  }
  try {
    const res = await api("/api/dataset/preview", "POST", {
      node_type: dataNode.type === "pattern_bank" ? "pattern_bank" : "dataset",
      params: dataNode.params || {},
    });
    state.datasetTable = res.dataset_table;
    renderDatasetTable();
    renderGraph();
  } catch (_err) {
    // If server wasn't restarted yet, populate from compiled sessionData if available
    if (state.sessionData?.dataset) {
      const ds = state.sessionData.dataset;
      const cols = ds.X[0]?.map((_, i) => `x${i + 1}`) || [];
      if (ds.y) cols.push("y");
      const rows = ds.X.map((r, idx) => (ds.y ? [...r, ds.y[idx]] : [...r]));
      state.datasetTable = { columns: cols, rows, has_target: Boolean(ds.y) };
      renderDatasetTable();
    }
  }
}

function renderDatasetTable() {
  const tbl = state.datasetTable;
  if (!tbl || !Array.isArray(tbl.columns) || !Array.isArray(tbl.rows)) {
    datasetDimTag.textContent = "—";
    datasetTableWrap.innerHTML = `<p class="muted" style="padding:8px;">No dataset loaded.</p>`;
    return;
  }

  const nRows = tbl.rows.length;
  const nCols = tbl.columns.length;
  datasetDimTag.textContent = `${nRows}×${nCols}`;

  datasetTableWrap.classList.toggle("fit-all-rows", nRows <= 4);
  const manyCols = nCols > 4;

  let html = `<table class="ds-table${manyCols ? " many-cols" : ""}"><thead><tr><th class="ds-row-idx">#</th>`;
  for (const col of tbl.columns) {
    html += `<th>${escapeHtml(col)}</th>`;
  }
  html += `</tr></thead><tbody>`;

  for (let r = 0; r < nRows; r++) {
    const rowLabel = tbl.row_labels && tbl.row_labels[r] ? tbl.row_labels[r] : String(r + 1);
    html += `<tr><td class="ds-row-idx">${escapeHtml(rowLabel)}</td>`;
    const row = tbl.rows[r];
    for (let c = 0; c < nCols; c++) {
      const v = row[c] ?? 0;
      html += `<td><input type="text" inputmode="decimal" class="ds-cell-input" data-r="${r}" data-c="${c}" value="${v}" /></td>`;
    }
    html += `</tr>`;
  }
  html += `</tbody></table>`;
  datasetTableWrap.innerHTML = html;
}

async function applyDatasetTableEdits() {
  const dataNode = findActiveDataNode();
  if (!dataNode || !state.datasetTable) return;
  dataNode.params.custom_table = JSON.parse(JSON.stringify(state.datasetTable));
  renderGraph();
  markGraphChanged();

  if (state.sessionId) {
    try {
      const updated = await api(`/api/session/${state.sessionId}/dataset`, "PUT", state.datasetTable);
      state.sessionData = updated;
      renderVisualization(updated);
    } catch (err) {
      showError(err.message);
    }
  }
}

datasetTableWrap.addEventListener("change", (ev) => {
  const inp = ev.target;
  if (!inp.classList.contains("ds-cell-input") || !state.datasetTable) return;
  const r = Number(inp.dataset.r);
  const c = Number(inp.dataset.c);
  const parsed = Number(inp.value);
  if (Number.isNaN(parsed)) {
    inp.value = state.datasetTable.rows[r][c];
    return;
  }
  state.datasetTable.rows[r][c] = parsed;
  applyDatasetTableEdits();
});

btnDsAddRow.addEventListener("click", () => {
  if (!state.datasetTable) return;
  const nCols = state.datasetTable.columns.length;
  const lastRow = state.datasetTable.rows[state.datasetTable.rows.length - 1];
  const nextRow = lastRow ? [...lastRow] : Array(nCols).fill(0);
  state.datasetTable.rows.push(nextRow);
  if (Array.isArray(state.datasetTable.row_labels)) {
    state.datasetTable.row_labels.push(`P${state.datasetTable.rows.length}`);
  }
  renderDatasetTable();
  applyDatasetTableEdits();
});

btnDsDelRow.addEventListener("click", () => {
  if (!state.datasetTable || state.datasetTable.rows.length <= 1) return;
  state.datasetTable.rows.pop();
  if (Array.isArray(state.datasetTable.row_labels)) {
    state.datasetTable.row_labels.pop();
  }
  renderDatasetTable();
  applyDatasetTableEdits();
});

btnDsReset.addEventListener("click", async () => {
  const dataNode = findActiveDataNode();
  if (!dataNode) return;
  delete dataNode.params.custom_table;
  await refreshDatasetPreview();
  if (state.sessionId) await buildGraph();
  markGraphChanged();
});

// ---------- Build, Train & Visualizations ----------

async function buildGraph() {
  stopPlayback();
  showError(null);
  try {
    setStatus("Compiling...");
    state.graph.name = projectNameInput.value.trim() || state.graph.name || "Untitled Network";
    state.graph.global_seed = getSelectedGlobalSeed();
    const data = await api("/api/session/build", "POST", state.graph);
    state.sessionId = data.session_id;
    state.sessionData = data;
    if (data.dataset_table) {
      state.datasetTable = data.dataset_table;
      renderDatasetTable();
    }
    state.chartViews = {};
    btnStep.disabled = false;
    btnPlay.disabled = false;
    btnReset.disabled = false;
    setStatus(`Ready · ${data.kind.toUpperCase()}`, "ok");
    renderGraph();
    renderVisualization(data);
    if (state.selectedEdgeId) renderInspector();
  } catch (err) {
    showError(err.message);
    setStatus("Build Error", "warn");
  }
}

async function stepOnce() {
  if (!state.sessionId) return;
  try {
    const kind = state.sessionData?.kind;
    let data;
    if (kind === "hopfield") {
      data = await api(`/api/session/${state.sessionId}/hopfield/recall`, "POST", {
        mode: "async",
        steps: 1,
      });
    } else {
      const epochs = kind === "mlp" ? 10 : 1;
      data = await api(`/api/session/${state.sessionId}/train`, "POST", { epochs });
    }
    state.sessionData = data;
    renderGraph();
    renderVisualization(data);
    if (state.selectedEdgeId) renderInspector();
  } catch (err) {
    stopPlayback();
    showError(err.message);
  }
}

async function togglePlay() {
  if (!state.sessionId) return;
  if (state.isPlaying) {
    stopPlayback();
    return;
  }
  state.isPlaying = true;
  btnPlay.textContent = "Pause";
  setStatus("Training...", "running");

  const loop = async () => {
    if (!state.isPlaying) return;
    await stepOnce();
    const m = state.sessionData?.model;
    if (m && m.converged) {
      stopPlayback();
      setStatus(`Stopped · ${m.stop_reason || "Converged"}`, "ok");
      return;
    }
    if (state.isPlaying) {
      state.playTimer = setTimeout(loop, state.sessionData?.kind === "hopfield" ? 180 : 90);
    }
  };
  loop();
}

async function resetSession() {
  stopPlayback();
  if (!state.sessionId) return;
  try {
    const data = await api(`/api/session/${state.sessionId}/reset`, "POST");
    state.sessionData = data;
    state.chartViews = {};
    renderGraph();
    renderVisualization(data);
    if (state.selectedEdgeId) renderInspector();
  } catch (err) {
    showError(err.message);
  }
}

function renderVisualization(data) {
  const m = data.model || {};
  const tagParts = [data.kind.toUpperCase()];
  if (m.num_neurons != null) tagParts.push(`${m.num_neurons}N / ${m.num_synapses}S`);
  if (m.backend) tagParts.push(m.backend);
  vizKindTag.textContent = tagParts.join(" · ");
  if (data.kind === "mlp") renderMlpViz(data);
  else if (data.kind === "kohonen") renderKohonenViz(data);
  else if (data.kind === "hopfield") renderHopfieldViz(data);
}

function setMetrics(items) {
  metricsBar.innerHTML = items
    .map(
      ([label, val]) => `
    <div class="metric-card">
      <div class="metric-label">${escapeHtml(label)}</div>
      <div class="metric-value">${escapeHtml(val)}</div>
    </div>`
    )
    .join("");
}

// ---------- Scroll-Zoomable High-Contrast Line Charts ----------

function formatAxisVal(v, scientific) {
  if (scientific) {
    return v === 0 ? "0.00e+0" : v.toExponential(2);
  }
  return v.toFixed(2);
}

function getChartView(canvasId) {
  if (!state.chartViews[canvasId]) {
    state.chartViews[canvasId] = { zoom: 1.0, centerFrac: 0.5 };
  }
  return state.chartViews[canvasId];
}

function attachChartZoomHandlers(canvas, redrawFn) {
  if (canvas.dataset.zoomBound === "1") return;
  canvas.dataset.zoomBound = "1";
  canvas.title = "Scroll wheel to zoom chart (double-click to reset zoom)";

  canvas.addEventListener(
    "wheel",
    (ev) => {
      if (!state.scrollZoomEnabled) return;
      ev.preventDefault();
      const view = getChartView(canvas.id);
      const rect = canvas.getBoundingClientRect();
      const fx = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
      const factor = ev.deltaY < 0 ? 1.25 : 0.8;
      const nextZoom = Math.max(1.0, Math.min(25.0, view.zoom * factor));

      const curSpan = 1 / view.zoom;
      const nextSpan = 1 / nextZoom;
      const start = Math.max(0, Math.min(1 - curSpan, view.centerFrac - curSpan / 2));
      const dataFrac = start + fx * curSpan;
      const nextStart = Math.max(0, Math.min(1 - nextSpan, dataFrac - fx * nextSpan));
      view.zoom = nextZoom;
      view.centerFrac = nextStart + nextSpan / 2;
      redrawFn();
    },
    { passive: false }
  );

  canvas.addEventListener("dblclick", () => {
    state.chartViews[canvas.id] = { zoom: 1.0, centerFrac: 0.5 };
    redrawFn();
  });
}

function drawLineChart(canvas, values, color = "#38bdf8", scientific = false) {
  if (!canvas) return;
  const tc = getThemeColors();
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.fillStyle = tc.canvasBg;
  ctx.fillRect(0, 0, w, h);

  attachChartZoomHandlers(canvas, () => {
    if (state.sessionData) renderVisualization(state.sessionData);
  });

  if (!values || values.length < 2) {
    ctx.fillStyle = tc.axisText;
    ctx.font = "italic 600 12px Georgia, serif";
    ctx.fillText("Train or step to record curve...", 14, h / 2);
    return;
  }

  const view = getChartView(canvas.id);
  const total = values.length;
  const winLen = Math.max(2, Math.round(total / view.zoom));
  const half = winLen / (2 * total);
  const startFrac = Math.max(0, Math.min(1 - winLen / total, view.centerFrac - half));
  const i0 = Math.max(0, Math.min(total - 2, Math.floor(startFrac * total)));
  const i1 = Math.min(total, Math.max(i0 + 2, i0 + winLen));
  const slice = values.slice(i0, i1);

  const minV = Math.min(...slice);
  const maxV = Math.max(...slice);
  const span = Math.max(1e-12, maxV - minV);
  const leftPad = scientific ? 68 : 48;
  const rightPad = 12;
  const topPad = 14;
  const botPad = 16;
  const plotW = w - leftPad - rightPad;
  const plotH = h - topPad - botPad;

  ctx.font = "700 10px Georgia, serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= 2; i++) {
    const frac = i / 2;
    const y = topPad + plotH * frac;
    const tickVal = maxV - span * frac;

    ctx.strokeStyle = tc.gridLine;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(leftPad, y);
    ctx.lineTo(w - rightPad, y);
    ctx.stroke();

    ctx.fillStyle = tc.axisText;
    ctx.fillText(formatAxisVal(tickVal, scientific), leftPad - 6, y);
  }

  ctx.fillStyle = tc.axisText;
  ctx.font = "700 10px Georgia, serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.fillText(`#${i0 + 1}`, leftPad, h - 2);
  ctx.textAlign = "right";
  const zoomSuffix = view.zoom > 1.02 ? ` (${view.zoom.toFixed(1)}× · dbl-click reset)` : "";
  ctx.fillText(`#${i1}${zoomSuffix}`, w - rightPad, h - 2);

  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";
  ctx.strokeStyle = color;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  slice.forEach((v, i) => {
    const x = leftPad + (plotW * i) / (slice.length - 1);
    const y = topPad + plotH * (1 - (v - minV) / span);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

function renderMlpViz(data) {
  const m = data.model;
  const tc = getThemeColors();
  setMetrics([
    ["Epoch", String(m.epoch)],
    ["MSE Loss", m.loss !== null ? m.loss.toExponential(2) : "—"],
    ["Accuracy", `${(m.accuracy * 100).toFixed(1)}%`],
  ]);

  if (!document.getElementById("mlp-boundary")) {
    vizContent.innerHTML = `
      <div class="viz-card">
        <div class="viz-card-title">
          <span>2D Decision Boundary</span>
          <span class="muted">Click to probe</span>
        </div>
        <canvas id="mlp-boundary" class="viz-canvas" width="340" height="235"></canvas>
      </div>
      <div class="viz-card">
        <div class="viz-card-title">
          <span>Live Weights &amp; Activations</span>
          <span class="muted">${m.layer_sizes.join(" → ")}</span>
        </div>
        <canvas id="mlp-net" class="viz-canvas" width="340" height="165"></canvas>
      </div>
      <div class="viz-card">
        <div class="viz-card-title">
          <span>MSE Loss History</span>
          <span class="muted">Scroll to zoom</span>
        </div>
        <canvas id="mlp-loss" class="viz-canvas" width="340" height="112"></canvas>
      </div>
    `;

    const bCanvas = document.getElementById("mlp-boundary");
    bCanvas.addEventListener("click", async (ev) => {
      if (!state.sessionId || !state.sessionData?.model?.decision_boundary) return;
      const rect = bCanvas.getBoundingClientRect();
      const db = state.sessionData.model.decision_boundary;
      const fx = (ev.clientX - rect.left) / rect.width;
      const fy = 1 - (ev.clientY - rect.top) / rect.height;
      const x = db.x_min + fx * (db.x_max - db.x_min);
      const y = db.y_min + fy * (db.y_max - db.y_min);
      const res = await api(`/api/session/${state.sessionId}/predict`, "POST", { inputs: [x, y] });
      state.sessionData = res.state;
      renderGraph();
      renderMlpViz(res.state);
    });
  }

  const bCanvas = document.getElementById("mlp-boundary");
  const ctx = bCanvas.getContext("2d");
  const W = bCanvas.width;
  const H = bCanvas.height;
  ctx.fillStyle = tc.canvasBg;
  ctx.fillRect(0, 0, W, H);

  const db = m.decision_boundary;
  if (db) {
    const res = db.resolution;
    const cw = W / res;
    const ch = H / res;
    for (let r = 0; r < res; r++) {
      for (let c = 0; c < res; c++) {
        const v = Math.max(0, Math.min(1, db.values[r][c]));
        const R = Math.round(30 * (1 - v) + 16 * v);
        const G = Math.round(64 * (1 - v) + 185 * v);
        const B = Math.round(175 * (1 - v) + 129 * v);
        ctx.fillStyle = `rgba(${R}, ${G}, ${B}, ${tc.isLight ? 0.55 : 0.74})`;
        ctx.fillRect(c * cw, H - (r + 1) * ch, Math.ceil(cw), Math.ceil(ch));
      }
    }

    const ds = data.dataset;
    if (ds) {
      for (let i = 0; i < ds.X.length; i++) {
        const [px, py] = ds.X[i];
        const sx = ((px - db.x_min) / (db.x_max - db.x_min)) * W;
        const sy = H - ((py - db.y_min) / (db.y_max - db.y_min)) * H;
        ctx.beginPath();
        ctx.arc(sx, sy, 3.8, 0, Math.PI * 2);
        ctx.fillStyle = ds.y[i] >= 0.5 ? "#10b981" : "#3b82f6";
        ctx.fill();
        ctx.strokeStyle = tc.pointStroke;
        ctx.lineWidth = 1.3;
        ctx.stroke();
      }
    }
  }

  const nCanvas = document.getElementById("mlp-net");
  const nctx = nCanvas.getContext("2d");
  nctx.fillStyle = tc.canvasBg;
  nctx.fillRect(0, 0, nCanvas.width, nCanvas.height);
  const layers = m.layer_sizes;
  const xStep = nCanvas.width / (layers.length + 1);
  const coords = layers.map((cnt, li) => {
    const shown = Math.min(cnt, 10);
    const x = xStep * (li + 1);
    const yStep = nCanvas.height / (shown + 1);
    return Array.from({ length: shown }, (_, ni) => ({ x, y: yStep * (ni + 1) }));
  });

  for (let li = 0; li < m.weights.length; li++) {
    const wMat = m.weights[li];
    for (let i = 0; i < coords[li].length; i++) {
      for (let j = 0; j < coords[li + 1].length; j++) {
        const wv = wMat[i]?.[j] ?? 0;
        const ws = weightVisualStyle(wv);
        nctx.strokeStyle = ws.rgba;
        nctx.lineWidth = ws.width;
        nctx.beginPath();
        nctx.moveTo(coords[li][i].x, coords[li][i].y);
        nctx.lineTo(coords[li + 1][j].x, coords[li + 1][j].y);
        nctx.stroke();
      }
    }
  }

  for (let li = 0; li < coords.length; li++) {
    const acts = m.neuron_activations[li] || [];
    for (let ni = 0; ni < coords[li].length; ni++) {
      const { x, y } = coords[li][ni];
      const a = acts[ni] ?? 0;
      const norm = Math.max(0, Math.min(1, (a + 1) / 2));
      nctx.beginPath();
      nctx.arc(x, y, 7, 0, Math.PI * 2);
      nctx.fillStyle = `rgb(${Math.round(35 + 55 * norm)}, ${Math.round(70 + 150 * norm)}, ${Math.round(
        130 + 120 * norm
      )})`;
      nctx.fill();
      nctx.strokeStyle = tc.neuronStroke;
      nctx.lineWidth = 1.4;
      nctx.stroke();
    }
  }

  drawLineChart(
    document.getElementById("mlp-loss"),
    m.loss_history,
    tc.isLight ? "#4338ca" : "#818cf8",
    true
  );
}

function renderKohonenViz(data) {
  const m = data.model;
  const tc = getThemeColors();
  const mode = data.meta?.mode || (m.input_dim >= 3 ? "rgb" : "2d");
  setMetrics([
    ["Epoch", String(m.epoch)],
    ["Quant. Err", m.quantization_error !== null ? m.quantization_error.toExponential(2) : "—"],
    ["σ / LR", `${m.sigma.toFixed(2)} / ${m.learning_rate.toFixed(2)}`],
  ]);

  if (!document.getElementById("som-map")) {
    vizContent.innerHTML = `
      <div class="viz-card">
        <div class="viz-card-title">
          <span>${mode === "rgb" ? "Self-Organizing Color Grid" : "2D Topological Weight Mesh"}</span>
          <span class="muted">${m.rows}×${m.cols}</span>
        </div>
        <canvas id="som-map" class="viz-canvas" width="340" height="225"></canvas>
      </div>
      <div class="viz-card">
        <div class="viz-card-title">
          <span>U-Matrix (Neighbor Distances)</span>
          <span class="muted">Bright = boundary</span>
        </div>
        <canvas id="som-umat" class="viz-canvas" width="340" height="158"></canvas>
      </div>
      <div class="viz-card">
        <div class="viz-card-title">
          <span>Quantization Error</span>
          <span class="muted">Scroll to zoom</span>
        </div>
        <canvas id="som-qe" class="viz-canvas" width="340" height="108"></canvas>
      </div>
    `;
  }

  const canvas = document.getElementById("som-map");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.fillStyle = tc.canvasBg;
  ctx.fillRect(0, 0, W, H);

  if (mode === "rgb" && m.input_dim >= 3) {
    const cw = W / m.cols;
    const ch = H / m.rows;
    for (let r = 0; r < m.rows; r++) {
      for (let c = 0; c < m.cols; c++) {
        const [rv, gv, bv] = m.weights[r][c];
        ctx.fillStyle = `rgb(${Math.round(Math.max(0, Math.min(1, rv)) * 255)}, ${Math.round(
          Math.max(0, Math.min(1, gv)) * 255
        )}, ${Math.round(Math.max(0, Math.min(1, bv)) * 255)})`;
        ctx.fillRect(c * cw, r * ch, Math.ceil(cw), Math.ceil(ch));
      }
    }
    if (m.last_bmu) {
      const [br, bc] = m.last_bmu;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2.5;
      ctx.strokeRect(bc * cw + 1, br * ch + 1, cw - 2, ch - 2);
    }
  } else {
    const toScreen = (x, y) => [((x + 1.35) / 2.7) * W, H - (((y ?? 0) + 1.35) / 2.7) * H];
    if (data.dataset?.X) {
      ctx.fillStyle = tc.dataScatter;
      for (const row of data.dataset.X) {
        const [sx, sy] = toScreen(row[0], row[1] ?? 0);
        ctx.beginPath();
        ctx.arc(sx, sy, 2.7, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.strokeStyle = tc.isLight ? "#d97706" : "#f59e0b";
    ctx.lineWidth = 1.6;
    for (let r = 0; r < m.rows; r++) {
      for (let c = 0; c < m.cols; c++) {
        const [x1, y1] = toScreen(m.weights[r][c][0], m.weights[r][c][1] ?? 0);
        if (c + 1 < m.cols) {
          const [x2, y2] = toScreen(m.weights[r][c + 1][0], m.weights[r][c + 1][1] ?? 0);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
        if (r + 1 < m.rows) {
          const [x2, y2] = toScreen(m.weights[r + 1][c][0], m.weights[r + 1][c][1] ?? 0);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
      }
    }
    for (let r = 0; r < m.rows; r++) {
      for (let c = 0; c < m.cols; c++) {
        const [sx, sy] = toScreen(m.weights[r][c][0], m.weights[r][c][1] ?? 0);
        ctx.beginPath();
        ctx.arc(sx, sy, 3.6, 0, Math.PI * 2);
        ctx.fillStyle = tc.isLight ? "#b45309" : "#fde68a";
        ctx.fill();
        ctx.strokeStyle = tc.pointStroke;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
  }

  const uCanvas = document.getElementById("som-umat");
  const uctx = uCanvas.getContext("2d");
  const ucw = uCanvas.width / m.cols;
  const uch = uCanvas.height / m.rows;
  for (let r = 0; r < m.rows; r++) {
    for (let c = 0; c < m.cols; c++) {
      const v = m.u_matrix[r][c];
      const R = Math.round(15 + v * 235);
      const G = Math.round(23 + v * 155);
      const B = Math.round(55 + (1 - v) * 80);
      uctx.fillStyle = `rgb(${R}, ${G}, ${B})`;
      uctx.fillRect(c * ucw, r * uch, Math.ceil(ucw), Math.ceil(uch));
    }
  }

  drawLineChart(
    document.getElementById("som-qe"),
    m.qe_history,
    tc.isLight ? "#b45309" : "#f59e0b",
    true
  );
}

function renderHopfieldViz(data) {
  const m = data.model;
  const tc = getThemeColors();
  setMetrics([
    ["Energy E(s)", m.energy.toFixed(2)],
    ["Match", m.best_match_name ? `${m.best_match_name} (${Math.round(m.best_match_overlap * 100)}%)` : "—"],
    ["Status", m.converged ? "Converged" : `Step ${m.step_count}`],
  ]);

  if (!document.getElementById("hop-weights") || document.getElementById("hop-grid")?.dataset.cols !== String(m.cols)) {
    vizContent.innerHTML = `
      <div class="viz-card">
        <div class="viz-card-title">
          <span>Interactive ${m.rows}×${m.cols} State Grid</span>
          <span class="muted">Click cells to flip</span>
        </div>
        <div id="hop-grid" data-cols="${m.cols}" class="hop-grid" style="grid-template-columns: repeat(${m.cols}, 1fr);"></div>
        <div class="pattern-chips" id="hop-patterns"></div>
        <div class="hop-controls">
          <button id="hop-corrupt" class="btn btn-secondary btn-sm">Corrupt 25%</button>
          <button id="hop-async" class="btn btn-secondary btn-sm">Async Step</button>
          <button id="hop-sync" class="btn btn-secondary btn-sm">Sync Step</button>
          <button id="hop-recall" class="btn btn-accent btn-sm">Recall</button>
        </div>
      </div>
      <div class="viz-card">
        <div class="viz-card-title">
          <span>Hebbian Weight Matrix (W)</span>
          <span class="muted">Symmetric · 0 diag</span>
        </div>
        <canvas id="hop-weights" class="viz-canvas" width="340" height="160"></canvas>
      </div>
      <div class="viz-card">
        <div class="viz-card-title">
          <span>Lyapunov Energy Trajectory</span>
          <span class="muted">Scroll to zoom</span>
        </div>
        <canvas id="hop-energy" class="viz-canvas" width="340" height="105"></canvas>
      </div>
    `;

    document.getElementById("hop-corrupt").addEventListener("click", async () => {
      const updated = await api(`/api/session/${state.sessionId}/hopfield/state`, "POST", { corrupt_noise: 0.25 });
      state.sessionData = updated;
      renderGraph();
      renderHopfieldViz(updated);
    });
    document.getElementById("hop-async").addEventListener("click", async () => {
      const updated = await api(`/api/session/${state.sessionId}/hopfield/recall`, "POST", { mode: "async", steps: 1 });
      state.sessionData = updated;
      renderGraph();
      renderHopfieldViz(updated);
    });
    document.getElementById("hop-sync").addEventListener("click", async () => {
      const updated = await api(`/api/session/${state.sessionId}/hopfield/recall`, "POST", { mode: "sync", steps: 1 });
      state.sessionData = updated;
      renderGraph();
      renderHopfieldViz(updated);
    });
    document.getElementById("hop-recall").addEventListener("click", async () => {
      const updated = await api(`/api/session/${state.sessionId}/hopfield/recall`, "POST", {
        mode: "async",
        until_converged: true,
      });
      state.sessionData = updated;
      renderGraph();
      renderHopfieldViz(updated);
    });
  }

  const gridEl = document.getElementById("hop-grid");
  gridEl.innerHTML = "";
  m.state.forEach((val, idx) => {
    const cell = document.createElement("div");
    cell.className = "hop-cell " + (val > 0 ? "on" : "off") + (idx === m.last_updated_index ? " updated" : "");
    cell.addEventListener("click", async () => {
      const next = [...m.state];
      next[idx] = next[idx] > 0 ? -1 : 1;
      const updated = await api(`/api/session/${state.sessionId}/hopfield/state`, "POST", { state: next });
      state.sessionData = updated;
      renderGraph();
      renderHopfieldViz(updated);
    });
    gridEl.appendChild(cell);
  });

  const chipsEl = document.getElementById("hop-patterns");
  chipsEl.innerHTML = "";
  m.stored_patterns.forEach((p, idx) => {
    const btn = document.createElement("button");
    btn.className = "btn btn-ghost btn-sm";
    btn.textContent = `Load ${p.name}`;
    btn.addEventListener("click", async () => {
      const updated = await api(`/api/session/${state.sessionId}/hopfield/state`, "POST", { pattern_index: idx });
      state.sessionData = updated;
      renderGraph();
      renderHopfieldViz(updated);
    });
    chipsEl.appendChild(btn);
  });

  const wCanvas = document.getElementById("hop-weights");
  const wctx = wCanvas.getContext("2d");
  wctx.fillStyle = tc.canvasBg;
  wctx.fillRect(0, 0, wCanvas.width, wCanvas.height);
  const n = m.n_neurons;
  const cw = wCanvas.width / n;
  const ch = wCanvas.height / n;
  let maxAbs = 0.01;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      maxAbs = Math.max(maxAbs, Math.abs(m.weights[i][j]));
    }
  }
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const v = m.weights[i][j] / maxAbs;
      if (v >= 0) wctx.fillStyle = `rgba(219, 39, 119, ${0.15 + 0.85 * v})`;
      else wctx.fillStyle = `rgba(2, 132, 199, ${0.15 + 0.85 * Math.abs(v)})`;
      wctx.fillRect(j * cw, i * ch, Math.ceil(cw), Math.ceil(ch));
    }
  }

  drawLineChart(
    document.getElementById("hop-energy"),
    m.energy_history,
    tc.isLight ? "#be185d" : "#ec4899",
    false
  );
}

// ---------- Automatic Graph/Config Save, Net Execution State Save & 1-Click OAuth ----------

function currentUiConfig() {
  return {
    theme: state.theme,
    zoom: state.zoom,
    scroll_zoom: state.scrollZoomEnabled,
    left_panel_width: state.leftPanelWidth,
  };
}

function buildConfigPayload() {
  const name = projectNameInput.value.trim() || state.graph.name || "Untitled Network";
  state.graph.name = name;
  state.graph.global_seed = getSelectedGlobalSeed();
  return {
    schema_version: SCHEMA_VERSION,
    saved_at: new Date().toISOString(),
    includes_weights: false,
    name,
    ui_config: currentUiConfig(),
    graph: JSON.parse(JSON.stringify(state.graph)),
    dataset_table: state.datasetTable ? JSON.parse(JSON.stringify(state.datasetTable)) : null,
  };
}

function cacheInLocalStorage(payload, isExecution = false) {
  try {
    if (!isExecution) {
      localStorage.setItem("neuraula_last_draft", JSON.stringify(payload));
    }
    const listRaw = localStorage.getItem("neuraula_local_saves");
    const saves = listRaw ? JSON.parse(listRaw) : {};
    const key = isExecution ? `${payload.name} [Execution State]` : payload.name;
    saves[key] = payload;
    localStorage.setItem("neuraula_local_saves", JSON.stringify(saves));
  } catch (_e) {
    // Ignore browser storage quota limits
  }
}

function markGraphChanged() {
  const payload = buildConfigPayload();
  const stamp = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

  if (!state.auth.signedIn) {
    cacheInLocalStorage(payload, false);
    setDriveStatus(`Auto-Saved · ${stamp}`, "ok");
    return;
  }

  setDriveStatus("Syncing to Drive...", "running");
  if (state.autoSaveTimer) clearTimeout(state.autoSaveTimer);
  state.autoSaveTimer = setTimeout(async () => {
    const latest = buildConfigPayload();
    try {
      const res = await api("/api/projects/autosave", "POST", {
        name: latest.name,
        graph: latest.graph,
        dataset_table: latest.dataset_table,
        ui_config: latest.ui_config,
      });
      const t = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
      setDriveStatus(
        res.saved_to_drive ? `Drive Auto-Saved · ${t}` : "Drive Sync Failed",
        res.saved_to_drive ? "ok" : "warn"
      );
    } catch (_err) {
      setDriveStatus("Drive Sync Failed", "warn");
    }
  }, 320);
}

async function handleSaveNetExecutionState() {
  showError(null);
  const name = projectNameInput.value.trim() || state.graph.name || "Untitled Network";
  state.graph.name = name;

  try {
    btnSaveWeights.disabled = true;
    setDriveStatus(state.auth.signedIn ? "Saving to Drive..." : "Saving Net State...", "running");
    const res = await api("/api/projects/save-execution", "POST", {
      name,
      session_id: state.sessionId,
      graph: state.graph,
      dataset_table: state.datasetTable,
      ui_config: currentUiConfig(),
    });
    state.sessionId = res.session_id;
    if (!state.auth.signedIn && res.exported_payload) {
      cacheInLocalStorage(res.exported_payload, true);
    }
    if (res.state) {
      state.sessionData = res.state;
      btnStep.disabled = false;
      btnPlay.disabled = false;
      btnReset.disabled = false;
      renderGraph();
      renderVisualization(res.state);
    }
    const stamp = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    if (state.auth.signedIn) {
      setDriveStatus(
        res.saved_to_drive ? `Drive Net State Saved · ${stamp}` : "Drive Save Failed",
        res.saved_to_drive ? "ok" : "warn"
      );
    } else {
      setDriveStatus(`Net State Saved · ${stamp}`, "ok");
    }
  } catch (err) {
    setDriveStatus("Save Failed", "warn");
    showError(err.message);
  } finally {
    btnSaveWeights.disabled = false;
  }
}

function updateAuthButtonUI(authInfo) {
  state.auth.signedIn = Boolean(authInfo?.signed_in);
  state.auth.email = authInfo?.email || null;
  if (state.auth.signedIn) {
    btnGoogleAuth.textContent = `Sign Out (${state.auth.email || "Google"})`;
  } else {
    btnGoogleAuth.textContent = "Sign in with Google";
  }
}

async function handleGoogleAuthClick() {
  if (state.auth.signedIn) {
    try {
      const status = await api("/api/auth/google/logout", "POST");
      updateAuthButtonUI(status);
      setDriveStatus("Auto-Saved", "ok");
    } catch (err) {
      showError(err.message);
    }
    return;
  }

  const w = 520;
  const h = 640;
  const left = Math.round(window.screenX + (window.outerWidth - w) / 2);
  const top = Math.round(window.screenY + (window.outerHeight - h) / 2);
  window.open(
    "/api/auth/google/login",
    "neuraula_google_oauth",
    `width=${w},height=${h},left=${left},top=${top},resizable=yes,scrollbars=yes`
  );
}

window.addEventListener("message", async (ev) => {
  if (ev.data && ev.data.type === "neuraula-google-auth-ok") {
    try {
      const status = await api("/api/auth/google/status");
      updateAuthButtonUI(status);
      // Immediately push current state (or full net state if running/run) upon login
      if (state.sessionId) {
        await handleSaveNetExecutionState();
      } else {
        markGraphChanged();
      }
    } catch (_e) {
      // Ignore
    }
  }
});

async function restoreProjectPayload(payload) {
  stopPlayback();
  showError(null);
  if (!payload || !payload.graph) {
    throw new Error("Invalid project file: missing graph definition.");
  }

  state.graph = JSON.parse(JSON.stringify(payload.graph));
  projectNameInput.value = payload.name || state.graph.name || "Restored Network";
  state.graph.name = projectNameInput.value;
  if ("global_seed" in state.graph) {
    syncGlobalSeedDropdown(state.graph.global_seed);
  }

  if (payload.ui_config) {
    if (payload.ui_config.theme) applyTheme(payload.ui_config.theme);
    if (typeof payload.ui_config.left_panel_width === "number") {
      applyLeftPanelWidth(payload.ui_config.left_panel_width, false);
    }
    if (typeof payload.ui_config.scroll_zoom === "boolean") {
      state.scrollZoomEnabled = payload.ui_config.scroll_zoom;
      chkScrollZoom.checked = state.scrollZoomEnabled;
    }
    if (payload.ui_config.zoom) setGraphZoom(payload.ui_config.zoom);
  }

  if (payload.dataset_table) {
    state.datasetTable = payload.dataset_table;
    renderDatasetTable();
  } else {
    await refreshDatasetPreview();
  }

  state.selectedNodeIds.clear();
  if (state.graph.nodes[0]) state.selectedNodeIds.add(state.graph.nodes[0].id);
  vizContent.innerHTML = "";
  renderGraph();
  renderInspector();

  if (payload.includes_weights && payload.model_weights) {
    setStatus("Restoring net state...");
    const restored = await api("/api/session/restore", "POST", {
      graph: state.graph,
      dataset_table: state.datasetTable,
      model_weights: payload.model_weights,
    });
    state.sessionId = restored.session_id;
    state.sessionData = restored;
    if (restored.dataset_table) {
      state.datasetTable = restored.dataset_table;
      renderDatasetTable();
    }
    btnStep.disabled = false;
    btnPlay.disabled = false;
    btnReset.disabled = false;
    setStatus(`Restored Net State · ${restored.kind.toUpperCase()}`, "ok");
    renderGraph();
    renderVisualization(restored);
  } else {
    await buildGraph();
  }
}

async function openSavedProjectsModal() {
  modalTitle.textContent = "Saved Graphs & Network Execution States";
  modalBody.innerHTML = `<p>Loading saved projects...</p>`;
  driveModal.classList.remove("hidden");

  let html = "";
  if (state.auth.signedIn) {
    try {
      const listing = await api("/api/projects");
      if (listing.drive && listing.drive.length > 0) {
        html += `<div class="section-label">Google Drive (${escapeHtml(state.auth.email || "Synced")})</div><div class="drive-file-list">`;
        for (const item of listing.drive) {
          const badge = item.includes_weights ? "Net Execution State (Weights)" : "Auto-Saved Graph & Config";
          html += `
            <div class="drive-file-row">
              <div class="drive-file-meta">
                <div class="drive-file-name">${escapeHtml(item.name)}</div>
                <div class="drive-file-time">${badge} · ${item.saved_at ? new Date(item.saved_at).toLocaleString() : ""}</div>
              </div>
              <button class="btn btn-primary btn-sm" data-proj-load="drive:${escapeHtml(item.id)}">Load</button>
            </div>
          `;
        }
        html += `</div>`;
      }
    } catch (_e) {
      html = `<p class="muted">Could not load Google Drive projects.</p>`;
    }
    if (!html) {
      html = `<p class="muted">No saved projects in Google Drive yet.</p>`;
    }
  } else {
    try {
      const localRaw = localStorage.getItem("neuraula_local_saves");
      const entries = localRaw ? Object.entries(JSON.parse(localRaw)) : [];
      entries.sort((a, b) => String(b[1]?.saved_at || "").localeCompare(String(a[1]?.saved_at || "")));
      if (entries.length > 0) {
        html += `<div class="section-label">Browser Storage</div><div class="drive-file-list">`;
        for (const [k, item] of entries) {
          const badge = item.includes_weights ? "Net Execution State (Weights)" : "Auto-Saved Graph & Config";
          const when = item.saved_at ? ` · ${new Date(item.saved_at).toLocaleString()}` : "";
          html += `
            <div class="drive-file-row">
              <div class="drive-file-meta">
                <div class="drive-file-name">${escapeHtml(item.name || k)}</div>
                <div class="drive-file-time">${badge}${when}</div>
              </div>
              <button class="btn btn-secondary btn-sm" data-browser-load="${escapeHtml(k)}">Load</button>
            </div>
          `;
        }
        html += `</div>`;
      }
    } catch (_e) {
      // Ignore malformed storage
    }
    if (!html) {
      html = `<p class="muted">No saved projects in browser storage yet.</p>`;
    }
  }

  modalBody.innerHTML = html;

  modalBody.querySelectorAll("[data-proj-load]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const [source, id] = btn.dataset.projLoad.split(":", 2);
      try {
        btn.disabled = true;
        btn.textContent = "Loading...";
        const data = await api(`/api/projects/${source}/${encodeURIComponent(id)}`);
        driveModal.classList.add("hidden");
        await restoreProjectPayload(data);
      } catch (err) {
        showError(err.message);
      }
    });
  });

  modalBody.querySelectorAll("[data-browser-load]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const key = btn.dataset.browserLoad;
      const map = JSON.parse(localStorage.getItem("neuraula_local_saves") || "{}");
      if (map[key]) {
        driveModal.classList.add("hidden");
        await restoreProjectPayload(map[key]);
      }
    });
  });
}

// ---------- Initialization ----------

async function loadPreset(presetId) {
  stopPlayback();
  const preset = state.presets.find((p) => p.id === presetId);
  if (!preset) return;
  state.graph = JSON.parse(JSON.stringify(preset.graph));
  projectNameInput.value = state.graph.name || preset.title;
  state.selectedNodeIds = new Set(state.graph.nodes[0] ? [state.graph.nodes[0].id] : []);
  state.selectedEdgeId = null;
  state.sessionData = null;
  vizContent.innerHTML = "";
  renderGraph();
  renderInspector();
  await refreshDatasetPreview();
  await buildGraph();
  markGraphChanged();
}

async function init() {
  applyTheme(state.theme);
  applyLeftPanelWidth(state.leftPanelWidth, false);
  chkScrollZoom.checked = state.scrollZoomEnabled;

  if (leftResizerEl) {
    leftResizerEl.addEventListener("mousedown", (ev) => {
      ev.preventDefault();
      leftResizerEl.classList.add("dragging");
      document.body.style.cursor = "col-resize";
      const onMove = (moveEv) => {
        const rect = workspaceEl.getBoundingClientRect();
        applyLeftPanelWidth(moveEv.clientX - rect.left, false);
      };
      const onUp = () => {
        leftResizerEl.classList.remove("dragging");
        document.body.style.cursor = "";
        window.removeEventListener("mousemove", onMove);
        window.removeEventListener("mouseup", onUp);
        applyLeftPanelWidth(state.leftPanelWidth, true);
        markGraphChanged();
      };
      window.addEventListener("mousemove", onMove);
      window.addEventListener("mouseup", onUp);
    });
  }
  graphStage.style.width = `${STAGE_WIDTH}px`;
  graphStage.style.height = `${STAGE_HEIGHT}px`;
  graphStageSizer.style.width = `${STAGE_WIDTH}px`;
  graphStageSizer.style.height = `${STAGE_HEIGHT}px`;

  try {
    const cfg = await api("/api/config");
    if (cfg.auth) updateAuthButtonUI(cfg.auth);
  } catch (_e) {
    // Non-fatal
  }

  document.querySelectorAll("[data-add-node]").forEach((btn) => {
    btn.addEventListener("click", () => addNodeFromTemplate(btn.dataset.addNode));
  });

  btnTheme.addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark");
    markGraphChanged();
  });

  chkScrollZoom.addEventListener("change", () => {
    state.scrollZoomEnabled = chkScrollZoom.checked;
    localStorage.setItem("neuraula_scroll_zoom", String(state.scrollZoomEnabled));
    markGraphChanged();
  });

  btnZoomIn.addEventListener("click", () => setGraphZoom(state.zoom + 0.15));
  btnZoomOut.addEventListener("click", () => setGraphZoom(state.zoom - 0.15));
  btnZoomReset.addEventListener("click", () => setGraphZoom(1.0));

  graphCanvas.addEventListener(
    "wheel",
    (ev) => {
      if (!state.scrollZoomEnabled) return;
      ev.preventDefault();
      const step = ev.deltaY < 0 ? 1.12 : 1 / 1.12;
      setGraphZoom(state.zoom * step, ev.clientX, ev.clientY);
    },
    { passive: false }
  );

  projectNameInput.addEventListener("input", () => {
    state.graph.name = projectNameInput.value.trim() || "Untitled Network";
    markGraphChanged();
  });

  globalSeedSelect.addEventListener("change", () => {
    state.graph.global_seed = getSelectedGlobalSeed();
    markGraphChanged();
  });

  btnSaveWeights.addEventListener("click", handleSaveNetExecutionState);
  btnOpenFiles.addEventListener("click", openSavedProjectsModal);
  btnGoogleAuth.addEventListener("click", handleGoogleAuthClick);
  btnModalClose.addEventListener("click", () => driveModal.classList.add("hidden"));
  driveModal.addEventListener("click", (ev) => {
    if (ev.target === driveModal) driveModal.classList.add("hidden");
  });

  btnClear.addEventListener("click", () => {
    stopPlayback();
    state.graph = { name: projectNameInput.value.trim() || "Custom Network", nodes: [], edges: [] };
    state.selectedNodeIds.clear();
    state.selectedEdgeId = null;
    state.sessionId = null;
    state.sessionData = null;
    state.datasetTable = null;
    btnStep.disabled = true;
    btnPlay.disabled = true;
    btnReset.disabled = true;
    renderGraph();
    renderInspector();
    renderDatasetTable();
    metricsBar.innerHTML = "";
    vizContent.innerHTML = `<div class="empty-viz">Add ordinary Neurons &amp; Bags plus Algorithmic Elements from the left palette, connect them, and click <strong>Build Graph</strong>.</div>`;
    setStatus("Cleared");
    markGraphChanged();
  });

  btnBuild.addEventListener("click", buildGraph);
  btnStep.addEventListener("click", stepOnce);
  btnPlay.addEventListener("click", togglePlay);
  btnReset.addEventListener("click", resetSession);

  presetSelect.addEventListener("change", () => loadPreset(presetSelect.value));

  function startPanAllNodes(startEv) {
    const startPt = clientToStage(startEv.clientX, startEv.clientY);
    const initialPos = state.graph.nodes.map((n) => ({ node: n, x: n.x, y: n.y }));
    let moved = false;
    document.body.style.cursor = "grabbing";

    const onMove = (moveEv) => {
      const pt = clientToStage(moveEv.clientX, moveEv.clientY);
      const dx = pt.x - startPt.x;
      const dy = pt.y - startPt.y;
      if (Math.abs(dx) > 1 || Math.abs(dy) > 1) moved = true;
      for (const item of initialPos) {
        item.node.x = Math.round(item.x + dx);
        item.node.y = Math.round(item.y + dy);
        const el = nodeLayer.querySelector(`[data-node-id="${item.node.id}"]`);
        if (el) {
          el.style.left = `${item.node.x}px`;
          el.style.top = `${item.node.y}px`;
        }
      }
      renderFloatingCollapseButton();
      renderEdges();
    };

    const onUp = () => {
      document.body.style.cursor = "";
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      if (moved) markGraphChanged();
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }

  graphCanvas.addEventListener("contextmenu", (ev) => {
    ev.preventDefault();
  });

  graphCanvas.addEventListener("mousedown", (ev) => {
    const isBackground =
      ev.target === graphCanvas ||
      ev.target === graphStageSizer ||
      ev.target === graphStage;
    if (!isBackground) return;
    ev.preventDefault();
    if (ev.button === 2) {
      startPanAllNodes(ev);
    } else if (ev.button === 0) {
      startFreehandLasso(ev);
    }
  });

  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Delete" || ev.key === "Backspace") {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
      if (state.selectedNodeIds.size > 0) {
        deleteNodes(Array.from(state.selectedNodeIds));
      } else if (state.selectedEdgeId) {
        state.graph.edges = state.graph.edges.filter((e) => e.id !== state.selectedEdgeId);
        state.selectedEdgeId = null;
        renderGraph();
        renderInspector();
        markGraphChanged();
      }
    }
  });

  const res = await api("/api/presets");
  state.presets = res.presets;
  presetSelect.innerHTML = state.presets
    .map((p) => `<option value="${p.id}">${escapeHtml(p.title)}</option>`)
    .join("");

  // Restore last auto-saved state strictly from Google Drive (when signed in) or browser storage (when signed out)
  let restoredLatest = false;
  if (state.auth.signedIn) {
    try {
      const projs = await api("/api/projects");
      const firstDrive = (projs.drive || [])[0];
      if (firstDrive) {
        const data = await api(`/api/projects/drive/${encodeURIComponent(firstDrive.id)}`);
        if (data && data.schema_version === SCHEMA_VERSION && data.graph) {
          await restoreProjectPayload(data);
          setDriveStatus("Drive Auto-Restored", "ok");
          restoredLatest = true;
        }
      }
    } catch (_e) {
      // Fallback to default preset
    }
  } else {
    try {
      const rawDraft = localStorage.getItem("neuraula_last_draft");
      if (rawDraft) {
        const draft = JSON.parse(rawDraft);
        if (draft && draft.schema_version === SCHEMA_VERSION && draft.graph) {
          await restoreProjectPayload(draft);
          setDriveStatus("Auto-Restored", "ok");
          restoredLatest = true;
        }
      }
    } catch (_e) {
      // Fallback to default preset
    }
  }

  if (!restoredLatest && state.presets.length) {
    await loadPreset(state.presets[0].id);
  }
}

init().catch((err) => showError(`Initialization failed: ${err.message}`));
