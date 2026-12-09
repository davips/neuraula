/* NeurAula Visual Node-Graph Studio Frontend */

const STAGE_WIDTH = 1300;
const STAGE_HEIGHT = 780;
const DRIVE_FOLDER_NAME = "NeurAula";

const state = {
  presets: [],
  graph: { name: "MLP XOR", nodes: [], edges: [] },
  selectedNodeIds: new Set(),
  selectedEdgeId: null,
  sessionId: null,
  sessionData: null,
  datasetTable: null, // { columns: [], rows: [[]], has_target: bool, row_labels?: [] }
  isPlaying: false,
  playTimer: null,
  wiring: null, // { mode: "new"|"rewire-target"|"rewire-source", anchorNodeId, edgeId?, hoveredNodeId? }
  draftPathEl: null,
  nodeCounter: 1,
  theme: localStorage.getItem("neuraula_theme") || "dark",
  zoom: 1.0,
  scrollZoomEnabled: localStorage.getItem("neuraula_scroll_zoom") !== "false",
  chartViews: {}, // canvasId -> { zoom: 1, centerFrac: 0.5 }
  drive: {
    clientId: localStorage.getItem("neuraula_google_client_id") || "",
    accessToken: null,
    userEmail: null,
    folderId: null,
    fileIdByName: {}, // filename -> drive fileId
    autoSaveTimer: null,
    isSaving: false,
  },
};

// Palette block templates — ALL neural architectures share type: "neuron"
const PALETTE_TEMPLATES = {
  neuron_single: {
    type: "neuron",
    label: "Neuron",
    params: { units: 1, rule: "perceptron", activation: "tanh" },
  },
  neuron_bag: {
    type: "neuron",
    label: "Neuron Bag",
    params: { units: 6, rule: "perceptron", activation: "tanh" },
  },
  input_bag: {
    type: "neuron",
    label: "Input Bag",
    params: { units: 2, rule: "input", activation: "linear" },
  },
  som_bag: {
    type: "neuron",
    label: "Kohonen Bag",
    params: {
      units: 64,
      rows: 8,
      cols: 8,
      rule: "competitive",
      activation: "distance",
      learning_rate: 0.5,
      neighborhood: "gaussian",
    },
  },
  hopfield_bag: {
    type: "neuron",
    label: "Hopfield Bag",
    selfLoop: true,
    params: {
      units: 25,
      rows: 5,
      cols: 5,
      rule: "hopfield",
      activation: "sign",
      initial_noise: 0.24,
      seed: 42,
    },
  },
  dataset: {
    type: "dataset",
    label: "Dataset",
    params: { dataset: "xor", n_samples: 120, noise: 0.08, seed: 42 },
  },
  pattern_bank: {
    type: "pattern_bank",
    label: "Pattern Bank",
    params: { patterns: ["T", "X", "O"] },
  },
  visualizer: {
    type: "visualizer",
    label: "Visualizer",
    params: {},
  },
};

const NODE_IO = {
  dataset: { hasIn: false, hasOut: true, label: "Dataset" },
  pattern_bank: { hasIn: false, hasOut: true, label: "Pattern Bank" },
  neuron: { hasIn: true, hasOut: true, label: "Neuron" },
  input_layer: { hasIn: true, hasOut: true, label: "Input" },
  dense_layer: { hasIn: true, hasOut: true, label: "Bag" },
  output_layer: { hasIn: true, hasOut: true, label: "Output" },
  kohonen_grid: { hasIn: true, hasOut: true, label: "Kohonen Bag" },
  hopfield_memory: { hasIn: true, hasOut: true, label: "Hopfield Bag" },
  visualizer: { hasIn: true, hasOut: false, label: "Visualizer" },
};

// DOM references
const presetSelect = document.getElementById("preset-select");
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
    subText: isLight ? "#1e293b" : "#dbeafe",
    pointStroke: isLight ? "#090d16" : "#050811",
    neuronStroke: isLight ? "#0f172a" : "#f8fafc",
    dataScatter: isLight ? "rgba(15, 23, 42, 0.58)" : "rgba(226, 232, 240, 0.62)",
  };
}

function applyTheme(theme) {
  state.theme = theme === "light" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", state.theme);
  localStorage.setItem("neuraula_theme", state.theme);
  btnTheme.textContent = state.theme === "dark" ? "☀ Light" : "🌙 Dark";
  renderEdges();
  if (state.sessionData) {
    renderVisualization(state.sessionData);
  }
}

// ---------- Utility & API ----------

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
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

// ---------- Universal Neuron / Bag Helpers ----------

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

function getNodeRule(node) {
  if (node.type === "kohonen_grid") return "competitive";
  if (node.type === "hopfield_memory") return "hopfield";
  if (node.type === "input_layer") return node.params?.rule || "input";
  return node.params?.rule || "perceptron";
}

function getNodeUnits(node) {
  if (node.params?.units != null) return Math.max(1, Number(node.params.units) || 1);
  if (node.type === "kohonen_grid") return (node.params?.rows || 8) * (node.params?.cols || 8);
  if (node.type === "hopfield_memory") return (node.params?.rows || 5) * (node.params?.cols || 5);
  if (node.type === "dense_layer") return 6;
  if (node.type === "input_layer") return 2;
  return 1;
}

function getPrimarySelectedNode() {
  if (state.selectedNodeIds.size === 0) return null;
  const firstId = Array.from(state.selectedNodeIds)[0];
  return state.graph.nodes.find((n) => n.id === firstId) || null;
}

// ---------- Coordinate & Zoom Management ----------

function clientToStage(clientX, clientY) {
  const rect = graphCanvas.getBoundingClientRect();
  const sx = (clientX - rect.left + graphCanvas.scrollLeft) / state.zoom;
  const sy = (clientY - rect.top + graphCanvas.scrollTop) / state.zoom;
  return { x: sx, y: sy };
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

function getLayerIndexInMlp(nodeId) {
  if (state.sessionData?.kind !== "mlp") return -1;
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
        depth[e.target] = Math.max(depth[e.target] || 0, (depth[cur] || 0) + 1);
        q.push(e.target);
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
    const acts = idx >= 0 && m.neuron_activations ? m.neuron_activations[idx] || [] : [];
    return acts.length ? acts.reduce((a, b) => a + b, 0) / acts.length : null;
  }
  if (kind === "hopfield" && getNodeRule(node) === "hopfield" && Array.isArray(m.state)) {
    return m.state.reduce((a, b) => a + b, 0) / Math.max(1, m.state.length);
  }
  return null;
}

function renderGraph() {
  nodeLayer.innerHTML = "";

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
      const isBag = count > 1;
      const rule = getNodeRule(node);
      el.className = `graph-node node-circle ${isBag ? "node-bag" : "node-single"} rule-${rule}${
        isSelected ? " selected" : ""
      }`;

      const actVal = getNodeActivityMean(node);
      const coreStyle = actVal != null ? activationStyle(actVal) : "";
      let subBadge = node.params?.activation || "tanh";
      if (rule === "input") subBadge = "in";
      else if (rule === "competitive") {
        const r = node.params?.rows;
        const c = node.params?.cols;
        subBadge = r && c && r * c === count ? `${r}×${c}` : "SOM";
      } else if (rule === "hopfield") {
        subBadge = "hop";
      }

      const innerHtml = isBag
        ? `<div class="circle-count">${count}</div><div class="circle-act">${subBadge}</div>`
        : `<div class="circle-core" style="${coreStyle}"></div>`;

      el.innerHTML = `
        <button class="soma-delete" title="Delete block">&times;</button>
        <div class="circle-top-caption">${escapeHtml(node.label || io.label)}</div>
        ${innerHtml}
        <div class="circle-bottom-controls">
          <span class="circle-bottom-caption">${escapeHtml(subBadge)}</span>
          <div class="layer-stepper">
            <button class="mini-btn" data-step-units="-1" title="Decrease neurons">−</button>
            <button class="mini-btn" data-step-units="1" title="Increase neurons">+</button>
          </div>
        </div>
      `;
    } else {
      el.className = "graph-node node-card" + (isSelected ? " selected" : "");
      const p = node.params || {};
      let body = "Live plots &amp; metrics";
      if (node.type === "dataset") {
        const rCount = p.custom_table?.rows?.length ?? state.datasetTable?.rows?.length ?? p.n_samples ?? 120;
        const cCount = p.custom_table?.columns?.length ?? state.datasetTable?.columns?.length ?? "—";
        body = `<strong>${escapeHtml(p.dataset || "custom")}</strong> · ${rCount}×${cCount}`;
      } else if (node.type === "pattern_bank") {
        body = `Patterns: <strong>${escapeHtml((p.patterns || []).join(", ") || "custom")}</strong>`;
      }

      el.innerHTML = `
        <div class="node-header type-${node.type}">
          <span>${escapeHtml(node.label || io.label)}</span>
          <button class="node-delete" title="Delete block">&times;</button>
        </div>
        <div class="node-body">${body}</div>
      `;
    }

    el.style.left = `${node.x}px`;
    el.style.top = `${node.y}px`;
    el.dataset.nodeId = node.id;

    if (io.hasIn) {
      const pIn = document.createElement("div");
      const hasInc = incomingEdges.length > 0;
      pIn.className = "port port-in" + (hasInc ? " occupied" : "");
      pIn.title = hasInc
        ? "Input port — drag to move incoming connection tip to another neuron/bag"
        : "Input port — drop connection here";
      pIn.addEventListener("mousedown", (ev) => {
        ev.stopPropagation();
        ev.preventDefault();
        if (hasInc) {
          // Pick selected incoming edge if any, else the most recent incoming edge
          const chosen =
            incomingEdges.find((e) => e.id === state.selectedEdgeId) ||
            incomingEdges[incomingEdges.length - 1];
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
        ? "Output port — drag to add connection (Shift+drag to move outgoing connection origin)"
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

    const delBtn = el.querySelector(".node-delete, .soma-delete");
    if (delBtn) {
      delBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        deleteNodes([node.id]);
      });
    }

    el.querySelectorAll("[data-step-units]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const delta = Number(btn.dataset.stepUnits);
        const cur = getNodeUnits(node);
        const next = Math.max(1, Math.min(256, cur + delta));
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
      if (
        ev.target.classList.contains("port") ||
        ev.target.classList.contains("node-delete") ||
        ev.target.classList.contains("soma-delete") ||
        ev.target.classList.contains("mini-btn")
      ) {
        return;
      }
      ev.stopPropagation();
      if (ev.shiftKey) {
        if (state.selectedNodeIds.has(node.id)) {
          state.selectedNodeIds.delete(node.id);
        } else {
          state.selectedNodeIds.add(node.id);
        }
        updateSelectionHighlights();
        renderInspector();
      } else if (!state.selectedNodeIds.has(node.id)) {
        selectNodes([node.id]);
      }
      startDragSelectedNodes(node, ev);
    });

    nodeLayer.appendChild(el);
  }

  updateSelectionTag();
  renderEdges();
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function getNodeBounds(nodeId) {
  const node = state.graph.nodes.find((n) => n.id === nodeId);
  if (!node) return { x: 0, y: 0, w: 40, h: 40 };
  const el = nodeLayer.querySelector(`[data-node-id="${nodeId}"]`);
  const isNeural = isNeuralType(node.type);
  const w = el ? el.offsetWidth : isNeural ? 40 : 132;
  const h = el ? el.offsetHeight : isNeural ? (getNodeUnits(node) > 1 ? 120 : 40) : 58;
  return { x: node.x, y: node.y, w, h };
}

function getPortPosition(nodeId, kind) {
  const b = getNodeBounds(nodeId);
  return {
    x: kind === "out" ? b.x + b.w : b.x,
    y: b.y + b.h / 2,
  };
}

function getNeuronAnchors(nodeId, side) {
  const node = state.graph.nodes.find((n) => n.id === nodeId);
  if (!node) return [getPortPosition(nodeId, side)];
  const b = getNodeBounds(nodeId);
  const count = getNodeUnits(node);
  if (isNeuralType(node.type) && count > 1) {
    const x = side === "out" ? b.x + b.w : b.x;
    const capPad = 20;
    const yStart = b.y + capPad;
    const yEnd = b.y + b.h - capPad;
    const strands = Math.min(count, 7);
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
  const dx = Math.max(46, Math.abs(x2 - x1) * 0.52);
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
    if (state.wiring && state.wiring.edgeId === edge.id) {
      // Hide the edge currently being dragged/rewired so the user sees the live draft clearly
      continue;
    }

    const srcNode = state.graph.nodes.find((n) => n.id === edge.source);
    const dstNode = state.graph.nodes.find((n) => n.id === edge.target);
    if (!srcNode || !dstNode) continue;

    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.setAttribute("class", "edge-group" + (edge.id === state.selectedEdgeId ? " edge-selected" : ""));

    // Self-recurrent loop (e.g., Hopfield recurrent neurons/bag)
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
      strand.setAttribute("stroke-opacity", "0.9");
      strand.setAttribute("stroke-width", "2.2");
      strand.setAttribute("marker-end", "url(#arrow)");
      g.appendChild(strand);

      const midX = b.x + b.w / 2;
      const midY = b.y - 31;
      const badge = document.createElementNS("http://www.w3.org/2000/svg", "g");
      badge.setAttribute("class", "edge-badge");
      badge.innerHTML = `
        <title>Recurrent lateral synapses (click to remove loop)</title>
        <rect class="edge-badge-bg" x="${midX - 24}" y="${midY - 9}" width="48" height="18" rx="9" />
        <text class="edge-badge-text" x="${midX}" y="${midY}">↻ Rec</text>
      `;
      badge.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.graph.edges = state.graph.edges.filter((e) => e.id !== edge.id);
        renderEdges();
        markGraphChanged();
      });
      g.appendChild(badge);
      edgeLayer.appendChild(g);
      continue;
    }

    const srcIsComp = isNeuralType(srcNode.type);
    const dstIsComp = isNeuralType(dstNode.type);

    const p1Center = getPortPosition(edge.source, "out");
    const p2Center = getPortPosition(edge.target, "in");
    const midX = (p1Center.x + p2Center.x) / 2;
    const midY = (p1Center.y + p2Center.y) / 2;

    const addRewireHandles = () => {
      const dx = p2Center.x - p1Center.x;
      const dy = p2Center.y - p1Center.y;
      const len = Math.hypot(dx, dy) || 1;
      const off = Math.min(20, Math.max(12, len * 0.18));
      const sx = p1Center.x + (dx / len) * off;
      const sy = p1Center.y + (dy / len) * off;
      const tx = p2Center.x - (dx / len) * off;
      const ty = p2Center.y - (dy / len) * off;

      const makeHandle = (hx, hy, mode, anchorNodeId, title) => {
        const hg = document.createElementNS("http://www.w3.org/2000/svg", "g");
        hg.setAttribute("class", "edge-handle-group");
        hg.innerHTML = `
          <title>${title}</title>
          <circle class="edge-handle-hit" cx="${hx}" cy="${hy}" r="18" />
          <circle class="edge-handle-vis" cx="${hx}" cy="${hy}" r="5" />
        `;
        hg.addEventListener("mousedown", (ev) => {
          ev.stopPropagation();
          ev.preventDefault();
          startWiring({ mode, anchorNodeId, edgeId: edge.id });
        });
        g.appendChild(hg);
      };

      makeHandle(
        sx,
        sy,
        "rewire-source",
        edge.target,
        "Connection origin handle — drag to move source to another block"
      );
      makeHandle(
        tx,
        ty,
        "rewire-target",
        edge.source,
        "Connection tip handle — drag to move destination to another neuron/bag"
      );
    };

    if (srcIsComp && dstIsComp) {
      const srcAnchors = getNeuronAnchors(edge.source, "out");
      const dstAnchors = getNeuronAnchors(edge.target, "in");
      const mTotal = getNodeUnits(srcNode);
      const nTotal = getNodeUnits(dstNode);
      const isFanIn = mTotal > 1 && nTotal === 1;
      const isFanOut = mTotal === 1 && nTotal > 1;
      const dstRule = getNodeRule(dstNode);
      const srcLayerIdx = getLayerIndexInMlp(srcNode.id);
      const wMat =
        mlpWeights && srcLayerIdx >= 0 && mlpWeights[srcLayerIdx] ? mlpWeights[srcLayerIdx] : null;
      const flatSom =
        somWeights && dstRule === "competitive" ? somWeights.flat() : null;

      if (mTotal * nTotal > 1) {
        const env = document.createElementNS("http://www.w3.org/2000/svg", "path");
        env.setAttribute("d", bezierPath(p1Center.x, p1Center.y, p2Center.x, p2Center.y));
        env.setAttribute("class", "edge-envelope");
        g.appendChild(env);
      }

      const denseBus = srcAnchors.length * dstAnchors.length > 36;
      const sList = denseBus ? srcAnchors.filter((_, i) => i % 2 === 0) : srcAnchors;
      const dList = denseBus ? dstAnchors.filter((_, j) => j % 2 === 0) : dstAnchors;

      sList.forEach((a1, si) => {
        dList.forEach((a2, di) => {
          const strand = document.createElementNS("http://www.w3.org/2000/svg", "path");
          strand.setAttribute("d", bezierPath(a1.x, a1.y, a2.x, a2.y));
          strand.setAttribute("class", "edge-strand");

          let color =
            dstRule === "competitive"
              ? "#f59e0b"
              : dstRule === "hopfield"
                ? "#ec4899"
                : isFanIn
                  ? "#0284c7"
                  : isFanOut
                    ? "#7c3aed"
                    : "#6366f1";
          if (state.theme === "dark" && dstRule === "perceptron") {
            color = isFanIn ? "#38bdf8" : isFanOut ? "#a78bfa" : "#818cf8";
          }
          let opacity = denseBus ? 0.42 : isFanIn || isFanOut ? 0.82 : 0.55;
          let width = isFanIn || isFanOut ? 1.9 : 1.4;

          if (wMat && wMat[si] && wMat[si][di] != null) {
            const wv = wMat[si][di];
            const mag = Math.min(1, Math.abs(wv) / 2.5);
            color = wv >= 0 ? "#10b981" : "#f43f5e";
            opacity = 0.35 + 0.65 * mag;
            width = 1.1 + 2.2 * mag;
          } else if (flatSom && flatSom[di] && flatSom[di][si] != null) {
            const wv = flatSom[di][si];
            const mag = Math.min(1, Math.abs(wv));
            opacity = 0.35 + 0.55 * mag;
            width = 1.1 + 1.6 * mag;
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

      addRewireHandles();

      const labelText =
        mTotal * nTotal > 1
          ? isFanIn
            ? `FC · ${mTotal}→1`
            : isFanOut
              ? `FC · 1→${nTotal}`
              : `FC · ${mTotal}×${nTotal}`
          : "×";
      const bw = mTotal * nTotal > 1 ? labelText.length * 6.5 + 14 : 20;
      const badge = document.createElementNS("http://www.w3.org/2000/svg", "g");
      badge.setAttribute("class", "edge-badge");
      badge.innerHTML = `
        <title>Click to delete connection</title>
        <rect class="edge-badge-bg" x="${midX - bw / 2}" y="${midY - 9}" width="${bw}" height="18" rx="9" />
        <text class="edge-badge-text" x="${midX}" y="${midY}">${labelText}</text>
      `;
      badge.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.graph.edges = state.graph.edges.filter((e) => e.id !== edge.id);
        if (state.selectedEdgeId === edge.id) state.selectedEdgeId = null;
        renderGraph();
        markGraphChanged();
      });
      g.appendChild(badge);
    } else {
      const strand = document.createElementNS("http://www.w3.org/2000/svg", "path");
      strand.setAttribute("d", bezierPath(p1Center.x, p1Center.y, p2Center.x, p2Center.y));
      strand.setAttribute("class", "edge-strand");
      strand.setAttribute("stroke", state.theme === "light" ? "#0d9488" : "#2dd4bf");
      strand.setAttribute("stroke-opacity", "0.9");
      strand.setAttribute("stroke-width", "2.3");
      strand.setAttribute("stroke-dasharray", "6 4");
      strand.setAttribute("marker-end", "url(#arrow)");
      g.appendChild(strand);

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

      addRewireHandles();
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

// Ray-casting point-in-polygon check for arbitrary freehand lasso shapes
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
        if (nodeInsideLasso(n.id, points)) {
          nextSet.add(n.id);
        }
      }
      state.selectedNodeIds = nextSet;
      updateSelectionHighlights();
    }
  }

  function onUp() {
    window.removeEventListener("mousemove", onMove);
    window.removeEventListener("mouseup", onUp);
    if (polyEl.parentNode) polyEl.parentNode.removeChild(polyEl);

    if (points.length < 3) {
      if (!additive) {
        state.selectedNodeIds.clear();
        state.selectedEdgeId = null;
        updateSelectionHighlights();
        renderEdges();
      }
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

    // Allow self-loop only on Hopfield neurons/bags
    if (node.id === wiringSpec.anchorNodeId && getNodeRule(node) !== "hopfield") {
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
        match && ((side === "in" && p.classList.contains("port-in")) || (side === "out" && p.classList.contains("port-out")));
      p.classList.toggle("port-drop-target", sideMatch);
    });
  });
}

function startWiring(wiringSpec) {
  state.wiring = { ...wiringSpec, hoveredNodeId: null };
  const anchorSide = wiringSpec.mode === "rewire-source" ? "in" : "out";
  const targetSide = wiringSpec.mode === "rewire-source" ? "out" : "in";
  const pAnchor = getPortPosition(wiringSpec.anchorNodeId, anchorSide);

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
  const allowSelf = targetNode && getNodeRule(targetNode) === "hopfield";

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

// ---------- Graph Mutation ----------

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
  if (tpl.selfLoop) {
    state.graph.edges.push({ id: `e_rec_${id}`, source: id, target: id });
  }
  selectNodes([id]);
  renderGraph();
  if (tpl.type === "dataset" || tpl.type === "pattern_bank") {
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
  if (source === target && (!dstNode || getNodeRule(dstNode) !== "hopfield")) return false;
  const exists = state.graph.edges.some((e) => e.source === source && e.target === target);
  if (exists) return false;
  state.graph.edges.push({ id: `e_${source}_${target}_${Date.now().toString(36)}`, source, target });
  return true;
}

// ---------- Node Inspector (Single & Multi-Bag Batch Editing) ----------

function renderInspector() {
  const selectedNodes = state.graph.nodes.filter((n) => state.selectedNodeIds.has(n.id));
  if (selectedNodes.length === 0) {
    if (state.selectedEdgeId) {
      inspectorEl.innerHTML = `
        <p class="muted">Connection selected. Drag either tip handle to rewire, or delete below.</p>
        <button id="btn-del-edge" class="btn btn-danger btn-sm">Delete Connection</button>
      `;
      document.getElementById("btn-del-edge")?.addEventListener("click", () => {
        state.graph.edges = state.graph.edges.filter((e) => e.id !== state.selectedEdgeId);
        state.selectedEdgeId = null;
        renderGraph();
        renderInspector();
        markGraphChanged();
      });
      return;
    }
    inspectorEl.innerHTML = `<p class="muted">Select a block or drag around multiple bags to inspect and edit.</p>`;
    return;
  }

  // Multi-node batch inspector
  if (selectedNodes.length > 1) {
    const neuralSel = selectedNodes.filter((n) => isNeuralType(n.type));
    let html = `<p class="muted"><strong>${selectedNodes.length} blocks</strong> selected via lasso/multi-select.</p>`;
    if (neuralSel.length > 0) {
      const sample = neuralSel[0];
      const curRule = getNodeRule(sample);
      const curUnits = getNodeUnits(sample);
      const curAct = sample.params?.activation || "tanh";
      html += `
        <div class="field-row">
          <div class="field">
            <label>Batch Neurons</label>
            <input type="number" id="batch-units" min="1" max="256" value="${curUnits}" />
          </div>
          <div class="field">
            <label>Batch Dynamics</label>
            <select id="batch-rule">
              <option value="perceptron" ${curRule === "perceptron" ? "selected" : ""}>MLP (Perceptron)</option>
              <option value="input" ${curRule === "input" ? "selected" : ""}>Input</option>
              <option value="competitive" ${curRule === "competitive" ? "selected" : ""}>Kohonen (SOM)</option>
              <option value="hopfield" ${curRule === "hopfield" ? "selected" : ""}>Hopfield (Recurrent)</option>
            </select>
          </div>
        </div>
        <div class="field">
          <label>Batch Activation</label>
          <select id="batch-act">
            ${["tanh", "sigmoid", "relu", "linear", "sign", "distance"]
              .map((a) => `<option value="${a}" ${curAct === a ? "selected" : ""}>${a}</option>`)
              .join("")}
          </select>
        </div>
      `;
    }
    html += `<button id="btn-batch-delete" class="btn btn-danger btn-sm">Delete Selected (${selectedNodes.length})</button>`;
    inspectorEl.innerHTML = html;

    document.getElementById("batch-units")?.addEventListener("input", (ev) => {
      const u = Math.max(1, Number(ev.target.value) || 1);
      neuralSel.forEach((n) => {
        n.type = "neuron";
        n.params.units = u;
      });
      renderGraph();
      markGraphChanged();
    });
    document.getElementById("batch-rule")?.addEventListener("change", (ev) => {
      const r = ev.target.value;
      neuralSel.forEach((n) => {
        n.type = "neuron";
        n.params.rule = r;
      });
      renderGraph();
      markGraphChanged();
    });
    document.getElementById("batch-act")?.addEventListener("change", (ev) => {
      const a = ev.target.value;
      neuralSel.forEach((n) => {
        n.params.activation = a;
      });
      renderGraph();
      markGraphChanged();
    });
    document.getElementById("btn-batch-delete")?.addEventListener("click", () => {
      deleteNodes(selectedNodes.map((n) => n.id));
    });
    return;
  }

  // Single-node inspector
  const node = selectedNodes[0];
  const p = node.params;
  let fieldsHtml = `
    <div class="field">
      <label>Block Label</label>
      <input type="text" id="inp-label" value="${escapeHtml(node.label || "")}" />
    </div>
  `;

  if (node.type === "dataset") {
    const opts = [
      ["xor_table", "MLP: XOR Truth Table (4×3)"],
      ["xor", "MLP: XOR Clusters (2D)"],
      ["circles", "MLP: Concentric Circles (2D)"],
      ["moons", "MLP: Two Moons (2D)"],
      ["linear", "MLP: Linear Blobs (2D)"],
      ["spiral", "MLP: Two-Arm Spiral (2D)"],
      ["rgb_colors", "Kohonen: RGB Colors (3D)"],
      ["blobs_2d", "Kohonen: 4 Clusters (2D)"],
      ["ring_2d", "Kohonen: Ring (2D)"],
      ["square_2d", "Kohonen: Uniform Square (2D)"],
    ];
    fieldsHtml += `
      <div class="field">
        <label>Generator Preset</label>
        <select id="inp-dataset">
          ${opts.map(([v, t]) => `<option value="${v}" ${p.dataset === v ? "selected" : ""}>${t}</option>`).join("")}
        </select>
      </div>
      <div class="field-row">
        <div class="field">
          <label>Samples</label>
          <input type="number" id="inp-samples" min="2" max="500" value="${p.n_samples ?? 120}" />
        </div>
        <div class="field">
          <label>Noise</label>
          <input type="number" id="inp-noise" min="0" max="0.5" step="0.02" value="${p.noise ?? 0.08}" />
        </div>
      </div>
    `;
  } else if (node.type === "pattern_bank") {
    const catalog = ["T", "X", "O", "H", "+", "L"];
    const selected = new Set(p.patterns || ["T", "X", "O"]);
    fieldsHtml += `
      <div class="field">
        <label>Stored 5×5 Patterns</label>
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
  } else if (isNeuralType(node.type)) {
    const units = getNodeUnits(node);
    const rule = getNodeRule(node);
    const act = p.activation || (rule === "hopfield" ? "sign" : rule === "competitive" ? "distance" : "tanh");
    fieldsHtml += `
      <div class="field-row">
        <div class="field">
          <label>Neurons (1 = ○)</label>
          <input type="number" id="inp-units" min="1" max="256" value="${units}" />
        </div>
        <div class="field">
          <label>Dynamics / Rule</label>
          <select id="inp-rule">
            <option value="perceptron" ${rule === "perceptron" ? "selected" : ""}>MLP (Perceptron)</option>
            <option value="input" ${rule === "input" ? "selected" : ""}>Input Pass-Through</option>
            <option value="competitive" ${rule === "competitive" ? "selected" : ""}>Kohonen (SOM)</option>
            <option value="hopfield" ${rule === "hopfield" ? "selected" : ""}>Hopfield (Recurrent)</option>
          </select>
        </div>
      </div>
    `;

    if (rule === "perceptron" || rule === "input") {
      fieldsHtml += `
        <div class="field">
          <label>Activation</label>
          <select id="inp-act">
            ${["tanh", "sigmoid", "relu", "linear"]
              .map((a) => `<option value="${a}" ${act === a ? "selected" : ""}>${a}</option>`)
              .join("")}
          </select>
        </div>
        <div class="field-row">
          <div class="field">
            <label>Learning Rate</label>
            <input type="number" id="inp-lr" min="0.005" max="2" step="0.05" value="${p.learning_rate ?? 0.4}" />
          </div>
          <div class="field">
            <label>Momentum</label>
            <input type="number" id="inp-mom" min="0" max="0.95" step="0.05" value="${p.momentum ?? 0.5}" />
          </div>
        </div>
      `;
    } else if (rule === "competitive") {
      fieldsHtml += `
        <div class="field-row">
          <div class="field">
            <label>Lattice Rows</label>
            <input type="number" id="inp-rows" min="1" max="24" value="${p.rows ?? Math.round(Math.sqrt(units))}" />
          </div>
          <div class="field">
            <label>Lattice Cols</label>
            <input type="number" id="inp-cols" min="1" max="24" value="${p.cols ?? Math.round(units / Math.max(1, Math.round(Math.sqrt(units))))}" />
          </div>
        </div>
        <div class="field-row">
          <div class="field">
            <label>Learning Rate</label>
            <input type="number" id="inp-lr" min="0.05" max="1.0" step="0.05" value="${p.learning_rate ?? 0.5}" />
          </div>
          <div class="field">
            <label>Neighborhood</label>
            <select id="inp-neigh">
              <option value="gaussian" ${p.neighborhood !== "bubble" ? "selected" : ""}>gaussian</option>
              <option value="bubble" ${p.neighborhood === "bubble" ? "selected" : ""}>bubble</option>
            </select>
          </div>
        </div>
      `;
    } else if (rule === "hopfield") {
      fieldsHtml += `
        <div class="field">
          <label>Initial Corruption Noise (0–0.6)</label>
          <input type="number" id="inp-noise" min="0" max="0.6" step="0.04" value="${p.initial_noise ?? 0.24}" />
        </div>
      `;
    }
  }

  inspectorEl.innerHTML = fieldsHtml;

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
    p.dataset = v;
    if (v === "xor_table") p.n_samples = 4;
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
    if (getNodeRule(node) === "hopfield") {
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
  bind("inp-rule", "change", (v) => {
    node.type = "neuron";
    p.rule = v;
    if (v === "hopfield") {
      p.activation = "sign";
      if (!state.graph.edges.some((e) => e.source === node.id && e.target === node.id)) {
        state.graph.edges.push({ id: `e_rec_${node.id}`, source: node.id, target: node.id });
      }
    } else if (v === "competitive") {
      p.activation = "distance";
    } else if (v === "input") {
      p.activation = "linear";
    } else if (p.activation === "sign" || p.activation === "distance") {
      p.activation = "tanh";
    }
    renderInspector();
  });
  bind("inp-act", "change", (v) => (p.activation = v));
  bind("inp-lr", "input", (v) => (p.learning_rate = Number(v) || 0.1));
  bind("inp-mom", "input", (v) => (p.momentum = Number(v) || 0));
  bind("inp-rows", "change", (v) => {
    const r = Math.max(1, Number(v) || 1);
    const c = Math.max(1, Number(p.cols) || Math.round(getNodeUnits(node) / r) || 1);
    p.rows = r;
    p.cols = c;
    p.units = r * c;
    renderInspector();
  });
  bind("inp-cols", "change", (v) => {
    const c = Math.max(1, Number(v) || 1);
    const r = Math.max(1, Number(p.rows) || Math.round(getNodeUnits(node) / c) || 1);
    p.rows = r;
    p.cols = c;
    p.units = r * c;
    renderInspector();
  });
  bind("inp-neigh", "change", (v) => (p.neighborhood = v));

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
      node_type: dataNode.type,
      params: dataNode.params || {},
    });
    state.datasetTable = res.dataset_table;
    renderDatasetTable();
    renderGraph();
  } catch (err) {
    showError(err.message);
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

  // <= 4 rows shown entirely; > 4 rows capped with vertical scrollbar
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
  if (state.sessionId) {
    await buildGraph();
  }
  markGraphChanged();
});

// ---------- Build, Train & Visualizations ----------

async function buildGraph() {
  stopPlayback();
  showError(null);
  try {
    setStatus("Compiling...");
    state.graph.name = projectNameInput.value.trim() || state.graph.name || "Untitled Network";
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
    if (state.sessionData?.kind === "hopfield" && state.sessionData.model.converged) {
      stopPlayback();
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

      // Keep hovered fraction anchored while zooming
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
    ctx.font = "600 11.5px Inter, sans-serif";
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

  ctx.font = "700 10px ui-monospace, SFMono-Regular, Menlo, monospace";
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

  // X range & zoom indicator
  ctx.fillStyle = tc.axisText;
  ctx.font = "700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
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

// ---------- MLP, Kohonen & Hopfield Visualizations ----------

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
  } else {
    ctx.fillStyle = tc.axisText;
    ctx.font = "600 12px Inter, sans-serif";
    ctx.fillText("2D boundary shown when input has 2 features.", 16, H / 2);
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
        const mag = Math.min(1, Math.abs(wv) / 2.5);
        nctx.strokeStyle =
          wv >= 0
            ? `rgba(16, 185, 129, ${0.22 + 0.75 * mag})`
            : `rgba(244, 63, 94, ${0.22 + 0.75 * mag})`;
        nctx.lineWidth = 0.8 + mag * 2.2;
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

// ---------- Google Drive Optional Login, Auto-Save & Full Weights Save ----------

function sanitizeProjectFileName(rawName, includeWeightsTag = false) {
  const clean = (rawName || "Untitled Network").trim().replace(/[\\/:*?"<>|]+/g, "_") || "Untitled Network";
  return includeWeightsTag ? `${clean} [Full State].neuraula.json` : `${clean}.neuraula.json`;
}

function buildConfigPayload() {
  const name = projectNameInput.value.trim() || state.graph.name || "Untitled Network";
  state.graph.name = name;
  return {
    schema_version: "1.0",
    saved_at: new Date().toISOString(),
    includes_weights: false,
    name,
    ui_config: {
      theme: state.theme,
      zoom: state.zoom,
      scroll_zoom: state.scrollZoomEnabled,
    },
    graph: JSON.parse(JSON.stringify(state.graph)),
    dataset_table: state.datasetTable ? JSON.parse(JSON.stringify(state.datasetTable)) : null,
  };
}

async function buildFullStateWithWeightsPayload() {
  if (!state.sessionId) {
    await buildGraph();
  }
  if (!state.sessionId) {
    throw new Error("Build a valid graph first before exporting trained network weights.");
  }
  const exported = await api(`/api/session/${state.sessionId}/export`);
  const base = buildConfigPayload();
  return {
    ...base,
    includes_weights: true,
    kind: exported.kind,
    model_weights: exported.model_weights,
    dataset_table: exported.dataset_table || base.dataset_table,
  };
}

function saveLocalDraft(payload) {
  try {
    localStorage.setItem("neuraula_last_draft", JSON.stringify(payload));
    const listRaw = localStorage.getItem("neuraula_local_saves");
    const saves = listRaw ? JSON.parse(listRaw) : {};
    const key = payload.includes_weights ? `${payload.name} [Full State]` : payload.name;
    saves[key] = payload;
    localStorage.setItem("neuraula_local_saves", JSON.stringify(saves));
  } catch (_e) {
    // Ignore localStorage quota limits
  }
}

function markGraphChanged() {
  const payload = buildConfigPayload();
  saveLocalDraft(payload);

  if (!state.drive.accessToken) return;

  setDriveStatus("Drive: Pending...", "running");
  if (state.drive.autoSaveTimer) clearTimeout(state.drive.autoSaveTimer);
  state.drive.autoSaveTimer = setTimeout(() => {
    savePayloadToGoogleDrive(buildConfigPayload(), false).catch((err) => {
      setDriveStatus("Drive Sync Error", "warn");
      showError(`Google Drive auto-save failed: ${err.message}`);
    });
  }, 600);
}

async function driveFetch(url, options = {}) {
  if (!state.drive.accessToken) throw new Error("Not signed in to Google Drive.");
  const headers = {
    Authorization: `Bearer ${state.drive.accessToken}`,
    ...(options.headers || {}),
  };
  const res = await fetch(url, { ...options, headers });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Drive API (${res.status}): ${txt.slice(0, 140)}`);
  }
  return res.json();
}

async function ensureDriveFolder() {
  if (state.drive.folderId) return state.drive.folderId;
  const q = encodeURIComponent(
    `name='${DRIVE_FOLDER_NAME}' and mimeType='application/vnd.google-apps.folder' and trashed=false`
  );
  const list = await driveFetch(`https://www.googleapis.com/drive/v3/files?q=${q}&fields=files(id,name)`);
  if (list.files && list.files.length > 0) {
    state.drive.folderId = list.files[0].id;
    return state.drive.folderId;
  }
  const created = await driveFetch("https://www.googleapis.com/drive/v3/files", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: DRIVE_FOLDER_NAME,
      mimeType: "application/vnd.google-apps.folder",
    }),
  });
  state.drive.folderId = created.id;
  return created.id;
}

async function findDriveFileByName(fileName, folderId) {
  if (state.drive.fileIdByName[fileName]) return state.drive.fileIdByName[fileName];
  const escaped = fileName.replace(/'/g, "\\'");
  const q = encodeURIComponent(`name='${escaped}' and '${folderId}' in parents and trashed=false`);
  const res = await driveFetch(`https://www.googleapis.com/drive/v3/files?q=${q}&fields=files(id,name)`);
  if (res.files && res.files.length > 0) {
    state.drive.fileIdByName[fileName] = res.files[0].id;
    return res.files[0].id;
  }
  return null;
}

async function savePayloadToGoogleDrive(payload, includeWeightsTag = false) {
  if (!state.drive.accessToken) return;
  setDriveStatus("Syncing to Drive...", "running");
  const folderId = await ensureDriveFolder();
  const fileName = sanitizeProjectFileName(payload.name, includeWeightsTag);
  const existingId = await findDriveFileByName(fileName, folderId);

  const metadata = existingId
    ? { name: fileName, mimeType: "application/json" }
    : { name: fileName, mimeType: "application/json", parents: [folderId] };

  const boundary = "neuraula_drive_boundary_" + Date.now().toString(36);
  const multipartBody =
    `--${boundary}\r\n` +
    `Content-Type: application/json; charset=UTF-8\r\n\r\n` +
    `${JSON.stringify(metadata)}\r\n` +
    `--${boundary}\r\n` +
    `Content-Type: application/json; charset=UTF-8\r\n\r\n` +
    `${JSON.stringify(payload, null, 2)}\r\n` +
    `--${boundary}--`;

  const uploadUrl = existingId
    ? `https://www.googleapis.com/upload/drive/v3/files/${existingId}?uploadType=multipart&fields=id,name,modifiedTime`
    : `https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,modifiedTime`;

  const saved = await driveFetch(uploadUrl, {
    method: existingId ? "PATCH" : "POST",
    headers: { "Content-Type": `multipart/related; boundary=${boundary}` },
    body: multipartBody,
  });

  state.drive.fileIdByName[fileName] = saved.id;
  const stamp = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  setDriveStatus(
    includeWeightsTag ? `Drive Saved + Weights · ${stamp}` : `Drive Saved · ${stamp}`,
    "ok"
  );
}

function startGoogleLoginFlow() {
  if (state.drive.accessToken) {
    // Sign out
    if (window.google?.accounts?.oauth2) {
      window.google.accounts.oauth2.revoke(state.drive.accessToken, () => {});
    }
    state.drive.accessToken = null;
    state.drive.userEmail = null;
    state.drive.folderId = null;
    state.drive.fileIdByName = {};
    btnGoogleAuth.textContent = "Google Login";
    setDriveStatus("Local Mode");
    return;
  }

  if (!state.drive.clientId) {
    openGoogleSetupModal();
    return;
  }

  if (!window.google?.accounts?.oauth2) {
    showError("Google Identity Services script could not be loaded (check internet access).");
    return;
  }

  const tokenClient = window.google.accounts.oauth2.initTokenClient({
    client_id: state.drive.clientId,
    scope: "https://www.googleapis.com/auth/drive.file https://www.googleapis.com/auth/userinfo.email",
    callback: async (resp) => {
      if (resp.error) {
        showError(`Google Sign-In error: ${resp.error}`);
        return;
      }
      state.drive.accessToken = resp.access_token;
      btnGoogleAuth.textContent = "Sign Out";
      try {
        const infoRes = await fetch("https://www.googleapis.com/oauth2/v3/userinfo", {
          headers: { Authorization: `Bearer ${resp.access_token}` },
        });
        if (infoRes.ok) {
          const profile = await infoRes.json();
          state.drive.userEmail = profile.email || "Google Account";
        }
      } catch (_e) {
        state.drive.userEmail = "Google Drive";
      }

      // Immediately save current state upon login (including weights if a session is active!)
      try {
        if (state.sessionId) {
          const fullPayload = await buildFullStateWithWeightsPayload();
          saveLocalDraft(fullPayload);
          await savePayloadToGoogleDrive(fullPayload, false);
        } else {
          const cfgPayload = buildConfigPayload();
          saveLocalDraft(cfgPayload);
          await savePayloadToGoogleDrive(cfgPayload, false);
        }
      } catch (err) {
        setDriveStatus("Drive Sync Error", "warn");
        showError(`Initial Google Drive save failed: ${err.message}`);
      }
    },
  });

  tokenClient.requestAccessToken({ prompt: "consent" });
}

async function handleSaveFullStateWithWeights() {
  showError(null);
  try {
    btnSaveWeights.disabled = true;
    const payload = await buildFullStateWithWeightsPayload();
    saveLocalDraft(payload);

    if (state.drive.accessToken) {
      await savePayloadToGoogleDrive(payload, true);
    } else {
      // Optional login fallback: save locally AND download the full state JSON file
      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = sanitizeProjectFileName(payload.name, true);
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(a.href);
      setDriveStatus("Saved Full State Locally", "ok");
    }
  } catch (err) {
    showError(err.message);
  } finally {
    btnSaveWeights.disabled = false;
  }
}

async function restoreProjectPayload(payload) {
  stopPlayback();
  showError(null);
  if (!payload || !payload.graph) {
    throw new Error("Invalid project file: missing graph definition.");
  }

  state.graph = JSON.parse(JSON.stringify(payload.graph));
  projectNameInput.value = payload.name || state.graph.name || "Restored Network";
  state.graph.name = projectNameInput.value;

  if (payload.ui_config) {
    if (payload.ui_config.theme) applyTheme(payload.ui_config.theme);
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
    setStatus("Restoring weights...");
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
    setStatus(`Restored + Weights · ${restored.kind.toUpperCase()}`, "ok");
    renderGraph();
    renderVisualization(restored);
  } else {
    await buildGraph();
  }
}

function openGoogleSetupModal() {
  modalTitle.textContent = "Optional Google Drive Sign-In Setup";
  modalBody.innerHTML = `
    <p>Login is optional — NeurAula works offline and saves locally at any time. To sync automatically to your Google Drive, enter a Google OAuth 2.0 Web Client ID (or pass <span class="code-inline">--google-client-id</span> to <span class="code-inline">neuraula serve</span>).</p>
    <p>In Google Cloud Console &rarr; Credentials, add <span class="code-inline">${escapeHtml(window.location.origin)}</span> under <strong>Authorized JavaScript origins</strong> and enable the <strong>Google Drive API</strong>.</p>
    <div class="field">
      <label>Google OAuth Web Client ID</label>
      <input type="text" id="inp-google-cid" placeholder="1234567890-abcdef.apps.googleusercontent.com" value="${escapeHtml(state.drive.clientId)}" />
    </div>
    <div style="display:flex; gap:8px; justify-content:flex-end;">
      <button id="btn-save-cid" class="btn btn-primary">Save &amp; Sign In with Google</button>
    </div>
  `;
  driveModal.classList.remove("hidden");

  document.getElementById("btn-save-cid")?.addEventListener("click", () => {
    const cid = document.getElementById("inp-google-cid").value.trim();
    if (!cid) return;
    state.drive.clientId = cid;
    localStorage.setItem("neuraula_google_client_id", cid);
    driveModal.classList.add("hidden");
    startGoogleLoginFlow();
  });
}

async function openSavedProjectsModal() {
  modalTitle.textContent = "Load Saved Graph / Full Network State";
  modalBody.innerHTML = `<p>Loading saved projects...</p>`;
  driveModal.classList.remove("hidden");

  let html = `
    <div style="display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap;">
      <span>Import a <span class="code-inline">.neuraula.json</span> file from disk:</span>
      <label class="btn btn-secondary btn-sm" style="cursor:pointer;">
        Import File
        <input type="file" id="inp-import-json" accept=".json,application/json" class="hidden" />
      </label>
    </div>
  `;

  if (state.drive.accessToken) {
    try {
      const folderId = await ensureDriveFolder();
      const q = encodeURIComponent(`'${folderId}' in parents and trashed=false`);
      const res = await driveFetch(
        `https://www.googleapis.com/drive/v3/files?q=${q}&orderBy=modifiedTime desc&pageSize=20&fields=files(id,name,modifiedTime)`
      );
      html += `<div class="section-label" style="margin-top:6px;">Google Drive (${escapeHtml(state.drive.userEmail || "Connected")})</div>`;
      if (!res.files || res.files.length === 0) {
        html += `<p class="muted">No files in Google Drive /${DRIVE_FOLDER_NAME} yet.</p>`;
      } else {
        html += `<div class="drive-file-list">`;
        for (const f of res.files) {
          html += `
            <div class="drive-file-row">
              <div class="drive-file-meta">
                <div class="drive-file-name">${escapeHtml(f.name)}</div>
                <div class="drive-file-time">${new Date(f.modifiedTime).toLocaleString()}</div>
              </div>
              <button class="btn btn-primary btn-sm" data-drive-load="${escapeHtml(f.id)}">Load</button>
            </div>
          `;
        }
        html += `</div>`;
      }
    } catch (err) {
      html += `<p class="muted">Could not list Google Drive files: ${escapeHtml(err.message)}</p>`;
    }
  } else {
    html += `
      <div class="drive-file-row">
        <span>Sign in to Google Drive (optional) to browse &amp; auto-sync cloud projects.</span>
        <button id="btn-modal-login" class="btn btn-secondary btn-sm">Google Login</button>
      </div>
    `;
  }

  // Local browser saves
  const localRaw = localStorage.getItem("neuraula_local_saves");
  const localSaves = localRaw ? Object.entries(JSON.parse(localRaw)) : [];
  if (localSaves.length > 0) {
    html += `<div class="section-label" style="margin-top:6px;">Recent Browser Saves</div><div class="drive-file-list">`;
    for (const [k, item] of localSaves.reverse().slice(0, 10)) {
      const tag = item.includes_weights ? "Graph + Config + Weights" : "Graph + Config";
      html += `
        <div class="drive-file-row">
          <div class="drive-file-meta">
            <div class="drive-file-name">${escapeHtml(k)}</div>
            <div class="drive-file-time">${tag} · ${item.saved_at ? new Date(item.saved_at).toLocaleString() : ""}</div>
          </div>
          <button class="btn btn-ghost btn-sm" data-local-load="${escapeHtml(k)}">Load</button>
        </div>
      `;
    }
    html += `</div>`;
  }

  modalBody.innerHTML = html;

  document.getElementById("btn-modal-login")?.addEventListener("click", () => {
    driveModal.classList.add("hidden");
    startGoogleLoginFlow();
  });

  document.getElementById("inp-import-json")?.addEventListener("change", async (ev) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);
      driveModal.classList.add("hidden");
      await restoreProjectPayload(parsed);
    } catch (err) {
      showError(`Failed to load file: ${err.message}`);
    }
  });

  modalBody.querySelectorAll("[data-drive-load]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const fid = btn.dataset.driveLoad;
      try {
        btn.disabled = true;
        btn.textContent = "Loading...";
        const data = await driveFetch(`https://www.googleapis.com/drive/v3/files/${fid}?alt=media`);
        driveModal.classList.add("hidden");
        await restoreProjectPayload(data);
      } catch (err) {
        showError(`Google Drive load failed: ${err.message}`);
      }
    });
  });

  modalBody.querySelectorAll("[data-local-load]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const key = btn.dataset.localLoad;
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
  chkScrollZoom.checked = state.scrollZoomEnabled;
  graphStage.style.width = `${STAGE_WIDTH}px`;
  graphStage.style.height = `${STAGE_HEIGHT}px`;
  graphStageSizer.style.width = `${STAGE_WIDTH}px`;
  graphStageSizer.style.height = `${STAGE_HEIGHT}px`;

  try {
    const cfg = await api("/api/config");
    if (cfg.google_client_id && !state.drive.clientId) {
      state.drive.clientId = cfg.google_client_id;
    }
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

  btnSaveWeights.addEventListener("click", handleSaveFullStateWithWeights);
  btnOpenFiles.addEventListener("click", openSavedProjectsModal);
  btnGoogleAuth.addEventListener("click", startGoogleLoginFlow);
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
    vizContent.innerHTML = `<div class="empty-viz">Add Neurons &amp; Bags from the left palette, connect them, and click <strong>Build Graph</strong>.</div>`;
    setStatus("Cleared");
    markGraphChanged();
  });

  btnBuild.addEventListener("click", buildGraph);
  btnStep.addEventListener("click", stepOnce);
  btnPlay.addEventListener("click", togglePlay);
  btnReset.addEventListener("click", resetSession);

  presetSelect.addEventListener("change", () => loadPreset(presetSelect.value));

  // Dragging on empty canvas launches freehand arbitrary-region lasso selection
  graphCanvas.addEventListener("mousedown", (ev) => {
    if (
      ev.target === graphCanvas ||
      ev.target === graphStageSizer ||
      ev.target === graphStage
    ) {
      ev.preventDefault();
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
  if (state.presets.length) {
    await loadPreset(state.presets[0].id);
  }
}

init().catch((err) => showError(`Initialization failed: ${err.message}`));
