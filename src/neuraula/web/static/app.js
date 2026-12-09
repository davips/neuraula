/* NeurAula Visual Node-Graph Studio Frontend */

const state = {
  presets: [],
  graph: { name: "Untitled", nodes: [], edges: [] },
  selectedNodeId: null,
  selectedEdgeId: null,
  sessionId: null,
  sessionData: null,
  isPlaying: false,
  playTimer: null,
  wiring: null, // { mode: "new"|"rewire-target"|"rewire-source", anchorNodeId, edgeId? }
  draftPathEl: null,
  nodeCounter: 1,
};

const NODE_DEFAULTS = {
  dataset: {
    label: "Dataset",
    hasIn: false,
    hasOut: true,
    params: { dataset: "xor", n_samples: 120, noise: 0.08, seed: 42 },
  },
  pattern_bank: {
    label: "Pattern Bank",
    hasIn: false,
    hasOut: true,
    params: { patterns: ["T", "X", "O"] },
  },
  neuron: {
    label: "Neuron",
    hasIn: true,
    hasOut: true,
    params: { units: 1, activation: "tanh" },
  },
  input_layer: {
    label: "Input",
    hasIn: true,
    hasOut: true,
    params: { units: 2 },
  },
  dense_layer: {
    label: "Bag",
    hasIn: true,
    hasOut: true,
    params: { units: 6, activation: "tanh" },
  },
  output_layer: {
    label: "Output",
    hasIn: true,
    hasOut: true,
    params: { units: 1, activation: "sigmoid", learning_rate: 0.4, momentum: 0.5 },
  },
  kohonen_grid: {
    label: "Kohonen SOM",
    hasIn: true,
    hasOut: true,
    params: { rows: 8, cols: 8, learning_rate: 0.5, neighborhood: "gaussian" },
  },
  hopfield_memory: {
    label: "Hopfield Net",
    hasIn: true,
    hasOut: true,
    params: { rows: 5, cols: 5, initial_noise: 0.24, seed: 42 },
  },
  visualizer: {
    label: "Visualizer",
    hasIn: true,
    hasOut: false,
    params: {},
  },
};

const MAX_SHOWN_NEURONS = 8;

// DOM refs
const presetSelect = document.getElementById("preset-select");
const btnClear = document.getElementById("btn-clear");
const btnBuild = document.getElementById("btn-build");
const btnStep = document.getElementById("btn-step");
const btnPlay = document.getElementById("btn-play");
const btnReset = document.getElementById("btn-reset");
const statusBadge = document.getElementById("status-badge");
const errorBanner = document.getElementById("error-banner");
const graphCanvas = document.getElementById("graph-canvas");
const edgeLayer = document.getElementById("edge-layer");
const nodeLayer = document.getElementById("node-layer");
const inspectorEl = document.getElementById("inspector");
const metricsBar = document.getElementById("metrics-bar");
const vizContent = document.getElementById("viz-content");
const vizKindTag = document.getElementById("viz-kind-tag");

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

function isLayerType(type) {
  return type === "input_layer" || type === "dense_layer" || type === "output_layer";
}

function getLayerUnitCount(node) {
  if (node.type === "input_layer") return node.params?.units ?? 2;
  if (node.type === "output_layer") return node.params?.units ?? 1;
  if (node.type === "dense_layer") return node.params?.units ?? 6;
  if (node.type === "neuron") return node.params?.units ?? 1;
  return 0;
}

// Compute live neuron activation color if session is active
function activationStyle(val) {
  if (val == null || Number.isNaN(val)) return "";
  const norm = Math.max(0, Math.min(1, (val + 1) / 2));
  const r = Math.round(30 + 25 * norm);
  const g = Math.round(70 + 150 * norm);
  const b = Math.round(145 + 100 * norm);
  return `background: rgb(${r}, ${g}, ${b}); box-shadow: 0 0 10px rgba(${r}, ${g}, ${b}, 0.7);`;
}

// ---------- Graph Rendering & Interaction ----------

function renderMiniGrid(node) {
  if (node.type === "kohonen_grid") {
    const m = state.sessionData?.kind === "kohonen" ? state.sessionData.model : null;
    const rows = m ? Math.min(5, m.rows) : 5;
    const cols = m ? Math.min(5, m.cols) : 5;
    let cells = "";
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        let color = `hsl(${(r * 40 + c * 25) % 360}, 65%, 45%)`;
        if (m && m.weights && m.input_dim >= 3) {
          const [rv, gv, bv] = m.weights[r][c];
          color = `rgb(${Math.round(rv * 255)}, ${Math.round(gv * 255)}, ${Math.round(bv * 255)})`;
        } else if (m && m.u_matrix) {
          const u = m.u_matrix[r][c];
          color = `rgb(${Math.round(40 + u * 210)}, ${Math.round(70 + u * 120)}, ${Math.round(140 - u * 70)})`;
        }
        cells += `<div class="mini-cell" style="background:${color}"></div>`;
      }
    }
    return `<div class="mini-lattice" style="grid-template-columns:repeat(${cols},1fr)">${cells}</div>`;
  }

  if (node.type === "hopfield_memory") {
    const m = state.sessionData?.kind === "hopfield" ? state.sessionData.model : null;
    const st = m ? m.state : Array.from({ length: 25 }, (_, i) => (i % 2 === 0 ? 1 : -1));
    const cells = st
      .slice(0, 25)
      .map((v) => `<div class="mini-cell" style="background:${v > 0 ? "#38bdf8" : "#111c33"}"></div>`)
      .join("");
    return `<div class="mini-lattice" style="grid-template-columns:repeat(5,1fr)">${cells}</div>`;
  }
  return "";
}

function getLayerIndexInMlp(nodeId) {
  if (state.sessionData?.kind !== "mlp") return -1;
  // Map layer/neuron nodes by topological order from dataset
  const ds = state.graph.nodes.find((n) => n.type === "dataset");
  if (!ds) return -1;
  const depth = { [ds.id]: 0 };
  const q = [ds.id];
  const seen = new Set();
  while (q.length) {
    const cur = q.shift();
    if (seen.has(cur)) continue;
    seen.add(cur);
    for (const e of state.graph.edges) {
      if (e.source === cur) {
        depth[e.target] = Math.max(depth[e.target] || 0, (depth[cur] || 0) + 1);
        q.push(e.target);
      }
    }
  }
  const comp = state.graph.nodes.filter(
    (n) => (isLayerType(n.type) || n.type === "neuron") && depth[n.id] != null
  );
  const depths = Array.from(new Set(comp.map((n) => depth[n.id]))).sort((a, b) => a - b);
  return depths.indexOf(depth[nodeId]);
}

function renderGraph() {
  nodeLayer.innerHTML = "";

  for (const node of state.graph.nodes) {
    const def = NODE_DEFAULTS[node.type] || { hasIn: true, hasOut: true };
    const el = document.createElement("div");
    const isSelected = node.id === state.selectedNodeId;
    const mlpLayerIdx = getLayerIndexInMlp(node.id);
    const layerActs =
      mlpLayerIdx >= 0 && state.sessionData?.model?.neuron_activations
        ? state.sessionData.model.neuron_activations[mlpLayerIdx] || []
        : [];

    if (node.type === "neuron" || isLayerType(node.type)) {
      const count = getLayerUnitCount(node);
      const isBag = count > 1;
      const roleCls =
        node.type === "input_layer"
          ? "role-input"
          : node.type === "output_layer"
            ? "role-output"
            : "role-hidden";
      el.className = `graph-node node-circle ${isBag ? "node-bag" : "node-single"} ${roleCls}${isSelected ? " selected" : ""}`;

      const actVal = layerActs.length ? layerActs.reduce((a, b) => a + b, 0) / layerActs.length : null;
      const coreStyle = actVal != null ? activationStyle(actVal) : "";
      const actLabel = node.type === "input_layer" ? "in" : node.params?.activation || "tanh";
      const canStep = node.type === "dense_layer" || node.type === "neuron";

      const innerHtml = isBag
        ? `<div class="circle-count">${count}</div><div class="circle-act">${actLabel}</div>`
        : `<div class="circle-core" style="${coreStyle}"></div>`;

      const stepperHtml = canStep
        ? `<div class="layer-stepper">
             <button class="mini-btn" data-step-units="-1" title="Decrease neurons">−</button>
             <button class="mini-btn" data-step-units="1" title="Increase neurons">+</button>
           </div>`
        : "";

      el.innerHTML = `
        <button class="soma-delete" title="Delete">&times;</button>
        <div class="circle-top-caption">${node.label || def.label}</div>
        ${innerHtml}
        <div class="circle-bottom-controls">
          <span class="circle-bottom-caption">${actLabel}</span>
          ${stepperHtml}
        </div>
      `;
    } else if (node.type === "kohonen_grid" || node.type === "hopfield_memory") {
      el.className = "graph-node node-grid" + (isSelected ? " selected" : "");
      const p = node.params || {};
      const sub =
        node.type === "kohonen_grid"
          ? `${p.rows || 8}×${p.cols || 8}`
          : `${(p.rows || 5) * (p.cols || 5)}N`;
      el.innerHTML = `
        <div class="node-header type-${node.type}">
          <span>${node.type === "kohonen_grid" ? "SOM" : "Hopfield"}</span>
          <button class="node-delete" title="Delete node">&times;</button>
        </div>
        <div class="node-body">
          ${renderMiniGrid(node)}
          <div style="text-align:center">${sub}</div>
        </div>
      `;
    } else {
      el.className = "graph-node node-card" + (isSelected ? " selected" : "");
      const p = node.params || {};
      let body = "Live plots &amp; state";
      if (node.type === "dataset") body = `<strong>${p.dataset || "xor"}</strong> · ${p.n_samples || 120} pts`;
      else if (node.type === "pattern_bank")
        body = `Patterns: <strong>${(p.patterns || []).join(", ") || "none"}</strong>`;

      el.innerHTML = `
        <div class="node-header type-${node.type}">
          <span>${node.label || def.label}</span>
          <button class="node-delete" title="Delete node">&times;</button>
        </div>
        <div class="node-body">${body}</div>
      `;
    }

    el.style.left = `${node.x}px`;
    el.style.top = `${node.y}px`;
    el.dataset.nodeId = node.id;

    if (def.hasIn) {
      const pIn = document.createElement("div");
      pIn.className = "port port-in";
      pIn.title = "Input port (drop wire here)";
      pIn.addEventListener("mouseup", (ev) => {
        ev.stopPropagation();
        completeWiringOnNode(node.id, "in");
      });
      el.appendChild(pIn);
    }

    if (def.hasOut) {
      const pOut = document.createElement("div");
      pOut.className = "port port-out";
      pOut.title = "Output port (drag to connect or drop rewired source here)";
      pOut.addEventListener("mousedown", (ev) => {
        ev.stopPropagation();
        startWiring({ mode: "new", anchorNodeId: node.id });
      });
      pOut.addEventListener("mouseup", (ev) => {
        ev.stopPropagation();
        completeWiringOnNode(node.id, "out");
      });
      el.appendChild(pOut);
    }

    // Allow dropping a wire anywhere on a node body for effortless targeting
    el.addEventListener("mouseup", (ev) => {
      if (!state.wiring) return;
      ev.stopPropagation();
      const targetSide = state.wiring.mode === "rewire-source" ? "out" : "in";
      if ((targetSide === "in" && def.hasIn) || (targetSide === "out" && def.hasOut)) {
        completeWiringOnNode(node.id, targetSide);
      } else {
        cancelWiring();
      }
    });

    const delBtn = el.querySelector(".node-delete, .soma-delete");
    if (delBtn) {
      delBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        deleteNode(node.id);
      });
    }

    el.querySelectorAll("[data-step-units]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const delta = Number(btn.dataset.stepUnits);
        const cur = getLayerUnitCount(node);
        node.params.units = Math.max(1, Math.min(32, cur + delta));
        renderGraph();
        renderInspector();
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
      selectNode(node.id);
      startDragNode(node, el, ev);
    });

    nodeLayer.appendChild(el);
  }

  renderEdges();
}

function getPortPosition(nodeId, kind) {
  const node = state.graph.nodes.find((n) => n.id === nodeId);
  if (!node) return { x: 0, y: 0 };
  const el = nodeLayer.querySelector(`[data-node-id="${nodeId}"]`);
  const w = el ? el.offsetWidth : 140;
  const h = el ? el.offsetHeight : 80;
  return {
    x: kind === "out" ? node.x + w : node.x,
    y: node.y + h / 2,
  };
}

// Return evenly distributed anchors along the parallel vertical side of an elongated Bag (or port for 1 Neuron)
function getNeuronAnchors(nodeId, side) {
  const node = state.graph.nodes.find((n) => n.id === nodeId);
  if (!node) return [getPortPosition(nodeId, side)];
  const el = nodeLayer.querySelector(`[data-node-id="${nodeId}"]`);
  if (!el) return [getPortPosition(nodeId, side)];

  const count = getLayerUnitCount(node);
  if ((isLayerType(node.type) || node.type === "neuron") && count > 1) {
    const x = side === "out" ? node.x + el.offsetWidth : node.x;
    const h = el.offsetHeight;
    const capPad = 20; // semicircular top/bottom cap radius = 20px
    const yStart = node.y + capPad;
    const yEnd = node.y + h - capPad;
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
  edgeLayer.innerHTML = "";
  if (defs) edgeLayer.appendChild(defs);

  const mlpWeights = state.sessionData?.kind === "mlp" ? state.sessionData.model.weights : null;

  for (const edge of state.graph.edges) {
    const srcNode = state.graph.nodes.find((n) => n.id === edge.source);
    const dstNode = state.graph.nodes.find((n) => n.id === edge.target);
    if (!srcNode || !dstNode) continue;

    const srcIsComp = isLayerType(srcNode.type) || srcNode.type === "neuron";
    const dstIsComp = isLayerType(dstNode.type) || dstNode.type === "neuron";

    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.setAttribute("class", "edge-group" + (edge.id === state.selectedEdgeId ? " edge-selected" : ""));

    const p1Center = getPortPosition(edge.source, "out");
    const p2Center = getPortPosition(edge.target, "in");
    const midX = (p1Center.x + p2Center.x) / 2;
    const midY = (p1Center.y + p2Center.y) / 2;

    const addRewireHandles = () => {
      // Place source & target grab handles slightly inset along the edge so they don't fight the node ports
      const dx = p2Center.x - p1Center.x;
      const dy = p2Center.y - p1Center.y;
      const len = Math.hypot(dx, dy) || 1;
      const off = Math.min(18, len * 0.22);
      const sx = p1Center.x + (dx / len) * off;
      const sy = p1Center.y + (dy / len) * off;
      const tx = p2Center.x - (dx / len) * off;
      const ty = p2Center.y - (dy / len) * off;

      const makeHandle = (hx, hy, mode, anchorNodeId, title) => {
        const hg = document.createElementNS("http://www.w3.org/2000/svg", "g");
        hg.setAttribute("class", "edge-handle-group");
        hg.innerHTML = `
          <title>${title}</title>
          <circle class="edge-handle-hit" cx="${hx}" cy="${hy}" r="16" />
          <circle class="edge-handle-vis" cx="${hx}" cy="${hy}" r="4.5" />
        `;
        hg.addEventListener("mousedown", (ev) => {
          ev.stopPropagation();
          startWiring({ mode, anchorNodeId, edgeId: edge.id });
        });
        g.appendChild(hg);
      };

      makeHandle(sx, sy, "rewire-source", edge.target, "Drag to move connection source to another neuron/bag");
      makeHandle(tx, ty, "rewire-target", edge.source, "Drag to move connection target to another neuron/bag");
    };

    if (srcIsComp && dstIsComp) {
      const srcAnchors = getNeuronAnchors(edge.source, "out");
      const dstAnchors = getNeuronAnchors(edge.target, "in");
      const mTotal = getLayerUnitCount(srcNode);
      const nTotal = getLayerUnitCount(dstNode);
      const isFanIn = mTotal > 1 && nTotal === 1;
      const isFanOut = mTotal === 1 && nTotal > 1;
      const srcLayerIdx = getLayerIndexInMlp(srcNode.id);
      const wMat = mlpWeights && srcLayerIdx >= 0 && mlpWeights[srcLayerIdx] ? mlpWeights[srcLayerIdx] : null;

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

          let color = isFanIn ? "#38bdf8" : isFanOut ? "#a78bfa" : "#818cf8";
          let opacity = denseBus ? 0.3 : isFanIn || isFanOut ? 0.72 : 0.4;
          let width = isFanIn || isFanOut ? 1.8 : 1.3;

          if (wMat && wMat[si] && wMat[si][di] != null) {
            const wv = wMat[si][di];
            const mag = Math.min(1, Math.abs(wv) / 2.5);
            color = wv >= 0 ? "#34d399" : "#fb7185";
            opacity = 0.28 + 0.7 * mag;
            width = 1.0 + 2.2 * mag;
          }

          strand.setAttribute("stroke", color);
          strand.setAttribute("stroke-opacity", opacity.toFixed(2));
          strand.setAttribute("stroke-width", width.toFixed(2));
          g.appendChild(strand);
        });
      });

      // Wide invisible hit path to select edge (Delete key removes selected edge)
      const hit = document.createElementNS("http://www.w3.org/2000/svg", "path");
      hit.setAttribute("d", bezierPath(p1Center.x, p1Center.y, p2Center.x, p2Center.y));
      hit.setAttribute("class", "edge-hit");
      hit.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.selectedEdgeId = edge.id;
        state.selectedNodeId = null;
        renderGraph();
        renderInspector();
      });
      g.appendChild(hit);

      addRewireHandles();

      // Badge (click to delete connection)
      const labelText =
        mTotal * nTotal > 1
          ? isFanIn
            ? `FC · ${mTotal}→1`
            : isFanOut
              ? `FC · 1→${nTotal}`
              : `FC · ${mTotal}×${nTotal}`
          : "×";
      const bw = mTotal * nTotal > 1 ? labelText.length * 6.2 + 14 : 18;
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
        renderEdges();
      });
      g.appendChild(badge);
    } else {
      const strand = document.createElementNS("http://www.w3.org/2000/svg", "path");
      strand.setAttribute("d", bezierPath(p1Center.x, p1Center.y, p2Center.x, p2Center.y));
      strand.setAttribute("class", "edge-strand");
      strand.setAttribute("stroke", "#2dd4bf");
      strand.setAttribute("stroke-opacity", "0.75");
      strand.setAttribute("stroke-width", "2.2");
      strand.setAttribute("stroke-dasharray", "6 4");
      strand.setAttribute("marker-end", "url(#arrow)");
      g.appendChild(strand);

      const hit = document.createElementNS("http://www.w3.org/2000/svg", "path");
      hit.setAttribute("d", bezierPath(p1Center.x, p1Center.y, p2Center.x, p2Center.y));
      hit.setAttribute("class", "edge-hit");
      hit.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.selectedEdgeId = edge.id;
        state.selectedNodeId = null;
        renderGraph();
        renderInspector();
      });
      g.appendChild(hit);

      addRewireHandles();
    }

    edgeLayer.appendChild(g);
  }
}

function startDragNode(node, el, startEv) {
  const startX = startEv.clientX;
  const startY = startEv.clientY;
  const origX = node.x;
  const origY = node.y;

  function onMove(ev) {
    node.x = Math.max(8, Math.round(origX + (ev.clientX - startX)));
    node.y = Math.max(8, Math.round(origY + (ev.clientY - startY)));
    el.style.left = `${node.x}px`;
    el.style.top = `${node.y}px`;
    renderEdges();
  }

  function onUp() {
    window.removeEventListener("mousemove", onMove);
    window.removeEventListener("mouseup", onUp);
  }

  window.addEventListener("mousemove", onMove);
  window.addEventListener("mouseup", onUp);
}

function startWiring(wiringSpec) {
  state.wiring = wiringSpec;
  const anchorSide = wiringSpec.mode === "rewire-source" ? "in" : "out";
  const pAnchor = getPortPosition(wiringSpec.anchorNodeId, anchorSide);

  const draft = document.createElementNS("http://www.w3.org/2000/svg", "path");
  draft.setAttribute("class", "edge-draft");
  draft.setAttribute("d", bezierPath(pAnchor.x, pAnchor.y, pAnchor.x + 10, pAnchor.y));
  draft.setAttribute("marker-end", "url(#arrow-active)");
  edgeLayer.appendChild(draft);
  state.draftPathEl = draft;

  function onMove(ev) {
    const rect = graphCanvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left + graphCanvas.scrollLeft;
    const my = ev.clientY - rect.top + graphCanvas.scrollTop;
    if (wiringSpec.mode === "rewire-source") {
      draft.setAttribute("d", bezierPath(mx, my, pAnchor.x, pAnchor.y));
    } else {
      draft.setAttribute("d", bezierPath(pAnchor.x, pAnchor.y, mx, my));
    }
  }

  function onUp() {
    window.removeEventListener("mousemove", onMove);
    window.removeEventListener("mouseup", onUp);
    cancelWiring();
  }

  window.addEventListener("mousemove", onMove);
  window.addEventListener("mouseup", onUp);
}

function completeWiringOnNode(nodeId, droppedSide) {
  if (!state.wiring) return;
  const { mode, anchorNodeId, edgeId } = state.wiring;
  if (nodeId === anchorNodeId) {
    cancelWiring();
    return;
  }

  if (mode === "new" && droppedSide === "in") {
    addEdge(anchorNodeId, nodeId);
  } else if (mode === "rewire-target" && droppedSide === "in") {
    const edge = state.graph.edges.find((e) => e.id === edgeId);
    if (edge) {
      const dup = state.graph.edges.some(
        (e) => e.id !== edgeId && e.source === edge.source && e.target === nodeId
      );
      if (!dup) edge.target = nodeId;
    }
    renderEdges();
  } else if (mode === "rewire-source" && droppedSide === "out") {
    const edge = state.graph.edges.find((e) => e.id === edgeId);
    if (edge) {
      const dup = state.graph.edges.some(
        (e) => e.id !== edgeId && e.source === nodeId && e.target === edge.target
      );
      if (!dup) edge.source = nodeId;
    }
    renderEdges();
  }
  cancelWiring();
}

function cancelWiring() {
  state.wiring = null;
  if (state.draftPathEl && state.draftPathEl.parentNode) {
    state.draftPathEl.parentNode.removeChild(state.draftPathEl);
  }
  state.draftPathEl = null;
}

function addNode(type) {
  const def = NODE_DEFAULTS[type];
  const id = `n${Date.now().toString(36)}_${state.nodeCounter++}`;
  const offset = (state.graph.nodes.length % 6) * 32;
  const node = {
    id,
    type,
    label: def.label,
    x: 80 + offset * 2,
    y: 90 + offset,
    params: JSON.parse(JSON.stringify(def.params)),
  };
  state.graph.nodes.push(node);
  state.selectedNodeId = id;
  renderGraph();
  renderInspector();
}

function deleteNode(nodeId) {
  state.graph.nodes = state.graph.nodes.filter((n) => n.id !== nodeId);
  state.graph.edges = state.graph.edges.filter((e) => e.source !== nodeId && e.target !== nodeId);
  if (state.selectedNodeId === nodeId) {
    state.selectedNodeId = null;
  }
  renderGraph();
  renderInspector();
}

function addEdge(source, target) {
  if (source === target) return;
  const exists = state.graph.edges.some((e) => e.source === source && e.target === target);
  if (exists) return;
  state.graph.edges.push({ id: `e_${source}_${target}`, source, target });
  renderEdges();
}

function selectNode(nodeId) {
  state.selectedNodeId = nodeId;
  if (nodeId) state.selectedEdgeId = null;
  document.querySelectorAll(".graph-node").forEach((el) => {
    el.classList.toggle("selected", el.dataset.nodeId === nodeId);
  });
  renderEdges();
  renderInspector();
}

// ---------- Node Inspector ----------

function renderInspector() {
  const node = state.graph.nodes.find((n) => n.id === state.selectedNodeId);
  if (!node) {
    inspectorEl.innerHTML = `<p class="muted">Select a node on the canvas to edit its parameters.</p>`;
    return;
  }

  const p = node.params;
  let fieldsHtml = `
    <div class="field">
      <label>Block Label</label>
      <input type="text" id="inp-label" value="${node.label || ""}" />
    </div>
  `;

  if (node.type === "dataset") {
    const opts = [
      ["xor", "MLP: XOR (2D)"],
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
        <label>Dataset</label>
        <select id="inp-dataset">
          ${opts.map(([v, t]) => `<option value="${v}" ${p.dataset === v ? "selected" : ""}>${t}</option>`).join("")}
        </select>
      </div>
      <div class="field-row">
        <div class="field">
          <label>Samples</label>
          <input type="number" id="inp-samples" min="20" max="500" value="${p.n_samples ?? 120}" />
        </div>
        <div class="field">
          <label>Noise</label>
          <input type="number" id="inp-noise" min="0" max="0.5" step="0.02" value="${p.noise ?? 0.08}" />
        </div>
      </div>
    `;
  } else if (node.type === "neuron") {
    fieldsHtml += `
      <div class="field-row">
        <div class="field">
          <label>Neurons (1 = single)</label>
          <input type="number" id="inp-units" min="1" max="32" value="${p.units ?? 1}" />
        </div>
        <div class="field">
          <label>Activation</label>
          <select id="inp-act">
            ${["tanh", "sigmoid", "relu", "linear"].map((a) => `<option value="${a}" ${p.activation === a ? "selected" : ""}>${a}</option>`).join("")}
          </select>
        </div>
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
  } else if (node.type === "dense_layer") {
    fieldsHtml += `
      <div class="field-row">
        <div class="field">
          <label>Neurons</label>
          <input type="number" id="inp-units" min="1" max="24" value="${p.units ?? 6}" />
        </div>
        <div class="field">
          <label>Activation</label>
          <select id="inp-act">
            ${["tanh", "sigmoid", "relu", "linear"].map((a) => `<option value="${a}" ${p.activation === a ? "selected" : ""}>${a}</option>`).join("")}
          </select>
        </div>
      </div>
    `;
  } else if (node.type === "output_layer") {
    fieldsHtml += `
      <div class="field">
        <label>Activation</label>
        <select id="inp-act">
          ${["sigmoid", "tanh", "linear"].map((a) => `<option value="${a}" ${p.activation === a ? "selected" : ""}>${a}</option>`).join("")}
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
  } else if (node.type === "kohonen_grid") {
    fieldsHtml += `
      <div class="field-row">
        <div class="field">
          <label>Grid Rows</label>
          <input type="number" id="inp-rows" min="3" max="18" value="${p.rows ?? 8}" />
        </div>
        <div class="field">
          <label>Grid Cols</label>
          <input type="number" id="inp-cols" min="3" max="18" value="${p.cols ?? 8}" />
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
            <option value="gaussian" ${p.neighborhood === "gaussian" ? "selected" : ""}>gaussian</option>
            <option value="bubble" ${p.neighborhood === "bubble" ? "selected" : ""}>bubble</option>
          </select>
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
  } else if (node.type === "hopfield_memory") {
    fieldsHtml += `
      <div class="field">
        <label>Initial Corruption Noise (0–0.6)</label>
        <input type="number" id="inp-noise" min="0" max="0.6" step="0.04" value="${p.initial_noise ?? 0.24}" />
      </div>
    `;
  }

  inspectorEl.innerHTML = fieldsHtml;

  const bind = (id, fn) => {
    const el = document.getElementById(id);
    if (el) {
      el.addEventListener("input", () => {
        fn(el.value);
        renderGraph();
      });
    }
  };

  bind("inp-label", (v) => (node.label = v));
  bind("inp-dataset", (v) => (p.dataset = v));
  bind("inp-samples", (v) => (p.n_samples = Number(v) || 120));
  bind("inp-noise", (v) => {
    if (node.type === "hopfield_memory") p.initial_noise = Number(v);
    else p.noise = Number(v);
  });
  bind("inp-units", (v) => (p.units = Math.max(1, Number(v) || 1)));
  bind("inp-act", (v) => (p.activation = v));
  bind("inp-lr", (v) => (p.learning_rate = Number(v) || 0.1));
  bind("inp-mom", (v) => (p.momentum = Number(v) || 0));
  bind("inp-rows", (v) => (p.rows = Math.max(2, Number(v) || 8)));
  bind("inp-cols", (v) => (p.cols = Math.max(2, Number(v) || 8)));
  bind("inp-neigh", (v) => (p.neighborhood = v));

  inspectorEl.querySelectorAll(".pat-chk").forEach((chk) => {
    chk.addEventListener("change", () => {
      const vals = Array.from(inspectorEl.querySelectorAll(".pat-chk:checked")).map((c) => c.value);
      p.patterns = vals.length ? vals : ["T"];
      renderGraph();
    });
  });
}

// ---------- Build, Train & Visualizations ----------

async function buildGraph() {
  stopPlayback();
  showError(null);
  try {
    setStatus("Compiling...");
    const data = await api("/api/session/build", "POST", state.graph);
    state.sessionId = data.session_id;
    state.sessionData = data;
    btnStep.disabled = false;
    btnPlay.disabled = false;
    btnReset.disabled = false;
    setStatus(`Ready · ${data.kind.toUpperCase()}`, "ok");
    renderGraph();
    renderVisualization(data);
  } catch (err) {
    showError(err.message);
    setStatus("Build Error");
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
      <div class="metric-label">${label}</div>
      <div class="metric-value">${val}</div>
    </div>`
    )
    .join("");
}

function formatAxisVal(v, scientific) {
  if (scientific) {
    return v === 0 ? "0.00e+0" : v.toExponential(2);
  }
  return v.toFixed(2);
}

function drawLineChart(canvas, values, color = "#38bdf8", scientific = false) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  if (!values || values.length < 2) {
    ctx.fillStyle = "#64748b";
    ctx.font = "11px Inter, sans-serif";
    ctx.fillText("Train or step to record curve...", 14, h / 2);
    return;
  }

  const minV = Math.min(...values);
  const maxV = Math.max(...values);
  const span = Math.max(1e-12, maxV - minV);
  const leftPad = scientific ? 64 : 44;
  const rightPad = 12;
  const topPad = 12;
  const botPad = 12;
  const plotW = w - leftPad - rightPad;
  const plotH = h - topPad - botPad;

  // Horizontal grid lines + y-axis ticks
  ctx.font = "9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= 2; i++) {
    const frac = i / 2;
    const y = topPad + plotH * frac;
    const tickVal = maxV - span * frac;

    ctx.strokeStyle = "#1a2234";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(leftPad, y);
    ctx.lineTo(w - rightPad, y);
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.fillText(formatAxisVal(tickVal, scientific), leftPad - 6, y);
  }
  ctx.textAlign = "left";
  ctx.textBaseline = "alphabetic";

  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  values.forEach((v, i) => {
    const x = leftPad + (plotW * i) / (values.length - 1);
    const y = topPad + plotH * (1 - (v - minV) / span);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}

// ---------- MLP Visualization ----------

function renderMlpViz(data) {
  const m = data.model;
  setMetrics([
    ["Epoch", m.epoch],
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
        <canvas id="mlp-boundary" class="viz-canvas" width="340" height="240"></canvas>
      </div>
      <div class="viz-card">
        <div class="viz-card-title">
          <span>Live Weights &amp; Activations</span>
          <span class="muted">${m.layer_sizes.join(" → ")}</span>
        </div>
        <canvas id="mlp-net" class="viz-canvas" width="340" height="170"></canvas>
      </div>
      <div class="viz-card">
        <div class="viz-card-title"><span>MSE Loss History</span></div>
        <canvas id="mlp-loss" class="viz-canvas" width="340" height="105"></canvas>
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
  ctx.clearRect(0, 0, W, H);

  const db = m.decision_boundary;
  if (db) {
    const res = db.resolution;
    const cw = W / res;
    const ch = H / res;
    for (let r = 0; r < res; r++) {
      for (let c = 0; c < res; c++) {
        const v = Math.max(0, Math.min(1, db.values[r][c]));
        const R = Math.round(30 * (1 - v) + 16 * v);
        const G = Math.round(58 * (1 - v) + 185 * v);
        const B = Math.round(138 * (1 - v) + 129 * v);
        ctx.fillStyle = `rgba(${R}, ${G}, ${B}, 0.72)`;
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
        ctx.arc(sx, sy, 3.6, 0, Math.PI * 2);
        ctx.fillStyle = ds.y[i] >= 0.5 ? "#34d399" : "#60a5fa";
        ctx.fill();
        ctx.strokeStyle = "#090f1d";
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }
  }

  const nCanvas = document.getElementById("mlp-net");
  const nctx = nCanvas.getContext("2d");
  nctx.clearRect(0, 0, nCanvas.width, nCanvas.height);
  const layers = m.layer_sizes;
  const xStep = nCanvas.width / (layers.length + 1);
  const coords = layers.map((cnt, li) => {
    const x = xStep * (li + 1);
    const yStep = nCanvas.height / (cnt + 1);
    return Array.from({ length: cnt }, (_, ni) => ({ x, y: yStep * (ni + 1) }));
  });

  for (let li = 0; li < m.weights.length; li++) {
    const wMat = m.weights[li];
    for (let i = 0; i < wMat.length; i++) {
      for (let j = 0; j < wMat[i].length; j++) {
        const wv = wMat[i][j];
        const mag = Math.min(1, Math.abs(wv) / 2.5);
        nctx.strokeStyle =
          wv >= 0 ? `rgba(52, 211, 153, ${0.15 + 0.75 * mag})` : `rgba(244, 63, 94, ${0.15 + 0.75 * mag})`;
        nctx.lineWidth = 0.7 + mag * 2.2;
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
      nctx.fillStyle = `rgb(${Math.round(30 + 60 * norm)}, ${Math.round(64 + 160 * norm)}, ${Math.round(110 + 140 * norm)})`;
      nctx.fill();
      nctx.strokeStyle = "#e2e8f0";
      nctx.lineWidth = 1.2;
      nctx.stroke();
    }
  }

  drawLineChart(document.getElementById("mlp-loss"), m.loss_history, "#818cf8", true);
}

// ---------- Kohonen SOM Visualization ----------

function renderKohonenViz(data) {
  const m = data.model;
  const mode = data.meta?.mode || (m.input_dim === 3 ? "rgb" : "2d");
  setMetrics([
    ["Epoch", m.epoch],
    ["Quant. Err", m.quantization_error !== null ? m.quantization_error.toFixed(4) : "—"],
    ["σ / LR", `${m.sigma.toFixed(2)} / ${m.learning_rate.toFixed(2)}`],
  ]);

  if (!document.getElementById("som-map")) {
    vizContent.innerHTML = `
      <div class="viz-card">
        <div class="viz-card-title">
          <span>${mode === "rgb" ? "Self-Organizing Color Grid" : "2D Topological Weight Mesh"}</span>
          <span class="muted">${m.rows}×${m.cols}</span>
        </div>
        <canvas id="som-map" class="viz-canvas" width="340" height="230"></canvas>
      </div>
      <div class="viz-card">
        <div class="viz-card-title">
          <span>U-Matrix (Neighbor Distances)</span>
          <span class="muted">Bright = boundary</span>
        </div>
        <canvas id="som-umat" class="viz-canvas" width="340" height="165"></canvas>
      </div>
      <div class="viz-card">
        <div class="viz-card-title"><span>Quantization Error</span></div>
        <canvas id="som-qe" class="viz-canvas" width="340" height="95"></canvas>
      </div>
    `;
  }

  const canvas = document.getElementById("som-map");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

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
    const toScreen = (x, y) => [((x + 1.35) / 2.7) * W, H - ((y + 1.35) / 2.7) * H];
    if (data.dataset?.X) {
      ctx.fillStyle = "rgba(148, 163, 184, 0.45)";
      for (const [x, y] of data.dataset.X) {
        const [sx, sy] = toScreen(x, y);
        ctx.beginPath();
        ctx.arc(sx, sy, 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.4;
    for (let r = 0; r < m.rows; r++) {
      for (let c = 0; c < m.cols; c++) {
        const [x1, y1] = toScreen(m.weights[r][c][0], m.weights[r][c][1]);
        if (c + 1 < m.cols) {
          const [x2, y2] = toScreen(m.weights[r][c + 1][0], m.weights[r][c + 1][1]);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
        if (r + 1 < m.rows) {
          const [x2, y2] = toScreen(m.weights[r + 1][c][0], m.weights[r + 1][c][1]);
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        }
      }
    }
    for (let r = 0; r < m.rows; r++) {
      for (let c = 0; c < m.cols; c++) {
        const [sx, sy] = toScreen(m.weights[r][c][0], m.weights[r][c][1]);
        ctx.beginPath();
        ctx.arc(sx, sy, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = "#fde68a";
        ctx.fill();
      }
    }
  }

  const uCanvas = document.getElementById("som-umat");
  const uctx = uCanvas.getContext("2d");
  uctx.clearRect(0, 0, uCanvas.width, uCanvas.height);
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

  drawLineChart(document.getElementById("som-qe"), m.qe_history, "#f59e0b", true);
}

// ---------- Hopfield Visualization ----------

function renderHopfieldViz(data) {
  const m = data.model;
  setMetrics([
    ["Energy E(s)", m.energy.toFixed(2)],
    ["Match", m.best_match_name ? `${m.best_match_name} (${Math.round(m.best_match_overlap * 100)}%)` : "—"],
    ["Status", m.converged ? "Converged" : `Step ${m.step_count}`],
  ]);

  vizContent.innerHTML = `
    <div class="viz-card">
      <div class="viz-card-title">
        <span>Interactive ${m.rows}×${m.cols} State Grid</span>
        <span class="muted">Click cells to flip</span>
      </div>
      <div id="hop-grid" class="hop-grid" style="grid-template-columns: repeat(${m.cols}, 1fr);"></div>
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
      <canvas id="hop-weights" class="viz-canvas" width="340" height="165"></canvas>
    </div>
    <div class="viz-card">
      <div class="viz-card-title"><span>Lyapunov Energy Trajectory</span></div>
      <canvas id="hop-energy" class="viz-canvas" width="340" height="95"></canvas>
    </div>
  `;

  const gridEl = document.getElementById("hop-grid");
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

  const wCanvas = document.getElementById("hop-weights");
  const wctx = wCanvas.getContext("2d");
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
      if (v >= 0) wctx.fillStyle = `rgba(236, 72, 153, ${0.1 + 0.9 * v})`;
      else wctx.fillStyle = `rgba(56, 189, 248, ${0.1 + 0.9 * Math.abs(v)})`;
      wctx.fillRect(j * cw, i * ch, Math.ceil(cw), Math.ceil(ch));
    }
  }

  drawLineChart(document.getElementById("hop-energy"), m.energy_history, "#ec4899");
}

// ---------- Initialization ----------

function loadPreset(presetId) {
  stopPlayback();
  const preset = state.presets.find((p) => p.id === presetId);
  if (!preset) return;
  state.graph = JSON.parse(JSON.stringify(preset.graph));
  state.selectedNodeId = state.graph.nodes[0]?.id || null;
  state.sessionData = null;
  vizContent.innerHTML = "";
  renderGraph();
  renderInspector();
  buildGraph();
}

async function init() {
  document.querySelectorAll("[data-add-node]").forEach((btn) => {
    btn.addEventListener("click", () => addNode(btn.dataset.addNode));
  });

  btnClear.addEventListener("click", () => {
    stopPlayback();
    state.graph = { name: "Custom Network", nodes: [], edges: [] };
    state.selectedNodeId = null;
    state.sessionId = null;
    state.sessionData = null;
    btnStep.disabled = true;
    btnPlay.disabled = true;
    btnReset.disabled = true;
    renderGraph();
    renderInspector();
    metricsBar.innerHTML = "";
    vizContent.innerHTML = `<div class="empty-viz">Add blocks from the left palette, connect them, and click <strong>Build Graph</strong>.</div>`;
    setStatus("Cleared");
  });

  btnBuild.addEventListener("click", buildGraph);
  btnStep.addEventListener("click", stepOnce);
  btnPlay.addEventListener("click", togglePlay);
  btnReset.addEventListener("click", resetSession);

  presetSelect.addEventListener("change", () => loadPreset(presetSelect.value));

  graphCanvas.addEventListener("mousedown", (ev) => {
    if (ev.target === graphCanvas || ev.target === nodeLayer || ev.target === edgeLayer) {
      selectNode(null);
    }
  });

  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Delete" || ev.key === "Backspace") {
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
      if (state.selectedNodeId) {
        deleteNode(state.selectedNodeId);
      } else if (state.selectedEdgeId) {
        state.graph.edges = state.graph.edges.filter((e) => e.id !== state.selectedEdgeId);
        state.selectedEdgeId = null;
        renderEdges();
      }
    }
  });

  const res = await api("/api/presets");
  state.presets = res.presets;
  presetSelect.innerHTML = state.presets
    .map((p) => `<option value="${p.id}">${p.title}</option>`)
    .join("");
  if (state.presets.length) {
    loadPreset(state.presets[0].id);
  }
}

init().catch((err) => showError(`Initialization failed: ${err.message}`));
