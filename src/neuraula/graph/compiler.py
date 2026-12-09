"""Compile a visual node-graph into a live MLP, Kohonen SOM, or Hopfield session."""

from __future__ import annotations

import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from neuraula.graph.schema import GraphSpec, NodeSpec
from neuraula.models.datasets import make_hopfield_patterns, make_mlp_dataset, make_som_dataset
from neuraula.models.hopfield import HopfieldNetwork
from neuraula.models.kohonen import KohonenSOM
from neuraula.models.mlp import MLP


class GraphCompilationError(ValueError):
    """Raised when a user's visual node-graph cannot be compiled into a valid network."""


def _topological_sort(spec: GraphSpec) -> list[NodeSpec]:
    """Return nodes in topological order; raise if graph has a cycle or unknown node refs."""
    node_map = {n.id: n for n in spec.nodes}
    indeg: dict[str, int] = {n.id: 0 for n in spec.nodes}
    adj: dict[str, list[str]] = {n.id: [] for n in spec.nodes}

    for e in spec.edges:
        if e.source not in node_map or e.target not in node_map:
            raise GraphCompilationError(f"Edge {e.id!r} references an unknown node.")
        if e.source == e.target:
            raise GraphCompilationError(f"Self-loop detected on node {e.source!r}.")
        adj[e.source].append(e.target)
        indeg[e.target] += 1

    q = deque([nid for nid, d in indeg.items() if d == 0])
    order: list[NodeSpec] = []
    while q:
        nid = q.popleft()
        order.append(node_map[nid])
        for nxt in adj[nid]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)

    if len(order) != len(spec.nodes):
        raise GraphCompilationError(
            "Graph contains a cycle. Connect layers in a directed acyclic flow "
            "(for Hopfield recurrent connections, use the Hopfield Memory block)."
        )
    return order


def _reachable_chain(spec: GraphSpec, start_id: str) -> list[NodeSpec]:
    """Return all nodes reachable from start_id in topological order."""
    topo = _topological_sort(spec)
    adj: dict[str, list[str]] = {n.id: [] for n in spec.nodes}
    for e in spec.edges:
        adj[e.source].append(e.target)

    visited: set[str] = set()
    q = deque([start_id])
    while q:
        cur = q.popleft()
        if cur in visited:
            continue
        visited.add(cur)
        for nxt in adj[cur]:
            q.append(nxt)

    return [n for n in topo if n.id in visited]


@dataclass
class GraphSession:
    """Live runnable session compiled from a visual node-graph."""

    session_id: str
    kind: str  # "mlp" | "kohonen" | "hopfield"
    graph: GraphSpec
    model: MLP | KohonenSOM | HopfieldNetwork
    X: np.ndarray | None = None
    y: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def state_payload(self) -> dict[str, Any]:
        snap = self.model.snapshot()
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "kind": self.kind,
            "meta": self.meta,
            "model": snap,
        }
        if self.kind == "mlp" and self.X is not None and self.y is not None:
            payload["dataset"] = {
                "X": np.round(self.X, 4).tolist(),
                "y": np.round(self.y.ravel(), 4).tolist(),
            }
        elif self.kind == "kohonen" and self.X is not None:
            payload["dataset"] = {
                "X": np.round(self.X, 4).tolist(),
            }
        return payload

    def train(self, epochs: int = 10, mode: str = "async") -> dict[str, Any]:
        if self.kind == "mlp":
            assert isinstance(self.model, MLP) and self.X is not None and self.y is not None
            self.model.train(self.X, self.y, epochs=epochs)
        elif self.kind == "kohonen":
            assert isinstance(self.model, KohonenSOM) and self.X is not None
            self.model.train(self.X, epochs=epochs)
        elif self.kind == "hopfield":
            assert isinstance(self.model, HopfieldNetwork)
            for _ in range(epochs):
                if self.model.converged:
                    break
                if mode == "sync":
                    self.model.step_sync()
                else:
                    self.model.step_async()
        return self.state_payload()

    def reset(self) -> dict[str, Any]:
        if self.kind == "mlp":
            assert isinstance(self.model, MLP)
            self.model.reset()
        elif self.kind == "kohonen":
            assert isinstance(self.model, KohonenSOM)
            if self.X is not None:
                self.model.init_from_data(self.X)
            else:
                self.model.reset()
        elif self.kind == "hopfield":
            assert isinstance(self.model, HopfieldNetwork)
            if self.model.stored_patterns:
                self.model.set_state(self.model.stored_patterns[0])
        return self.state_payload()


def compile_graph(spec: GraphSpec) -> GraphSession:
    """Validate and compile a visual GraphSpec into a runnable GraphSession."""
    if not spec.nodes:
        raise GraphCompilationError("Canvas is empty. Add nodes or load a starter preset.")

    topo = _topological_sort(spec)
    types = {n.type for n in topo}
    session_id = uuid.uuid4().hex[:12]

    # 1. Hopfield pipeline
    if "hopfield_memory" in types:
        hop_nodes = [n for n in topo if n.type == "hopfield_memory"]
        if len(hop_nodes) > 1:
            raise GraphCompilationError("Only one Hopfield Memory block is supported per graph.")
        hop_node = hop_nodes[0]

        bank_nodes = [n for n in topo if n.type == "pattern_bank"]
        if not bank_nodes:
            raise GraphCompilationError(
                "Hopfield Memory requires a connected Pattern Bank block."
            )
        bank_node = bank_nodes[0]
        chain_ids = {n.id for n in _reachable_chain(spec, bank_node.id)}
        if hop_node.id not in chain_ids:
            raise GraphCompilationError(
                "Connect the Pattern Bank block to the Hopfield Memory block."
            )

        selected_names = bank_node.params.get("patterns", ["T", "X", "O"])
        custom_patterns = bank_node.params.get("custom_patterns")
        bank = make_hopfield_patterns(selected_names)
        rows = int(hop_node.params.get("rows", bank["rows"]))
        cols = int(hop_node.params.get("cols", bank["cols"]))
        patterns = custom_patterns if custom_patterns else bank["patterns"]
        names = (
            [f"Custom {i + 1}" for i in range(len(custom_patterns))]
            if custom_patterns
            else bank["names"]
        )

        model = HopfieldNetwork(rows=rows, cols=cols, seed=int(hop_node.params.get("seed", 42)))
        model.train(patterns, names=names)
        # Start with a lightly corrupted version of the first pattern so recall is immediately fun
        noise = float(hop_node.params.get("initial_noise", 0.2))
        if noise > 0 and model.stored_patterns:
            model.corrupt_state(noise_level=noise, seed=int(hop_node.params.get("seed", 42)))

        return GraphSession(
            session_id=session_id,
            kind="hopfield",
            graph=spec,
            model=model,
            meta={
                "catalog": bank["catalog"],
                "selected_patterns": names,
                "name": spec.name,
            },
        )

    # 2. Kohonen SOM pipeline
    if "kohonen_grid" in types:
        som_nodes = [n for n in topo if n.type == "kohonen_grid"]
        if len(som_nodes) > 1:
            raise GraphCompilationError("Only one Kohonen SOM Grid block is supported per graph.")
        som_node = som_nodes[0]

        ds_nodes = [n for n in topo if n.type == "dataset"]
        if not ds_nodes:
            raise GraphCompilationError(
                "Kohonen SOM Grid requires a connected Dataset block."
            )
        ds_node = ds_nodes[0]
        chain_ids = {n.id for n in _reachable_chain(spec, ds_node.id)}
        if som_node.id not in chain_ids:
            raise GraphCompilationError(
                "Connect the Dataset block to the Kohonen SOM Grid block."
            )

        ds_name = str(ds_node.params.get("dataset", "rgb_colors"))
        if ds_name not in ("rgb_colors", "blobs_2d", "ring_2d", "square_2d"):
            ds_name = "rgb_colors"
        n_samples = int(ds_node.params.get("n_samples", 160))
        seed = int(ds_node.params.get("seed", 42))
        X, meta = make_som_dataset(ds_name, n_samples=n_samples, seed=seed)

        rows = int(som_node.params.get("rows", 8))
        cols = int(som_node.params.get("cols", 8))
        lr = float(som_node.params.get("learning_rate", 0.5))
        sigma = som_node.params.get("sigma")
        neighborhood = str(som_node.params.get("neighborhood", "gaussian"))

        model = KohonenSOM(
            rows=rows,
            cols=cols,
            input_dim=X.shape[1],
            learning_rate=lr,
            sigma=float(sigma) if sigma is not None else None,
            neighborhood=neighborhood,
            seed=seed,
        )
        model.init_from_data(X)

        return GraphSession(
            session_id=session_id,
            kind="kohonen",
            graph=spec,
            model=model,
            X=X,
            meta={**meta, "name": spec.name},
        )

    # 3. MLP pipeline (unified depth-based compilation for Layer and Neuron blocks)
    ds_nodes = [n for n in topo if n.type == "dataset"]
    if not ds_nodes:
        raise GraphCompilationError(
            "Add a Dataset block (for MLP / Kohonen) or a Pattern Bank block (for Hopfield)."
        )
    ds_node = ds_nodes[0]
    chain = _reachable_chain(spec, ds_node.id)
    mlp_types = ("input_layer", "dense_layer", "output_layer", "neuron")
    comp_nodes = [n for n in chain if n.type in mlp_types]

    ds_name = str(ds_node.params.get("dataset", "xor"))
    if ds_name not in ("xor", "circles", "moons", "linear", "spiral"):
        ds_name = "xor"
    n_samples = int(ds_node.params.get("n_samples", 120))
    noise = float(ds_node.params.get("noise", 0.08))
    seed = int(ds_node.params.get("seed", 42))
    X, y = make_mlp_dataset(ds_name, n_samples=n_samples, noise=noise, seed=seed)

    depth: dict[str, int] = {ds_node.id: 0}
    for node in chain:
        if node.id == ds_node.id:
            continue
        parent_depths = [
            depth[e.source] for e in spec.edges if e.target == node.id and e.source in depth
        ]
        depth[node.id] = (max(parent_depths) + 1) if parent_depths else 1

    grouped: dict[int, list[NodeSpec]] = {}
    for n in comp_nodes:
        grouped.setdefault(depth[n.id], []).append(n)
    sorted_depths = sorted(grouped.keys())
    if len(sorted_depths) < 2:
        raise GraphCompilationError(
            "Connect at least two stages from the Dataset (e.g. Input Layer -> Dense Layer -> Output Layer, or Layer -> Neuron)."
        )

    layer_sizes: list[int] = []
    activations: list[str] = []
    learning_rate = float(ds_node.params.get("learning_rate", 0.35))
    momentum = float(ds_node.params.get("momentum", 0.4))

    for d_idx, d in enumerate(sorted_depths):
        grp = grouped[d]
        is_first = d_idx == 0
        is_last = d_idx == len(sorted_depths) - 1

        if is_first:
            if any(n.type == "input_layer" for n in grp):
                units = X.shape[1]
            else:
                units = sum(
                    int(n.params.get("units", 1)) if n.type == "neuron" else int(n.params.get("units", X.shape[1]))
                    for n in grp
                )
                if all(n.type == "neuron" for n in grp) and units != X.shape[1]:
                    units = X.shape[1]
            layer_sizes.append(units)
        else:
            units = sum(
                int(n.params.get("units", 1))
                if n.type in ("neuron", "output_layer")
                else int(n.params.get("units", 6))
                for n in grp
            )
            if is_last:
                units = 1
            for n in grp:
                if "learning_rate" in n.params:
                    learning_rate = float(n.params["learning_rate"])
                if "momentum" in n.params:
                    momentum = float(n.params["momentum"])
            default_act = "sigmoid" if is_last else "tanh"
            act = str(grp[0].params.get("activation", default_act))
            layer_sizes.append(units)
            activations.append(act)

    if layer_sizes[0] != X.shape[1]:
        raise GraphCompilationError(
            f"Input layer has {layer_sizes[0]} units, but dataset {ds_name!r} has {X.shape[1]} features."
        )

    model = MLP(
        layer_sizes=layer_sizes,
        activations=activations,
        learning_rate=learning_rate,
        momentum=momentum,
        seed=seed,
    )
    # Prime forward pass on first sample for initial activation preview
    model.forward(X[:1])

    return GraphSession(
        session_id=session_id,
        kind="mlp",
        graph=spec,
        model=model,
        X=X,
        y=y,
        meta={"dataset": ds_name, "name": spec.name},
    )


class SessionManager:
    """In-memory registry of active compiled neural-network sessions."""

    def __init__(self, max_sessions: int = 32) -> None:
        self._sessions: dict[str, GraphSession] = {}
        self._max_sessions = max_sessions

    def create(self, spec: GraphSpec) -> GraphSession:
        session = compile_graph(spec)
        if len(self._sessions) >= self._max_sessions:
            oldest = next(iter(self._sessions))
            del self._sessions[oldest]
        self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> GraphSession:
        if session_id not in self._sessions:
            raise KeyError(f"Unknown session: {session_id!r}")
        return self._sessions[session_id]


def get_presets() -> list[dict[str, Any]]:
    """Return built-in visual node-graph presets for MLP, Kohonen SOM, and Hopfield."""
    return [
        {
            "id": "mlp_xor",
            "title": "MLP — XOR (Bag → Neuron)",
            "subtitle": "Input(2) → Bag(6) → Output Neuron",
            "kind": "mlp",
            "graph": {
                "name": "MLP XOR (Bag → Neuron)",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "XOR Dataset",
                        "x": 40,
                        "y": 175,
                        "params": {"dataset": "xor", "n_samples": 120, "noise": 0.08, "seed": 42},
                    },
                    {
                        "id": "in1",
                        "type": "input_layer",
                        "label": "Input",
                        "x": 250,
                        "y": 175,
                        "params": {"units": 2},
                    },
                    {
                        "id": "h1",
                        "type": "dense_layer",
                        "label": "Hidden Bag",
                        "x": 450,
                        "y": 175,
                        "params": {"units": 6, "activation": "tanh"},
                    },
                    {
                        "id": "out1",
                        "type": "neuron",
                        "label": "Output",
                        "x": 650,
                        "y": 175,
                        "params": {
                            "units": 1,
                            "activation": "sigmoid",
                            "learning_rate": 0.45,
                            "momentum": 0.5,
                        },
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "ds1", "target": "in1"},
                    {"id": "e2", "source": "in1", "target": "h1"},
                    {"id": "e3", "source": "h1", "target": "out1"},
                ],
            },
        },
        {
            "id": "mlp_neurons",
            "title": "MLP — Neuron-by-Neuron (XOR)",
            "subtitle": "Input(2) → 4 Individual Neurons → Output",
            "kind": "mlp",
            "graph": {
                "name": "MLP Neuron-by-Neuron",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "XOR Dataset",
                        "x": 35,
                        "y": 180,
                        "params": {"dataset": "xor", "n_samples": 120, "noise": 0.08, "seed": 42},
                    },
                    {
                        "id": "in1",
                        "type": "input_layer",
                        "label": "Input",
                        "x": 230,
                        "y": 180,
                        "params": {"units": 2},
                    },
                    {
                        "id": "n1",
                        "type": "neuron",
                        "label": "h1",
                        "x": 430,
                        "y": 60,
                        "params": {"units": 1, "activation": "tanh"},
                    },
                    {
                        "id": "n2",
                        "type": "neuron",
                        "label": "h2",
                        "x": 430,
                        "y": 140,
                        "params": {"units": 1, "activation": "tanh"},
                    },
                    {
                        "id": "n3",
                        "type": "neuron",
                        "label": "h3",
                        "x": 430,
                        "y": 220,
                        "params": {"units": 1, "activation": "tanh"},
                    },
                    {
                        "id": "n4",
                        "type": "neuron",
                        "label": "h4",
                        "x": 430,
                        "y": 300,
                        "params": {"units": 1, "activation": "tanh"},
                    },
                    {
                        "id": "out1",
                        "type": "neuron",
                        "label": "Output",
                        "x": 635,
                        "y": 180,
                        "params": {
                            "units": 1,
                            "activation": "sigmoid",
                            "learning_rate": 0.45,
                            "momentum": 0.5,
                        },
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "ds1", "target": "in1"},
                    {"id": "e2", "source": "in1", "target": "n1"},
                    {"id": "e3", "source": "in1", "target": "n2"},
                    {"id": "e4", "source": "in1", "target": "n3"},
                    {"id": "e5", "source": "in1", "target": "n4"},
                    {"id": "e6", "source": "n1", "target": "out1"},
                    {"id": "e7", "source": "n2", "target": "out1"},
                    {"id": "e8", "source": "n3", "target": "out1"},
                    {"id": "e9", "source": "n4", "target": "out1"},
                ],
            },
        },
        {
            "id": "mlp_circles",
            "title": "MLP — Concentric Circles",
            "subtitle": "2 → 8 (tanh) → 4 (tanh) → 1",
            "kind": "mlp",
            "graph": {
                "name": "MLP Concentric Circles",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "Dataset (Circles)",
                        "x": 30,
                        "y": 150,
                        "params": {"dataset": "circles", "n_samples": 160, "noise": 0.07, "seed": 7},
                    },
                    {
                        "id": "in1",
                        "type": "input_layer",
                        "label": "Input Layer",
                        "x": 230,
                        "y": 150,
                        "params": {"units": 2},
                    },
                    {
                        "id": "h1",
                        "type": "dense_layer",
                        "label": "Hidden 1",
                        "x": 420,
                        "y": 100,
                        "params": {"units": 8, "activation": "tanh"},
                    },
                    {
                        "id": "h2",
                        "type": "dense_layer",
                        "label": "Hidden 2",
                        "x": 610,
                        "y": 200,
                        "params": {"units": 4, "activation": "tanh"},
                    },
                    {
                        "id": "out1",
                        "type": "output_layer",
                        "label": "Output Layer",
                        "x": 800,
                        "y": 150,
                        "params": {
                            "units": 1,
                            "activation": "sigmoid",
                            "learning_rate": 0.35,
                            "momentum": 0.5,
                        },
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "ds1", "target": "in1"},
                    {"id": "e2", "source": "in1", "target": "h1"},
                    {"id": "e3", "source": "h1", "target": "h2"},
                    {"id": "e4", "source": "h2", "target": "out1"},
                ],
            },
        },
        {
            "id": "kohonen_rgb",
            "title": "Kohonen SOM — RGB Colors",
            "subtitle": "10×10 Grid · Self-Organizing Color Map",
            "kind": "kohonen",
            "graph": {
                "name": "Kohonen RGB Color Map",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "RGB Palette Data",
                        "x": 90,
                        "y": 150,
                        "params": {"dataset": "rgb_colors", "n_samples": 160, "seed": 42},
                    },
                    {
                        "id": "som1",
                        "type": "kohonen_grid",
                        "label": "Kohonen SOM Grid",
                        "x": 380,
                        "y": 150,
                        "params": {
                            "rows": 10,
                            "cols": 10,
                            "learning_rate": 0.5,
                            "neighborhood": "gaussian",
                        },
                    },
                    {
                        "id": "vis1",
                        "type": "visualizer",
                        "label": "U-Matrix & Map",
                        "x": 670,
                        "y": 150,
                        "params": {},
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "ds1", "target": "som1"},
                    {"id": "e2", "source": "som1", "target": "vis1"},
                ],
            },
        },
        {
            "id": "kohonen_2d",
            "title": "Kohonen SOM — 2D Topology",
            "subtitle": "8×8 Mesh unfolding over 2D Ring",
            "kind": "kohonen",
            "graph": {
                "name": "Kohonen 2D Mesh",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "2D Ring Data",
                        "x": 90,
                        "y": 150,
                        "params": {"dataset": "ring_2d", "n_samples": 180, "seed": 11},
                    },
                    {
                        "id": "som1",
                        "type": "kohonen_grid",
                        "label": "Kohonen SOM Grid",
                        "x": 380,
                        "y": 150,
                        "params": {
                            "rows": 8,
                            "cols": 8,
                            "learning_rate": 0.45,
                            "neighborhood": "gaussian",
                        },
                    },
                    {
                        "id": "vis1",
                        "type": "visualizer",
                        "label": "Mesh & U-Matrix",
                        "x": 670,
                        "y": 150,
                        "params": {},
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "ds1", "target": "som1"},
                    {"id": "e2", "source": "som1", "target": "vis1"},
                ],
            },
        },
        {
            "id": "hopfield_5x5",
            "title": "Hopfield — 5×5 Associative Memory",
            "subtitle": "Hebbian Memory · Patterns T, X, O",
            "kind": "hopfield",
            "graph": {
                "name": "Hopfield 5x5 Memory",
                "nodes": [
                    {
                        "id": "pb1",
                        "type": "pattern_bank",
                        "label": "Pattern Bank (T, X, O)",
                        "x": 90,
                        "y": 150,
                        "params": {"patterns": ["T", "X", "O"]},
                    },
                    {
                        "id": "hop1",
                        "type": "hopfield_memory",
                        "label": "Hopfield Network",
                        "x": 390,
                        "y": 150,
                        "params": {"rows": 5, "cols": 5, "initial_noise": 0.24, "seed": 42},
                    },
                    {
                        "id": "vis1",
                        "type": "visualizer",
                        "label": "Attractor & Energy",
                        "x": 690,
                        "y": 150,
                        "params": {},
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "pb1", "target": "hop1"},
                    {"id": "e2", "source": "hop1", "target": "vis1"},
                ],
            },
        },
    ]
