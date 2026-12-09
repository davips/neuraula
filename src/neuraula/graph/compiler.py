"""Compile a visual node-graph into a live MLP, Kohonen SOM, or Hopfield session.

All neural architectures (MLP, Kohonen SOM, Hopfield, and future models) are built from
the same universal Neuron / Neuron Bag building block (`type="neuron"`, `units=1` for a
single neuron circle or `units=N` for an elongated bag of N neurons, configured via `rule`).
"""

from __future__ import annotations

import math
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from neuraula.graph.schema import DatasetTablePayload, GraphSpec, NodeSpec
from neuraula.models.datasets import make_hopfield_patterns, make_mlp_dataset, make_som_dataset
from neuraula.models.hopfield import HopfieldNetwork
from neuraula.models.kohonen import KohonenSOM
from neuraula.models.mlp import MLP

NEURAL_NODE_TYPES = (
    "neuron",
    "input_layer",
    "dense_layer",
    "output_layer",
    "kohonen_grid",
    "hopfield_memory",
)


class GraphCompilationError(ValueError):
    """Raised when a user's visual node-graph cannot be compiled into a valid network."""


def effective_rule(node: NodeSpec) -> str:
    """Return the neural rule ('input', 'perceptron', 'competitive', 'hopfield') for a node."""
    if node.type == "kohonen_grid":
        return "competitive"
    if node.type == "hopfield_memory":
        return "hopfield"
    if node.type == "input_layer":
        return str(node.params.get("rule", "input"))
    if node.type in ("neuron", "dense_layer", "output_layer"):
        return str(node.params.get("rule", "perceptron"))
    return ""


def effective_units(node: NodeSpec) -> int:
    """Return the neuron count represented by a universal Neuron (1) or Neuron Bag (N)."""
    if "units" in node.params and node.params["units"] is not None:
        return max(1, int(node.params["units"]))
    if node.type == "kohonen_grid":
        return max(1, int(node.params.get("rows", 8)) * int(node.params.get("cols", 8)))
    if node.type == "hopfield_memory":
        return max(1, int(node.params.get("rows", 5)) * int(node.params.get("cols", 5)))
    if node.type == "dense_layer":
        return 6
    if node.type == "input_layer":
        return 2
    return 1


def infer_grid_shape(total_units: int, nodes: list[NodeSpec]) -> tuple[int, int]:
    """Infer a 2D (rows, cols) lattice layout for `total_units` neurons across 1+ blocks."""
    for n in nodes:
        r = n.params.get("rows")
        c = n.params.get("cols")
        if r is not None and c is not None and int(r) * int(c) == total_units:
            return int(r), int(c)
    root = int(math.isqrt(total_units))
    for r in range(root, 0, -1):
        if total_units % r == 0:
            return r, total_units // r
    return 1, total_units


def _is_recurrent_edge(node_map: dict[str, NodeSpec], src_id: str, dst_id: str) -> bool:
    """Allow explicit self-loops or lateral edges between recurrent Hopfield neuron blocks."""
    s = node_map.get(src_id)
    t = node_map.get(dst_id)
    if s is None or t is None:
        return False
    return effective_rule(s) == "hopfield" and effective_rule(t) == "hopfield"


def _topological_sort(spec: GraphSpec) -> list[NodeSpec]:
    """Return nodes in topological order; raise if feedforward graph has a cycle."""
    node_map = {n.id: n for n in spec.nodes}
    indeg: dict[str, int] = {n.id: 0 for n in spec.nodes}
    adj: dict[str, list[str]] = {n.id: [] for n in spec.nodes}

    for e in spec.edges:
        if e.source not in node_map or e.target not in node_map:
            raise GraphCompilationError(f"Edge {e.id!r} references an unknown node.")
        if _is_recurrent_edge(node_map, e.source, e.target):
            continue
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
            "Graph contains a cycle. Connect feedforward layers in a directed acyclic flow "
            "(or set neuron rule to 'hopfield' for recurrent associative memory)."
        )
    return order


def _reachable_chain(spec: GraphSpec, start_id: str) -> list[NodeSpec]:
    """Return all nodes reachable from start_id in topological order."""
    topo = _topological_sort(spec)
    node_map = {n.id: n for n in spec.nodes}
    adj: dict[str, list[str]] = {n.id: [] for n in spec.nodes}
    for e in spec.edges:
        if _is_recurrent_edge(node_map, e.source, e.target):
            continue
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


def build_dataset_table(
    X: np.ndarray,
    y: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    row_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Format dataset arrays into a JSON-serializable editable table dict."""
    X_2d = np.atleast_2d(np.asarray(X, dtype=np.float64))
    n_features = X_2d.shape[1]
    cols = (
        list(feature_names)
        if feature_names and len(feature_names) == n_features
        else [f"x{i + 1}" for i in range(n_features)]
    )
    has_target = y is not None
    if y is not None:
        y_2d = np.atleast_2d(np.asarray(y, dtype=np.float64))
        if y_2d.shape[0] != X_2d.shape[0] and y_2d.shape[1] == X_2d.shape[0]:
            y_2d = y_2d.T
        t_cols = ["y"] if y_2d.shape[1] == 1 else [f"y{j + 1}" for j in range(y_2d.shape[1])]
        cols.extend(t_cols)
        mat = np.hstack([X_2d, y_2d])
    else:
        mat = X_2d
    return {
        "columns": cols,
        "rows": np.round(mat, 4).tolist(),
        "has_target": has_target,
        "row_labels": row_labels,
    }


def preview_dataset_table(node_type: str, params: dict[str, Any]) -> dict[str, Any]:
    """Generate or return the editable dataset table for a Dataset or Pattern Bank block."""
    custom = params.get("custom_table")
    if isinstance(custom, dict) and custom.get("columns") and custom.get("rows"):
        return {
            "columns": [str(c) for c in custom["columns"]],
            "rows": [[float(v) for v in row] for row in custom["rows"]],
            "has_target": bool(custom.get("has_target", False)),
            "row_labels": custom.get("row_labels"),
        }

    if node_type == "pattern_bank" or params.get("dataset") == "hopfield_patterns":
        selected_names = params.get("patterns", ["T", "X", "O"])
        custom_patterns = params.get("custom_patterns")
        bank = make_hopfield_patterns(selected_names)
        patterns = custom_patterns if custom_patterns else bank["patterns"]
        names = (
            [f"P{i + 1}" for i in range(len(custom_patterns))]
            if custom_patterns
            else bank["names"]
        )
        arr = np.asarray(patterns, dtype=np.float64)
        cols = [f"s{i + 1}" for i in range(arr.shape[1])]
        return build_dataset_table(arr, y=None, feature_names=cols, row_labels=names)

    ds_name = str(params.get("dataset", "xor"))
    n_samples = int(params.get("n_samples", 120))
    noise = float(params.get("noise", 0.08))
    seed = int(params.get("seed", 42))

    if ds_name in ("rgb_colors", "blobs_2d", "ring_2d", "square_2d"):
        X, _ = make_som_dataset(ds_name, n_samples=n_samples, seed=seed)
        fnames = ["r", "g", "b"] if ds_name == "rgb_colors" else ["x1", "x2"]
        return build_dataset_table(X, y=None, feature_names=fnames)

    if ds_name not in ("xor_table", "xor", "circles", "moons", "linear", "spiral"):
        ds_name = "xor"
    X, y = make_mlp_dataset(ds_name, n_samples=n_samples, noise=noise, seed=seed)
    return build_dataset_table(X, y=y, feature_names=["x1", "x2"])


def _resize_hopfield_patterns(patterns: list[list[int]], target_dim: int) -> list[list[int]]:
    """Adapt stored bipolar patterns if the user changed the total number of Hopfield neurons."""
    resized: list[list[int]] = []
    for idx, pat in enumerate(patterns):
        arr = [1 if float(v) > 0 else -1 for v in pat]
        if len(arr) == target_dim:
            resized.append(arr)
        elif len(arr) > target_dim:
            resized.append(arr[:target_dim])
        else:
            reps = (target_dim + len(arr) - 1) // max(1, len(arr))
            tiled = (arr * reps)[:target_dim]
            if idx % 2 == 1:
                tiled = [v if k % 2 == 0 else -v for k, v in enumerate(tiled)]
            resized.append(tiled)
    return resized


@dataclass
class GraphSession:
    """Live runnable session compiled from a visual node-graph."""

    session_id: str
    kind: str  # "mlp" | "kohonen" | "hopfield"
    graph: GraphSpec
    model: MLP | KohonenSOM | HopfieldNetwork
    X: np.ndarray | None = None
    y: np.ndarray | None = None
    dataset_table: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def state_payload(self) -> dict[str, Any]:
        snap = self.model.snapshot()
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "kind": self.kind,
            "meta": self.meta,
            "model": snap,
            "dataset_table": self.dataset_table,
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

    def update_dataset(self, table: DatasetTablePayload) -> dict[str, Any]:
        """Apply live cell edits from the UI dataset table directly to the active session."""
        if not table.rows or not table.columns:
            raise ValueError("Dataset table cannot be empty.")
        mat = np.asarray(table.rows, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] < 1:
            raise ValueError("Dataset table must be a 2D matrix with at least 1 row.")

        if self.kind == "mlp":
            assert isinstance(self.model, MLP)
            in_dim = self.model.layer_sizes[0]
            out_dim = self.model.layer_sizes[-1]
            if mat.shape[1] < in_dim + out_dim:
                raise ValueError(
                    f"MLP expects {in_dim} feature column(s) + {out_dim} target column(s), "
                    f"got {mat.shape[1]} columns."
                )
            self.X = mat[:, :in_dim].copy()
            self.y = mat[:, in_dim : in_dim + out_dim].copy()
            self.dataset_table = {
                "columns": list(table.columns[: in_dim + out_dim]),
                "rows": np.round(mat[:, : in_dim + out_dim], 4).tolist(),
                "has_target": True,
                "row_labels": table.row_labels,
            }
            self.model.forward(self.X[:1])
        elif self.kind == "kohonen":
            assert isinstance(self.model, KohonenSOM)
            in_dim = self.model.input_dim
            if mat.shape[1] < in_dim:
                raise ValueError(
                    f"Kohonen SOM expects at least {in_dim} feature columns, got {mat.shape[1]}."
                )
            self.X = mat[:, :in_dim].copy()
            self.dataset_table = {
                "columns": list(table.columns[:in_dim]),
                "rows": np.round(self.X, 4).tolist(),
                "has_target": False,
                "row_labels": table.row_labels,
            }
        elif self.kind == "hopfield":
            assert isinstance(self.model, HopfieldNetwork)
            n_dim = self.model.n_neurons
            patterns = _resize_hopfield_patterns(mat.tolist(), n_dim)
            names = (
                list(table.row_labels)
                if table.row_labels and len(table.row_labels) == len(patterns)
                else [f"P{i + 1}" for i in range(len(patterns))]
            )
            self.model.train(patterns, names=names)
            self.dataset_table = build_dataset_table(
                np.asarray(patterns, dtype=np.float64),
                feature_names=[f"s{i + 1}" for i in range(n_dim)],
                row_labels=names,
            )

        # Persist custom_table inside the graph's data node as well
        for n in self.graph.nodes:
            if n.type in ("dataset", "pattern_bank"):
                n.params["custom_table"] = self.dataset_table
                break

        return self.state_payload()

    def export_full_state(self) -> dict[str, Any]:
        """Export complete project state including graph, dataset table, and full weights."""
        return {
            "schema_version": "1.0",
            "name": self.graph.name,
            "kind": self.kind,
            "graph": self.graph.model_dump(),
            "dataset_table": self.dataset_table,
            "meta": self.meta,
            "model_weights": self.model.export_weights(),
            "state": self.state_payload(),
        }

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
    session_id = uuid.uuid4().hex[:12]

    data_nodes = [n for n in topo if n.type in ("dataset", "pattern_bank")]
    if not data_nodes:
        raise GraphCompilationError(
            "Add a Dataset (or Pattern Bank) block and connect it to your Neurons / Neuron Bags."
        )
    data_node = data_nodes[0]
    chain = _reachable_chain(spec, data_node.id)
    neural_nodes = [n for n in chain if n.type in NEURAL_NODE_TYPES]
    if not neural_nodes:
        raise GraphCompilationError(
            "Connect your Dataset block to at least one Neuron or Neuron Bag."
        )

    rules_present = {effective_rule(n) for n in neural_nodes}

    # ------------------------------------------------------------------
    # 1. Hopfield pipeline (built from universal Neuron / Neuron Bag blocks with rule='hopfield')
    # ------------------------------------------------------------------
    if "hopfield" in rules_present:
        hop_nodes = [n for n in neural_nodes if effective_rule(n) == "hopfield"]
        total_units = sum(effective_units(n) for n in hop_nodes)
        if total_units < 2:
            raise GraphCompilationError(
                "Hopfield associative memory requires at least 2 recurrent neurons (e.g. a Bag of 25 or 2+ Neurons)."
            )
        rows, cols = infer_grid_shape(total_units, hop_nodes)
        first_hop = hop_nodes[0]
        seed = int(first_hop.params.get("seed", data_node.params.get("seed", 42)))
        noise = float(first_hop.params.get("initial_noise", 0.24))

        custom_tbl = data_node.params.get("custom_table")
        bank = make_hopfield_patterns(data_node.params.get("patterns", ["T", "X", "O"]))
        if isinstance(custom_tbl, dict) and custom_tbl.get("rows"):
            raw_pats = custom_tbl["rows"]
            patterns = _resize_hopfield_patterns(raw_pats, total_units)
            r_labels = custom_tbl.get("row_labels")
            names = (
                [str(x) for x in r_labels]
                if isinstance(r_labels, list) and len(r_labels) == len(patterns)
                else [f"P{i + 1}" for i in range(len(patterns))]
            )
        else:
            custom_patterns = data_node.params.get("custom_patterns")
            base_pats = custom_patterns if custom_patterns else bank["patterns"]
            patterns = _resize_hopfield_patterns(base_pats, total_units)
            names = (
                [f"Custom {i + 1}" for i in range(len(custom_patterns))]
                if custom_patterns
                else bank["names"]
            )

        model = HopfieldNetwork(rows=rows, cols=cols, seed=seed)
        model.train(patterns, names=names)
        if noise > 0 and model.stored_patterns:
            model.corrupt_state(noise_level=noise, seed=seed)

        ds_table = build_dataset_table(
            np.asarray(patterns, dtype=np.float64),
            feature_names=[f"s{i + 1}" for i in range(total_units)],
            row_labels=names,
        )

        return GraphSession(
            session_id=session_id,
            kind="hopfield",
            graph=spec,
            model=model,
            dataset_table=ds_table,
            meta={
                "catalog": bank["catalog"],
                "selected_patterns": names,
                "name": spec.name,
            },
        )

    # ------------------------------------------------------------------
    # 2. Kohonen SOM pipeline (built from universal Neuron / Neuron Bag blocks with rule='competitive')
    # ------------------------------------------------------------------
    if "competitive" in rules_present:
        som_nodes = [n for n in neural_nodes if effective_rule(n) == "competitive"]
        in_nodes = [n for n in neural_nodes if effective_rule(n) != "competitive"]

        ds_name = str(data_node.params.get("dataset", "rgb_colors"))
        if ds_name not in ("rgb_colors", "blobs_2d", "ring_2d", "square_2d"):
            ds_name = "rgb_colors"
        n_samples = int(data_node.params.get("n_samples", 160))
        seed = int(data_node.params.get("seed", 42))

        custom_tbl = data_node.params.get("custom_table")
        if isinstance(custom_tbl, dict) and custom_tbl.get("rows") and custom_tbl.get("columns"):
            mat = np.asarray(custom_tbl["rows"], dtype=np.float64)
            cols_list = [str(c) for c in custom_tbl["columns"]]
            if custom_tbl.get("has_target") and mat.shape[1] > 1:
                X = mat[:, :-1]
                cols_list = cols_list[:-1]
            else:
                X = mat
            meta = {
                "mode": "rgb" if X.shape[1] >= 3 else "2d",
                "input_dim": int(X.shape[1]),
                "name": ds_name,
            }
            ds_table = build_dataset_table(X, feature_names=cols_list)
        else:
            X, meta = make_som_dataset(ds_name, n_samples=n_samples, seed=seed)
            fnames = ["r", "g", "b"] if ds_name == "rgb_colors" else ["x1", "x2"]
            ds_table = build_dataset_table(X, feature_names=fnames)

        if in_nodes:
            in_units = sum(effective_units(n) for n in in_nodes)
            if in_units != X.shape[1]:
                raise GraphCompilationError(
                    f"Input neurons/bags total {in_units} units, but dataset has {X.shape[1]} features."
                )

        total_comp = sum(effective_units(n) for n in som_nodes)
        if total_comp < 2:
            raise GraphCompilationError(
                "Kohonen SOM requires at least 2 competitive neurons (e.g. a Bag of 64 or 2+ competitive Neurons)."
            )
        rows, cols = infer_grid_shape(total_comp, som_nodes)
        primary_som = som_nodes[0]
        lr = float(primary_som.params.get("learning_rate", 0.5))
        sigma = primary_som.params.get("sigma")
        neighborhood = str(primary_som.params.get("neighborhood", "gaussian"))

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
            dataset_table=ds_table,
            meta={**meta, "name": spec.name},
        )

    # ------------------------------------------------------------------
    # 3. MLP pipeline (unified depth-based compilation of Neuron / Neuron Bag blocks)
    # ------------------------------------------------------------------
    ds_name = str(data_node.params.get("dataset", "xor"))
    if ds_name not in ("xor_table", "xor", "circles", "moons", "linear", "spiral"):
        ds_name = "xor"
    n_samples = int(data_node.params.get("n_samples", 120))
    noise = float(data_node.params.get("noise", 0.08))
    seed = int(data_node.params.get("seed", 42))

    custom_tbl = data_node.params.get("custom_table")
    if isinstance(custom_tbl, dict) and custom_tbl.get("rows") and custom_tbl.get("columns"):
        mat = np.asarray(custom_tbl["rows"], dtype=np.float64)
        cols_list = [str(c) for c in custom_tbl["columns"]]
        if mat.shape[1] < 2:
            raise GraphCompilationError(
                "Supervised MLP dataset requires at least 2 columns (features + target y)."
            )
        X = mat[:, :-1]
        y = mat[:, -1:]
        ds_table = build_dataset_table(X, y=y, feature_names=cols_list[:-1])
    else:
        X, y = make_mlp_dataset(ds_name, n_samples=n_samples, noise=noise, seed=seed)
        ds_table = build_dataset_table(X, y=y, feature_names=["x1", "x2"])

    depth: dict[str, int] = {data_node.id: 0}
    for node in chain:
        if node.id == data_node.id:
            continue
        parent_depths = [
            depth[e.source] for e in spec.edges if e.target == node.id and e.source in depth
        ]
        depth[node.id] = (max(parent_depths) + 1) if parent_depths else 1

    grouped: dict[int, list[NodeSpec]] = {}
    for n in neural_nodes:
        grouped.setdefault(depth[n.id], []).append(n)
    sorted_depths = sorted(grouped.keys())
    if len(sorted_depths) < 2:
        raise GraphCompilationError(
            "Connect at least two stages of Neurons/Bags from the Dataset (e.g. Input Bag -> Hidden Bag -> Output Neuron)."
        )

    layer_sizes: list[int] = []
    activations: list[str] = []
    learning_rate = float(data_node.params.get("learning_rate", 0.35))
    momentum = float(data_node.params.get("momentum", 0.4))

    for d_idx, d in enumerate(sorted_depths):
        grp = grouped[d]
        is_first = d_idx == 0
        is_last = d_idx == len(sorted_depths) - 1

        if is_first:
            if any(n.type == "input_layer" or effective_rule(n) == "input" for n in grp):
                explicit_sum = sum(effective_units(n) for n in grp)
                units = explicit_sum if explicit_sum == X.shape[1] else X.shape[1]
            else:
                units = sum(effective_units(n) for n in grp)
                if all(effective_units(n) == 1 for n in grp) and units != X.shape[1]:
                    units = X.shape[1]
            layer_sizes.append(units)
        else:
            units = sum(effective_units(n) for n in grp)
            if is_last:
                units = max(1, y.shape[1] if y is not None else 1)
            for n in grp:
                if "learning_rate" in n.params:
                    learning_rate = float(n.params["learning_rate"])
                if "momentum" in n.params:
                    momentum = float(n.params["momentum"])
            default_act = "sigmoid" if is_last else "tanh"
            act = str(grp[0].params.get("activation", default_act))
            if act in ("sign", "distance"):
                act = default_act
            layer_sizes.append(units)
            activations.append(act)

    if layer_sizes[0] != X.shape[1]:
        raise GraphCompilationError(
            f"Input stage has {layer_sizes[0]} units, but dataset has {X.shape[1]} features."
        )

    model = MLP(
        layer_sizes=layer_sizes,
        activations=activations,
        learning_rate=learning_rate,
        momentum=momentum,
        seed=seed,
    )
    model.forward(X[:1])

    return GraphSession(
        session_id=session_id,
        kind="mlp",
        graph=spec,
        model=model,
        X=X,
        y=y,
        dataset_table=ds_table,
        meta={"dataset": ds_name, "name": spec.name},
    )


class SessionManager:
    """In-memory registry of active compiled neural-network sessions."""

    def __init__(self, max_sessions: int = 32) -> None:
        self._sessions: dict[str, GraphSession] = {}
        self._max_sessions = max_sessions

    def _register(self, session: GraphSession) -> GraphSession:
        if len(self._sessions) >= self._max_sessions:
            oldest = next(iter(self._sessions))
            del self._sessions[oldest]
        self._sessions[session.session_id] = session
        return session

    def create(self, spec: GraphSpec) -> GraphSession:
        session = compile_graph(spec)
        return self._register(session)

    def restore(
        self,
        spec: GraphSpec,
        dataset_table: DatasetTablePayload | None = None,
        model_weights: dict[str, Any] | None = None,
    ) -> GraphSession:
        if dataset_table is not None:
            for n in spec.nodes:
                if n.type in ("dataset", "pattern_bank"):
                    n.params["custom_table"] = dataset_table.model_dump()
                    break
        session = compile_graph(spec)
        if model_weights is not None:
            session.model.load_weights(model_weights)
            if session.kind == "mlp" and session.X is not None:
                assert isinstance(session.model, MLP)
                session.model.forward(session.X[:1])
        return self._register(session)

    def get(self, session_id: str) -> GraphSession:
        if session_id not in self._sessions:
            raise KeyError(f"Unknown session: {session_id!r}")
        return self._sessions[session_id]


def get_presets() -> list[dict[str, Any]]:
    """Return starter graphs where MLP, Kohonen, and Hopfield all share the Neuron/Bag building block."""
    return [
        {
            "id": "mlp_xor",
            "title": "MLP — XOR (Bag → Neuron)",
            "subtitle": "Input Bag(2) → Hidden Bag(6) → Output Neuron",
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
                        "type": "neuron",
                        "label": "Input Bag",
                        "x": 250,
                        "y": 145,
                        "params": {"units": 2, "rule": "input", "activation": "linear"},
                    },
                    {
                        "id": "h1",
                        "type": "neuron",
                        "label": "Hidden Bag",
                        "x": 450,
                        "y": 145,
                        "params": {"units": 6, "rule": "perceptron", "activation": "tanh"},
                    },
                    {
                        "id": "out1",
                        "type": "neuron",
                        "label": "Output",
                        "x": 650,
                        "y": 185,
                        "params": {
                            "units": 1,
                            "rule": "perceptron",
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
            "subtitle": "2 Input Neurons → 4 Hidden Neurons → Output Neuron",
            "kind": "mlp",
            "graph": {
                "name": "MLP Neuron-by-Neuron",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "XOR Table (4×3)",
                        "x": 35,
                        "y": 170,
                        "params": {"dataset": "xor_table", "n_samples": 4, "noise": 0.0, "seed": 42},
                    },
                    {
                        "id": "in1",
                        "type": "neuron",
                        "label": "x1",
                        "x": 235,
                        "y": 130,
                        "params": {"units": 1, "rule": "input", "activation": "linear"},
                    },
                    {
                        "id": "in2",
                        "type": "neuron",
                        "label": "x2",
                        "x": 235,
                        "y": 230,
                        "params": {"units": 1, "rule": "input", "activation": "linear"},
                    },
                    {
                        "id": "n1",
                        "type": "neuron",
                        "label": "h1",
                        "x": 430,
                        "y": 60,
                        "params": {"units": 1, "rule": "perceptron", "activation": "tanh"},
                    },
                    {
                        "id": "n2",
                        "type": "neuron",
                        "label": "h2",
                        "x": 430,
                        "y": 140,
                        "params": {"units": 1, "rule": "perceptron", "activation": "tanh"},
                    },
                    {
                        "id": "n3",
                        "type": "neuron",
                        "label": "h3",
                        "x": 430,
                        "y": 220,
                        "params": {"units": 1, "rule": "perceptron", "activation": "tanh"},
                    },
                    {
                        "id": "n4",
                        "type": "neuron",
                        "label": "h4",
                        "x": 430,
                        "y": 300,
                        "params": {"units": 1, "rule": "perceptron", "activation": "tanh"},
                    },
                    {
                        "id": "out1",
                        "type": "neuron",
                        "label": "Output",
                        "x": 635,
                        "y": 180,
                        "params": {
                            "units": 1,
                            "rule": "perceptron",
                            "activation": "sigmoid",
                            "learning_rate": 0.55,
                            "momentum": 0.6,
                        },
                    },
                ],
                "edges": [
                    {"id": "e0a", "source": "ds1", "target": "in1"},
                    {"id": "e0b", "source": "ds1", "target": "in2"},
                    {"id": "e1", "source": "in1", "target": "n1"},
                    {"id": "e2", "source": "in1", "target": "n2"},
                    {"id": "e3", "source": "in1", "target": "n3"},
                    {"id": "e4", "source": "in1", "target": "n4"},
                    {"id": "e5", "source": "in2", "target": "n1"},
                    {"id": "e6", "source": "in2", "target": "n2"},
                    {"id": "e7", "source": "in2", "target": "n3"},
                    {"id": "e8", "source": "in2", "target": "n4"},
                    {"id": "e9", "source": "n1", "target": "out1"},
                    {"id": "e10", "source": "n2", "target": "out1"},
                    {"id": "e11", "source": "n3", "target": "out1"},
                    {"id": "e12", "source": "n4", "target": "out1"},
                ],
            },
        },
        {
            "id": "mlp_circles",
            "title": "MLP — Concentric Circles",
            "subtitle": "Bag(2) → Bag(8) → Bag(4) → Neuron(1)",
            "kind": "mlp",
            "graph": {
                "name": "MLP Concentric Circles",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "Dataset (Circles)",
                        "x": 35,
                        "y": 165,
                        "params": {"dataset": "circles", "n_samples": 160, "noise": 0.07, "seed": 7},
                    },
                    {
                        "id": "in1",
                        "type": "neuron",
                        "label": "Input Bag",
                        "x": 235,
                        "y": 140,
                        "params": {"units": 2, "rule": "input", "activation": "linear"},
                    },
                    {
                        "id": "h1",
                        "type": "neuron",
                        "label": "Hidden 1",
                        "x": 420,
                        "y": 95,
                        "params": {"units": 8, "rule": "perceptron", "activation": "tanh"},
                    },
                    {
                        "id": "h2",
                        "type": "neuron",
                        "label": "Hidden 2",
                        "x": 605,
                        "y": 185,
                        "params": {"units": 4, "rule": "perceptron", "activation": "tanh"},
                    },
                    {
                        "id": "out1",
                        "type": "neuron",
                        "label": "Output",
                        "x": 790,
                        "y": 180,
                        "params": {
                            "units": 1,
                            "rule": "perceptron",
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
            "subtitle": "Input Bag(3) → Competitive Bag(100 · 10×10)",
            "kind": "kohonen",
            "graph": {
                "name": "Kohonen RGB Color Map",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "RGB Palette Data",
                        "x": 50,
                        "y": 170,
                        "params": {"dataset": "rgb_colors", "n_samples": 160, "seed": 42},
                    },
                    {
                        "id": "in_rgb",
                        "type": "neuron",
                        "label": "RGB Input",
                        "x": 270,
                        "y": 140,
                        "params": {"units": 3, "rule": "input", "activation": "linear"},
                    },
                    {
                        "id": "som1",
                        "type": "neuron",
                        "label": "Kohonen Bag (10×10)",
                        "x": 490,
                        "y": 140,
                        "params": {
                            "units": 100,
                            "rows": 10,
                            "cols": 10,
                            "rule": "competitive",
                            "activation": "distance",
                            "learning_rate": 0.5,
                            "neighborhood": "gaussian",
                        },
                    },
                    {
                        "id": "vis1",
                        "type": "visualizer",
                        "label": "U-Matrix & Map",
                        "x": 700,
                        "y": 170,
                        "params": {},
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "ds1", "target": "in_rgb"},
                    {"id": "e2", "source": "in_rgb", "target": "som1"},
                    {"id": "e3", "source": "som1", "target": "vis1"},
                ],
            },
        },
        {
            "id": "kohonen_2d",
            "title": "Kohonen SOM — 2D Topology",
            "subtitle": "2 Input Neurons → Competitive Bag(64 · 8×8)",
            "kind": "kohonen",
            "graph": {
                "name": "Kohonen 2D Mesh",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "2D Ring Data",
                        "x": 50,
                        "y": 175,
                        "params": {"dataset": "ring_2d", "n_samples": 180, "seed": 11},
                    },
                    {
                        "id": "in_x",
                        "type": "neuron",
                        "label": "x1",
                        "x": 265,
                        "y": 130,
                        "params": {"units": 1, "rule": "input", "activation": "linear"},
                    },
                    {
                        "id": "in_y",
                        "type": "neuron",
                        "label": "x2",
                        "x": 265,
                        "y": 230,
                        "params": {"units": 1, "rule": "input", "activation": "linear"},
                    },
                    {
                        "id": "som1",
                        "type": "neuron",
                        "label": "Kohonen Bag (8×8)",
                        "x": 485,
                        "y": 140,
                        "params": {
                            "units": 64,
                            "rows": 8,
                            "cols": 8,
                            "rule": "competitive",
                            "activation": "distance",
                            "learning_rate": 0.45,
                            "neighborhood": "gaussian",
                        },
                    },
                    {
                        "id": "vis1",
                        "type": "visualizer",
                        "label": "Mesh & U-Matrix",
                        "x": 700,
                        "y": 175,
                        "params": {},
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "ds1", "target": "in_x"},
                    {"id": "e2", "source": "ds1", "target": "in_y"},
                    {"id": "e3", "source": "in_x", "target": "som1"},
                    {"id": "e4", "source": "in_y", "target": "som1"},
                    {"id": "e5", "source": "som1", "target": "vis1"},
                ],
            },
        },
        {
            "id": "hopfield_5x5",
            "title": "Hopfield — 5×5 Associative Memory",
            "subtitle": "Patterns (T, X, O) → Recurrent Bag(25 · 5×5)",
            "kind": "hopfield",
            "graph": {
                "name": "Hopfield 5x5 Memory",
                "nodes": [
                    {
                        "id": "pb1",
                        "type": "pattern_bank",
                        "label": "Pattern Bank (T, X, O)",
                        "x": 65,
                        "y": 170,
                        "params": {"patterns": ["T", "X", "O"]},
                    },
                    {
                        "id": "hop1",
                        "type": "neuron",
                        "label": "Hopfield Bag (25)",
                        "x": 370,
                        "y": 140,
                        "params": {
                            "units": 25,
                            "rows": 5,
                            "cols": 5,
                            "rule": "hopfield",
                            "activation": "sign",
                            "initial_noise": 0.24,
                            "seed": 42,
                        },
                    },
                    {
                        "id": "vis1",
                        "type": "visualizer",
                        "label": "Attractor & Energy",
                        "x": 640,
                        "y": 170,
                        "params": {},
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "pb1", "target": "hop1"},
                    {"id": "e_rec", "source": "hop1", "target": "hop1"},
                    {"id": "e2", "source": "hop1", "target": "vis1"},
                ],
            },
        },
    ]
