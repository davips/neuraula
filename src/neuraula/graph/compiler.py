"""Compile a visual node-graph into a live MLP, Kohonen SOM, or Hopfield session.

Every neural network uses the same ordinary `Neuron` (`units=1`) and `Neuron Bag` (`units=N`)
structural building blocks. Algorithmic behavior arises from how those ordinary neurons/bags are
connected to reusable algorithmic operator elements:
  - `pattern_matcher`: Similarity/distance matching & Winner-Take-All BMU selection
  - `neighborhood`:    Topological lateral coupling across a bag of neurons (e.g. SOM Gaussian/Bubble)
  - `hebbian_rule`:    Correlational synaptic plasticity (e.g. Hopfield outer-product rule)
  - `backprop_rule`:   Supervised loss & gradient backpropagation (e.g. MLP MSE/BCE)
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

OPERATOR_NODE_TYPES = (
    "pattern_matcher",
    "neighborhood",
    "hebbian_rule",
    "backprop_rule",
)


class GraphCompilationError(ValueError):
    """Raised when a user's visual node-graph cannot be compiled into a valid network."""


def effective_units(node: NodeSpec) -> int:
    """Return the neuron count represented by an ordinary Neuron (1) or Neuron Bag (N)."""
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
    """Infer a 2D (rows, cols) arrangement for `total_units` neurons across 1+ ordinary bags/neurons."""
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


def _has_self_loop(spec: GraphSpec, node_id: str) -> bool:
    return any(e.source == node_id and e.target == node_id for e in spec.edges)


def _incident_nodes(spec: GraphSpec, node_id: str) -> list[NodeSpec]:
    node_map = {n.id: n for n in spec.nodes}
    res: list[NodeSpec] = []
    for e in spec.edges:
        if e.source == e.target:
            continue
        if e.source == node_id and e.target in node_map:
            res.append(node_map[e.target])
        elif e.target == node_id and e.source in node_map:
            res.append(node_map[e.source])
    return res


def _is_allowed_recurrent_self_edge(spec: GraphSpec, src_id: str, dst_id: str) -> bool:
    """Self-edges on ordinary Neuron/Bag nodes represent recurrent feedback synapses."""
    if src_id != dst_id:
        return False
    node_map = {n.id: n for n in spec.nodes}
    n = node_map.get(src_id)
    return n is not None and n.type in NEURAL_NODE_TYPES


def _topological_sort(spec: GraphSpec) -> list[NodeSpec]:
    """Return nodes in topological order (ignoring recurrent self-loops on neural blocks)."""
    node_map = {n.id: n for n in spec.nodes}
    indeg: dict[str, int] = {n.id: 0 for n in spec.nodes}
    adj: dict[str, list[str]] = {n.id: [] for n in spec.nodes}

    for e in spec.edges:
        if e.source not in node_map or e.target not in node_map:
            raise GraphCompilationError(f"Edge {e.id!r} references an unknown node.")
        if _is_allowed_recurrent_self_edge(spec, e.source, e.target):
            continue
        if e.source == e.target:
            raise GraphCompilationError(f"Self-loop detected on non-neural node {e.source!r}.")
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
            "Graph contains a feedforward cycle. Use a self-loop on a Neuron Bag (with Hebbian Rule) "
            "for recurrent associative memory, and keep feedforward stages acyclic."
        )
    return order


def _connected_component_from(spec: GraphSpec, start_id: str) -> list[NodeSpec]:
    """Return all nodes connected (directed forward or via attached operator blocks) to start_id."""
    topo = _topological_sort(spec)
    adj: dict[str, list[str]] = {n.id: [] for n in spec.nodes}
    node_map = {n.id: n for n in spec.nodes}
    for e in spec.edges:
        if e.source == e.target:
            continue
        adj[e.source].append(e.target)
        # Operator blocks (Neighborhood, Hebbian, Pattern Matcher, Backprop) may attach into a bag
        if node_map[e.source].type in OPERATOR_NODE_TYPES or node_map[e.target].type in OPERATOR_NODE_TYPES:
            adj[e.target].append(e.source)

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
    """Generate or return the editable dataset table for a Dataset (or legacy Pattern Bank) block."""
    custom = params.get("custom_table")
    if isinstance(custom, dict) and custom.get("columns") and custom.get("rows"):
        return {
            "columns": [str(c) for c in custom["columns"]],
            "rows": [[float(v) for v in row] for row in custom["rows"]],
            "has_target": bool(custom.get("has_target", False)),
            "row_labels": custom.get("row_labels"),
        }

    ds_name = str(params.get("dataset", "xor"))
    if node_type == "pattern_bank" or ds_name == "hopfield_patterns":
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
    """Adapt stored bipolar patterns if the user changed the total number of neurons in the bag."""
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
                    f"Competitive/SOM map expects at least {in_dim} feature columns, got {mat.shape[1]}."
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

        for n in self.graph.nodes:
            if n.type in ("dataset", "pattern_bank"):
                n.params["custom_table"] = self.dataset_table
                break

        return self.state_payload()

    def export_full_state(self) -> dict[str, Any]:
        """Export complete project state including graph, dataset table, and execution weights."""
        return {
            "schema_version": "1.1",
            "name": self.graph.name,
            "kind": self.kind,
            "includes_weights": True,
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
        next_seed = (
            int(self.graph.global_seed)
            if self.graph.global_seed is not None
            else int(np.random.default_rng().integers(0, 2**31 - 1))
        )
        if self.kind == "mlp":
            assert isinstance(self.model, MLP)
            self.model.reset(seed=next_seed)
        elif self.kind == "kohonen":
            assert isinstance(self.model, KohonenSOM)
            self.model.seed = next_seed
            if self.X is not None:
                self.model.init_from_data(self.X)
            else:
                self.model.reset(seed=next_seed)
        elif self.kind == "hopfield":
            assert isinstance(self.model, HopfieldNetwork)
            self.model.seed = next_seed
            self.model._rng = np.random.default_rng(next_seed)
            if self.model.stored_patterns:
                self.model.set_state(self.model.stored_patterns[0])
        return self.state_payload()


def _resolve_global_seed(spec: GraphSpec, fallback: int = 42) -> int:
    """Use spec.global_seed when deterministic, or draw a fresh random seed when None."""
    if spec.global_seed is None:
        return int(np.random.default_rng().integers(0, 2**31 - 1))
    return int(spec.global_seed)


def compile_graph(spec: GraphSpec) -> GraphSession:
    """Validate and compile a visual GraphSpec of ordinary Neurons/Bags + Operators."""
    if not spec.nodes:
        raise GraphCompilationError("Canvas is empty. Add nodes or load a starter preset.")

    topo = _topological_sort(spec)
    session_id = uuid.uuid4().hex[:12]

    data_nodes = [n for n in topo if n.type in ("dataset", "pattern_bank")]
    if not data_nodes:
        raise GraphCompilationError(
            "Add a Dataset block and connect it to your Neurons / Neuron Bags."
        )
    data_node = data_nodes[0]
    component = _connected_component_from(spec, data_node.id)
    comp_ids = {n.id for n in component}

    neural_nodes = [n for n in component if n.type in NEURAL_NODE_TYPES]
    if not neural_nodes:
        raise GraphCompilationError(
            "Connect your Dataset block to at least one Neuron or Neuron Bag."
        )

    matchers = [n for n in component if n.type == "pattern_matcher"]
    neighborhoods = [n for n in component if n.type == "neighborhood"]
    hebbians = [n for n in component if n.type == "hebbian_rule"]
    backprops = [n for n in component if n.type == "backprop_rule"]

    has_legacy_hop = any(
        n.type == "hopfield_memory" or n.params.get("rule") == "hopfield" for n in neural_nodes
    )
    has_recurrent_bags = any(_has_self_loop(spec, n.id) for n in neural_nodes)
    has_legacy_som = any(
        n.type == "kohonen_grid" or n.params.get("rule") == "competitive" for n in neural_nodes
    )

    # ------------------------------------------------------------------
    # 1. Associative / Recurrent Hebbian Pipeline (Hopfield)
    #    Triggered by: `hebbian_rule` operator OR recurrent self-loop on Neuron Bag(s)
    # ------------------------------------------------------------------
    if hebbians or has_recurrent_bags or has_legacy_hop:
        # Identify which ordinary Neuron/Bag nodes participate in the recurrent memory:
        hop_nodes = [
            n
            for n in neural_nodes
            if _has_self_loop(spec, n.id)
            or n.type == "hopfield_memory"
            or n.params.get("rule") == "hopfield"
            or any(nb.type == "hebbian_rule" for nb in _incident_nodes(spec, n.id))
        ]
        if not hop_nodes:
            hop_nodes = [neural_nodes[-1]]

        total_units = sum(effective_units(n) for n in hop_nodes)
        if total_units < 2:
            raise GraphCompilationError(
                "Recurrent associative memory requires at least 2 neurons (e.g. a Neuron Bag of 25 or 2+ Neurons)."
            )
        rows, cols = infer_grid_shape(total_units, hop_nodes)
        hebb_op = hebbians[0] if hebbians else hop_nodes[0]
        seed = _resolve_global_seed(spec, int(hebb_op.params.get("seed", data_node.params.get("seed", 42))))
        noise = float(
            hebb_op.params.get("initial_noise", hop_nodes[0].params.get("initial_noise", 0.24))
        )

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
    # 2. Pattern-Matching / Competitive / Kohonen SOM Pipeline
    #    Triggered by: `pattern_matcher` (and optional `neighborhood`) connected to ordinary Neuron Bag(s)
    # ------------------------------------------------------------------
    if matchers or neighborhoods or has_legacy_som:
        # Determine which ordinary Neuron/Bag blocks are the map neurons vs input neurons:
        map_nodes: list[NodeSpec] = []
        if matchers:
            matcher_ids = {m.id for m in matchers}
            # Targets of Pattern Matcher (`Pattern Matcher -> Bag`), or if Pattern Matcher attaches sideways
            targets = [
                n
                for n in neural_nodes
                if any(e.source in matcher_ids and e.target == n.id for e in spec.edges)
            ]
            if targets:
                map_nodes = targets
        if not map_nodes and neighborhoods:
            neigh_ids = {nb.id for nb in neighborhoods}
            map_nodes = [
                n
                for n in neural_nodes
                if any(
                    (e.source in neigh_ids and e.target == n.id)
                    or (e.target in neigh_ids and e.source == n.id)
                    for e in spec.edges
                )
            ]
        if not map_nodes and has_legacy_som:
            map_nodes = [
                n
                for n in neural_nodes
                if n.type == "kohonen_grid" or n.params.get("rule") == "competitive"
            ]
        if not map_nodes:
            map_nodes = [neural_nodes[-1]]

        map_ids = {n.id for n in map_nodes}
        in_nodes = [n for n in neural_nodes if n.id not in map_ids]

        ds_name = str(data_node.params.get("dataset", "rgb_colors"))
        if ds_name not in ("rgb_colors", "blobs_2d", "ring_2d", "square_2d"):
            ds_name = "rgb_colors"
        n_samples = int(data_node.params.get("n_samples", 160))
        seed = _resolve_global_seed(spec, int(data_node.params.get("seed", 42)))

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
                    f"Input neurons/bag total {in_units} units, but dataset has {X.shape[1]} features."
                )

        total_map_units = sum(effective_units(n) for n in map_nodes)
        if total_map_units < 2:
            raise GraphCompilationError(
                "Pattern-matched competitive map requires at least 2 neurons in the target Neuron Bag."
            )
        rows, cols = infer_grid_shape(total_map_units, map_nodes)

        matcher_op = matchers[0] if matchers else None
        neigh_op = neighborhoods[0] if neighborhoods else None
        fallback_node = map_nodes[0]

        lr = float(
            (neigh_op.params.get("learning_rate") if neigh_op else None)
            or (matcher_op.params.get("learning_rate") if matcher_op else None)
            or fallback_node.params.get("learning_rate", 0.5)
        )

        if neigh_op is not None:
            neighborhood = str(neigh_op.params.get("neighborhood", "gaussian"))
            if neighborhood not in ("gaussian", "bubble"):
                neighborhood = "gaussian"
            raw_sig = neigh_op.params.get("sigma")
            sigma = float(raw_sig) if raw_sig is not None else None
        elif has_legacy_som and not matchers:
            neighborhood = str(fallback_node.params.get("neighborhood", "gaussian"))
            raw_sig = fallback_node.params.get("sigma")
            sigma = float(raw_sig) if raw_sig is not None else None
        else:
            # Pattern Matcher alone (without Neighborhood operator) -> pure Winner-Take-All (BMU only)!
            neighborhood = "bubble"
            sigma = 0.5

        model = KohonenSOM(
            rows=rows,
            cols=cols,
            input_dim=X.shape[1],
            learning_rate=lr,
            sigma=sigma,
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
            meta={
                **meta,
                "name": spec.name,
                "has_neighborhood": bool(neigh_op or has_legacy_som),
                "metric": str(matcher_op.params.get("metric", "euclidean")) if matcher_op else "euclidean",
            },
        )

    # ------------------------------------------------------------------
    # 3. Feedforward Supervised Pipeline (MLP)
    #    Ordinary Neurons & Bags arranged in depth stages (+ optional `backprop_rule`)
    # ------------------------------------------------------------------
    ds_name = str(data_node.params.get("dataset", "xor"))
    if ds_name not in ("xor_table", "xor", "circles", "moons", "linear", "spiral"):
        ds_name = "xor"
    n_samples = int(data_node.params.get("n_samples", 120))
    noise = float(data_node.params.get("noise", 0.08))
    seed = _resolve_global_seed(spec, int(data_node.params.get("seed", 42)))

    custom_tbl = data_node.params.get("custom_table")
    if isinstance(custom_tbl, dict) and custom_tbl.get("rows") and custom_tbl.get("columns"):
        mat = np.asarray(custom_tbl["rows"], dtype=np.float64)
        cols_list = [str(c) for c in custom_tbl["columns"]]
        if mat.shape[1] < 2:
            raise GraphCompilationError(
                "Supervised feedforward dataset requires at least 2 columns (features + target y)."
            )
        X = mat[:, :-1]
        y = mat[:, -1:]
        ds_table = build_dataset_table(X, y=y, feature_names=cols_list[:-1])
    else:
        X, y = make_mlp_dataset(ds_name, n_samples=n_samples, noise=noise, seed=seed)
        ds_table = build_dataset_table(X, y=y, feature_names=["x1", "x2"])

    depth: dict[str, int] = {data_node.id: 0}
    for node in topo:
        if node.id == data_node.id or node.id not in comp_ids:
            continue
        if node.type in OPERATOR_NODE_TYPES:
            continue
        parent_depths = [
            depth[e.source]
            for e in spec.edges
            if e.target == node.id and e.source in depth and e.source != e.target
        ]
        if parent_depths:
            depth[node.id] = max(parent_depths) + 1

    grouped: dict[int, list[NodeSpec]] = {}
    for n in neural_nodes:
        if n.id in depth:
            grouped.setdefault(depth[n.id], []).append(n)
    sorted_depths = sorted(grouped.keys())
    if len(sorted_depths) < 1:
        raise GraphCompilationError(
            "Connect at least one Neuron or Neuron Bag from the Dataset."
        )

    layer_sizes: list[int] = []
    activations: list[str] = []
    learning_rate = float(data_node.params.get("learning_rate", 0.4))
    momentum = float(data_node.params.get("momentum", 0.5))

    if backprops:
        bp = backprops[0]
        learning_rate = float(bp.params.get("learning_rate", learning_rate))
        momentum = float(bp.params.get("momentum", momentum))

    # Determine whether stage 0 is an explicit pass-through input layer (units == n_features and linear)
    # or already Layer 1 (computing neurons receiving weights directly from Dataset features).
    first_grp = grouped[sorted_depths[0]]
    first_units = sum(effective_units(n) for n in first_grp)
    first_is_passthrough = (
        len(sorted_depths) >= 2
        and (
            any(n.type == "input_layer" for n in first_grp)
            or (
                first_units == X.shape[1]
                and all(str(n.params.get("activation", "tanh")) == "linear" for n in first_grp)
            )
        )
    )

    node_layer_map: dict[str, int] = {}
    node_unit_offset: dict[str, int] = {}

    if first_is_passthrough:
        layer_sizes.append(X.shape[1])
        offset = 0
        for n in first_grp:
            node_layer_map[n.id] = 0
            node_unit_offset[n.id] = offset
            offset += effective_units(n)
        compute_depths = sorted_depths[1:]
    else:
        # Dataset itself supplies X.shape[1] input features directly into Layer 1!
        layer_sizes.append(int(X.shape[1]))
        node_layer_map[data_node.id] = 0
        node_unit_offset[data_node.id] = 0
        compute_depths = sorted_depths

    if not compute_depths:
        raise GraphCompilationError(
            "Connect at least one computing Neuron or Neuron Bag from the Dataset."
        )

    for c_idx, d in enumerate(compute_depths):
        grp = grouped[d]
        is_last = c_idx == len(compute_depths) - 1
        units = sum(effective_units(n) for n in grp)
        if is_last:
            units = max(1, y.shape[1] if y is not None else 1)
        layer_idx = c_idx + 1
        offset = 0
        for n in grp:
            node_layer_map[n.id] = layer_idx
            node_unit_offset[n.id] = offset
            offset += effective_units(n)
        if not backprops:
            for n in grp:
                if "learning_rate" in n.params:
                    learning_rate = float(n.params["learning_rate"])
                if "momentum" in n.params:
                    momentum = float(n.params["momentum"])
        default_act = "sigmoid" if is_last else "tanh"
        act = str(grp[0].params.get("activation", default_act))
        if act not in ("linear", "sigmoid", "tanh", "relu"):
            act = default_act
        layer_sizes.append(units)
        activations.append(act)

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
        meta={
            "dataset": ds_name,
            "name": spec.name,
            "node_layer_map": node_layer_map,
            "node_unit_offset": node_unit_offset,
        },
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
    """Starter presets built strictly from ordinary Neurons/Bags + reusable algorithmic elements."""
    return [
        {
            "id": "mlp_xor",
            "title": "MLP — XOR (Dataset → Hidden → Out)",
            "subtitle": "XOR → Hidden → Output → Error / Backprop",
            "kind": "mlp",
            "graph": {
                "name": "MLP XOR",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "XOR Dataset",
                        "x": 30,
                        "y": 175,
                        "params": {"dataset": "xor", "n_samples": 120, "noise": 0.08, "seed": 42},
                    },
                    {
                        "id": "b_hid",
                        "type": "neuron",
                        "label": "Hidden",
                        "x": 330,
                        "y": 135,
                        "params": {"units": 6, "activation": "tanh"},
                    },
                    {
                        "id": "n_out",
                        "type": "neuron",
                        "label": "Output",
                        "x": 560,
                        "y": 185,
                        "params": {"units": 1, "activation": "sigmoid"},
                    },
                    {
                        "id": "op_bp",
                        "type": "backprop_rule",
                        "label": "Error / Backprop",
                        "x": 740,
                        "y": 182,
                        "params": {"loss": "mse", "learning_rate": 0.45, "momentum": 0.5},
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "ds1", "target": "b_hid"},
                    {"id": "e2", "source": "b_hid", "target": "n_out"},
                    {"id": "e3", "source": "n_out", "target": "op_bp"},
                ],
            },
        },
        {
            "id": "mlp_neurons",
            "title": "MLP — Neuron-by-Neuron (4×3 XOR)",
            "subtitle": "2 Neurons → 4 Neurons → 1 Neuron → Backprop",
            "kind": "mlp",
            "graph": {
                "name": "MLP Neuron-by-Neuron",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "XOR Table (4×3)",
                        "x": 25,
                        "y": 175,
                        "params": {"dataset": "xor_table", "n_samples": 4, "noise": 0.0, "seed": 42},
                    },
                    {
                        "id": "in1",
                        "type": "neuron",
                        "label": "x1",
                        "x": 310,
                        "y": 115,
                        "params": {"units": 1, "activation": "linear"},
                    },
                    {
                        "id": "in2",
                        "type": "neuron",
                        "label": "x2",
                        "x": 310,
                        "y": 245,
                        "params": {"units": 1, "activation": "linear"},
                    },
                    {
                        "id": "n1",
                        "type": "neuron",
                        "label": "h1",
                        "x": 500,
                        "y": 40,
                        "params": {"units": 1, "activation": "tanh"},
                    },
                    {
                        "id": "n2",
                        "type": "neuron",
                        "label": "h2",
                        "x": 500,
                        "y": 135,
                        "params": {"units": 1, "activation": "tanh"},
                    },
                    {
                        "id": "n3",
                        "type": "neuron",
                        "label": "h3",
                        "x": 500,
                        "y": 230,
                        "params": {"units": 1, "activation": "tanh"},
                    },
                    {
                        "id": "n4",
                        "type": "neuron",
                        "label": "h4",
                        "x": 500,
                        "y": 325,
                        "params": {"units": 1, "activation": "tanh"},
                    },
                    {
                        "id": "out1",
                        "type": "neuron",
                        "label": "Out",
                        "x": 690,
                        "y": 185,
                        "params": {"units": 1, "activation": "sigmoid"},
                    },
                    {
                        "id": "op_bp",
                        "type": "backprop_rule",
                        "label": "Error / Backprop",
                        "x": 840,
                        "y": 182,
                        "params": {"loss": "mse", "learning_rate": 0.55, "momentum": 0.6},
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
                    {"id": "e13", "source": "out1", "target": "op_bp"},
                ],
            },
        },
        {
            "id": "mlp_circles",
            "title": "MLP — Concentric Circles",
            "subtitle": "Bag(2) → Bag(8) → Bag(4) → Neuron(1) → Backprop",
            "kind": "mlp",
            "graph": {
                "name": "MLP Concentric Circles",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "Circles Dataset",
                        "x": 25,
                        "y": 170,
                        "params": {"dataset": "circles", "n_samples": 160, "noise": 0.07, "seed": 7},
                    },
                    {
                        "id": "in1",
                        "type": "neuron",
                        "label": "Input",
                        "x": 300,
                        "y": 140,
                        "params": {"units": 2, "activation": "linear"},
                    },
                    {
                        "id": "h1",
                        "type": "neuron",
                        "label": "Hidden 1",
                        "x": 475,
                        "y": 95,
                        "params": {"units": 8, "activation": "tanh"},
                    },
                    {
                        "id": "h2",
                        "type": "neuron",
                        "label": "Hidden 2",
                        "x": 650,
                        "y": 185,
                        "params": {"units": 4, "activation": "tanh"},
                    },
                    {
                        "id": "out1",
                        "type": "neuron",
                        "label": "Out",
                        "x": 825,
                        "y": 185,
                        "params": {"units": 1, "activation": "sigmoid"},
                    },
                    {
                        "id": "op_bp",
                        "type": "backprop_rule",
                        "label": "Error / Backprop",
                        "x": 965,
                        "y": 182,
                        "params": {"loss": "mse", "learning_rate": 0.35, "momentum": 0.5},
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "ds1", "target": "in1"},
                    {"id": "e2", "source": "in1", "target": "h1"},
                    {"id": "e3", "source": "h1", "target": "h2"},
                    {"id": "e4", "source": "h2", "target": "out1"},
                    {"id": "e5", "source": "out1", "target": "op_bp"},
                ],
            },
        },
        {
            "id": "kohonen_rgb",
            "title": "Kohonen SOM — RGB Colors",
            "subtitle": "RGB → Pattern Matcher → Neurons + Neighborhood",
            "kind": "kohonen",
            "graph": {
                "name": "Kohonen RGB Color Map",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "RGB Dataset",
                        "x": 30,
                        "y": 175,
                        "params": {"dataset": "rgb_colors", "n_samples": 160, "seed": 42},
                    },
                    {
                        "id": "op_match",
                        "type": "pattern_matcher",
                        "label": "Pattern Matcher",
                        "x": 330,
                        "y": 182,
                        "params": {"metric": "euclidean", "competition": "wta"},
                    },
                    {
                        "id": "b_map",
                        "type": "neuron",
                        "label": "Map",
                        "x": 640,
                        "y": 135,
                        "params": {"units": 100, "rows": 10, "cols": 10, "activation": "linear"},
                    },
                    {
                        "id": "op_neigh",
                        "type": "neighborhood",
                        "label": "Neighborhood",
                        "x": 590,
                        "y": 360,
                        "params": {"neighborhood": "gaussian", "learning_rate": 0.5},
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "ds1", "target": "op_match"},
                    {"id": "e2", "source": "op_match", "target": "b_map"},
                    {"id": "e3", "source": "op_neigh", "target": "b_map"},
                ],
            },
        },
        {
            "id": "kohonen_2d",
            "title": "Kohonen SOM — 2D Topology",
            "subtitle": "2 Neurons → Pattern Matcher → Bag(64) + Neighborhood",
            "kind": "kohonen",
            "graph": {
                "name": "Kohonen 2D Mesh",
                "nodes": [
                    {
                        "id": "ds1",
                        "type": "dataset",
                        "label": "2D Ring Data",
                        "x": 25,
                        "y": 175,
                        "params": {"dataset": "ring_2d", "n_samples": 180, "seed": 11},
                    },
                    {
                        "id": "in_x",
                        "type": "neuron",
                        "label": "x1",
                        "x": 300,
                        "y": 115,
                        "params": {"units": 1, "activation": "linear"},
                    },
                    {
                        "id": "in_y",
                        "type": "neuron",
                        "label": "x2",
                        "x": 300,
                        "y": 245,
                        "params": {"units": 1, "activation": "linear"},
                    },
                    {
                        "id": "op_match",
                        "type": "pattern_matcher",
                        "label": "Pattern Matcher",
                        "x": 465,
                        "y": 182,
                        "params": {"metric": "euclidean", "competition": "wta"},
                    },
                    {
                        "id": "b_map",
                        "type": "neuron",
                        "label": "Map",
                        "x": 760,
                        "y": 135,
                        "params": {"units": 64, "rows": 8, "cols": 8, "activation": "linear"},
                    },
                    {
                        "id": "op_neigh",
                        "type": "neighborhood",
                        "label": "Neighborhood",
                        "x": 710,
                        "y": 360,
                        "params": {"neighborhood": "gaussian", "learning_rate": 0.45},
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "ds1", "target": "in_x"},
                    {"id": "e2", "source": "ds1", "target": "in_y"},
                    {"id": "e3", "source": "in_x", "target": "op_match"},
                    {"id": "e4", "source": "in_y", "target": "op_match"},
                    {"id": "e5", "source": "op_match", "target": "b_map"},
                    {"id": "e6", "source": "op_neigh", "target": "b_map"},
                ],
            },
        },
        {
            "id": "hopfield_5x5",
            "title": "Hopfield — Associative Memory",
            "subtitle": "Patterns → Neurons (↻) + Hebbian Rule",
            "kind": "hopfield",
            "graph": {
                "name": "Hopfield 5x5 Memory",
                "nodes": [
                    {
                        "id": "ds_pat",
                        "type": "dataset",
                        "label": "Patterns (T, X, O)",
                        "x": 35,
                        "y": 175,
                        "params": {"dataset": "hopfield_patterns", "patterns": ["T", "X", "O"]},
                    },
                    {
                        "id": "b_mem",
                        "type": "neuron",
                        "label": "Memory",
                        "x": 380,
                        "y": 135,
                        "params": {"units": 25, "rows": 5, "cols": 5, "activation": "sign"},
                    },
                    {
                        "id": "op_hebb",
                        "type": "hebbian_rule",
                        "label": "Hebbian Rule",
                        "x": 330,
                        "y": 360,
                        "params": {"rule": "outer_product", "initial_noise": 0.24, "seed": 42},
                    },
                ],
                "edges": [
                    {"id": "e1", "source": "ds_pat", "target": "b_mem"},
                    {"id": "e_rec", "source": "b_mem", "target": "b_mem"},
                    {"id": "e_hebb", "source": "op_hebb", "target": "b_mem"},
                ],
            },
        },
    ]
