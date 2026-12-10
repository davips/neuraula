"""Tests for uniform Neuron/Bag + Algorithmic Elements, auto-save, net-state save, and OAuth2 PKCE."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neuraula.graph.compiler import GraphCompilationError, compile_graph, get_presets
from neuraula.graph.schema import EdgeSpec, GraphSpec, NodeSpec
from neuraula.web.app import create_app
from neuraula.web.storage_and_oauth import ProjectStoreAndDriveSync, save_oauth_client_config


def test_all_presets_use_ordinary_neuron_bags_and_reusable_operators() -> None:
    allowed_types = {
        "dataset",
        "neuron",
        "pattern_matcher",
        "neighborhood",
        "hebbian_rule",
        "backprop_rule",
    }
    for preset in get_presets():
        spec = GraphSpec.model_validate(preset["graph"])
        assert {n.type for n in spec.nodes}.issubset(allowed_types)
        # Ensure ordinary neuron bags carry no specialized 'rule' attribute
        for n in spec.nodes:
            if n.type == "neuron":
                assert "rule" not in n.params
        session = compile_graph(spec)
        assert session.kind == preset["kind"]
        state = session.train(epochs=3)
        assert state["kind"] == preset["kind"]


def test_ordinary_bag_with_pattern_matcher_alone_vs_with_neighborhood() -> None:
    # 1. Ordinary Bag(16) + Pattern Matcher ONLY -> pure Winner-Take-All (sigma=0.5, bubble)
    wta_spec = GraphSpec(
        name="WTA Only",
        nodes=[
            NodeSpec(id="ds", type="dataset", params={"dataset": "blobs_2d", "n_samples": 40}),
            NodeSpec(id="in_bag", type="neuron", params={"units": 2}),
            NodeSpec(id="match", type="pattern_matcher", params={"metric": "euclidean", "competition": "wta"}),
            NodeSpec(id="map_bag", type="neuron", params={"units": 16}),
        ],
        edges=[
            EdgeSpec(id="e1", source="ds", target="in_bag"),
            EdgeSpec(id="e2", source="in_bag", target="match"),
            EdgeSpec(id="e3", source="match", target="map_bag"),
        ],
    )
    wta_session = compile_graph(wta_spec)
    assert wta_session.kind == "kohonen"
    assert wta_session.meta["has_neighborhood"] is False
    wta_state = wta_session.train(epochs=5)
    assert wta_state["model"]["neighborhood"] == "bubble"
    assert wta_state["model"]["sigma"] == pytest.approx(0.5)

    # 2. Same ordinary Bag(16) + Pattern Matcher + Neighborhood -> full Kohonen SOM
    som_spec = GraphSpec(
        name="Full SOM",
        nodes=[
            *wta_spec.nodes,
            NodeSpec(id="neigh", type="neighborhood", params={"neighborhood": "gaussian", "learning_rate": 0.45}),
        ],
        edges=[
            *wta_spec.edges,
            EdgeSpec(id="e4", source="neigh", target="map_bag"),
        ],
    )
    som_session = compile_graph(som_spec)
    assert som_session.kind == "kohonen"
    assert som_session.meta["has_neighborhood"] is True
    som_state = som_session.train(epochs=5)
    assert som_state["model"]["neighborhood"] == "gaussian"
    assert som_state["model"]["rows"] == 4
    assert som_state["model"]["cols"] == 4


def test_ordinary_bag_with_recurrent_loop_and_hebbian_rule_compiles_hopfield() -> None:
    spec = GraphSpec(
        name="Associative Bag + Hebbian",
        nodes=[
            NodeSpec(id="ds", type="dataset", params={"dataset": "hopfield_patterns", "patterns": ["T", "X"]}),
            NodeSpec(id="bag1", type="neuron", params={"units": 7, "activation": "sign"}),
            NodeSpec(id="n1", type="neuron", params={"units": 1, "activation": "sign"}),
            NodeSpec(id="n2", type="neuron", params={"units": 1, "activation": "sign"}),
            NodeSpec(id="hebb", type="hebbian_rule", params={"initial_noise": 0.2}),
        ],
        edges=[
            EdgeSpec(id="e1", source="ds", target="bag1"),
            EdgeSpec(id="e2", source="ds", target="n1"),
            EdgeSpec(id="e3", source="ds", target="n2"),
            EdgeSpec(id="e_loop", source="bag1", target="bag1"),
            EdgeSpec(id="e_h1", source="hebb", target="bag1"),
            EdgeSpec(id="e_h2", source="hebb", target="n1"),
            EdgeSpec(id="e_h3", source="hebb", target="n2"),
        ],
    )
    session = compile_graph(spec)
    assert session.kind == "hopfield"
    state = session.train(epochs=15)
    assert state["model"]["n_neurons"] == 9


def test_individual_neuron_graph_compiles_and_trains() -> None:
    spec = GraphSpec(
        name="Custom Neuron Graph",
        nodes=[
            NodeSpec(id="ds", type="dataset", params={"dataset": "xor", "n_samples": 80}),
            NodeSpec(id="n_in1", type="neuron", params={"activation": "linear"}),
            NodeSpec(id="n_in2", type="neuron", params={"activation": "linear"}),
            NodeSpec(id="n_h1", type="neuron", params={"activation": "tanh"}),
            NodeSpec(id="n_h2", type="neuron", params={"activation": "tanh"}),
            NodeSpec(id="n_h3", type="neuron", params={"activation": "tanh"}),
            NodeSpec(id="n_out", type="neuron", params={"activation": "sigmoid"}),
        ],
        edges=[
            EdgeSpec(id="e1", source="ds", target="n_in1"),
            EdgeSpec(id="e2", source="ds", target="n_in2"),
            EdgeSpec(id="e3", source="n_in1", target="n_h1"),
            EdgeSpec(id="e4", source="n_in1", target="n_h2"),
            EdgeSpec(id="e5", source="n_in2", target="n_h3"),
            EdgeSpec(id="e6", source="n_h1", target="n_out"),
            EdgeSpec(id="e7", source="n_h2", target="n_out"),
            EdgeSpec(id="e8", source="n_h3", target="n_out"),
        ],
    )
    session = compile_graph(spec)
    assert session.kind == "mlp"
    state = session.train(epochs=20)
    assert state["model"]["layer_sizes"] == [2, 3, 1]
    assert state["model"]["epoch"] == 20


def test_dataset_connects_directly_to_hidden_bag_or_single_perceptron() -> None:
    # Dataset (2 features) -> Bag(6) -> Output(1) compiles to [2, 6, 1] without requiring a 2-unit input bag
    mlp_spec = GraphSpec(
        name="Direct Dataset to Hidden Bag",
        nodes=[
            NodeSpec(id="ds", type="dataset", params={"dataset": "xor", "n_samples": 60}),
            NodeSpec(id="h1", type="neuron", params={"units": 6, "activation": "tanh"}),
            NodeSpec(id="out1", type="neuron", params={"units": 1, "activation": "sigmoid"}),
        ],
        edges=[
            EdgeSpec(id="e1", source="ds", target="h1"),
            EdgeSpec(id="e2", source="h1", target="out1"),
        ],
    )
    sess = compile_graph(mlp_spec)
    assert sess.kind == "mlp"
    st = sess.train(epochs=15)
    assert st["model"]["layer_sizes"] == [2, 6, 1]

    # Single-layer Perceptron: Dataset (2 features) -> Neuron(1) compiles to [2, 1]
    perc_spec = GraphSpec(
        name="Single Layer Perceptron",
        nodes=[
            NodeSpec(id="ds", type="dataset", params={"dataset": "linear", "n_samples": 40}),
            NodeSpec(id="out1", type="neuron", params={"units": 1, "activation": "sigmoid"}),
        ],
        edges=[EdgeSpec(id="e1", source="ds", target="out1")],
    )
    p_sess = compile_graph(perc_spec)
    assert p_sess.kind == "mlp"
    p_st = p_sess.train(epochs=15)
    assert p_st["model"]["layer_sizes"] == [2, 1]


def test_global_seed_deterministic_vs_nondeterministic_and_stuck_detection() -> None:
    base_nodes = [
        NodeSpec(id="ds", type="dataset", params={"dataset": "xor_table", "n_samples": 4}),
        NodeSpec(id="h1", type="neuron", params={"units": 4, "activation": "tanh"}),
        NodeSpec(id="out1", type="neuron", params={"units": 1, "activation": "sigmoid"}),
        NodeSpec(id="bp", type="backprop_rule", params={"learning_rate": 0.0, "momentum": 0.0}),
    ]
    base_edges = [
        EdgeSpec(id="e1", source="ds", target="h1"),
        EdgeSpec(id="e2", source="h1", target="out1"),
        EdgeSpec(id="e3", source="out1", target="bp"),
    ]

    # Deterministic global_seed=7 produces identical initial weights
    s1 = compile_graph(GraphSpec(name="Det1", global_seed=7, nodes=base_nodes, edges=base_edges))
    s2 = compile_graph(GraphSpec(name="Det2", global_seed=7, nodes=base_nodes, edges=base_edges))
    assert np.allclose(s1.model.weights[0], s2.model.weights[0])

    # Nondeterministic global_seed=None produces different random weights across compiles
    r1 = compile_graph(GraphSpec(name="Rand1", global_seed=None, nodes=base_nodes, edges=base_edges))
    r2 = compile_graph(GraphSpec(name="Rand2", global_seed=None, nodes=base_nodes, edges=base_edges))
    assert not np.allclose(r1.model.weights[0], r2.model.weights[0])

    # Stuck detection: with lr=0.0, loss is completely flat -> MLP detects plateau and sets converged=True
    st = s1.train(epochs=70)
    assert st["model"]["converged"] is True
    assert st["model"]["stop_reason"] is not None


def test_cycle_detection_raises_compilation_error() -> None:
    spec = GraphSpec(
        name="Cyclic",
        nodes=[
            NodeSpec(id="a", type="neuron", params={"units": 3}),
            NodeSpec(id="b", type="neuron", params={"units": 3}),
        ],
        edges=[
            EdgeSpec(id="e1", source="a", target="b"),
            EdgeSpec(id="e2", source="b", target="a"),
        ],
    )
    with pytest.raises(GraphCompilationError, match="cycle"):
        compile_graph(spec)


def test_autosave_and_save_execution_store_nothing_on_server(tmp_path: Path) -> None:
    client = TestClient(create_app(data_dir=tmp_path))
    presets = client.get("/api/presets").json()["presets"]
    mlp_graph = next(p for p in presets if p["id"] == "mlp_xor")["graph"]

    # 1. Auto-save graph & config without login succeeds and writes nothing to server disk
    auto_res = client.post(
        "/api/projects/autosave",
        json={"name": "My XOR Auto", "graph": mlp_graph, "ui_config": {"theme": "dark"}},
    )
    assert auto_res.status_code == 200
    assert auto_res.json()["status"] == "ok"
    assert auto_res.json()["saved_to_drive"] is False
    assert list(tmp_path.iterdir()) == []

    # 2. Clicking "Save Net State" WITHOUT login and EVEN BEFORE clicking Build Graph (or with stale session_id)
    save_unbuilt = client.post(
        "/api/projects/save-execution",
        json={"name": "My XOR Auto", "session_id": "stale_or_missing", "graph": mlp_graph},
    )
    assert save_unbuilt.status_code == 200
    sid = save_unbuilt.json()["session_id"]

    # 3. Train 50 epochs, export net execution state for browser storage, and verify zero server files written
    client.post(f"/api/session/{sid}/train", json={"epochs": 50})
    pred_before = client.post(f"/api/session/{sid}/predict", json={"inputs": [0.8, -0.8]}).json()["output"]

    save_trained = client.post(
        "/api/projects/save-execution",
        json={"name": "My XOR Auto", "session_id": sid, "graph": mlp_graph},
    )
    assert save_trained.status_code == 200
    assert save_trained.json()["saved_to_drive"] is False
    payload = save_trained.json()["exported_payload"]
    assert payload["includes_weights"] is True
    assert payload["model_weights"]["epoch"] == 50
    assert list(tmp_path.iterdir()) == []

    # Server /api/projects only lists Drive projects (no local server storage)
    listing = client.get("/api/projects").json()
    assert listing == {"drive": []}
    assert client.get("/api/projects/local/anything.neuraula.json").status_code == 404

    # Restoring the browser-stored exported payload reproduces exact predictions
    restored = client.post(
        "/api/session/restore",
        json={"graph": payload["graph"], "model_weights": payload["model_weights"]},
    )
    assert restored.status_code == 200
    rsid = restored.json()["session_id"]
    pred_after = client.post(f"/api/session/{rsid}/predict", json={"inputs": [0.8, -0.8]}).json()["output"]
    assert np.allclose(pred_before, pred_after)


def test_google_oauth2_pkce_flow_url_generation(tmp_path: Path) -> None:
    save_oauth_client_config("test-client-id.apps.googleusercontent.com", data_dir=tmp_path)
    store = ProjectStoreAndDriveSync(data_dir=tmp_path)
    assert store.auth_status()["configured"] is True
    url = store.start_oauth_flow(redirect_uri="http://127.0.0.1:8000/api/auth/google/callback")
    assert url.startswith("https://accounts.google.com/o/oauth2/v2/auth?")
    assert "code_challenge_method=S256" in url
    assert "prompt=select_account" in url
    assert "drive.file" in url


def test_fastapi_studio_end_to_end(tmp_path: Path) -> None:
    client = TestClient(create_app(data_dir=tmp_path))

    resp = client.get("/")
    assert resp.status_code == 200
    assert "Pattern Matcher" in resp.text
    assert "Save Net State" in resp.text

    presets = client.get("/api/presets").json()["presets"]
    hop_preset = next(p for p in presets if p["id"] == "hopfield_5x5")
    h_built = client.post("/api/session/build", json=hop_preset["graph"])
    assert h_built.status_code == 200
    h_sid = h_built.json()["session_id"]

    recalled = client.post(
        f"/api/session/{h_sid}/hopfield/recall",
        json={"mode": "async", "until_converged": True},
    )
    assert recalled.status_code == 200
    assert recalled.json()["model"]["converged"] is True
