"""Tests for unified Neuron/Bag compilation, editable dataset tables, weight export/restore, and APIs."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neuraula.graph.compiler import GraphCompilationError, compile_graph, get_presets
from neuraula.graph.schema import EdgeSpec, GraphSpec, NodeSpec
from neuraula.web.app import create_app


def test_all_presets_use_unified_neuron_blocks_and_train() -> None:
    allowed_types = {"dataset", "pattern_bank", "neuron", "visualizer"}
    for preset in get_presets():
        spec = GraphSpec.model_validate(preset["graph"])
        assert {n.type for n in spec.nodes}.issubset(allowed_types)
        session = compile_graph(spec)
        assert session.kind == preset["kind"]
        state = session.train(epochs=3)
        assert state["kind"] == preset["kind"]
        assert "dataset_table" in state
        assert len(state["dataset_table"]["columns"]) >= 2
        assert len(state["dataset_table"]["rows"]) >= 3


def test_kohonen_built_from_single_neurons_and_bags_compiles_and_trains() -> None:
    spec = GraphSpec(
        name="Kohonen From Universal Neurons",
        nodes=[
            NodeSpec(id="ds", type="dataset", params={"dataset": "blobs_2d", "n_samples": 40}),
            NodeSpec(id="in_x", type="neuron", params={"units": 1, "rule": "input"}),
            NodeSpec(id="in_y", type="neuron", params={"units": 1, "rule": "input"}),
            NodeSpec(id="c1", type="neuron", params={"units": 3, "rule": "competitive"}),
            NodeSpec(id="c2", type="neuron", params={"units": 1, "rule": "competitive"}),
            NodeSpec(id="c3", type="neuron", params={"units": 2, "rule": "competitive"}),
        ],
        edges=[
            EdgeSpec(id="e1", source="ds", target="in_x"),
            EdgeSpec(id="e2", source="ds", target="in_y"),
            EdgeSpec(id="e3", source="in_x", target="c1"),
            EdgeSpec(id="e4", source="in_y", target="c1"),
            EdgeSpec(id="e5", source="in_x", target="c2"),
            EdgeSpec(id="e6", source="in_y", target="c3"),
        ],
    )
    session = compile_graph(spec)
    assert session.kind == "kohonen"
    state = session.train(epochs=10)
    # 3 + 1 + 2 = 6 competitive neurons -> 2x3 SOM lattice + 2 input neurons = 8 total neurons
    assert state["model"]["rows"] * state["model"]["cols"] == 6
    assert state["model"]["num_neurons"] == 8
    assert state["model"]["epoch"] == 10


def test_hopfield_built_from_multiple_neuron_bags_and_single_neurons() -> None:
    spec = GraphSpec(
        name="Hopfield From Universal Neurons",
        nodes=[
            NodeSpec(id="pb", type="pattern_bank", params={"patterns": ["T", "X"]}),
            NodeSpec(id="h_bag", type="neuron", params={"units": 7, "rule": "hopfield", "initial_noise": 0.2}),
            NodeSpec(id="h_n1", type="neuron", params={"units": 1, "rule": "hopfield"}),
            NodeSpec(id="h_n2", type="neuron", params={"units": 1, "rule": "hopfield"}),
        ],
        edges=[
            EdgeSpec(id="e1", source="pb", target="h_bag"),
            EdgeSpec(id="e2", source="pb", target="h_n1"),
            EdgeSpec(id="e3", source="pb", target="h_n2"),
            EdgeSpec(id="e_rec", source="h_bag", target="h_bag"),
        ],
    )
    session = compile_graph(spec)
    assert session.kind == "hopfield"
    state = session.train(epochs=15)
    assert state["model"]["n_neurons"] == 9
    assert state["model"]["rows"] == 3
    assert state["model"]["cols"] == 3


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


def test_mixed_layer_to_neuron_fanin_compiles_and_trains() -> None:
    spec = GraphSpec(
        name="Layer to Neuron Fan-In",
        nodes=[
            NodeSpec(id="ds", type="dataset", params={"dataset": "xor", "n_samples": 80}),
            NodeSpec(id="in1", type="input_layer", params={"units": 2}),
            NodeSpec(id="h1", type="dense_layer", params={"units": 5, "activation": "tanh"}),
            NodeSpec(id="out1", type="neuron", params={"activation": "sigmoid"}),
        ],
        edges=[
            EdgeSpec(id="e1", source="ds", target="in1"),
            EdgeSpec(id="e2", source="in1", target="h1"),
            EdgeSpec(id="e3", source="h1", target="out1"),
        ],
    )
    session = compile_graph(spec)
    assert session.kind == "mlp"
    state = session.train(epochs=30)
    assert state["model"]["layer_sizes"] == [2, 5, 1]
    assert state["model"]["epoch"] == 30


def test_mixed_bag_and_single_neurons_in_same_layer() -> None:
    spec = GraphSpec(
        name="Mixed Bag + Single Neurons",
        nodes=[
            NodeSpec(id="ds", type="dataset", params={"dataset": "xor", "n_samples": 80}),
            NodeSpec(id="in1", type="neuron", params={"units": 2, "rule": "input"}),
            NodeSpec(id="bag1", type="neuron", params={"units": 3, "activation": "tanh"}),
            NodeSpec(id="n1", type="neuron", params={"units": 1, "activation": "tanh"}),
            NodeSpec(id="n2", type="neuron", params={"units": 1, "activation": "tanh"}),
            NodeSpec(id="out1", type="neuron", params={"units": 1, "activation": "sigmoid"}),
        ],
        edges=[
            EdgeSpec(id="e1", source="ds", target="in1"),
            EdgeSpec(id="e2", source="in1", target="bag1"),
            EdgeSpec(id="e3", source="in1", target="n1"),
            EdgeSpec(id="e4", source="in1", target="n2"),
            EdgeSpec(id="e5", source="bag1", target="out1"),
            EdgeSpec(id="e6", source="n1", target="out1"),
            EdgeSpec(id="e7", source="n2", target="out1"),
        ],
    )
    session = compile_graph(spec)
    assert session.kind == "mlp"
    state = session.train(epochs=15)
    assert state["model"]["layer_sizes"] == [2, 5, 1]
    assert state["model"]["epoch"] == 15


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


def test_editable_dataset_preview_update_and_full_state_weight_restore() -> None:
    client = TestClient(create_app())

    # Preview compact 4x3 XOR truth table
    prev = client.post(
        "/api/dataset/preview",
        json={"node_type": "dataset", "params": {"dataset": "xor_table"}},
    )
    assert prev.status_code == 200
    tbl = prev.json()["dataset_table"]
    assert tbl["columns"] == ["x1", "x2", "y"]
    assert len(tbl["rows"]) == 4

    # Build MLP, edit a cell in dataset table, train, export full weights, and restore
    presets = client.get("/api/presets").json()["presets"]
    mlp_preset = next(p for p in presets if p["id"] == "mlp_xor")
    built = client.post("/api/session/build", json=mlp_preset["graph"])
    assert built.status_code == 200
    sid = built.json()["session_id"]

    # Edit cell [0][0] via PUT /api/session/{sid}/dataset
    ds_tbl = built.json()["dataset_table"]
    ds_tbl["rows"][0][0] = 0.4321
    upd = client.put(f"/api/session/{sid}/dataset", json=ds_tbl)
    assert upd.status_code == 200
    assert upd.json()["dataset"]["X"][0][0] == pytest.approx(0.4321, abs=1e-4)

    # Train 60 epochs and export full state including weights
    client.post(f"/api/session/{sid}/train", json={"epochs": 60})
    pred_before = client.post(f"/api/session/{sid}/predict", json={"inputs": [0.7, -0.7]}).json()["output"]

    exported = client.get(f"/api/session/{sid}/export")
    assert exported.status_code == 200
    exp_json = exported.json()
    assert exp_json["model_weights"]["epoch"] == 60
    assert len(exp_json["model_weights"]["weights"]) == 2

    # Restore into a brand-new session and verify identical weights & prediction
    restored = client.post(
        "/api/session/restore",
        json={
            "graph": exp_json["graph"],
            "dataset_table": exp_json["dataset_table"],
            "model_weights": exp_json["model_weights"],
        },
    )
    assert restored.status_code == 200
    rsid = restored.json()["session_id"]
    assert rsid != sid
    assert restored.json()["model"]["epoch"] == 60
    pred_after = client.post(f"/api/session/{rsid}/predict", json={"inputs": [0.7, -0.7]}).json()["output"]
    assert np.allclose(pred_before, pred_after)


def test_fastapi_studio_end_to_end() -> None:
    client = TestClient(create_app())

    resp = client.get("/")
    assert resp.status_code == 200
    assert "NeurAula" in resp.text

    cfg = client.get("/api/config")
    assert cfg.status_code == 200
    assert "google_client_id" in cfg.json()

    presets = client.get("/api/presets").json()["presets"]
    assert len(presets) >= 6

    # Build, train, export & restore Kohonen preset
    som_preset = next(p for p in presets if p["id"] == "kohonen_rgb")
    s_built = client.post("/api/session/build", json=som_preset["graph"])
    assert s_built.status_code == 200
    s_sid = s_built.json()["session_id"]
    client.post(f"/api/session/{s_sid}/train", json={"epochs": 5})
    s_exp = client.get(f"/api/session/{s_sid}/export").json()
    s_res = client.post(
        "/api/session/restore",
        json={"graph": s_exp["graph"], "model_weights": s_exp["model_weights"]},
    )
    assert s_res.status_code == 200
    assert s_res.json()["model"]["epoch"] == 5

    # Build, recall, export & restore Hopfield preset
    hop_preset = next(p for p in presets if p["id"] == "hopfield_5x5")
    h_built = client.post("/api/session/build", json=hop_preset["graph"])
    assert h_built.status_code == 200
    h_sid = h_built.json()["session_id"]

    corrupted = client.post(
        f"/api/session/{h_sid}/hopfield/state",
        json={"pattern_index": 1, "corrupt_noise": 0.12},
    )
    assert corrupted.status_code == 200

    recalled = client.post(
        f"/api/session/{h_sid}/hopfield/recall",
        json={"mode": "async", "until_converged": True},
    )
    assert recalled.status_code == 200
    assert recalled.json()["model"]["converged"] is True

    h_exp = client.get(f"/api/session/{h_sid}/export").json()
    h_res = client.post(
        "/api/session/restore",
        json={"graph": h_exp["graph"], "model_weights": h_exp["model_weights"]},
    )
    assert h_res.status_code == 200
    assert h_res.json()["model"]["converged"] is True
