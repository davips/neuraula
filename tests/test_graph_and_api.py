"""Tests for visual node-graph compilation and FastAPI studio endpoints."""

import pytest
from fastapi.testclient import TestClient

from neuraula.graph.compiler import GraphCompilationError, compile_graph, get_presets
from neuraula.graph.schema import EdgeSpec, GraphSpec, NodeSpec
from neuraula.web.app import create_app


def test_all_presets_compile_and_train() -> None:
    for preset in get_presets():
        spec = GraphSpec.model_validate(preset["graph"])
        session = compile_graph(spec)
        assert session.kind == preset["kind"]
        state = session.train(epochs=3)
        assert state["kind"] == preset["kind"]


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
            NodeSpec(id="in1", type="input_layer", params={"units": 2}),
            NodeSpec(id="bag1", type="dense_layer", params={"units": 3, "activation": "tanh"}),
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
            NodeSpec(id="a", type="dense_layer"),
            NodeSpec(id="b", type="dense_layer"),
        ],
        edges=[
            EdgeSpec(id="e1", source="a", target="b"),
            EdgeSpec(id="e2", source="b", target="a"),
        ],
    )
    with pytest.raises(GraphCompilationError, match="cycle"):
        compile_graph(spec)


def test_fastapi_studio_end_to_end() -> None:
    client = TestClient(create_app())

    # Serve frontend HTML
    resp = client.get("/")
    assert resp.status_code == 200
    assert "NeurAula" in resp.text

    # List presets
    presets = client.get("/api/presets").json()["presets"]
    assert len(presets) >= 5

    # Build & train MLP XOR preset
    mlp_preset = next(p for p in presets if p["id"] == "mlp_xor")
    built = client.post("/api/session/build", json=mlp_preset["graph"])
    assert built.status_code == 200
    sid = built.json()["session_id"]

    trained = client.post(f"/api/session/{sid}/train", json={"epochs": 40})
    assert trained.status_code == 200
    assert trained.json()["model"]["epoch"] == 40

    pred = client.post(f"/api/session/{sid}/predict", json={"inputs": [0.8, -0.8]})
    assert pred.status_code == 200
    assert len(pred.json()["output"]) == 1

    # Build & recall Hopfield preset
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
