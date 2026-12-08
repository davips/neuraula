"""Unit tests for unified Neuron/Synapse core, C99 native engine, and all three networks."""

import numpy as np

from neuraula.core.engine import backend_info
from neuraula.core.neuron import NeuralNetwork, Neuron, Synapse
from neuraula.models.datasets import make_hopfield_patterns, make_mlp_dataset, make_som_dataset
from neuraula.models.hopfield import HopfieldNetwork
from neuraula.models.kohonen import KohonenSOM
from neuraula.models.mlp import MLP


def test_native_c99_backend_active() -> None:
    info = backend_info()
    assert info["backend"] == "c99-native"
    assert info["native_c99"] is True


def test_all_models_share_neuron_and_synapse_building_blocks() -> None:
    mlp = MLP([2, 4, 1], seed=1)
    som = KohonenSOM(rows=4, cols=4, input_dim=3, seed=1)
    hop = HopfieldNetwork(rows=4, cols=4, seed=1)

    for net in (mlp, som, hop):
        assert isinstance(net, NeuralNetwork)
        assert all(isinstance(n, Neuron) for n in net.neurons)
        assert all(isinstance(s, Synapse) for s in net.synapses)

    assert mlp.num_neurons == 2 + 4 + 1
    assert mlp.num_synapses == 2 * 4 + 4 * 1

    assert som.num_neurons == 3 + 16
    assert som.num_synapses == 3 * 16

    assert hop.num_neurons == 16
    assert hop.num_synapses == 16 * 15  # symmetric, zero diagonal


def test_mlp_learns_xor_and_syncs_synapses() -> None:
    X, y = make_mlp_dataset("xor", n_samples=120, noise=0.06, seed=42)
    mlp = MLP(
        layer_sizes=[2, 6, 1],
        activations=["tanh", "sigmoid"],
        learning_rate=0.45,
        momentum=0.5,
        seed=42,
    )
    losses = mlp.train(X, y, epochs=250)
    assert losses[-1] < losses[0]
    assert mlp.accuracy >= 0.95

    # Verify synapse weights match compiled matrix
    exported = mlp.export_matrix_from_synapses(mlp.layers[0], mlp.layers[1])
    assert np.allclose(exported, mlp.weights[0])

    snap = mlp.snapshot(X[:1])
    assert snap["kind"] == "mlp"
    assert snap["backend"] == "c99-native"
    assert snap["num_neurons"] == 9
    assert snap["decision_boundary"] is not None


def test_kohonen_som_reduces_quantization_error_and_syncs_synapses() -> None:
    X, meta = make_som_dataset("rgb_colors", n_samples=120, seed=42)
    assert meta["input_dim"] == 3

    som = KohonenSOM(rows=6, cols=6, input_dim=3, learning_rate=0.5, seed=42)
    som.init_from_data(X)
    initial_qe = som.quantization_error(X)
    som.train(X, epochs=15, total_epochs=30)
    final_qe = som.quantization_error(X)

    assert final_qe < initial_qe
    # Verify competitive neuron incoming weights match SOM weight tensor
    n_0_0 = som.grid_neurons[0][0]
    assert np.allclose(n_0_0.incoming_weights(), som.weights[0, 0])

    umat = som.u_matrix()
    assert umat.shape == (6, 6)
    assert float(np.min(umat)) >= 0.0
    assert float(np.max(umat)) <= 1.0 + 1e-9


def test_hopfield_stores_and_recalls_patterns_with_monotonic_energy() -> None:
    bank = make_hopfield_patterns(["T", "X", "O"])
    net = HopfieldNetwork(rows=5, cols=5, seed=42)
    net.train(bank["patterns"], names=bank["names"])

    assert np.allclose(net.weights, net.weights.T)
    assert np.allclose(np.diag(net.weights), 0.0)

    target = np.array(bank["patterns"][0], dtype=np.int8)
    noisy = target.copy()
    noisy[[0, 6, 18]] *= -1

    recalled = net.recall(noisy, mode="async", max_steps=60)
    assert np.array_equal(recalled, target)
    assert [int(n.state) for n in net.hop_neurons] == target.tolist()

    energies = net.energy_history
    assert len(energies) >= 2
    for e_prev, e_next in zip(energies[:-1], energies[1:]):
        assert e_next <= e_prev + 1e-9
