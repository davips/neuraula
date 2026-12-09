"""Multi-Layer Perceptron (MLP) built from unified Neuron/Synapse blocks + C99 native engine."""

from __future__ import annotations

from typing import Any

import numpy as np

from neuraula.core.engine import backend_info, mlp_train_epochs_fast
from neuraula.core.neuron import NeuralNetwork, Neuron


def _activate(z: np.ndarray, name: str) -> np.ndarray:
    if name == "sigmoid":
        zc = np.clip(z, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-zc))
    if name == "tanh":
        return np.tanh(z)
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "linear":
        return z
    raise ValueError(f"Unsupported activation: {name!r}")


def _activate_deriv(z: np.ndarray, a: np.ndarray, name: str) -> np.ndarray:
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a * a
    if name == "relu":
        return (z > 0.0).astype(np.float64)
    if name == "linear":
        return np.ones_like(z)
    raise ValueError(f"Unsupported activation: {name!r}")


class MLP(NeuralNetwork):
    """Multi-Layer Perceptron composed of Neuron and Synapse building blocks."""

    def __init__(
        self,
        layer_sizes: list[int],
        activations: list[str] | None = None,
        learning_rate: float = 0.25,
        momentum: float = 0.4,
        seed: int = 42,
    ) -> None:
        super().__init__(name="MLP")
        if len(layer_sizes) < 2:
            raise ValueError("MLP requires at least 2 layers (input and output).")
        if any(s < 1 for s in layer_sizes):
            raise ValueError("All layer sizes must be positive integers.")

        self.layer_sizes = list(layer_sizes)
        n_transitions = len(layer_sizes) - 1
        if activations is None:
            self.activations = ["tanh"] * (n_transitions - 1) + ["sigmoid"]
        else:
            if len(activations) != n_transitions:
                raise ValueError(
                    f"Expected {n_transitions} activations for {len(layer_sizes)} layers, "
                    f"got {len(activations)}."
                )
            self.activations = list(activations)

        self.learning_rate = float(learning_rate)
        self.momentum = float(momentum)
        self.seed = int(seed)

        # Build the Neuron & Synapse graph
        self.layers: list[list[Neuron]] = []
        for l_idx, size in enumerate(self.layer_sizes):
            layer_neurons: list[Neuron] = []
            kind = "input" if l_idx == 0 else "perceptron"
            act = "linear" if l_idx == 0 else self.activations[l_idx - 1]
            for u_idx in range(size):
                n = self.add_neuron(
                    neuron_id=f"L{l_idx}_N{u_idx}",
                    kind=kind,
                    activation=act,
                    bias=0.0,
                    layer=l_idx,
                )
                layer_neurons.append(n)
            self.layers.append(layer_neurons)

        for l_idx in range(n_transitions):
            for src in self.layers[l_idx]:
                for dst in self.layers[l_idx + 1]:
                    self.connect(src, dst, weight=0.0, trainable=True)

        # Contiguous compiled buffers for fast execution
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self._vel_w: list[np.ndarray] = []
        self._vel_b: list[np.ndarray] = []
        self.epoch: int = 0
        self.loss_history: list[float] = []
        self.accuracy: float = 0.0
        self.converged: bool = False
        self.stop_reason: str | None = None
        self._last_activations: list[np.ndarray] = []
        self._last_zs: list[np.ndarray] = []

        self.reset(seed=self.seed)

    def _sync_buffers_to_neurons(self) -> None:
        """Synchronize compiled matrix weights, biases, and mean states into Neuron/Synapse objects."""
        for l_idx, w in enumerate(self.weights):
            self.sync_matrix_to_synapses(self.layers[l_idx], self.layers[l_idx + 1], w)
            b_vec = self.biases[l_idx][0]
            for j, neuron in enumerate(self.layers[l_idx + 1]):
                neuron.bias = float(b_vec[j])

        if len(self._last_activations) == len(self.layers):
            for l_idx, a in enumerate(self._last_activations):
                mean_a = np.mean(a, axis=0)
                for j, neuron in enumerate(self.layers[l_idx]):
                    neuron.state = float(mean_a[j])

    def reset(self, seed: int | None = None) -> None:
        """Re-initialize weights, biases, momentum buffers, and training history."""
        if seed is not None:
            self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        self.weights = []
        self.biases = []
        self._vel_w = []
        self._vel_b = []
        for idx, (fan_in, fan_out) in enumerate(zip(self.layer_sizes[:-1], self.layer_sizes[1:])):
            act = self.activations[idx]
            scale = np.sqrt(2.0 / fan_in) if act == "relu" else np.sqrt(2.0 / (fan_in + fan_out))
            w = rng.normal(0.0, scale, size=(fan_in, fan_out))
            b = np.zeros((1, fan_out), dtype=np.float64)
            self.weights.append(w)
            self.biases.append(b)
            self._vel_w.append(np.zeros_like(w))
            self._vel_b.append(np.zeros_like(b))

        self.epoch = 0
        self.loss_history = []
        self.accuracy = 0.0
        self.converged = False
        self.stop_reason = None
        self._last_activations = [np.zeros((1, s), dtype=np.float64) for s in self.layer_sizes]
        self._last_zs = []
        self._sync_buffers_to_neurons()

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Run a forward pass and sync activations to Neuron states."""
        a = np.atleast_2d(np.asarray(X, dtype=np.float64))
        activations = [a]
        zs = []
        for w, b, act_name in zip(self.weights, self.biases, self.activations):
            z = a @ w + b
            a = _activate(z, act_name)
            zs.append(z)
            activations.append(a)
        self._last_activations = activations
        self._last_zs = zs
        return a

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict outputs for input batch X."""
        return self.forward(X)

    def _train_epoch_numpy(self, X_arr: np.ndarray, y_arr: np.ndarray) -> float:
        out = self.forward(X_arr)
        n = X_arr.shape[0]
        err = out - y_arr
        loss = float(np.mean(err * err))

        delta = (2.0 / n) * err * _activate_deriv(
            self._last_zs[-1], self._last_activations[-1], self.activations[-1]
        )
        grad_w: list[np.ndarray] = [np.empty(0)] * len(self.weights)
        grad_b: list[np.ndarray] = [np.empty(0)] * len(self.biases)

        for i in range(len(self.weights) - 1, -1, -1):
            grad_w[i] = self._last_activations[i].T @ delta
            grad_b[i] = np.sum(delta, axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.weights[i].T) * _activate_deriv(
                    self._last_zs[i - 1], self._last_activations[i], self.activations[i - 1]
                )

        for i in range(len(self.weights)):
            self._vel_w[i] = self.momentum * self._vel_w[i] - self.learning_rate * grad_w[i]
            self._vel_b[i] = self.momentum * self._vel_b[i] - self.learning_rate * grad_b[i]
            self.weights[i] += self._vel_w[i]
            self.biases[i] += self._vel_b[i]

        self.epoch += 1
        self.loss_history.append(loss)
        if y_arr.shape[1] == 1:
            preds = (out >= 0.5).astype(np.float64)
            self.accuracy = float(np.mean(preds == (y_arr >= 0.5)))
        else:
            self.accuracy = float(np.mean(np.argmax(out, axis=1) == np.argmax(y_arr, axis=1)))
        return loss

    def train_epoch(self, X: np.ndarray, y: np.ndarray) -> float:
        """Perform one full-batch backpropagation update and return MSE loss."""
        return self.train(X, y, epochs=1)[-1]

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int = 100) -> list[float]:
        """Train for multiple epochs using the compiled C99 kernel (or NumPy fallback)."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        y_arr = np.atleast_2d(np.asarray(y, dtype=np.float64))
        if y_arr.shape[0] != X_arr.shape[0] and y_arr.shape[1] == X_arr.shape[0]:
            y_arr = y_arr.T

        n_epochs = int(epochs)
        native_res = mlp_train_epochs_fast(
            self.layer_sizes,
            self.activations,
            X_arr,
            y_arr,
            self.weights,
            self.biases,
            self._vel_w,
            self._vel_b,
            self.learning_rate,
            self.momentum,
            n_epochs,
        )

        if native_res is not None:
            losses, acc = native_res
            self.epoch += n_epochs
            self.loss_history.extend(losses)
            self.accuracy = acc
            self.forward(X_arr[:1])
            self._sync_buffers_to_neurons()
            self._check_stuck()
            return losses

        losses = [self._train_epoch_numpy(X_arr, y_arr) for _ in range(n_epochs)]
        self._sync_buffers_to_neurons()
        self._check_stuck()
        return losses

    def _check_stuck(self) -> None:
        """Detect target convergence, NaN divergence, or loss plateau (stuck training)."""
        if not self.loss_history:
            return
        last = self.loss_history[-1]
        if not np.isfinite(last):
            self.converged = True
            self.stop_reason = "Diverged (non-finite loss)"
            return
        if last <= 1e-6:
            self.converged = True
            self.stop_reason = "Target loss reached"
            return
        if len(self.loss_history) >= 60:
            window = self.loss_history[-50:]
            span = max(window) - min(window)
            delta = abs(window[0] - window[-1])
            if span < 1e-5 and delta < 1e-6:
                self.converged = True
                self.stop_reason = "Loss plateau (stuck)"

    def decision_boundary(
        self,
        x_min: float = -1.6,
        x_max: float = 1.6,
        y_min: float = -1.6,
        y_max: float = 1.6,
        resolution: int = 32,
    ) -> dict[str, Any] | None:
        """Evaluate output probabilities on a 2D grid (for 2-input MLPs)."""
        if self.layer_sizes[0] != 2:
            return None
        xs = np.linspace(x_min, x_max, resolution)
        ys = np.linspace(y_min, y_max, resolution)
        xx, yy = np.meshgrid(xs, ys)
        grid = np.column_stack([xx.ravel(), yy.ravel()])
        saved_act = self._last_activations
        saved_z = self._last_zs
        preds = self.forward(grid)[:, 0].reshape(resolution, resolution)
        self._last_activations = saved_act
        self._last_zs = saved_z
        return {
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max,
            "resolution": resolution,
            "values": np.round(preds, 4).tolist(),
        }

    def snapshot(self, sample_input: np.ndarray | None = None) -> dict[str, Any]:
        """Return a JSON-serializable state snapshot for live visualization."""
        if sample_input is not None:
            self.forward(np.atleast_2d(sample_input))
            self._sync_buffers_to_neurons()
        mean_acts = [
            np.round(np.mean(a, axis=0), 4).tolist()
            for a in self._last_activations
        ]
        return {
            "kind": "mlp",
            "backend": backend_info()["backend"],
            "num_neurons": self.num_neurons,
            "num_synapses": self.num_synapses,
            "layer_sizes": self.layer_sizes,
            "activations": self.activations,
            "learning_rate": self.learning_rate,
            "momentum": self.momentum,
            "epoch": self.epoch,
            "loss": self.loss_history[-1] if self.loss_history else None,
            "accuracy": round(self.accuracy, 4),
            "converged": self.converged,
            "stop_reason": self.stop_reason,
            "loss_history": [float(f"{v:.6g}") for v in self.loss_history[-300:]],
            "weights": [np.round(w, 4).tolist() for w in self.weights],
            "biases": [np.round(b[0], 4).tolist() for b in self.biases],
            "neuron_activations": mean_acts,
            "decision_boundary": self.decision_boundary(),
        }

    def export_weights(self) -> dict[str, Any]:
        """Export full-precision weights, biases, velocities, and training history."""
        return {
            "kind": "mlp",
            "layer_sizes": list(self.layer_sizes),
            "activations": list(self.activations),
            "learning_rate": self.learning_rate,
            "momentum": self.momentum,
            "seed": self.seed,
            "epoch": self.epoch,
            "accuracy": self.accuracy,
            "loss_history": list(self.loss_history),
            "weights": [w.tolist() for w in self.weights],
            "biases": [b.tolist() for b in self.biases],
            "vel_w": [vw.tolist() for vw in self._vel_w],
            "vel_b": [vb.tolist() for vb in self._vel_b],
        }

    def load_weights(self, state: dict[str, Any]) -> None:
        """Restore full-precision weights, biases, velocities, and training history."""
        if "weights" in state:
            self.weights = [np.asarray(w, dtype=np.float64) for w in state["weights"]]
        if "biases" in state:
            self.biases = [np.atleast_2d(np.asarray(b, dtype=np.float64)) for b in state["biases"]]
        if "vel_w" in state and len(state["vel_w"]) == len(self.weights):
            self._vel_w = [np.asarray(vw, dtype=np.float64) for vw in state["vel_w"]]
        else:
            self._vel_w = [np.zeros_like(w) for w in self.weights]
        if "vel_b" in state and len(state["vel_b"]) == len(self.biases):
            self._vel_b = [np.atleast_2d(np.asarray(vb, dtype=np.float64)) for vb in state["vel_b"]]
        else:
            self._vel_b = [np.zeros_like(b) for b in self.biases]
        self.epoch = int(state.get("epoch", self.epoch))
        self.accuracy = float(state.get("accuracy", self.accuracy))
        if "loss_history" in state:
            self.loss_history = [float(v) for v in state["loss_history"]]
        self._sync_buffers_to_neurons()
