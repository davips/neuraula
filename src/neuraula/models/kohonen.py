"""Kohonen Self-Organizing Map (SOM) built from unified Neuron/Synapse blocks + C99 native engine."""

from __future__ import annotations

from typing import Any

import numpy as np

from neuraula.core.engine import backend_info, som_train_epochs_fast
from neuraula.core.neuron import NeuralNetwork, Neuron


class KohonenSOM(NeuralNetwork):
    """2D Kohonen SOM composed of input Neurons wired to a lattice of competitive Neurons."""

    def __init__(
        self,
        rows: int = 8,
        cols: int = 8,
        input_dim: int = 3,
        learning_rate: float = 0.5,
        sigma: float | None = None,
        neighborhood: str = "gaussian",
        seed: int = 42,
    ) -> None:
        super().__init__(name="KohonenSOM")
        if rows < 1 or cols < 1 or (rows * cols) < 2:
            raise ValueError("Kohonen SOM must contain at least 2 competitive neurons.")
        if input_dim < 1:
            raise ValueError("input_dim must be positive.")
        if neighborhood not in ("gaussian", "bubble"):
            raise ValueError("neighborhood must be 'gaussian' or 'bubble'.")

        self.rows = int(rows)
        self.cols = int(cols)
        self.input_dim = int(input_dim)
        self.initial_lr = float(learning_rate)
        self.initial_sigma = float(sigma) if sigma is not None else max(rows, cols) / 2.0
        self.neighborhood = neighborhood
        self.seed = int(seed)

        # Build the Neuron & Synapse graph
        self.input_neurons: list[Neuron] = [
            self.add_neuron(f"in_{d}", kind="input", activation="linear", layer=0)
            for d in range(self.input_dim)
        ]
        self.grid_neurons: list[list[Neuron]] = []
        self.flat_competitive_neurons: list[Neuron] = []
        for r in range(self.rows):
            row_neurons: list[Neuron] = []
            for c in range(self.cols):
                n = self.add_neuron(
                    f"som_{r}_{c}",
                    kind="competitive",
                    activation="distance",
                    layer=1,
                    grid_coord=(r, c),
                )
                row_neurons.append(n)
                self.flat_competitive_neurons.append(n)
                for src in self.input_neurons:
                    self.connect(src, n, weight=0.0, trainable=True)
            self.grid_neurons.append(row_neurons)

        rr, cc = np.meshgrid(np.arange(self.rows), np.arange(self.cols), indexing="ij")
        self._grid_coords = np.stack([rr, cc], axis=-1).astype(np.float64)

        self.weights: np.ndarray = np.empty(0)
        self.epoch: int = 0
        self.step_count: int = 0
        self.qe_history: list[float] = []
        self.last_bmu: tuple[int, int] | None = None
        self.current_lr: float = self.initial_lr
        self.current_sigma: float = self.initial_sigma
        self.converged: bool = False
        self.stop_reason: str | None = None
        self._rng = np.random.default_rng(self.seed)

        self.reset(seed=self.seed)

    def _sync_buffers_to_neurons(self) -> None:
        """Synchronize prototype weight tensor back into input->competitive Synapses."""
        # weights shape: (rows, cols, input_dim) -> transpose to (input_dim, rows * cols)
        mat = self.weights.reshape(self.rows * self.cols, self.input_dim).T
        self.sync_matrix_to_synapses(self.input_neurons, self.flat_competitive_neurons, mat)
        for n in self.flat_competitive_neurons:
            n.state = 0.0
        if self.last_bmu is not None:
            r, c = self.last_bmu
            self.grid_neurons[r][c].state = 1.0

    def reset(self, seed: int | None = None, low: float = 0.0, high: float = 1.0) -> None:
        """Re-initialize SOM prototype weights and training state."""
        if seed is not None:
            self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.weights = self._rng.uniform(low, high, size=(self.rows, self.cols, self.input_dim))
        self.epoch = 0
        self.step_count = 0
        self.qe_history = []
        self.last_bmu = None
        self.current_lr = self.initial_lr
        self.current_sigma = self.initial_sigma
        self.converged = False
        self.stop_reason = None
        self._sync_buffers_to_neurons()

    def init_from_data(self, X: np.ndarray) -> None:
        """Initialize prototype weights within the bounding box of input data X."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        lo = np.min(X_arr, axis=0)
        hi = np.max(X_arr, axis=0)
        self._rng = np.random.default_rng(self.seed)
        self.weights = self._rng.uniform(lo, hi, size=(self.rows, self.cols, self.input_dim))
        self.epoch = 0
        self.step_count = 0
        self.qe_history = []
        self.last_bmu = None
        self.current_lr = self.initial_lr
        self.current_sigma = self.initial_sigma
        self.converged = False
        self.stop_reason = None
        self._sync_buffers_to_neurons()

    def find_bmu(self, x: np.ndarray) -> tuple[int, int]:
        """Return (row, col) of the Best Matching Unit for vector x."""
        diff = self.weights - x.reshape(1, 1, -1)
        dists_sq = np.sum(diff * diff, axis=-1)
        flat_idx = int(np.argmin(dists_sq))
        return divmod(flat_idx, self.cols)

    def train_sample(self, x: np.ndarray, progress: float = 0.0) -> tuple[int, int]:
        """Update map weights for a single sample at normalized progress in [0, 1]."""
        p = float(np.clip(progress, 0.0, 1.0))
        lr = max(0.01, self.initial_lr * np.exp(-2.5 * p))
        sigma = max(0.5, self.initial_sigma * np.exp(-2.5 * p))
        self.current_lr = float(lr)
        self.current_sigma = float(sigma)

        bmu_r, bmu_c = self.find_bmu(x)
        bmu_coord = np.array([bmu_r, bmu_c], dtype=np.float64)
        grid_dist_sq = np.sum((self._grid_coords - bmu_coord) ** 2, axis=-1)

        if self.neighborhood == "gaussian":
            influence = np.exp(-grid_dist_sq / (2.0 * sigma * sigma))
        else:
            influence = (grid_dist_sq <= sigma * sigma).astype(np.float64)

        self.weights += lr * influence[:, :, None] * (x.reshape(1, 1, -1) - self.weights)
        self.step_count += 1
        self.last_bmu = (bmu_r, bmu_c)
        return bmu_r, bmu_c

    def quantization_error(self, X: np.ndarray) -> float:
        """Compute mean Euclidean distance from each sample to its BMU."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        flat_w = self.weights.reshape(-1, self.input_dim)
        dists = np.linalg.norm(X_arr[:, None, :] - flat_w[None, :, :], axis=-1)
        return float(np.mean(np.min(dists, axis=1)))

    def train_epoch(self, X: np.ndarray, total_epochs: int = 60) -> float:
        """Train one full pass over dataset X and return quantization error."""
        return self.train(X, epochs=1, total_epochs=total_epochs)[-1]

    def train(self, X: np.ndarray, epochs: int = 30, total_epochs: int = 60) -> list[float]:
        """Train for multiple epochs using the native C99 kernel (or NumPy fallback)."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        n_epochs = int(epochs)
        eff_total = max(int(total_epochs), self.epoch + n_epochs)
        perm_orders = np.vstack([self._rng.permutation(len(X_arr)) for _ in range(n_epochs)])

        native_res = som_train_epochs_fast(
            self.rows,
            self.cols,
            X_arr,
            perm_orders,
            self.weights,
            self.initial_lr,
            self.initial_sigma,
            self.neighborhood,
            self.epoch,
            eff_total,
            n_epochs,
        )

        if native_res is not None:
            qes, last_bmu, final_lr, final_sigma = native_res
            self.epoch += n_epochs
            self.step_count += n_epochs * len(X_arr)
            self.qe_history.extend(qes)
            self.last_bmu = last_bmu
            self.current_lr = final_lr
            self.current_sigma = final_sigma
            self._sync_buffers_to_neurons()
            self._check_stuck()
            return qes

        qes = []
        for ep_idx in range(n_epochs):
            progress = self.epoch / max(1, eff_total)
            for idx in perm_orders[ep_idx]:
                self.train_sample(X_arr[idx], progress=progress)
            self.epoch += 1
            qe = self.quantization_error(X_arr)
            self.qe_history.append(qe)
            qes.append(qe)
        self._sync_buffers_to_neurons()
        self._check_stuck()
        return qes

    def _check_stuck(self) -> None:
        """Detect quantization error plateau (stuck/converged map)."""
        if len(self.qe_history) < 12:
            return
        last = self.qe_history[-1]
        if not np.isfinite(last):
            self.converged = True
            self.stop_reason = "Diverged (non-finite QE)"
            return
        window = self.qe_history[-10:]
        if max(window) - min(window) < 1e-4:
            self.converged = True
            self.stop_reason = "QE plateau (stuck)"

    def u_matrix(self) -> np.ndarray:
        """Compute normalized Unified Distance Matrix (mean distance to 4-neighbors)."""
        umat = np.zeros((self.rows, self.cols), dtype=np.float64)
        for r in range(self.rows):
            for c in range(self.cols):
                neighbors = []
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols:
                        neighbors.append(np.linalg.norm(self.weights[r, c] - self.weights[nr, nc]))
                umat[r, c] = float(np.mean(neighbors)) if neighbors else 0.0
        mx = float(np.max(umat))
        if mx > 1e-12:
            umat = umat / mx
        return umat

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable state snapshot for visualization."""
        return {
            "kind": "kohonen",
            "backend": backend_info()["backend"],
            "num_neurons": self.num_neurons,
            "num_synapses": self.num_synapses,
            "rows": self.rows,
            "cols": self.cols,
            "input_dim": self.input_dim,
            "neighborhood": self.neighborhood,
            "epoch": self.epoch,
            "learning_rate": round(self.current_lr, 4),
            "sigma": round(self.current_sigma, 4),
            "quantization_error": round(self.qe_history[-1], 5) if self.qe_history else None,
            "converged": self.converged,
            "stop_reason": self.stop_reason,
            "qe_history": [float(f"{v:.6g}") for v in self.qe_history[-300:]],
            "weights": np.round(self.weights, 4).tolist(),
            "u_matrix": np.round(self.u_matrix(), 4).tolist(),
            "last_bmu": list(self.last_bmu) if self.last_bmu is not None else None,
        }

    def export_weights(self) -> dict[str, Any]:
        """Export full-precision SOM prototype weights and training history."""
        return {
            "kind": "kohonen",
            "rows": self.rows,
            "cols": self.cols,
            "input_dim": self.input_dim,
            "initial_lr": self.initial_lr,
            "initial_sigma": self.initial_sigma,
            "current_lr": self.current_lr,
            "current_sigma": self.current_sigma,
            "neighborhood": self.neighborhood,
            "seed": self.seed,
            "epoch": self.epoch,
            "step_count": self.step_count,
            "qe_history": list(self.qe_history),
            "last_bmu": list(self.last_bmu) if self.last_bmu is not None else None,
            "weights": self.weights.tolist(),
        }

    def load_weights(self, state: dict[str, Any]) -> None:
        """Restore full-precision SOM prototype weights and training history."""
        if "weights" in state:
            w = np.asarray(state["weights"], dtype=np.float64)
            self.weights = w.reshape(self.rows, self.cols, self.input_dim)
        self.epoch = int(state.get("epoch", self.epoch))
        self.step_count = int(state.get("step_count", self.step_count))
        self.current_lr = float(state.get("current_lr", self.current_lr))
        self.current_sigma = float(state.get("current_sigma", self.current_sigma))
        if "qe_history" in state:
            self.qe_history = [float(v) for v in state["qe_history"]]
        bmu = state.get("last_bmu")
        self.last_bmu = (int(bmu[0]), int(bmu[1])) if bmu is not None else None
        self._sync_buffers_to_neurons()
