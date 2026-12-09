"""Hopfield Recurrent Associative Memory built from unified Neuron/Synapse blocks + C99 engine."""

from __future__ import annotations

from typing import Any

import numpy as np

from neuraula.core.engine import backend_info, hopfield_recall_async_fast
from neuraula.core.neuron import NeuralNetwork, Neuron


class HopfieldNetwork(NeuralNetwork):
    """Classical bipolar (-1 / +1) Hopfield network composed of recurrent Hopfield Neurons."""

    def __init__(self, rows: int = 5, cols: int = 5, seed: int = 42) -> None:
        super().__init__(name="HopfieldNetwork")
        if rows < 1 or cols < 1 or (rows * cols) < 2:
            raise ValueError("Hopfield network must contain at least 2 neurons.")
        self.rows = int(rows)
        self.cols = int(cols)
        self.n_neurons = self.rows * self.cols
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

        # Build the Neuron & symmetric zero-diagonal Synapse graph
        self.hop_neurons: list[Neuron] = []
        for idx in range(self.n_neurons):
            r, c = divmod(idx, self.cols)
            self.hop_neurons.append(
                self.add_neuron(
                    neuron_id=f"H_{r}_{c}",
                    kind="hopfield",
                    activation="sign",
                    bias=0.0,
                    layer=0,
                    grid_coord=(r, c),
                )
            )
        for i, src in enumerate(self.hop_neurons):
            for j, dst in enumerate(self.hop_neurons):
                if i != j:
                    self.connect(src, dst, weight=0.0, trainable=True)

        self.weights = np.zeros((self.n_neurons, self.n_neurons), dtype=np.float64)
        self.stored_patterns: list[np.ndarray] = []
        self.pattern_names: list[str] = []
        self.state = -np.ones(self.n_neurons, dtype=np.int8)
        self.energy_history: list[float] = []
        self.step_count: int = 0
        self.last_updated_index: int | None = None
        self.converged: bool = False
        self.stop_reason: str | None = None
        self._recent_states: list[bytes] = []
        self._sync_state_to_neurons()

    def _sync_weights_to_synapses(self) -> None:
        self.sync_matrix_to_synapses(self.hop_neurons, self.hop_neurons, self.weights)

    def _sync_state_to_neurons(self) -> None:
        for idx, neuron in enumerate(self.hop_neurons):
            neuron.state = float(self.state[idx])

    def _to_bipolar(self, pattern: list[int] | np.ndarray) -> np.ndarray:
        arr = np.asarray(pattern).ravel()
        if arr.size != self.n_neurons:
            raise ValueError(f"Expected pattern of size {self.n_neurons}, got {arr.size}.")
        return np.where(arr > 0, 1, -1).astype(np.int8)

    def train(
        self,
        patterns: list[list[int] | np.ndarray],
        names: list[str] | None = None,
    ) -> None:
        """Store bipolar patterns via Hebbian outer-product rule with zero diagonal."""
        self.stored_patterns = [self._to_bipolar(p) for p in patterns]
        if names is not None and len(names) == len(self.stored_patterns):
            self.pattern_names = list(names)
        else:
            self.pattern_names = [f"P{i + 1}" for i in range(len(self.stored_patterns))]

        w = np.zeros((self.n_neurons, self.n_neurons), dtype=np.float64)
        for p in self.stored_patterns:
            pf = p.astype(np.float64)
            w += np.outer(pf, pf)
        if self.stored_patterns:
            w /= float(self.n_neurons)
        np.fill_diagonal(w, 0.0)
        self.weights = w
        self._sync_weights_to_synapses()

        if self.stored_patterns:
            self.set_state(self.stored_patterns[0])
        else:
            self.set_state(-np.ones(self.n_neurons, dtype=np.int8))

    def energy(self, state: np.ndarray | None = None) -> float:
        """Compute Hopfield Lyapunov energy E(s) = -0.5 * s^T W s."""
        s = self.state if state is None else self._to_bipolar(state)
        sf = s.astype(np.float64)
        return float(-0.5 * (sf @ self.weights @ sf))

    def set_state(self, state: list[int] | np.ndarray) -> None:
        """Set the current network state and initialize energy tracking."""
        self.state = self._to_bipolar(state).copy()
        self.step_count = 0
        self.last_updated_index = None
        self.converged = False
        self.stop_reason = None
        self._recent_states = [self.state.tobytes()]
        self.energy_history = [self.energy(self.state)]
        self._sync_state_to_neurons()

    def corrupt_state(self, noise_level: float = 0.25, seed: int | None = None) -> np.ndarray:
        """Flip a fraction of neurons in the current state."""
        rng = np.random.default_rng(seed) if seed is not None else self._rng
        k = max(1, int(round(float(np.clip(noise_level, 0.0, 1.0)) * self.n_neurons)))
        indices = rng.choice(self.n_neurons, size=min(k, self.n_neurons), replace=False)
        corrupted = self.state.copy()
        corrupted[indices] *= -1
        self.set_state(corrupted)
        return self.state.copy()

    def _is_fixed_point(self) -> bool:
        h = self.weights @ self.state.astype(np.float64)
        next_s = np.where(h > 0, 1, np.where(h < 0, -1, self.state)).astype(np.int8)
        return bool(np.array_equal(next_s, self.state))

    def step_async(self, index: int | None = None) -> tuple[int, bool, float]:
        """Update a single neuron asynchronously; guaranteed non-increasing energy."""
        if index is None:
            h = self.weights @ self.state.astype(np.float64)
            desired = np.where(h > 0, 1, np.where(h < 0, -1, self.state)).astype(np.int8)
            diff_idx = np.flatnonzero(desired != self.state)
            if diff_idx.size > 0:
                idx = int(self._rng.choice(diff_idx))
            else:
                idx = int(self._rng.integers(0, self.n_neurons))
        else:
            idx = int(index) % self.n_neurons

        field = float(self.weights[idx] @ self.state.astype(np.float64))
        new_val = int(self.state[idx]) if field == 0.0 else (1 if field > 0.0 else -1)
        changed = new_val != int(self.state[idx])
        self.state[idx] = new_val
        self.hop_neurons[idx].state = float(new_val)
        self.step_count += 1
        self.last_updated_index = idx
        e = self.energy(self.state)
        self.energy_history.append(e)
        self.converged = self._is_fixed_point()
        if self.converged:
            self.stop_reason = "Fixed point"
        elif not changed and len(self.energy_history) >= 6:
            if max(self.energy_history[-5:]) - min(self.energy_history[-5:]) < 1e-9:
                self.converged = True
                self.stop_reason = "Energy plateau (stuck)"
        return idx, changed, e

    def step_sync(self) -> tuple[bool, float]:
        """Update all neurons simultaneously."""
        h = self.weights @ self.state.astype(np.float64)
        next_s = np.where(h > 0, 1, np.where(h < 0, -1, self.state)).astype(np.int8)
        changed = not bool(np.array_equal(next_s, self.state))
        self.state = next_s
        self._sync_state_to_neurons()
        self.step_count += 1
        self.last_updated_index = None
        e = self.energy(self.state)
        self.energy_history.append(e)
        sig = self.state.tobytes()
        in_cycle = changed and sig in self._recent_states[-4:]
        self._recent_states.append(sig)
        if len(self._recent_states) > 8:
            self._recent_states = self._recent_states[-8:]
        self.converged = (not changed) or in_cycle or self._is_fixed_point()
        if self.converged:
            self.stop_reason = "Limit cycle (stuck)" if in_cycle else "Fixed point"
        return changed, e

    def recall(
        self,
        initial_state: list[int] | np.ndarray | None = None,
        mode: str = "async",
        max_steps: int = 100,
    ) -> np.ndarray:
        """Iteratively recall a stored attractor using native C99 async kernel when available."""
        if initial_state is not None:
            self.set_state(initial_state)

        if mode == "async" and not self.converged:
            order = self._rng.integers(0, self.n_neurons, size=int(max_steps), dtype=np.int32)
            native_res = hopfield_recall_async_fast(self.weights, self.state, order, int(max_steps))
            if native_res is not None:
                energies, last_idx, converged = native_res
                self.energy_history.extend(energies)
                self.step_count += len(energies)
                if last_idx is not None:
                    self.last_updated_index = last_idx
                self.converged = converged
                self._sync_state_to_neurons()
                return self.state.copy()

        for _ in range(int(max_steps)):
            if self.converged:
                break
            if mode == "sync":
                changed, _ = self.step_sync()
                if not changed:
                    break
            else:
                self.step_async()
                if self.converged:
                    break
        return self.state.copy()

    def best_match(self) -> tuple[int | None, str | None, float]:
        """Find stored pattern with highest absolute overlap with current state."""
        if not self.stored_patterns:
            return None, None, 0.0
        best_i = 0
        best_overlap = -1.0
        s = self.state.astype(np.float64)
        for i, p in enumerate(self.stored_patterns):
            ov = float(np.dot(s, p.astype(np.float64)) / self.n_neurons)
            if abs(ov) > abs(best_overlap):
                best_overlap = ov
                best_i = i
        return best_i, self.pattern_names[best_i], round(best_overlap, 4)

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable state snapshot for visualization."""
        match_idx, match_name, match_ov = self.best_match()
        return {
            "kind": "hopfield",
            "backend": backend_info()["backend"],
            "num_neurons": self.num_neurons,
            "num_synapses": self.num_synapses,
            "rows": self.rows,
            "cols": self.cols,
            "n_neurons": self.n_neurons,
            "state": self.state.astype(int).tolist(),
            "weights": np.round(self.weights, 4).tolist(),
            "energy": round(self.energy(), 4),
            "energy_history": [round(v, 4) for v in self.energy_history[-200:]],
            "stored_patterns": [
                {"name": name, "pattern": p.astype(int).tolist()}
                for name, p in zip(self.pattern_names, self.stored_patterns)
            ],
            "step_count": self.step_count,
            "last_updated_index": self.last_updated_index,
            "converged": self.converged,
            "stop_reason": self.stop_reason,
            "best_match_index": match_idx,
            "best_match_name": match_name,
            "best_match_overlap": match_ov,
        }

    def export_weights(self) -> dict[str, Any]:
        """Export full-precision Hopfield synaptic matrix, stored patterns, and state."""
        return {
            "kind": "hopfield",
            "rows": self.rows,
            "cols": self.cols,
            "n_neurons": self.n_neurons,
            "seed": self.seed,
            "weights": self.weights.tolist(),
            "state": self.state.astype(int).tolist(),
            "stored_patterns": [p.astype(int).tolist() for p in self.stored_patterns],
            "pattern_names": list(self.pattern_names),
            "energy_history": list(self.energy_history),
            "step_count": self.step_count,
            "last_updated_index": self.last_updated_index,
            "converged": self.converged,
        }

    def load_weights(self, state: dict[str, Any]) -> None:
        """Restore full-precision Hopfield synaptic matrix, stored patterns, and state."""
        if "stored_patterns" in state:
            self.stored_patterns = [self._to_bipolar(p) for p in state["stored_patterns"]]
        if "pattern_names" in state:
            self.pattern_names = [str(n) for n in state["pattern_names"]]
        if "weights" in state:
            self.weights = np.asarray(state["weights"], dtype=np.float64).reshape(
                self.n_neurons, self.n_neurons
            )
            self._sync_weights_to_synapses()
        if "state" in state:
            self.state = self._to_bipolar(state["state"]).copy()
            self._sync_state_to_neurons()
        self.step_count = int(state.get("step_count", 0))
        self.last_updated_index = state.get("last_updated_index")
        self.converged = bool(state.get("converged", self._is_fixed_point()))
        if "energy_history" in state and state["energy_history"]:
            self.energy_history = [float(v) for v in state["energy_history"]]
        else:
            self.energy_history = [self.energy(self.state)]
