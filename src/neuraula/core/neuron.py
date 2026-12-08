"""Unified Neuron, Synapse, and NeuralNetwork building blocks for all architectures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

NeuronKind = Literal["input", "perceptron", "competitive", "hopfield"]


@dataclass
class Synapse:
    """Directed weighted connection between two Neurons."""

    source: Neuron
    target: Neuron
    weight: float = 0.0
    trainable: bool = True

    @property
    def id(self) -> str:
        return f"{self.source.id}->{self.target.id}"


@dataclass
class Neuron:
    """Common computational unit shared by MLP, Kohonen SOM, and Hopfield networks."""

    id: str
    kind: NeuronKind = "perceptron"
    activation: str = "tanh"
    bias: float = 0.0
    state: float = 0.0
    layer: int = 0
    grid_coord: tuple[int, int] | None = None
    incoming: list[Synapse] = field(default_factory=list, repr=False)
    outgoing: list[Synapse] = field(default_factory=list, repr=False)

    def potential(self) -> float:
        """Compute weighted sum of incoming connected neuron states plus bias."""
        return float(self.bias + sum(s.weight * s.source.state for s in self.incoming))

    def incoming_weights(self) -> np.ndarray:
        """Return incoming synapse weights as a 1D float64 vector."""
        return np.array([s.weight for s in self.incoming], dtype=np.float64)


class NeuralNetwork:
    """Graph of Neuron and Synapse building blocks with contiguous matrix synchronization."""

    def __init__(self, name: str = "NeuralNetwork") -> None:
        self.name = name
        self.neurons: list[Neuron] = []
        self.synapses: list[Synapse] = []
        self._neuron_map: dict[str, Neuron] = {}
        self._synapse_map: dict[tuple[str, str], Synapse] = {}

    def add_neuron(
        self,
        neuron_id: str,
        kind: NeuronKind = "perceptron",
        activation: str = "tanh",
        bias: float = 0.0,
        layer: int = 0,
        grid_coord: tuple[int, int] | None = None,
    ) -> Neuron:
        """Create and register a Neuron in this network."""
        if neuron_id in self._neuron_map:
            raise ValueError(f"Duplicate neuron id: {neuron_id!r}")
        neuron = Neuron(
            id=neuron_id,
            kind=kind,
            activation=activation,
            bias=float(bias),
            layer=int(layer),
            grid_coord=grid_coord,
        )
        self.neurons.append(neuron)
        self._neuron_map[neuron_id] = neuron
        return neuron

    def get_neuron(self, neuron_id: str) -> Neuron:
        return self._neuron_map[neuron_id]

    def neurons_by_kind(self, kind: NeuronKind) -> list[Neuron]:
        return [n for n in self.neurons if n.kind == kind]

    def connect(
        self,
        source: Neuron | str,
        target: Neuron | str,
        weight: float = 0.0,
        trainable: bool = True,
    ) -> Synapse:
        """Create a directed Synapse between source and target Neurons."""
        src = self._neuron_map[source] if isinstance(source, str) else source
        dst = self._neuron_map[target] if isinstance(target, str) else target
        key = (src.id, dst.id)
        if key in self._synapse_map:
            syn = self._synapse_map[key]
            syn.weight = float(weight)
            syn.trainable = trainable
            return syn
        syn = Synapse(source=src, target=dst, weight=float(weight), trainable=trainable)
        src.outgoing.append(syn)
        dst.incoming.append(syn)
        self.synapses.append(syn)
        self._synapse_map[key] = syn
        return syn

    def get_synapse(self, source_id: str, target_id: str) -> Synapse | None:
        return self._synapse_map.get((source_id, target_id))

    def sync_matrix_to_synapses(
        self,
        src_neurons: list[Neuron],
        dst_neurons: list[Neuron],
        matrix: np.ndarray,
    ) -> None:
        """Write a dense 2D weight matrix back into the corresponding Synapse objects."""
        for i, src in enumerate(src_neurons):
            for j, dst in enumerate(dst_neurons):
                syn = self._synapse_map.get((src.id, dst.id))
                if syn is not None:
                    syn.weight = float(matrix[i, j])

    def export_matrix_from_synapses(
        self,
        src_neurons: list[Neuron],
        dst_neurons: list[Neuron],
    ) -> np.ndarray:
        """Extract a dense 2D weight matrix from the Synapse objects."""
        mat = np.zeros((len(src_neurons), len(dst_neurons)), dtype=np.float64)
        for i, src in enumerate(src_neurons):
            for j, dst in enumerate(dst_neurons):
                syn = self._synapse_map.get((src.id, dst.id))
                if syn is not None:
                    mat[i, j] = syn.weight
        return mat

    @property
    def num_neurons(self) -> int:
        return len(self.neurons)

    @property
    def num_synapses(self) -> int:
        return len(self.synapses)
