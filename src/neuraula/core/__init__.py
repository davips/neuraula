"""Core unified building blocks: Neuron, Synapse, and NeuralNetwork + fast C99 engine."""

from neuraula.core.engine import backend_info
from neuraula.core.neuron import NeuralNetwork, Neuron, Synapse

__all__ = ["NeuralNetwork", "Neuron", "Synapse", "backend_info"]
