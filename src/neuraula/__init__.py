"""NeurAula: Unified Neuron-based visual studio and fast C99 classical neural networks."""

from neuraula.core.engine import backend_info
from neuraula.core.neuron import NeuralNetwork, Neuron, Synapse
from neuraula.graph.compiler import GraphCompilationError, GraphSession, SessionManager, compile_graph
from neuraula.graph.schema import EdgeSpec, GraphSpec, NodeSpec
from neuraula.models.hopfield import HopfieldNetwork
from neuraula.models.kohonen import KohonenSOM
from neuraula.models.mlp import MLP

__version__ = "0.1.0"

__all__ = [
    "EdgeSpec",
    "GraphCompilationError",
    "GraphSession",
    "GraphSpec",
    "HopfieldNetwork",
    "KohonenSOM",
    "MLP",
    "NeuralNetwork",
    "Neuron",
    "NodeSpec",
    "SessionManager",
    "Synapse",
    "__version__",
    "backend_info",
    "compile_graph",
]
