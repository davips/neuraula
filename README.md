# NeurAula

Interactive visual node-graph studio and fast Python library for classical neural networks built on a **unified `Neuron` / `Synapse` abstraction** and accelerated by an **`-O3` C99 native execution engine** (with automatic NumPy/BLAS fallback).

## Architecture

- **Common Building Block (`Neuron` & `Synapse`)**: Every architecture (`MLP`, `KohonenSOM`, `HopfieldNetwork`) inherits from `NeuralNetwork` and is constructed from first-class `Neuron` and `Synapse` objects.
- **Fast Native Execution (`c99-native`)**: Training and recall hot loops compile the `Neuron`/`Synapse` graph into contiguous `float64`/`int8` buffers and execute in `-O3` C99 kernels (`src/neuraula/core/_native.c`) with zero Python loop overhead, syncing updated weights and states back to the `Neuron` and `Synapse` graph.
- **Supported Networks**:
  - **MLP (Multi-Layer Perceptron)** — Backpropagation with momentum, live 2D decision boundaries, weight-colored topology graph, and loss curve.
  - **Kohonen SOM (Self-Organizing Map)** — 2D lattice of competitive neurons with Gaussian/bubble neighborhoods, color/mesh map, U-Matrix heatmap, and quantization error curve.
  - **Hopfield Network** — Recurrent associative memory of bipolar neurons with Hebbian learning, clickable 5×5 pattern editor, noise corruption, async/sync recall, weight matrix heatmap, and Lyapunov energy curve.

## Installation

```bash
poetry install
```

## Launch the Visual Node-Graph Studio

```bash
poetry run neuraula serve --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in your browser. Drag individual `Neuron` blocks or layer/grid/memory blocks onto the canvas, wire ports together, or load one of the built-in presets.

## Python API

```python
from neuraula import MLP, KohonenSOM, HopfieldNetwork, Neuron, Synapse, backend_info
from neuraula.models.datasets import make_mlp_dataset

print(backend_info())  # {'backend': 'c99-native', 'native_c99': True}

X, y = make_mlp_dataset("xor")
mlp = MLP(layer_sizes=[2, 6, 1], activations=["tanh", "sigmoid"], learning_rate=0.45, seed=42)
mlp.train(X, y, epochs=300)
print(f"Neurons: {mlp.num_neurons}, Synapses: {mlp.num_synapses}, Acc: {mlp.accuracy:.2%}")
```

## Running Tests

```bash
poetry run pytest -v
```
