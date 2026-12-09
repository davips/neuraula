# NeurAula

Interactive visual node-graph studio and fast Python library for classical neural networks built on a **unified `Neuron` / `Synapse` abstraction** and accelerated by an **`-O3` C99 native execution engine** (with automatic NumPy/BLAS fallback).

## Architecture

- **Common Building Block (`Neuron` & `Synapse`)**: Every architecture (`MLP`, `KohonenSOM`, `HopfieldNetwork`) inherits from `NeuralNetwork` and is constructed from first-class `Neuron` and `Synapse` objects.
- **Fast Native Execution (`c99-native`)**: Training and recall hot loops compile the `Neuron`/`Synapse` graph into contiguous `float64`/`int8` buffers and execute in `-O3` C99 kernels (`src/neuraula/core/_native.c`) with zero Python/framework dispatch overhead, syncing updated weights and states back to every `Neuron` and `Synapse`.
- **Supported Networks**:
  - **MLP (Multi-Layer Perceptron)** — Backpropagation with momentum, live 2D decision boundaries, weight-colored topology graph, and loss curve.
  - **Kohonen SOM (Self-Organizing Map)** — 2D lattice of competitive neurons with Gaussian/bubble neighborhoods, color/mesh map, U-Matrix heatmap, and quantization error curve.
  - **Hopfield Network** — Recurrent associative memory of bipolar neurons with Hebbian learning, clickable 5×5 pattern editor, noise corruption, async/sync recall, weight matrix heatmap, and Lyapunov energy curve.

## Installation (Poetry)

Poetry manages the project virtualenv automatically:

```bash
poetry install
```

## Launch the Visual Node-Graph Studio

```bash
poetry run neuraula serve --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in your browser.

### Studio Capabilities
- **Universal Neuron & Bag Building Block**: Every network (MLP, Kohonen SOM, Hopfield, and custom topologies) is built from the same `Neuron` (`40px` circle for `1` neuron) and `Neuron Bag` (`40×120px` elongated stadium for `N` neurons) blocks configured by rule (`perceptron`, `input`, `competitive`, `hopfield`).
- **Editable Scrollable Dataset Table**: View and edit every dataset cell directly (`≤ 4` rows/columns displayed in full; `> 4` rows/columns displayed partially with vertical and horizontal scrollbars).
- **Freehand Arbitrary-Region Lasso Selection**: Drag any freehand shape around multiple bags/neurons to multi-select, move, batch-edit, or delete them together.
- **Scroll Wheel Zoom & Dark/Light High-Contrast Themes**: Toggle mouse-wheel zoom on both the node-graph canvas and metric charts, and invert between pure-black Dark and pure-white Light WCAG high-contrast themes.
- **Optional Google Drive Auto-Sync & Full Weight Snapshots**: Work offline in Local Mode or optionally sign in with Google (`--google-client-id` or `NEURAULA_GOOGLE_CLIENT_ID`, or paste in the UI modal) to save immediately on login, auto-save named graphs/configs on every edit, and click **Save State + Weights** to persist full trained weights of running or completed networks.

## Testing on a Remote Headless Server (e.g., `ciaagro`)

### 1. Graphical Studio via SSH Port Forwarding (Recommended)

From your local machine, forward port `8000` to the remote server:

```bash
ssh -L 8000:127.0.0.1:8000 ciaagro
```

On the remote server:

```bash
cd ~/neuraula
poetry run neuraula serve --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your local browser.

### 2. Headless Verification (Tests, Benchmarks, and Python CLI)

```bash
poetry run pytest -v
poetry run neuraula bench
poetry run python -c "from neuraula import backend_info; print(backend_info())"
```

## Python API

```bash
poetry run python - <<'EOF'
from neuraula import MLP, backend_info
from neuraula.models.datasets import make_mlp_dataset

print(backend_info())  # {'backend': 'c99-native', 'native_c99': True}

X, y = make_mlp_dataset("xor")
mlp = MLP(layer_sizes=[2, 6, 1], activations=["tanh", "sigmoid"], learning_rate=0.45, seed=42)
mlp.train(X, y, epochs=300)
print(f"Neurons: {mlp.num_neurons}, Synapses: {mlp.num_synapses}, Acc: {mlp.accuracy:.2%}")
EOF
```
