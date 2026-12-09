"""Pydantic schemas for the NeurAula visual node-graph builder and REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

NodeType = Literal[
    # Data & visualization
    "dataset",
    "pattern_bank",
    "visualizer",
    # Universal neural structural block (units=1 -> single neuron, units>1 -> ordinary bag of neurons)
    "neuron",
    # Reusable algorithmic operator blocks
    "pattern_matcher",
    "neighborhood",
    "hebbian_rule",
    "backprop_rule",
    # Backward-compatible legacy aliases
    "input_layer",
    "dense_layer",
    "output_layer",
    "kohonen_grid",
    "hopfield_memory",
]


class NodeSpec(BaseModel):
    """A single draggable block on the visual node-graph canvas."""

    id: str
    type: NodeType
    label: str = ""
    x: float = 100.0
    y: float = 100.0
    params: dict[str, Any] = Field(default_factory=dict)


class EdgeSpec(BaseModel):
    """A directed connection between two nodes on the canvas."""

    id: str
    source: str
    target: str


class GraphSpec(BaseModel):
    """Complete visual node-graph definition submitted from the UI or Python."""

    name: str = "Untitled Network"
    global_seed: int | None = 42  # None -> nondeterministic (fresh random seed each run)
    nodes: list[NodeSpec]
    edges: list[EdgeSpec]


class DatasetPreviewRequest(BaseModel):
    """Parameters to preview or initialize a dataset table before or during graph building."""

    node_type: Literal["dataset", "pattern_bank"] = "dataset"
    params: dict[str, Any] = Field(default_factory=dict)


class DatasetTablePayload(BaseModel):
    """Editable tabular dataset representation (columns and rows)."""

    columns: list[str]
    rows: list[list[float]]
    has_target: bool = False
    row_labels: list[str] | None = None


class ProjectAutoSaveRequest(BaseModel):
    """Auto-saved graph and configuration state (saved automatically on every edit)."""

    name: str = "Untitled Network"
    graph: GraphSpec
    dataset_table: DatasetTablePayload | None = None
    ui_config: dict[str, Any] = Field(default_factory=dict)


class NetExecutionSaveRequest(BaseModel):
    """Explicit save of a running or executed network's weights and execution state."""

    name: str = "Untitled Network"
    session_id: str | None = None
    graph: GraphSpec
    dataset_table: DatasetTablePayload | None = None
    ui_config: dict[str, Any] = Field(default_factory=dict)


class SessionRestoreRequest(BaseModel):
    """Payload to restore a saved graph, dataset, and full trained model weights."""

    graph: GraphSpec
    dataset_table: DatasetTablePayload | None = None
    model_weights: dict[str, Any] | None = None


class TrainRequest(BaseModel):
    """Parameters for stepping or training an active compiled session."""

    epochs: int = Field(default=10, ge=1, le=2000)
    mode: Literal["async", "sync"] = "async"


class PredictRequest(BaseModel):
    """Input vector for live forward inference (MLP or Kohonen BMU lookup)."""

    inputs: list[float]


class HopfieldStateRequest(BaseModel):
    """Set or corrupt the Hopfield network state."""

    state: list[int] | None = None
    corrupt_noise: float | None = Field(default=None, ge=0.0, le=1.0)
    pattern_index: int | None = None


class HopfieldRecallRequest(BaseModel):
    """Run one step or full recall on a Hopfield network."""

    mode: Literal["async", "sync"] = "async"
    steps: int = Field(default=1, ge=1, le=200)
    until_converged: bool = False
    neuron_index: int | None = None
