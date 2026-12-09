"""FastAPI application powering the NeurAula visual node-graph neural network studio."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from neuraula.graph.compiler import (
    GraphCompilationError,
    SessionManager,
    get_presets,
    preview_dataset_table,
)
from neuraula.graph.schema import (
    DatasetPreviewRequest,
    DatasetTablePayload,
    GraphSpec,
    HopfieldRecallRequest,
    HopfieldStateRequest,
    PredictRequest,
    SessionRestoreRequest,
    TrainRequest,
)
from neuraula.models.hopfield import HopfieldNetwork
from neuraula.models.kohonen import KohonenSOM
from neuraula.models.mlp import MLP

STATIC_DIR = Path(__file__).parent / "static"


def create_app() -> FastAPI:
    """Create and configure the NeurAula FastAPI application."""
    application = FastAPI(
        title="NeurAula Studio",
        description="Interactive visual node-graph studio for MLP, Kohonen SOM, and Hopfield networks.",
        version="0.2.0",
    )
    sessions = SessionManager()

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    def index() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend assets not found.")
        return FileResponse(str(index_file))

    @application.get("/api/config")
    def get_config() -> dict[str, Any]:
        return {
            "google_client_id": os.environ.get("NEURAULA_GOOGLE_CLIENT_ID", "").strip(),
            "version": "0.2.0",
        }

    @application.get("/api/presets")
    def list_presets() -> dict[str, Any]:
        return {"presets": get_presets()}

    @application.post("/api/dataset/preview")
    def dataset_preview(req: DatasetPreviewRequest) -> dict[str, Any]:
        try:
            table = preview_dataset_table(req.node_type, req.params)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"dataset_table": table}

    @application.post("/api/session/build")
    def build_session(spec: GraphSpec) -> dict[str, Any]:
        try:
            session = sessions.create(spec)
        except (GraphCompilationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return session.state_payload()

    @application.post("/api/session/restore")
    def restore_session(req: SessionRestoreRequest) -> dict[str, Any]:
        try:
            session = sessions.restore(
                spec=req.graph,
                dataset_table=req.dataset_table,
                model_weights=req.model_weights,
            )
        except (GraphCompilationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return session.state_payload()

    @application.get("/api/session/{session_id}/state")
    def get_state(session_id: str) -> dict[str, Any]:
        try:
            session = sessions.get(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return session.state_payload()

    @application.get("/api/session/{session_id}/export")
    def export_session(session_id: str) -> dict[str, Any]:
        try:
            session = sessions.get(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return session.export_full_state()

    @application.put("/api/session/{session_id}/dataset")
    def update_session_dataset(session_id: str, table: DatasetTablePayload) -> dict[str, Any]:
        try:
            session = sessions.get(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        try:
            return session.update_dataset(table)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/session/{session_id}/train")
    def train_session(session_id: str, req: TrainRequest) -> dict[str, Any]:
        try:
            session = sessions.get(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return session.train(epochs=req.epochs, mode=req.mode)

    @application.post("/api/session/{session_id}/reset")
    def reset_session(session_id: str) -> dict[str, Any]:
        try:
            session = sessions.get(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return session.reset()

    @application.post("/api/session/{session_id}/predict")
    def predict_session(session_id: str, req: PredictRequest) -> dict[str, Any]:
        try:
            session = sessions.get(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        x = np.asarray(req.inputs, dtype=np.float64)
        if session.kind == "mlp":
            assert isinstance(session.model, MLP)
            if x.size != session.model.layer_sizes[0]:
                raise HTTPException(
                    status_code=400,
                    detail=f"Expected {session.model.layer_sizes[0]} inputs, got {x.size}.",
                )
            out = session.model.forward(x.reshape(1, -1))[0]
            return {
                "output": np.round(out, 4).tolist(),
                "state": session.state_payload(),
            }
        if session.kind == "kohonen":
            assert isinstance(session.model, KohonenSOM)
            if x.size != session.model.input_dim:
                raise HTTPException(
                    status_code=400,
                    detail=f"Expected {session.model.input_dim} inputs, got {x.size}.",
                )
            bmu = session.model.find_bmu(x)
            session.model.last_bmu = bmu
            return {
                "bmu": list(bmu),
                "state": session.state_payload(),
            }
        raise HTTPException(status_code=400, detail="Use /hopfield/recall for Hopfield sessions.")

    @application.post("/api/session/{session_id}/hopfield/state")
    def hopfield_set_state(session_id: str, req: HopfieldStateRequest) -> dict[str, Any]:
        try:
            session = sessions.get(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if session.kind != "hopfield":
            raise HTTPException(status_code=400, detail="Session is not a Hopfield network.")
        assert isinstance(session.model, HopfieldNetwork)

        if req.pattern_index is not None:
            if not (0 <= req.pattern_index < len(session.model.stored_patterns)):
                raise HTTPException(status_code=400, detail="Invalid pattern_index.")
            session.model.set_state(session.model.stored_patterns[req.pattern_index])
        if req.state is not None:
            try:
                session.model.set_state(req.state)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        if req.corrupt_noise is not None and req.corrupt_noise > 0:
            session.model.corrupt_state(noise_level=req.corrupt_noise)
        return session.state_payload()

    @application.post("/api/session/{session_id}/hopfield/recall")
    def hopfield_recall(session_id: str, req: HopfieldRecallRequest) -> dict[str, Any]:
        try:
            session = sessions.get(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if session.kind != "hopfield":
            raise HTTPException(status_code=400, detail="Session is not a Hopfield network.")
        assert isinstance(session.model, HopfieldNetwork)

        if req.until_converged:
            session.model.recall(mode=req.mode, max_steps=max(req.steps, 80))
        else:
            for _ in range(req.steps):
                if req.mode == "sync":
                    session.model.step_sync()
                else:
                    session.model.step_async(index=req.neuron_index)
        return session.state_payload()

    return application


app = create_app()
