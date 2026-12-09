"""FastAPI application powering the NeurAula visual node-graph neural network studio."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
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
    NetExecutionSaveRequest,
    PredictRequest,
    ProjectAutoSaveRequest,
    SessionRestoreRequest,
    TrainRequest,
)
from neuraula.models.hopfield import HopfieldNetwork
from neuraula.models.kohonen import KohonenSOM
from neuraula.models.mlp import MLP
from neuraula.web.storage_and_oauth import ProjectStoreAndDriveSync

STATIC_DIR = Path(__file__).parent / "static"


def create_app(data_dir: Path | None = None) -> FastAPI:
    """Create and configure the NeurAula FastAPI application."""
    application = FastAPI(
        title="NeurAula Studio",
        description="Interactive visual node-graph studio for neural networks.",
        version="0.3.0",
    )
    sessions = SessionManager()
    store = ProjectStoreAndDriveSync(data_dir=data_dir)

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
            "version": "0.3.0",
            "auth": store.auth_status(),
        }

    # ---------- Google OAuth 2.0 + PKCE Endpoints ----------

    @application.get("/api/auth/google/status")
    def google_auth_status() -> dict[str, Any]:
        return store.auth_status()

    @application.post("/api/auth/google/logout")
    def google_auth_logout() -> dict[str, Any]:
        store.logout()
        return store.auth_status()

    @application.get("/api/auth/google/login", include_in_schema=False)
    def google_auth_login(request: Request) -> Any:
        redirect_uri = str(request.url_for("google_auth_callback"))
        try:
            auth_url = store.start_oauth_flow(redirect_uri=redirect_uri)
        except ValueError:
            return HTMLResponse(
                status_code=200,
                content="""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Google Sign-In</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0a0e17; color: #f8fafc; padding: 28px; line-height: 1.5; }
  code { background: #161f33; padding: 2px 6px; border-radius: 4px; color: #38bdf8; }
  .box { max-width: 460px; margin: 24px auto; background: #121826; border: 1px solid #334155; border-radius: 10px; padding: 20px; }
  button { margin-top: 14px; padding: 8px 16px; border-radius: 6px; border: none; background: #2563eb; color: #fff; font-weight: 700; cursor: pointer; }
</style></head>
<body><div class="box">
  <h3 style="margin-top:0">Host Google OAuth App Not Registered Yet</h3>
  <p>NeurAula is already auto-saving your graph and config locally on every change.</p>
  <p>To enable 1-click Gmail/Google Drive login on this server, register the app's OAuth client once on the host:</p>
  <p><code>poetry run neuraula auth-setup client_secret.json</code></p>
  <button onclick="window.close()">Close Window</button>
</div></body></html>""",
            )
        return RedirectResponse(url=auth_url)

    @application.get("/api/auth/google/callback", include_in_schema=False)
    def google_auth_callback(
        code: str = "",
        state: str = "",
        error: str = "",
        error_description: str = "",
    ) -> Any:
        if not error and not code:
            # Direct visit to callback URL without OAuth parameters -> start the login flow
            return RedirectResponse(url="/api/auth/google/login")
        if error or not code:
            detail = f"{error}: {error_description}".strip(": ") if error else "Authorization cancelled."
            msg = html.escape(detail)
            return HTMLResponse(
                content=f"<html><body style='font-family:Georgia,serif;background:#0d1015;color:#f7f9fc;padding:24px;'>"
                f"<h3>Google Sign-In did not complete</h3><p>{msg}</p>"
                f"<p><a href='/api/auth/google/login' style='color:#60a5fa;'>Try signing in again</a></p>"
                f"</body></html>"
            )
        try:
            status = store.complete_oauth_callback(code=code, state_token=state)
        except Exception as exc:  # noqa: BLE001
            err_msg = html.escape(str(exc))
            return HTMLResponse(
                status_code=400,
                content=f"<html><body style='font-family:sans-serif;background:#0a0e17;color:#fff;padding:24px;'>"
                f"<h3>Google Sign-In Error</h3><p>{err_msg}</p></body></html>",
            )
        email_js = html.escape(str(status.get("email") or "Google Drive"))
        return HTMLResponse(
            content=f"""<!DOCTYPE html>
<html><body style="font-family:system-ui,sans-serif;background:#0a0e17;color:#f8fafc;padding:28px;text-align:center;">
  <h3>Signed in as {email_js}</h3>
  <p>Current state synced to Google Drive. Closing window...</p>
  <script>
    if (window.opener) {{
      window.opener.postMessage({{ type: "neuraula-google-auth-ok", email: "{email_js}" }}, "*");
    }}
    window.close();
  </script>
</body></html>"""
        )

    # ---------- Automatic Graph/Config Persistence & Net Execution State Save ----------

    @application.post("/api/projects/autosave")
    def autosave_project(req: ProjectAutoSaveRequest) -> dict[str, Any]:
        req.graph.name = req.name
        payload = {
            "schema_version": "1.1",
            "name": req.name,
            "includes_weights": False,
            "ui_config": req.ui_config,
            "graph": req.graph.model_dump(),
            "dataset_table": req.dataset_table.model_dump() if req.dataset_table else None,
        }
        filename = store.save_local_project(payload, is_execution_state=False)
        drive_file_id = None
        drive_error = None
        if store.auth_status()["signed_in"]:
            try:
                drive_file_id = store.upload_to_drive(payload, is_execution_state=False)
            except RuntimeError as exc:
                drive_error = str(exc)
        return {
            "status": "ok",
            "filename": filename,
            "saved_to_drive": drive_file_id is not None,
            "drive_error": drive_error,
        }

    @application.post("/api/projects/save-execution")
    def save_net_execution_state(req: NetExecutionSaveRequest) -> dict[str, Any]:
        """Save full execution state (weights, neuron states, epoch/history) of a running or run network."""
        req.graph.name = req.name
        session = None
        if req.session_id:
            try:
                session = sessions.get(req.session_id)
            except KeyError:
                session = None

        # Never fail with 404 Not Found — if session wasn't built or expired, build it seamlessly!
        if session is None:
            try:
                if req.dataset_table is not None:
                    for n in req.graph.nodes:
                        if n.type in ("dataset", "pattern_bank"):
                            n.params["custom_table"] = req.dataset_table.model_dump()
                            break
                session = sessions.create(req.graph)
            except (GraphCompilationError, ValueError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        exported = session.export_full_state()
        exported["name"] = req.name
        exported["ui_config"] = req.ui_config

        filename = store.save_local_project(exported, is_execution_state=True)
        drive_file_id = None
        drive_error = None
        if store.auth_status()["signed_in"]:
            try:
                drive_file_id = store.upload_to_drive(exported, is_execution_state=True)
            except RuntimeError as exc:
                drive_error = str(exc)

        return {
            "status": "ok",
            "session_id": session.session_id,
            "filename": filename,
            "saved_to_drive": drive_file_id is not None,
            "drive_error": drive_error,
            "state": session.state_payload(),
        }

    @application.get("/api/projects")
    def list_saved_projects() -> dict[str, Any]:
        local_items = store.list_local_projects()
        drive_items: list[dict[str, Any]] = []
        if store.auth_status()["signed_in"]:
            try:
                drive_items = store.list_drive_projects()
            except RuntimeError:
                drive_items = []
        return {
            "latest_autosave": store.get_latest_autosave(),
            "drive": drive_items,
            "local": local_items,
        }

    @application.get("/api/projects/{source}/{item_id}")
    def load_saved_project(source: str, item_id: str) -> dict[str, Any]:
        try:
            if source == "drive":
                return store.load_drive_project(item_id)
            return store.load_local_project(item_id)
        except (FileNotFoundError, RuntimeError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    # ---------- Presets, Datasets & Neural Execution Sessions ----------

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
