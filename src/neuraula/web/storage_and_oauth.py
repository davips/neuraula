"""Local & Google Drive project persistence and OAuth 2.0 + PKCE Google Sign-In."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DRIVE_FOLDER_NAME = "NeurAula"
GOOGLE_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_ENDPOINT = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_ENDPOINT = "https://www.googleapis.com/oauth2/v3/userinfo"
GOOGLE_DRIVE_FILES_ENDPOINT = "https://www.googleapis.com/drive/v3/files"
GOOGLE_DRIVE_UPLOAD_ENDPOINT = "https://www.googleapis.com/upload/drive/v3/files"
GOOGLE_SCOPES = "openid email profile https://www.googleapis.com/auth/drive.file"

# App-wide public OAuth Client ID (can be pre-configured once on the host via `neuraula auth-setup`
# or NEURAULA_GOOGLE_CLIENT_ID so end-users sign in with 1 click using their active Gmail session).
DEFAULT_GOOGLE_CLIENT_ID = ""


def default_data_dir() -> Path:
    env_dir = os.environ.get("NEURAULA_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".neuraula"


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n]+', "_", (name or "Untitled Network").strip())
    return cleaned[:100] or "Untitled Network"


def save_oauth_client_config(source: str, data_dir: Path | None = None) -> Path:
    """Configure the host's Google OAuth Client from a client_secret_*.json path or client_id string."""
    base = data_dir or default_data_dir()
    base.mkdir(parents=True, exist_ok=True)
    target = base / "google_oauth_client.json"

    candidate_path = Path(source).expanduser()
    client_id = ""
    client_secret = ""
    if candidate_path.is_file():
        raw = json.loads(candidate_path.read_text(encoding="utf-8"))
        block = raw.get("installed") or raw.get("web") or raw
        client_id = str(block.get("client_id", "")).strip()
        client_secret = str(block.get("client_secret", "")).strip()
    else:
        if source.strip().lower().endswith(".json") or "/" in source or "\\" in source:
            raise FileNotFoundError(
                f"OAuth credentials file not found: {candidate_path}. "
                "Download your OAuth client JSON from Google Cloud Console and pass its real path."
            )
        parts = source.strip().split(":", 1)
        client_id = parts[0].strip()
        client_secret = parts[1].strip() if len(parts) > 1 else ""

    if not client_id or not client_id.endswith(".apps.googleusercontent.com"):
        raise ValueError(
            f"Invalid Google OAuth client_id ({client_id!r}). "
            "Expected a value ending in '.apps.googleusercontent.com' or a path to client_secret_*.json."
        )

    target.write_text(
        json.dumps({"client_id": client_id, "client_secret": client_secret}, indent=2),
        encoding="utf-8",
    )
    return target


def load_oauth_client_credentials(data_dir: Path | None = None) -> tuple[str, str]:
    """Return (client_id, client_secret) configured for this NeurAula instance."""
    cid = os.environ.get("NEURAULA_GOOGLE_CLIENT_ID", "").strip() or DEFAULT_GOOGLE_CLIENT_ID
    csec = os.environ.get("NEURAULA_GOOGLE_CLIENT_SECRET", "").strip()
    if cid:
        return cid, csec

    base = data_dir or default_data_dir()
    cfg_file = base / "google_oauth_client.json"
    if cfg_file.is_file():
        try:
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
            block = raw.get("installed") or raw.get("web") or raw
            return (
                str(block.get("client_id", "")).strip(),
                str(block.get("client_secret", "")).strip(),
            )
        except (OSError, ValueError):
            pass
    return "", ""


def _http_json(
    url: str,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
) -> dict[str, Any]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:240]
        raise RuntimeError(f"Google API HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error contacting Google API: {exc.reason}") from exc


class ProjectStoreAndDriveSync:
    """Manages instant local auto-save, net execution state snapshots, and Google OAuth2 Drive sync."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or default_data_dir()
        self.projects_dir = self.data_dir / "projects"
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self._pkce_states: dict[str, tuple[str, str]] = {}  # state -> (code_verifier, redirect_uri)
        self._auth: dict[str, Any] = {
            "access_token": None,
            "refresh_token": None,
            "expires_at": 0.0,
            "email": None,
            "name": None,
            "picture": None,
            "folder_id": None,
            "file_ids": {},
        }
        self._load_cached_token()

    @property
    def _token_path(self) -> Path:
        return self.data_dir / "google_session.json"

    def _load_cached_token(self) -> None:
        if not self._token_path.is_file():
            return
        try:
            saved = json.loads(self._token_path.read_text(encoding="utf-8"))
            for k in ("access_token", "refresh_token", "expires_at", "email", "name", "picture"):
                if k in saved:
                    self._auth[k] = saved[k]
        except (OSError, ValueError):
            pass

    def _persist_token(self) -> None:
        try:
            payload = {
                k: self._auth[k]
                for k in ("access_token", "refresh_token", "expires_at", "email", "name", "picture")
            }
            self._token_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    # ---------- Local Auto-Save & Net Execution State ----------

    def save_local_project(self, payload: dict[str, Any], is_execution_state: bool = False) -> str:
        """Persist graph+config (auto-save) or full execution state+weights locally."""
        base_name = sanitize_filename(str(payload.get("name", "Untitled Network")))
        suffix = ".execution.neuraula.json" if is_execution_state else ".neuraula.json"
        filename = f"{base_name}{suffix}"
        payload["saved_at"] = datetime.now(timezone.utc).isoformat()
        payload["includes_weights"] = bool(is_execution_state)

        path = self.projects_dir / filename
        encoded = json.dumps(payload, indent=2)
        path.write_text(encoded, encoding="utf-8")

        # Keep pointer to latest auto-saved working config
        if not is_execution_state:
            (self.projects_dir / "_latest_autosave.json").write_text(encoded, encoding="utf-8")
        return filename

    def get_latest_autosave(self) -> dict[str, Any] | None:
        latest = self.projects_dir / "_latest_autosave.json"
        if not latest.is_file():
            return None
        try:
            return json.loads(latest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def list_local_projects(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for p in sorted(self.projects_dir.glob("*.neuraula.json"), key=lambda f: f.stat().st_mtime, reverse=True):
            if p.name.startswith("_"):
                continue
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                items.append(
                    {
                        "id": p.name,
                        "source": "local",
                        "name": raw.get("name", p.stem),
                        "filename": p.name,
                        "includes_weights": bool(raw.get("includes_weights", False)),
                        "saved_at": raw.get("saved_at"),
                    }
                )
            except (OSError, ValueError):
                continue
        return items

    def load_local_project(self, filename: str) -> dict[str, Any]:
        safe_name = Path(filename).name
        path = self.projects_dir / safe_name
        if not path.is_file():
            raise FileNotFoundError(f"Saved project {safe_name!r} not found.")
        return json.loads(path.read_text(encoding="utf-8"))

    # ---------- OAuth 2.0 + PKCE Google Sign-In ----------

    def auth_status(self) -> dict[str, Any]:
        cid, _ = load_oauth_client_credentials(self.data_dir)
        signed_in = bool(self._auth.get("access_token") or self._auth.get("refresh_token"))
        return {
            "configured": bool(cid),
            "signed_in": signed_in,
            "email": self._auth.get("email") if signed_in else None,
            "name": self._auth.get("name") if signed_in else None,
        }

    def start_oauth_flow(self, redirect_uri: str) -> str:
        """Build Google OAuth 2.0 Authorization URL with PKCE S256 challenge."""
        client_id, _ = load_oauth_client_credentials(self.data_dir)
        if not client_id:
            raise ValueError("GOOGLE_OAUTH_NOT_CONFIGURED")

        verifier = secrets.token_urlsafe(48)
        digest = hashlib.sha256(verifier.encode("ascii")).digest()
        challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
        state_token = secrets.token_urlsafe(24)
        self._pkce_states[state_token] = (verifier, redirect_uri)

        params = {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": GOOGLE_SCOPES,
            "access_type": "offline",
            "include_granted_scopes": "true",
            "prompt": "select_account",
            "state": state_token,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        return f"{GOOGLE_AUTH_ENDPOINT}?{urllib.parse.urlencode(params)}"

    def complete_oauth_callback(self, code: str, state_token: str) -> dict[str, Any]:
        """Exchange OAuth 2.0 authorization code + PKCE verifier for tokens and user profile."""
        if state_token not in self._pkce_states:
            raise ValueError("Invalid or expired OAuth state parameter.")
        verifier, redirect_uri = self._pkce_states.pop(state_token)
        client_id, client_secret = load_oauth_client_credentials(self.data_dir)

        form: dict[str, str] = {
            "client_id": client_id,
            "code": code,
            "code_verifier": verifier,
            "grant_type": "authorization_code",
            "redirect_uri": redirect_uri,
        }
        if client_secret:
            form["client_secret"] = client_secret

        token_data = _http_json(
            GOOGLE_TOKEN_ENDPOINT,
            method="POST",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            body=urllib.parse.urlencode(form).encode("utf-8"),
        )

        self._auth["access_token"] = token_data["access_token"]
        if token_data.get("refresh_token"):
            self._auth["refresh_token"] = token_data["refresh_token"]
        self._auth["expires_at"] = time.time() + float(token_data.get("expires_in", 3600)) - 60.0

        profile = _http_json(
            GOOGLE_USERINFO_ENDPOINT,
            headers={"Authorization": f"Bearer {self._auth['access_token']}"},
        )
        self._auth["email"] = profile.get("email", "Google Account")
        self._auth["name"] = profile.get("name", self._auth["email"])
        self._auth["picture"] = profile.get("picture")
        self._auth["folder_id"] = None
        self._auth["file_ids"] = {}
        self._persist_token()

        # Immediately sync latest state to Google Drive upon login!
        latest = self.get_latest_autosave()
        if latest:
            try:
                self.upload_to_drive(latest, is_execution_state=bool(latest.get("includes_weights")))
            except RuntimeError:
                pass

        return self.auth_status()

    def logout(self) -> None:
        self._auth = {
            "access_token": None,
            "refresh_token": None,
            "expires_at": 0.0,
            "email": None,
            "name": None,
            "picture": None,
            "folder_id": None,
            "file_ids": {},
        }
        if self._token_path.is_file():
            try:
                self._token_path.unlink()
            except OSError:
                pass

    def _valid_access_token(self) -> str | None:
        token = self._auth.get("access_token")
        if token and time.time() < float(self._auth.get("expires_at", 0)):
            return str(token)

        refresh = self._auth.get("refresh_token")
        if not refresh:
            return str(token) if token else None

        client_id, client_secret = load_oauth_client_credentials(self.data_dir)
        if not client_id:
            return None
        form: dict[str, str] = {
            "client_id": client_id,
            "refresh_token": str(refresh),
            "grant_type": "refresh_token",
        }
        if client_secret:
            form["client_secret"] = client_secret
        refreshed = _http_json(
            GOOGLE_TOKEN_ENDPOINT,
            method="POST",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            body=urllib.parse.urlencode(form).encode("utf-8"),
        )
        self._auth["access_token"] = refreshed["access_token"]
        self._auth["expires_at"] = time.time() + float(refreshed.get("expires_in", 3600)) - 60.0
        self._persist_token()
        return str(self._auth["access_token"])

    # ---------- Google Drive v3 Operations ----------

    def _ensure_drive_folder(self, token: str) -> str:
        if self._auth.get("folder_id"):
            return str(self._auth["folder_id"])
        q = urllib.parse.quote(
            f"name='{DRIVE_FOLDER_NAME}' and mimeType='application/vnd.google-apps.folder' and trashed=false"
        )
        res = _http_json(
            f"{GOOGLE_DRIVE_FILES_ENDPOINT}?q={q}&fields=files(id,name)",
            headers={"Authorization": f"Bearer {token}"},
        )
        files = res.get("files", [])
        if files:
            fid = str(files[0]["id"])
            self._auth["folder_id"] = fid
            return fid

        created = _http_json(
            GOOGLE_DRIVE_FILES_ENDPOINT,
            method="POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            body=json.dumps(
                {"name": DRIVE_FOLDER_NAME, "mimeType": "application/vnd.google-apps.folder"}
            ).encode("utf-8"),
        )
        fid = str(created["id"])
        self._auth["folder_id"] = fid
        return fid

    def _find_drive_file(self, token: str, folder_id: str, filename: str) -> str | None:
        cached = self._auth["file_ids"].get(filename)
        if cached:
            return str(cached)
        esc = filename.replace("'", "\\'")
        q = urllib.parse.quote(f"name='{esc}' and '{folder_id}' in parents and trashed=false")
        res = _http_json(
            f"{GOOGLE_DRIVE_FILES_ENDPOINT}?q={q}&fields=files(id,name)",
            headers={"Authorization": f"Bearer {token}"},
        )
        files = res.get("files", [])
        if files:
            fid = str(files[0]["id"])
            self._auth["file_ids"][filename] = fid
            return fid
        return None

    def upload_to_drive(self, payload: dict[str, Any], is_execution_state: bool = False) -> str | None:
        """Upload or update project JSON in the user's Google Drive if signed in."""
        token = self._valid_access_token()
        if not token:
            return None

        folder_id = self._ensure_drive_folder(token)
        base_name = sanitize_filename(str(payload.get("name", "Untitled Network")))
        suffix = ".execution.neuraula.json" if is_execution_state else ".neuraula.json"
        filename = f"{base_name}{suffix}"
        existing_id = self._find_drive_file(token, folder_id, filename)

        meta = (
            {"name": filename, "mimeType": "application/json"}
            if existing_id
            else {"name": filename, "mimeType": "application/json", "parents": [folder_id]}
        )
        boundary = f"neuraula_{secrets.token_hex(8)}"
        multipart = (
            f"--{boundary}\r\n"
            f"Content-Type: application/json; charset=UTF-8\r\n\r\n"
            f"{json.dumps(meta)}\r\n"
            f"--{boundary}\r\n"
            f"Content-Type: application/json; charset=UTF-8\r\n\r\n"
            f"{json.dumps(payload, indent=2)}\r\n"
            f"--{boundary}--"
        ).encode("utf-8")

        url = (
            f"{GOOGLE_DRIVE_UPLOAD_ENDPOINT}/{existing_id}?uploadType=multipart&fields=id,name"
            if existing_id
            else f"{GOOGLE_DRIVE_UPLOAD_ENDPOINT}?uploadType=multipart&fields=id,name"
        )
        saved = _http_json(
            url,
            method="PATCH" if existing_id else "POST",
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": f"multipart/related; boundary={boundary}",
            },
            body=multipart,
        )
        fid = str(saved["id"])
        self._auth["file_ids"][filename] = fid
        return fid

    def list_drive_projects(self) -> list[dict[str, Any]]:
        token = self._valid_access_token()
        if not token:
            return []
        folder_id = self._ensure_drive_folder(token)
        q = urllib.parse.quote(f"'{folder_id}' in parents and trashed=false")
        res = _http_json(
            f"{GOOGLE_DRIVE_FILES_ENDPOINT}?q={q}&orderBy=modifiedTime%20desc&pageSize=25&fields=files(id,name,modifiedTime)",
            headers={"Authorization": f"Bearer {token}"},
        )
        out: list[dict[str, Any]] = []
        for f in res.get("files", []):
            fname = str(f.get("name", ""))
            out.append(
                {
                    "id": str(f["id"]),
                    "source": "drive",
                    "name": fname.replace(".execution.neuraula.json", "").replace(".neuraula.json", ""),
                    "filename": fname,
                    "includes_weights": ".execution." in fname,
                    "saved_at": f.get("modifiedTime"),
                }
            )
        return out

    def load_drive_project(self, file_id: str) -> dict[str, Any]:
        token = self._valid_access_token()
        if not token:
            raise RuntimeError("Not signed in to Google Drive.")
        return _http_json(
            f"{GOOGLE_DRIVE_FILES_ENDPOINT}/{urllib.parse.quote(file_id)}?alt=media",
            headers={"Authorization": f"Bearer {token}"},
        )
