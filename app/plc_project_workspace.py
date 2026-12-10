"""Persistent, isolated project workspaces for the unified PLC Copilot."""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = ROOT / "plc_ingestion" / "workspaces"


def _safe_id(workspace_id: str) -> str:
    value = "".join(ch for ch in str(workspace_id) if ch.isalnum() or ch in "-_")
    if not value:
        raise ValueError("Invalid workspace id")
    return value


def ensure_root() -> Path:
    WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
    return WORKSPACE_ROOT


def create_workspace(name: str) -> dict:
    ensure_root()
    workspace_id = uuid.uuid4().hex[:12]
    directory = WORKSPACE_ROOT / workspace_id
    directory.mkdir(parents=True)
    for subdir in ("sources", "parsed", "ir", "graph", "index", "exports"):
        (directory / subdir).mkdir()
    workspace = {"id": workspace_id, "name": name.strip() or "PLC Project", "sources": [], "created_at": None}
    (directory / "project.json").write_text(json.dumps(workspace, indent=2, ensure_ascii=False), encoding="utf-8")
    return workspace


def list_workspaces() -> list[dict]:
    ensure_root()
    workspaces = []
    for directory in sorted(WORKSPACE_ROOT.iterdir(), key=lambda p: p.name, reverse=True):
        project_file = directory / "project.json"
        if project_file.is_file():
            try:
                workspaces.append(json.loads(project_file.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
    return workspaces


def get_workspace(workspace_id: str) -> dict:
    directory = WORKSPACE_ROOT / _safe_id(workspace_id)
    project_file = directory / "project.json"
    if not project_file.is_file():
        raise KeyError(workspace_id)
    return json.loads(project_file.read_text(encoding="utf-8"))


def workspace_directory(workspace_id: str) -> Path:
    directory = WORKSPACE_ROOT / _safe_id(workspace_id)
    if not (directory / "project.json").is_file():
        raise KeyError(workspace_id)
    return directory


def save_source(workspace_id: str, filename: str, content: str) -> dict:
    directory = workspace_directory(workspace_id)
    safe_name = Path(filename or "uploaded.plc").name
    if safe_name in {"", ".", ".."}:
        raise ValueError("Invalid filename")
    source_path = directory / "sources" / safe_name
    source_path.write_text(content, encoding="utf-8")
    project_file = directory / "project.json"
    workspace = json.loads(project_file.read_text(encoding="utf-8"))
    if safe_name not in workspace["sources"]:
        workspace["sources"].append(safe_name)
    project_file.write_text(json.dumps(workspace, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        display_path = str(source_path.relative_to(ROOT))
    except ValueError:
        display_path = str(source_path)
    return {"filename": safe_name, "path": display_path, "size": len(content.encode("utf-8"))}


def save_artifact(workspace_id: str, artifact_name: str, payload: dict) -> dict:
    directory = workspace_directory(workspace_id)
    safe_name = Path(artifact_name).name
    target = directory / "parsed" / safe_name
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"artifact": str(target.relative_to(ROOT)), "filename": safe_name}


def delete_workspace(workspace_id: str) -> None:
    directory = workspace_directory(workspace_id)
    shutil.rmtree(directory)
