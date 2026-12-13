"""Task workspace reservation and ownership checks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


class TaskWorkspaceOwnershipError(RuntimeError):
    """Raised when a task tries to use another task's workspace."""


@dataclass(frozen=True)
class TaskWorkspaceReservation:
    requested_name: str
    task_name: str
    task_id: str
    path: Path


def _validate_task_name(task_name: str) -> None:
    if not task_name or task_name in {".", ".."}:
        raise ValueError("Task name must be non-empty")
    if Path(task_name).name != task_name or "/" in task_name or "\\" in task_name:
        raise ValueError(f"Task name must not contain path separators: {task_name!r}")


def reserve_task_workspace(
    tasks_path: Path,
    requested_name: str,
    task_id: str,
) -> TaskWorkspaceReservation:
    """Atomically reserve a uniquely owned task directory."""

    _validate_task_name(requested_name)
    tasks_path.mkdir(parents=True, exist_ok=True)
    suffix = task_id.replace("-", "")[-8:] or "task"
    candidates = [requested_name, f"{requested_name}_{suffix}"]
    candidates.extend(f"{requested_name}_{suffix}_{index}" for index in range(2, 1000))

    for task_name in candidates:
        task_path = tasks_path / task_name
        try:
            task_path.mkdir()
        except FileExistsError:
            continue

        manifest = {
            "layout_version": 2,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "task": {
                "task_id": task_id,
                "task_name": task_name,
                "requested_name": requested_name,
            },
        }
        (task_path / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=True),
            encoding="utf-8",
        )
        return TaskWorkspaceReservation(
            requested_name=requested_name,
            task_name=task_name,
            task_id=task_id,
            path=task_path,
        )

    raise RuntimeError(f"Unable to reserve task workspace for {requested_name!r}")


def assert_task_workspace_owner(
    workspace: Path,
    task_id: str,
    *,
    allow_legacy: bool = False,
) -> None:
    """Assert that a manifest-owned workspace belongs to ``task_id``."""

    manifest_path = workspace / "manifest.json"
    if not manifest_path.exists():
        if allow_legacy:
            return
        raise TaskWorkspaceOwnershipError(
            f"Task workspace has no ownership manifest: {workspace}"
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TaskWorkspaceOwnershipError(
            f"Task workspace manifest is unreadable: {manifest_path}"
        ) from exc

    owner = manifest.get("task", {}).get("task_id") or manifest.get("task_id")
    if owner and owner != task_id:
        raise TaskWorkspaceOwnershipError(
            f"Task workspace {workspace} belongs to {owner}, not {task_id}"
        )
    if not owner and not allow_legacy:
        raise TaskWorkspaceOwnershipError(
            f"Task workspace manifest has no task owner: {manifest_path}"
        )


def requested_task_name(workspace: Path) -> str | None:
    """Return the originally requested name recorded by the reservation."""

    manifest_path = workspace / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return manifest.get("task", {}).get("requested_name")
