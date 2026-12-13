"""Shared basin-file resolution helpers."""

from pathlib import Path
from typing import Any, Iterable, List, Optional


def resolve_task_basin_file(
    task: Any,
    basin_file: Path | str,
    *,
    settings: Optional[Any] = None,
) -> Path:
    """Resolve a task basin file consistently across Memory and Experimenter."""
    path = basin_file if isinstance(basin_file, Path) else Path(str(basin_file))
    candidates = list(iter_task_basin_file_candidates(task, path, settings=settings))
    if path.is_absolute():
        return path
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else path


def iter_task_basin_file_candidates(
    task: Any,
    basin_file: Path,
    *,
    settings: Optional[Any] = None,
) -> Iterable[Path]:
    if basin_file.is_absolute():
        yield basin_file
        return

    seen = set()

    def add(candidate: Path) -> List[Path]:
        resolved_key = str(candidate)
        if resolved_key in seen:
            return []
        seen.add(resolved_key)
        return [candidate]

    workspace_path = getattr(task, "workspace_path", None)
    if workspace_path:
        workspace_path = Path(workspace_path)
        for candidate in add(workspace_path / basin_file):
            yield candidate
        if len(workspace_path.parents) >= 2:
            for candidate in add(workspace_path.parents[1] / basin_file):
                yield candidate
        if len(workspace_path.parents) >= 3:
            for candidate in add(workspace_path.parents[2] / basin_file):
                yield candidate

    if settings is not None:
        resolver = getattr(settings, "resolve_project_path", None)
        if callable(resolver):
            resolved = resolver(basin_file)
            if resolved is not None:
                for candidate in add(Path(resolved)):
                    yield candidate
        workspace = getattr(settings, "workspace_path", None)
        if workspace:
            for candidate in add(Path(workspace) / basin_file):
                yield candidate

    for candidate in add(basin_file):
        yield candidate
