"""
Persistent workflow checkpoint support for resume.

The checkpoint stores workflow-level state only. NH training itself is resumed
at the HydroAutoScientist iteration boundary, not at a neuralhydrology epoch.
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from hydroautoscientist.artifacts import ArtifactPaths
from hydroautoscientist.domain.workflow import AgentName, WorkflowState
from hydroautoscientist.workflow.task_identity import assert_task_workspace_owner


CHECKPOINT_FILENAME = "workflow_checkpoint.json"
RESUMABLE_STATUSES = {"running", "interrupted"}
CHECKPOINT_REPLACE_RETRIES = 3
CHECKPOINT_REPLACE_RETRY_DELAY_SECONDS = 0.05


class WorkflowCheckpoint(BaseModel):
    """Minimal persisted state needed to continue a workflow after interruption."""

    schema_version: int = Field(default=2)
    task_name: str
    task_workspace: str
    task: Dict[str, Any] = Field(default_factory=dict)
    status: str = "running"
    phase: str = "created"
    iteration: int = 0
    max_iterations: Optional[int] = None
    # Legacy pre-round naming, retained for old checkpoint compatibility.
    search_step_count: int = 0
    max_search_steps: Optional[int] = None
    search_round_count: int = 0
    max_search_rounds: Optional[int] = None
    training_run_count: int = 0
    max_training_runs: Optional[int] = None
    search_candidate_keys: List[str] = Field(default_factory=list)
    architecture: Optional[Dict[str, Any]] = None
    workflow_history: List[Dict[str, Any]] = Field(default_factory=list)
    eval_result: Optional[Dict[str, Any]] = None
    current_path_info: Optional[Dict[str, Any]] = None
    pending_path_decision_type: str = "initial_design"
    search_tree_path: Optional[str] = None
    active_search_node_id: Optional[str] = None
    best_search_node_id: Optional[str] = None
    workflow_state: WorkflowState
    task_experiments: List[str] = Field(default_factory=list)
    incomplete_experiment_id: Optional[str] = None
    updated_at: datetime = Field(default_factory=datetime.now)

    @property
    def workspace_path(self) -> Path:
        """Return the task workspace as a Path."""
        return Path(self.task_workspace)

    def is_resumable(self) -> bool:
        """Return whether this checkpoint represents a workflow that can continue."""
        return self.status in RESUMABLE_STATUSES


class WorkflowCheckpointStore:
    """Read, write, and discover workflow checkpoints under workspace/tasks."""

    def __init__(self, tasks_path: Path):
        self.tasks_path = Path(tasks_path)

    def path_for(self, task_workspace: Path) -> Path:
        """Return the checkpoint path for a task workspace."""
        return ArtifactPaths.for_task(Path(task_workspace)).checkpoint_path()

    def existing_path_for(self, task_workspace: Path) -> Path:
        """Return the existing checkpoint path, accepting the legacy root layout."""
        return ArtifactPaths.for_task(Path(task_workspace)).existing_checkpoint_path()

    def save(self, checkpoint: WorkflowCheckpoint) -> Path:
        """Atomically save a checkpoint."""
        task_id = str(
            checkpoint.task.get("id")
            or checkpoint.task.get("task_id")
            or checkpoint.workflow_state.task_id
        )
        assert_task_workspace_owner(checkpoint.workspace_path, task_id, allow_legacy=True)
        checkpoint.updated_at = datetime.now()
        path = self.path_for(checkpoint.workspace_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        temp_path.write_text(
            json.dumps(checkpoint.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self._replace_with_retry(temp_path, path)
        return path

    def _replace_with_retry(self, temp_path: Path, path: Path) -> None:
        last_error: Optional[OSError] = None
        for attempt in range(CHECKPOINT_REPLACE_RETRIES + 1):
            try:
                temp_path.replace(path)
                return
            except PermissionError as exc:
                last_error = exc
                if attempt >= CHECKPOINT_REPLACE_RETRIES:
                    break
                time.sleep(CHECKPOINT_REPLACE_RETRY_DELAY_SECONDS)
        if last_error is not None:
            raise last_error

    def load(self, task_workspace: Path) -> WorkflowCheckpoint:
        """Load a checkpoint from a task workspace."""
        path = self.existing_path_for(task_workspace)
        data = json.loads(path.read_text(encoding="utf-8"))
        checkpoint = WorkflowCheckpoint.model_validate(data)
        if int(data.get("schema_version") or 1) < 2:
            self._upgrade_legacy_active_time(checkpoint)
            checkpoint.schema_version = 2
        self._migrate_legacy_search_step_fields(checkpoint)
        return checkpoint

    @staticmethod
    def _migrate_legacy_search_step_fields(checkpoint: "WorkflowCheckpoint") -> None:
        """Carry legacy search_step fields into the search_round naming.

        Older checkpoints persisted ``search_step_count``/``max_search_steps``;
        new code reads ``search_round_count``/``max_search_rounds``. Migrate
        only when the new fields are unset so a fresh checkpoint keeps both.
        """
        if checkpoint.search_round_count == 0 and checkpoint.search_step_count:
            checkpoint.search_round_count = checkpoint.search_step_count
        if checkpoint.max_search_rounds is None and checkpoint.max_search_steps is not None:
            checkpoint.max_search_rounds = checkpoint.max_search_steps

    def try_load(self, task_workspace: Path) -> Optional[WorkflowCheckpoint]:
        """Load a checkpoint if present and valid."""
        path = self.existing_path_for(task_workspace)
        if not path.exists():
            return None
        try:
            return self.load(task_workspace)
        except (OSError, json.JSONDecodeError, ValueError):
            return None

    def reconcile_stale_running(
        self,
        task_workspace: Path,
        *,
        stale_after_seconds: int = 300,
    ) -> Optional[WorkflowCheckpoint]:
        """Convert an abandoned running checkpoint into an interrupted task."""
        checkpoint = self.try_load(task_workspace)
        if checkpoint is None or checkpoint.status != "running":
            return checkpoint
        age_seconds = max(0.0, (datetime.now() - checkpoint.updated_at).total_seconds())
        if age_seconds <= max(1, int(stale_after_seconds)):
            return checkpoint

        last_heartbeat = checkpoint.updated_at
        checkpoint.status = "interrupted"
        checkpoint.workflow_state.status = "interrupted"
        checkpoint.workflow_state.active_segment_started_at = None
        checkpoint.workflow_state.add_log(
            AgentName.NAVIGATOR,
            f"Stale running checkpoint recovered as interrupted after {int(age_seconds)} seconds without heartbeat.",
            level="WARN",
        )
        self.save(checkpoint)
        self._write_stale_partial_summary(checkpoint, last_heartbeat=last_heartbeat)
        return checkpoint

    def _write_stale_partial_summary(
        self,
        checkpoint: WorkflowCheckpoint,
        *,
        last_heartbeat: datetime,
    ) -> None:
        paths = ArtifactPaths.for_task(checkpoint.workspace_path)
        summary_path = paths.final_summary_path()
        if not summary_path.exists():
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(
                "\n".join(
                    [
                        "# Final Summary",
                        "",
                        "- status: `interrupted`",
                        f"- total_iterations: `{checkpoint.iteration}`",
                        f"- experiments_count: `{len(checkpoint.task_experiments)}`",
                        "- stopped_reason: `stale_running_checkpoint`",
                        f"- checkpoint_phase: `{checkpoint.phase}`",
                        f"- last_heartbeat: `{last_heartbeat.isoformat()}`",
                        "",
                        "Partial summary generated from the last persisted workflow checkpoint.",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
        manifest_path = paths.manifest_path()
        if not manifest_path.exists():
            return
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        reports = manifest.setdefault("artifacts", {}).setdefault("reports", {})
        reports["final_summary"] = "reports/final_summary.md"
        manifest["generated_at"] = datetime.now().isoformat()
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def find_latest_resumable(self) -> Optional[WorkflowCheckpoint]:
        """Return the newest running/interrupted checkpoint, ignoring completed tasks."""
        candidates: List[WorkflowCheckpoint] = []
        if not self.tasks_path.exists():
            return None
        for item in self.tasks_path.iterdir():
            if not item.is_dir():
                continue
            checkpoint = self.reconcile_stale_running(item)
            if checkpoint is not None and checkpoint.is_resumable():
                candidates.append(checkpoint)
        if not candidates:
            return None
        return max(candidates, key=lambda checkpoint: checkpoint.updated_at)

    def _upgrade_legacy_active_time(self, checkpoint: WorkflowCheckpoint) -> None:
        """Legacy checkpoints cannot distinguish active runtime from offline gaps."""
        state = checkpoint.workflow_state
        if state.active_elapsed_seconds:
            return
        state.active_elapsed_seconds = 0.0
        state.active_segment_started_at = None
