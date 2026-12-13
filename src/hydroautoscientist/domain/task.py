"""
Task data models.

Defines typed scientific tasks and their data configurations.
"""

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from hydroautoscientist.config.settings import get_settings


def _task_default_data_value(key: str, default):
    return get_settings().get_project_config("defaults", "data", key, default=default)


SUPPORTED_TASK_TYPES = ["runoff_prediction"]


def normalize_task_type(task_type: Optional[str]) -> str:
    """Normalize typed task identifiers while keeping the interface open-ended."""
    value = str(task_type or "").strip().lower()
    return value or "runoff_prediction"


class TaskStatus(str, Enum):
    """Task lifecycle status."""

    CREATED = "created"
    PLANNING = "planning"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"


class DataConfig(BaseModel):
    """Data configuration for a task."""

    dataset: str = Field(
        default_factory=lambda: str(_task_default_data_value("dataset", "camels_us")),
        description="Dataset name",
    )
    data_dir: Optional[Path] = Field(
        default=None,
        description="Path to dataset directory (relative to neuralhydrology)",
    )
    basin_file: Optional[Path] = Field(
        default_factory=lambda: Path(str(_task_default_data_value("basin_file", "basins/01013500_basin.txt"))),
        description="Path to basin list file",
    )
    train_start_date: Optional[str] = Field(
        default_factory=lambda: str(_task_default_data_value("train_start_date", "01/10/1980")),
        description="Training start date (DD/MM/YYYY)",
    )
    train_end_date: Optional[str] = Field(
        default_factory=lambda: str(_task_default_data_value("train_end_date", "30/09/1995")),
        description="Training end date (DD/MM/YYYY)",
    )
    validation_start_date: Optional[str] = Field(
        default_factory=lambda: str(_task_default_data_value("validation_start_date", "01/10/1995")),
        description="Validation start date",
    )
    validation_end_date: Optional[str] = Field(
        default_factory=lambda: str(_task_default_data_value("validation_end_date", "30/09/2000")),
        description="Validation end date",
    )
    test_start_date: Optional[str] = Field(
        default_factory=lambda: str(_task_default_data_value("test_start_date", "01/10/2000")),
        description="Test start date",
    )
    test_end_date: Optional[str] = Field(
        default_factory=lambda: str(_task_default_data_value("test_end_date", "30/09/2008")),
        description="Test end date",
    )
    forcings: List[str] = Field(
        default_factory=lambda: list(_task_default_data_value("forcings", ["daymet"])),
        description="Forcing products",
    )
    dynamic_inputs: List[str] = Field(
        default_factory=lambda: list(
            _task_default_data_value(
                "dynamic_inputs",
                ["prcp(mm/day)", "srad(W/m2)", "tmax(C)", "tmin(C)", "vp(Pa)"],
            )
        ),
        description="Dynamic input variables",
    )
    static_attributes: List[str] = Field(
        default_factory=lambda: list(_task_default_data_value("static_attributes", [])),
        description="Static basin attributes",
    )

    def get_data_dir(self, base_path: Optional[Path] = None) -> Path:
        """Get absolute data directory path."""
        if self.data_dir is None:
            if base_path is None:
                base_path = Path(__file__).parent.parent.parent.parent
            return base_path / "../neuralhydrology/data/CAMELS_US"
        return self.data_dir if self.data_dir.is_absolute() else base_path / self.data_dir


class TaskConfig(BaseModel):
    """Task configuration for typed scientific workflows."""

    model_config = ConfigDict(protected_namespaces=())

    task_type: str = Field(default="runoff_prediction", description="Typed scientific task identifier")
    research_notes: str = Field(default="", description="Optional advisory notes for the LLM scientist")
    objective: str = Field(
        default="Runoff prediction task",
        description="Human-readable task objective summary",
    )
    time_scale: str = Field(
        default_factory=lambda: str(get_settings().get_project_config("defaults", "time_scale", default="daily")),
        description="Time scale (daily/hourly/monthly)",
    )
    data_config: DataConfig = Field(default_factory=DataConfig, description="Data configuration")
    model_type_preference: Optional[str] = Field(
        default=None,
        description="Optional architecture preference",
    )
    constraints: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional constraints or requirements",
    )

    def model_post_init(self, __context) -> None:
        self.task_type = normalize_task_type(self.task_type)
        if not self.objective:
            self.objective = self.default_objective_text()

    def default_objective_text(self) -> str:
        if self.task_type == "runoff_prediction":
            return "Runoff prediction task"
        return f"{self.task_type} task"

    def display_goal(self) -> str:
        notes = str(self.research_notes or "").strip()
        return f"{self.task_type}: {notes}" if notes else self.task_type

    def display_summary(self) -> str:
        """Compact human-facing summary for logs and status output."""
        notes = str(self.research_notes or "").strip()
        return f"{self.task_type} ({notes})" if notes else self.task_type


class Task(BaseModel):
    """A typed scientific modeling task."""

    id: str = Field(description="Unique task identifier")
    name: str = Field(description="Task name")
    config: TaskConfig = Field(description="Task configuration")
    experiments: List[str] = Field(default_factory=list, description="List of experiment IDs")
    status: TaskStatus = Field(default=TaskStatus.CREATED, description="Current status")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation timestamp")
    updated_at: datetime = Field(default_factory=datetime.now, description="Last update timestamp")
    workspace_path: Optional[Path] = Field(default=None, description="Path to task workspace")

    def update_status(self, new_status: TaskStatus) -> None:
        """Update task status."""
        self.status = new_status
        self.updated_at = datetime.now()

    def add_experiment(self, experiment_id: str) -> None:
        """Add an experiment to this task."""
        if experiment_id not in self.experiments:
            self.experiments.append(experiment_id)
            self.updated_at = datetime.now()

    def get_experiment_count(self) -> int:
        """Get the number of experiments in this task."""
        return len(self.experiments)
