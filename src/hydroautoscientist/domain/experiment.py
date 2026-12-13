"""
Experiment data models.

Defines the Experiment structure for individual experiments within a task.
"""

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, Optional

from pydantic import BaseModel, ConfigDict, Field


class ExperimentStatus(str, Enum):
    """Experiment lifecycle status."""
    CREATED = "created"
    CONFIG_GENERATED = "config_generated"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class Experiment(BaseModel):
    """An individual experiment within a task."""
    model_config = ConfigDict(protected_namespaces=())

    id: str = Field(description="Unique experiment identifier (e.g., exp_001)")
    task_id: str = Field(description="Parent task ID")
    name: str = Field(description="Experiment name (e.g., lstm_baseline)")
    description: Optional[str] = Field(default=None, description="Experiment description")

    # Paths
    config_path: Optional[Path] = Field(default=None, description="Path to neuralhydrology config.yml")
    results_path: Optional[Path] = Field(default=None, description="Path to results directory")

    # Status
    status: ExperimentStatus = Field(default=ExperimentStatus.CREATED, description="Current status")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation timestamp")
    started_at: Optional[datetime] = Field(default=None, description="Execution start timestamp")
    completed_at: Optional[datetime] = Field(default=None, description="Completion timestamp")

    # Results (populated after completion)
    metrics: Optional[Dict[str, float]] = Field(default=None, description="Performance metrics")
    best_epoch: Optional[int] = Field(default=None, description="Best training epoch")
    model_path: Optional[Path] = Field(default=None, description="Path to best model weights")

    # Architecture info
    model_type: Optional[str] = Field(default=None, description="Model type (lstm, gru, transformer, etc.)")
    architecture_summary: Optional[str] = Field(default=None, description="Architecture description")

    def update_status(self, new_status: ExperimentStatus) -> None:
        """Update experiment status."""
        self.status = new_status
        if new_status == ExperimentStatus.RUNNING:
            self.started_at = datetime.now()
        elif new_status in [ExperimentStatus.COMPLETED, ExperimentStatus.FAILED, ExperimentStatus.CANCELLED]:
            self.completed_at = datetime.now()

    def set_results(self, metrics: Dict[str, float], best_epoch: int, model_path: Path) -> None:
        """Set experiment results after completion."""
        self.metrics = metrics
        self.best_epoch = best_epoch
        self.model_path = model_path
        self.update_status(ExperimentStatus.COMPLETED)

    def get_nse(self) -> Optional[float]:
        """Get NSE metric value."""
        return self.metrics.get("NSE") if self.metrics else None

    def get_kge(self) -> Optional[float]:
        """Get KGE metric value."""
        return self.metrics.get("KGE") if self.metrics else None

    def is_successful(self) -> bool:
        """Check if experiment completed successfully."""
        return self.status == ExperimentStatus.COMPLETED and self.metrics is not None
