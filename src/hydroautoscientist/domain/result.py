"""
Result data models.

Defines the Result structure for experiment results,
including metrics, model weights, and training logs.
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class TrainingLog(BaseModel):
    """Training log information."""
    total_epochs: int = Field(description="Total training epochs")
    best_epoch: int = Field(description="Best epoch based on validation metrics")
    final_train_loss: float = Field(description="Final training loss")
    final_val_loss: float = Field(description="Final validation loss")
    learning_rate_history: Dict[int, float] = Field(
        default_factory=dict,
        description="Learning rate at each epoch milestone"
    )


class Metrics(BaseModel):
    """Performance metrics for an experiment."""
    # Primary metrics
    nse: float = Field(description="Nash-Sutcliffe Efficiency")
    kge: float = Field(description="Kling-Gupta Efficiency")
    bias: float = Field(description="Relative bias")

    # Additional metrics
    nse_log: Optional[float] = Field(default=None, description="NSE on log-transformed flow")
    alpha_nse: Optional[float] = Field(default=None, description="Alpha-NSE (variability)")
    beta_nse: Optional[float] = Field(default=None, description="Beta-NSE (volume)")

    # Per-basin metrics (optional)
    per_basin_nse: Optional[Dict[str, float]] = Field(
        default=None,
        description="NSE for each basin"
    )
    per_basin_kge: Optional[Dict[str, float]] = Field(
        default=None,
        description="KGE for each basin"
    )

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "NSE": self.nse,
            "KGE": self.kge,
            "Bias": self.bias,
            "NSE_log": self.nse_log,
            "Alpha-NSE": self.alpha_nse,
            "Beta-NSE": self.beta_nse,
        }

class Result(BaseModel):
    """Complete results of an experiment."""
    model_config = ConfigDict(protected_namespaces=())

    experiment_id: str = Field(description="Experiment ID")
    task_id: str = Field(description="Parent task ID")

    # Metrics
    metrics: Metrics = Field(description="Performance metrics")

    # Paths
    model_path: Path = Field(description="Path to best model weights")
    training_log_path: Path = Field(description="Path to training log file")
    prediction_path: Optional[Path] = Field(default=None, description="Path to predictions file")

    # Training info
    training_log: Optional[TrainingLog] = Field(default=None, description="Training log summary")

    # Timestamps
    created_at: datetime = Field(default_factory=datetime.now, description="Result creation timestamp")

    # Analysis (optional)
    analysis_notes: Optional[str] = Field(default=None, description="Analysis notes from Evaluator")
    recommendations: Optional[List[str]] = Field(default=None, description="Recommendations for improvement")

    def get_summary(self) -> str:
        """Get a summary string of the results."""
        return (
            f"Experiment {self.experiment_id}: "
            f"NSE={self.metrics.nse:.3f}, "
            f"KGE={self.metrics.kge:.3f}, "
            f"Bias={self.metrics.bias:.3f}"
        )
