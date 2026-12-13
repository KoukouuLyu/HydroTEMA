"""
Models module - Data structures and schemas.

Defines core data models using Pydantic for validation:
- Task: Modeling task with scientific objectives
- TaskConfig: Task configuration (objectives, metrics, data range)
- Experiment: Individual experiment within a task
- Result: Experiment results (metrics, model weights, logs)
- WorkflowState: Workflow pipeline state tracking
"""

from hydroautoscientist.domain.task import Task, TaskConfig, TaskStatus
from hydroautoscientist.domain.experiment import Experiment, ExperimentStatus
from hydroautoscientist.domain.result import Result
from hydroautoscientist.domain.workflow import (
    WorkflowState,
    AgentState,
    AgentStateStatus,
    AgentName,
)

__all__ = [
    "Task",
    "TaskConfig",
    "TaskStatus",
    "Experiment",
    "ExperimentStatus",
    "Result",
    "WorkflowState",
    "AgentState",
    "AgentStateStatus",
    "AgentName",
]