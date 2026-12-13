"""
Workflow state management.

Tracks the state of the multi-agent workflow pipeline.
"""

import json
from collections import deque
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Deque, Dict, Optional

from pydantic import BaseModel, Field


class AgentStateStatus(str, Enum):
    """Status of an individual agent in the workflow."""
    WAITING = "waiting"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class AgentName(str, Enum):
    """Names of agents in the pipeline."""
    NAVIGATOR = "Navigator"
    PLANNER = "Planner"
    EXPERIMENTER = "Experimenter"
    EVALUATOR = "Evaluator"


class AgentState(BaseModel):
    """State of a single agent."""
    name: AgentName = Field(description="Agent name")
    status: AgentStateStatus = Field(
        default=AgentStateStatus.WAITING,
        description="Current status"
    )
    action: Optional[str] = Field(default=None, description="Current action description")
    started_at: Optional[datetime] = Field(default=None, description="Start timestamp")
    completed_at: Optional[datetime] = Field(default=None, description="Completion timestamp")
    error: Optional[str] = Field(default=None, description="Error message if failed")
    iteration: Optional[int] = Field(default=None, description="Workflow iteration for the current state")

    def start(self, action: str, iteration: Optional[int] = None) -> None:
        """Mark agent as running with an action."""
        self.status = AgentStateStatus.RUNNING
        self.action = action
        self.started_at = datetime.now()
        self.completed_at = None
        self.error = None
        self.iteration = iteration

    def complete(self, action: Optional[str] = None, iteration: Optional[int] = None) -> None:
        """Mark agent as completed."""
        self.status = AgentStateStatus.COMPLETED
        if action:
            self.action = action
        self.completed_at = datetime.now()
        self.error = None
        if iteration is not None:
            self.iteration = iteration

    def fail(self, error: str, iteration: Optional[int] = None) -> None:
        """Mark agent as failed."""
        self.status = AgentStateStatus.FAILED
        self.error = error
        self.completed_at = datetime.now()
        if iteration is not None:
            self.iteration = iteration

    def skip(self, reason: str, iteration: Optional[int] = None) -> None:
        """Mark agent as skipped."""
        self.status = AgentStateStatus.SKIPPED
        self.action = f"Skipped: {reason}"
        self.completed_at = datetime.now()
        self.error = None
        if iteration is not None:
            self.iteration = iteration


class LogEntry(BaseModel):
    """A single log entry."""
    timestamp: datetime = Field(default_factory=datetime.now)
    agent: AgentName = Field(description="Agent that generated the log")
    message: str = Field(description="Log message")
    level: str = Field(default="INFO", description="Log level (INFO/WARN/ERROR)")


class WorkflowState(BaseModel):
    """
    Complete state of the workflow pipeline.

    Tracks all agent states and maintains a log queue for real-time display.
    """
    task_name: str = Field(description="Task name")
    task_id: str = Field(description="Task ID")
    status: str = Field(default="pending", description="Overall workflow status")

    # Agent states
    agents: Dict[AgentName, AgentState] = Field(
        default_factory=lambda: {
            AgentName.NAVIGATOR: AgentState(name=AgentName.NAVIGATOR),
            AgentName.PLANNER: AgentState(name=AgentName.PLANNER),
            AgentName.EXPERIMENTER: AgentState(name=AgentName.EXPERIMENTER),
            AgentName.EVALUATOR: AgentState(name=AgentName.EVALUATOR),
        },
        description="Agent states"
    )

    # Current step
    current_step: str = Field(default="Initializing", description="Current step description")
    current_iteration: int = Field(default=0, description="Current workflow iteration")
    current_training_setup: Optional[Dict[str, str]] = Field(
        default=None,
        description="Current training setup summary for display",
    )
    current_nh_status: Optional[str] = Field(
        default=None,
        description="Latest single-line NH training/evaluation status for display",
    )
    current_training_metrics: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Latest epoch-level training metrics for display",
    )
    external_output_active: bool = Field(
        default=False,
        description="Whether an external process is actively writing progress to the terminal",
    )

    # Timing
    started_at: Optional[datetime] = Field(default=None, description="Workflow start time")
    completed_at: Optional[datetime] = Field(default=None, description="Workflow completion time")
    active_elapsed_seconds: float = Field(
        default=0.0,
        description="Accumulated active workflow runtime, excluding offline gaps between resume sessions.",
    )
    active_segment_started_at: Optional[datetime] = Field(
        default=None,
        description="Start timestamp for the currently active run/resume segment.",
    )

    # Log queue (not persisted, only for display)
    log_entries: list = Field(default_factory=list, description="Log entries")
    agent_result_entries: list = Field(default_factory=list, description="Compact agent result entries")
    iteration_result_entries: list = Field(default_factory=list, description="Compact per-iteration result entries")
    search_tree_snapshot: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Latest value-guided search tree snapshot for live CLI display",
    )
    memory_evidence_snapshot: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Latest Memory evidence packet summary for live CLI display",
    )

    def start_workflow(self, now: Optional[datetime] = None) -> None:
        """Mark workflow as started."""
        current_time = now or datetime.now()
        self.started_at = self.started_at or current_time
        self.status = "running"
        self.completed_at = None
        self.start_or_resume_active_segment(current_time)

    def complete_workflow(self, success: bool = True, now: Optional[datetime] = None) -> None:
        """Mark workflow as completed."""
        current_time = now or datetime.now()
        self.finish_active_segment(current_time)
        self.completed_at = current_time
        self.status = "completed" if success else "failed"

    def start_or_resume_active_segment(self, now: Optional[datetime] = None) -> None:
        """Start a new active runtime segment if none is currently running."""
        current_time = now or datetime.now()
        if self.started_at is None:
            self.started_at = current_time
        if self.active_segment_started_at is None:
            self.active_segment_started_at = current_time
        self.status = "running"
        self.completed_at = None

    def restart_active_segment_for_resume(self, now: Optional[datetime] = None) -> None:
        """Start resume timing now, discarding any stale open segment from before interruption."""
        current_time = now or datetime.now()
        if self.started_at is None:
            self.started_at = current_time
        self.active_segment_started_at = current_time
        self.status = "running"
        self.completed_at = None

    def repair_active_elapsed_from_log_gaps(
        self,
        max_offline_gap_seconds: float = 12 * 3600,
        tolerance_seconds: float = 300,
    ) -> None:
        """Best-effort repair for checkpoints that accidentally counted long offline gaps."""
        timestamps = []
        for entry in self.log_entries:
            timestamp = self._coerce_datetime((entry or {}).get("timestamp"))
            if timestamp is not None:
                timestamps.append(timestamp)
        if len(timestamps) < 2:
            return
        timestamps = sorted(timestamps)
        estimated = 0.0
        saw_offline_gap = False
        for previous, current in zip(timestamps, timestamps[1:]):
            delta = (current - previous).total_seconds()
            if delta <= 0:
                continue
            if delta > max_offline_gap_seconds:
                saw_offline_gap = True
                continue
            estimated += delta
        if saw_offline_gap and self.active_elapsed_seconds > estimated + tolerance_seconds:
            self.active_elapsed_seconds = estimated
            self.active_segment_started_at = None

    def _coerce_datetime(self, value: Any) -> Optional[datetime]:
        if isinstance(value, datetime):
            return value
        if isinstance(value, str):
            try:
                return datetime.fromisoformat(value)
            except ValueError:
                return None
        return None

    def touch_active_time(self, now: Optional[datetime] = None) -> None:
        """Accumulate elapsed time for the current active segment and keep it open."""
        if self.active_segment_started_at is None:
            return
        current_time = now or datetime.now()
        elapsed = (current_time - self.active_segment_started_at).total_seconds()
        if elapsed > 0:
            self.active_elapsed_seconds += elapsed
        self.active_segment_started_at = current_time

    def finish_active_segment(self, now: Optional[datetime] = None) -> None:
        """Close the current active segment without counting later offline time."""
        self.touch_active_time(now)
        self.active_segment_started_at = None

    def get_elapsed_seconds(self, now: Optional[datetime] = None) -> float:
        """Get elapsed time in seconds."""
        if self.started_at is None:
            return 0.0
        elapsed = float(self.active_elapsed_seconds or 0.0)
        if self.active_segment_started_at is not None:
            current_time = now or datetime.now()
            active_delta = (current_time - self.active_segment_started_at).total_seconds()
            elapsed += max(0.0, active_delta)
        return elapsed

    def get_elapsed_str(self) -> str:
        """Get elapsed time as HH:MM:SS string."""
        seconds = int(self.get_elapsed_seconds())
        hours, remainder = divmod(seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def update_agent(
        self,
        agent_name: AgentName,
        status: Optional[AgentStateStatus] = None,
        action: Optional[str] = None,
        error: Optional[str] = None,
        iteration: Optional[int] = None,
    ) -> None:
        """
        Update an agent's state.

        Parameters
        ----------
        agent_name : AgentName
            Agent to update.
        status : Optional[AgentStateStatus]
            New status.
        action : Optional[str]
            Current/completed action.
        error : Optional[str]
            Error message if failed.
        """
        agent = self.agents[agent_name]
        effective_iteration = iteration if iteration is not None else self.current_iteration or None

        if status == AgentStateStatus.RUNNING:
            agent.start(action or "Working...", iteration=effective_iteration)
        elif status == AgentStateStatus.COMPLETED:
            agent.complete(action, iteration=effective_iteration)
        elif status == AgentStateStatus.FAILED:
            agent.fail(error or "Unknown error", iteration=effective_iteration)
        elif status == AgentStateStatus.SKIPPED:
            agent.skip(action or "Not needed", iteration=effective_iteration)
        elif action:
            agent.action = action
            if effective_iteration is not None:
                agent.iteration = effective_iteration

    def start_iteration(self, iteration: int) -> None:
        """Prepare workflow state for a new iteration."""
        self.current_iteration = iteration
        self.current_step = f"Step {iteration}: Initializing"
        self.current_training_setup = None
        self.current_nh_status = None
        self.current_training_metrics = None
        self.external_output_active = False
        for agent_name in [AgentName.PLANNER, AgentName.EXPERIMENTER, AgentName.EVALUATOR]:
            agent = self.agents[agent_name]
            agent.status = AgentStateStatus.WAITING
            agent.action = "Waiting for this iteration"
            agent.error = None
            agent.started_at = None
            agent.completed_at = None
            agent.iteration = iteration

    def set_training_setup(self, summary: Optional[Dict[str, str]]) -> None:
        """Store the current training setup summary for UI display."""
        self.current_training_setup = summary or None

    def set_nh_status(self, status: Optional[str]) -> None:
        """Store latest NH one-line status for UI display."""
        self.current_nh_status = status or None

    def set_training_metrics(self, metrics: Optional[Dict[str, Any]]) -> None:
        """Store latest parsed epoch-level training metrics for UI display."""
        self.current_training_metrics = metrics or None

    def set_external_output_active(self, active: bool) -> None:
        """Mark whether an external process is actively writing to terminal output."""
        self.external_output_active = active

    def add_agent_result(
        self,
        agent: AgentName,
        message: str,
        iteration: Optional[int] = None,
        level: str = "INFO",
    ) -> None:
        """Add a compact agent completion result for the live display."""
        entry = {
            "timestamp": datetime.now(),
            "agent": agent.value,
            "message": message,
            "iteration": iteration if iteration is not None else self.current_iteration or None,
            "level": level,
        }
        self.agent_result_entries.append(entry)
        if len(self.agent_result_entries) > 12:
            self.agent_result_entries = self.agent_result_entries[-12:]

    def update_iteration_result(self, iteration: int, **updates: Any) -> None:
        """Upsert a compact per-iteration result for the live display."""
        if iteration <= 0:
            return
        entry = None
        for candidate in self.iteration_result_entries:
            if candidate.get("iteration") == iteration:
                entry = candidate
                break
        if entry is None:
            entry = {
                "timestamp": datetime.now(),
                "iteration": iteration,
                "architecture": "-",
                "parameters": "-",
                "nse": "-",
                "suggestion": "-",
                "status": "running",
            }
            self.iteration_result_entries.append(entry)
        entry["timestamp"] = datetime.now()
        for key, value in updates.items():
            if value not in (None, ""):
                entry[key] = value
        if len(self.iteration_result_entries) > 12:
            self.iteration_result_entries = self.iteration_result_entries[-12:]

    def set_search_tree_snapshot(self, snapshot: Optional[Dict[str, Any]]) -> None:
        """Store the latest search tree snapshot for live display."""
        self.search_tree_snapshot = dict(snapshot or {}) if snapshot else None

    def set_memory_evidence_snapshot(self, snapshot: Optional[Dict[str, Any]]) -> None:
        """Store the latest Memory evidence packet for live display."""
        self.memory_evidence_snapshot = dict(snapshot or {}) if snapshot else None

    def add_log(
        self,
        agent: AgentName,
        message: str,
        level: str = "INFO"
    ) -> None:
        """Add a log entry."""
        entry = LogEntry(
            agent=agent,
            message=message,
            level=level,
        )
        self.log_entries.append(entry.model_dump())

    def get_recent_logs(self, count: int = 20) -> list:
        """Get recent log entries."""
        return self.log_entries[-count:]

    def get_current_agent(self) -> Optional[AgentName]:
        """Get the currently running agent."""
        for name, agent in self.agents.items():
            if agent.status == AgentStateStatus.RUNNING:
                return name
        return None

    def get_progress_summary(self) -> str:
        """Get a one-line progress summary."""
        completed = sum(
            1 for a in self.agents.values()
            if a.status == AgentStateStatus.COMPLETED
        )
        total = len(self.agents)
        return f"{completed}/{total} agents completed"

    def save_logs(self, log_path: Path) -> Path:
        """
        Save all logs to a file.

        Parameters
        ----------
        log_path : Path
            Path to save the log file.

        Returns
        -------
        Path
            Path to the saved log file.
        """
        log_path.parent.mkdir(parents=True, exist_ok=True)

        lines = [
            f"=== Workflow Log ===",
            f"Task: {self.task_name} ({self.task_id})",
            f"Started: {self.started_at.isoformat() if self.started_at else 'N/A'}",
            f"Completed: {self.completed_at.isoformat() if self.completed_at else 'N/A'}",
            f"Status: {self.status}",
            f"Elapsed: {self.get_elapsed_str()}",
            "",
            f"=== Agent States ===",
        ]

        for agent_name, agent in self.agents.items():
            lines.append(
                f"{agent_name.value}: {agent.status.value} - {agent.action or 'N/A'}"
            )
            if agent.error:
                lines.append(f"  Error: {agent.error}")
            if agent.started_at:
                lines.append(f"  Started: {agent.started_at.isoformat()}")
            if agent.completed_at:
                lines.append(f"  Completed: {agent.completed_at.isoformat()}")

        lines.append("")
        lines.append("=== Log Entries ===")

        for entry in self.log_entries:
            ts = entry.get("timestamp")
            if isinstance(ts, datetime):
                timestamp = ts.strftime("%Y-%m-%d %H:%M:%S")
            elif isinstance(ts, str):
                timestamp = ts
            else:
                timestamp = "??:??:??"
            level = entry.get("level", "INFO")
            agent = entry.get("agent", "Unknown")
            message = entry.get("message", "")
            lines.append(f"[{timestamp}] [{level}] [{agent}] {message}")

        if self.agent_result_entries:
            lines.append("")
            lines.append("=== Agent Results ===")
            for entry in self.agent_result_entries:
                iteration = entry.get("iteration")
                iteration_text = f" iter={iteration}" if iteration is not None else ""
                lines.append(f"[{entry.get('agent', 'Unknown')}{iteration_text}] {entry.get('message', '')}")

        if self.iteration_result_entries:
            lines.append("")
            lines.append("=== Iteration Results ===")
            for entry in self.iteration_result_entries:
                lines.append(
                    "Iter {iteration}: budget={budget_stage} | search={search_action} | "
                    "value={path_value} | value_decision={value_decision} | arch={architecture} | "
                    "params={parameters} | NSE={nse} | suggestion={suggestion} | status={status} | "
                    "failure={failure_summary}".format(
                        iteration=entry.get("iteration", "-"),
                        budget_stage=entry.get("budget_stage", "-"),
                        search_action=entry.get("search_action", "-"),
                        path_value=entry.get("path_value", "-"),
                        value_decision=entry.get("value_decision", "-"),
                        architecture=entry.get("architecture", "-"),
                        parameters=entry.get("parameters", "-"),
                        nse=entry.get("nse", "-"),
                        suggestion=entry.get("suggestion", "-"),
                        status=entry.get("status", "-"),
                        failure_summary=entry.get("failure_summary", "-"),
                    )
                )

        with open(log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        return log_path

    def get_logs_summary(self) -> Dict:
        """Get a summary of logs for JSON output."""
        return {
            "task_name": self.task_name,
            "task_id": self.task_id,
            "status": self.status,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "elapsed_seconds": self.get_elapsed_seconds(),
            "agents": {
                name.value: {
                    "status": agent.status.value,
                    "action": agent.action,
                    "error": agent.error,
                }
                for name, agent in self.agents.items()
            },
            "log_entries": [
                {
                    "timestamp": entry.get("timestamp").isoformat() if isinstance(entry.get("timestamp"), datetime) else entry.get("timestamp"),
                    "level": entry.get("level"),
                    "agent": entry.get("agent"),
                    "message": entry.get("message"),
                }
                for entry in self.log_entries
            ],
            "agent_result_entries": [
                {
                    "timestamp": entry.get("timestamp").isoformat() if isinstance(entry.get("timestamp"), datetime) else entry.get("timestamp"),
                    "level": entry.get("level"),
                    "agent": entry.get("agent"),
                    "iteration": entry.get("iteration"),
                    "message": entry.get("message"),
                }
                for entry in self.agent_result_entries
            ],
            "iteration_result_entries": [
                {
                    "timestamp": entry.get("timestamp").isoformat() if isinstance(entry.get("timestamp"), datetime) else entry.get("timestamp"),
                    "iteration": entry.get("iteration"),
                    "architecture": entry.get("architecture"),
                    "parameters": entry.get("parameters"),
                    "nse": entry.get("nse"),
                    "suggestion": entry.get("suggestion"),
                    "status": entry.get("status"),
                    "run_level": entry.get("run_level"),
                    "budget_stage": entry.get("budget_stage"),
                    "evidence_role": entry.get("evidence_role"),
                    "path_value": entry.get("path_value"),
                    "value_confidence": entry.get("value_confidence"),
                    "value_decision": entry.get("value_decision"),
                    "value_reason": entry.get("value_reason"),
                    "search_node": entry.get("search_node"),
                    "search_action": entry.get("search_action"),
                    "bandit_selected_arm": entry.get("bandit_selected_arm"),
                    "failure_summary": entry.get("failure_summary"),
                    "failure_category": entry.get("failure_category"),
                }
                for entry in self.iteration_result_entries
            ],
        }
