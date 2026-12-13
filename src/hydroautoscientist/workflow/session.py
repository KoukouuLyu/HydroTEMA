"""
Session management for Navigator Agent.

Handles conversation history, task state, and session persistence.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from hydroautoscientist.domain.experiment import Experiment
from hydroautoscientist.domain.task import Task


class Message(BaseModel):
    """A message in the conversation."""
    role: str = Field(description="Message role: user, assistant, system")
    content: str = Field(description="Message content")
    timestamp: datetime = Field(default_factory=datetime.now, description="Message timestamp")


class Session(BaseModel):
    """
    Interactive session state.

    Maintains conversation history, current task, and active experiments.
    Supports save/load for session persistence.
    """

    id: str = Field(description="Session ID")
    created_at: datetime = Field(default_factory=datetime.now, description="Session creation time")
    updated_at: datetime = Field(default_factory=datetime.now, description="Last update time")

    # Conversation
    conversation_history: List[Message] = Field(
        default_factory=list,
        description="Conversation messages"
    )

    # Task state
    current_task: Optional[Task] = Field(default=None, description="Current active task")
    tasks: Dict[str, Task] = Field(default_factory=dict, description="All tasks in session")

    # Active experiments
    active_experiments: Dict[str, Experiment] = Field(
        default_factory=dict,
        description="Experiments currently running"
    )

    # Metadata
    metadata: Dict[str, str] = Field(default_factory=dict, description="Session metadata")

    def add_message(self, role: str, content: str) -> Message:
        """
        Add a message to conversation history.

        Parameters
        ----------
        role : str
            Message role (user, assistant, system).
        content : str
            Message content.

        Returns
        -------
        Message
            The added message.
        """
        message = Message(role=role, content=content)
        self.conversation_history.append(message)
        self.updated_at = datetime.now()
        return message

    def get_last_user_message(self) -> Optional[Message]:
        """Get the last user message."""
        for msg in reversed(self.conversation_history):
            if msg.role == "user":
                return msg
        return None

    def set_current_task(self, task: Task) -> None:
        """
        Set the current active task.

        Parameters
        ----------
        task : Task
            The task to set as current.
        """
        self.current_task = task
        self.tasks[task.id] = task
        self.updated_at = datetime.now()

    def add_experiment(self, experiment: Experiment) -> None:
        """
        Add an experiment to active experiments.

        Parameters
        ----------
        experiment : Experiment
            The experiment to add.
        """
        self.active_experiments[experiment.id] = experiment
        self.updated_at = datetime.now()

    def get_task(self, task_id: str) -> Optional[Task]:
        """
        Get a task by ID.

        Parameters
        ----------
        task_id : str
            Task ID.

        Returns
        -------
        Optional[Task]
            The task, or None if not found.
        """
        return self.tasks.get(task_id)

    def list_tasks(self) -> List[Task]:
        """Get all tasks in session."""
        return list(self.tasks.values())

    def clear_conversation(self) -> None:
        """Clear conversation history."""
        self.conversation_history = []
        self.updated_at = datetime.now()

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "id": self.id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "conversation_history": [
                {"role": msg.role, "content": msg.content, "timestamp": msg.timestamp.isoformat()}
                for msg in self.conversation_history
            ],
            "current_task_id": self.current_task.id if self.current_task else None,
            "tasks": {
                task_id: task.model_dump(mode="json")
                for task_id, task in self.tasks.items()
            },
            "active_experiments": {
                exp_id: exp.model_dump(mode="json")
                for exp_id, exp in self.active_experiments.items()
            },
            "metadata": self.metadata,
        }

    def save(self, path: Path) -> None:
        """
        Save session to file.

        Parameters
        ----------
        path : Path
            File path to save to.
        """
        data = self.to_dict()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "Session":
        """
        Load session from file.

        Parameters
        ----------
        path : Path
            File path to load from.

        Returns
        -------
        Session
            Loaded session.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Parse messages
        conversation_history = [
            Message(
                role=msg["role"],
                content=msg["content"],
                timestamp=datetime.fromisoformat(msg["timestamp"])
            )
            for msg in data.get("conversation_history", [])
        ]

        # Parse tasks
        tasks = {}
        for task_id, task_data in data.get("tasks", {}).items():
            # Parse datetime fields
            task_data["created_at"] = datetime.fromisoformat(task_data["created_at"])
            task_data["updated_at"] = datetime.fromisoformat(task_data["updated_at"])
            tasks[task_id] = Task(**task_data)

        # Parse experiments
        active_experiments = {}
        for exp_id, exp_data in data.get("active_experiments", {}).items():
            exp_data["created_at"] = datetime.fromisoformat(exp_data["created_at"])
            if exp_data.get("started_at"):
                exp_data["started_at"] = datetime.fromisoformat(exp_data["started_at"])
            if exp_data.get("completed_at"):
                exp_data["completed_at"] = datetime.fromisoformat(exp_data["completed_at"])
            active_experiments[exp_id] = Experiment(**exp_data)

        # Get current task
        current_task_id = data.get("current_task_id")
        current_task = tasks.get(current_task_id) if current_task_id else None

        return cls(
            id=data["id"],
            created_at=datetime.fromisoformat(data["created_at"]),
            updated_at=datetime.fromisoformat(data["updated_at"]),
            conversation_history=conversation_history,
            current_task=current_task,
            tasks=tasks,
            active_experiments=active_experiments,
            metadata=data.get("metadata", {}),
        )

    def get_summary(self) -> str:
        """Get session summary."""
        task_count = len(self.tasks)
        experiment_count = len(self.active_experiments)
        message_count = len(self.conversation_history)

        current_task_name = self.current_task.name if self.current_task else "None"

        return (
            f"Session {self.id}: "
            f"{task_count} tasks, {experiment_count} experiments, {message_count} messages. "
            f"Current task: {current_task_name}"
        )