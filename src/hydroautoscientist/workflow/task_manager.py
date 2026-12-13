"""
Task manager for asynchronous task execution.

Manages background task queue, status tracking, and task cancellation.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Union

from hydroautoscientist.domain.task import Task


class BackgroundTaskStatus(str, Enum):
    """Status of background tasks."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class BackgroundTask:
    """A background task being executed."""
    id: str
    name: str
    coroutine: Callable
    status: BackgroundTaskStatus = BackgroundTaskStatus.PENDING
    result: Optional[Any] = None
    error: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    task: Optional[Task] = None  # Associated modeling task

    def to_info(self) -> Dict[str, Any]:
        """Convert to info dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "task_id": self.task.id if self.task else None,
        }


class TaskManager:
    """
    Manages asynchronous background tasks.

    Features:
    - Submit tasks for background execution
    - Track task status
    - Cancel running tasks
    - List all tasks

    Uses asyncio for concurrent task execution.
    """

    def __init__(self, max_concurrent_tasks: int = 3):
        """
        Initialize task manager.

        Parameters
        ----------
        max_concurrent_tasks : int
            Maximum number of concurrent background tasks.
        """
        self.max_concurrent_tasks = max_concurrent_tasks
        self._tasks: Dict[str, BackgroundTask] = {}
        self._running_tasks: Dict[str, asyncio.Task] = {}
        self._task_counter = 0
        self._lock = asyncio.Lock()

    def _generate_task_id(self) -> str:
        """Generate unique task ID."""
        self._task_counter += 1
        return f"bg_{self._task_counter:03d}"

    async def submit(
        self,
        coroutine: Callable,
        name: str,
        task: Optional[Task] = None
    ) -> str:
        """
        Submit a coroutine for background execution.

        Parameters
        ----------
        coroutine : Callable
            Async function to execute.
        name : str
            Human-readable task name.
        task : Optional[Task]
            Associated modeling task.

        Returns
        -------
        str
            Task ID for tracking.
        """
        async with self._lock:
            bg_task_id = self._generate_task_id()
            bg_task = BackgroundTask(
                id=bg_task_id,
                name=name,
                coroutine=coroutine,
                task=task,
            )
            self._tasks[bg_task_id] = bg_task

            # Create asyncio task
            async_task = asyncio.create_task(self._execute_task(bg_task_id))
            self._running_tasks[bg_task_id] = async_task

            return bg_task_id

    async def _execute_task(self, bg_task_id: str) -> None:
        """
        Execute a background task.

        Parameters
        ----------
        bg_task_id : str
            Background task ID.
        """
        bg_task = self._tasks[bg_task_id]
        bg_task.status = BackgroundTaskStatus.RUNNING
        bg_task.started_at = datetime.now()

        try:
            result = await bg_task.coroutine()
            bg_task.result = result
            bg_task.status = BackgroundTaskStatus.COMPLETED
        except asyncio.CancelledError:
            bg_task.status = BackgroundTaskStatus.CANCELLED
        except Exception as e:
            bg_task.status = BackgroundTaskStatus.FAILED
            bg_task.error = str(e)
        finally:
            bg_task.completed_at = datetime.now()
            if bg_task_id in self._running_tasks:
                del self._running_tasks[bg_task_id]

    async def get_status(self, bg_task_id: str) -> Optional[Dict[str, Any]]:
        """
        Get status of a background task.

        Parameters
        ----------
        bg_task_id : str
            Background task ID.

        Returns
        -------
        Optional[Dict[str, Any]]
            Task info dict, or None if not found.
        """
        bg_task = self._tasks.get(bg_task_id)
        if bg_task:
            return bg_task.to_info()
        return None

    async def cancel(self, bg_task_id: str) -> bool:
        """
        Cancel a running background task.

        Parameters
        ----------
        bg_task_id : str
            Background task ID.

        Returns
        -------
        bool
            True if cancelled, False if not found or not running.
        """
        async with self._lock:
            async_task = self._running_tasks.get(bg_task_id)
            if async_task:
                async_task.cancel()
                return True
            return False

    async def list_all(self) -> List[Dict[str, Any]]:
        """
        List all background tasks.

        Returns
        -------
        List[Dict[str, Any]]
            List of task info dicts.
        """
        return [bg_task.to_info() for bg_task in self._tasks.values()]

    async def list_running(self) -> List[Dict[str, Any]]:
        """
        List currently running tasks.

        Returns
        -------
        List[Dict[str, Any]]
            List of running task info dicts.
        """
        return [
            bg_task.to_info()
            for bg_task in self._tasks.values()
            if bg_task.status == BackgroundTaskStatus.RUNNING
        ]

    async def wait_for_completion(self, bg_task_id: str, timeout: Optional[float] = None) -> Optional[Any]:
        """
        Wait for a task to complete.

        Parameters
        ----------
        bg_task_id : str
            Background task ID.
        timeout : Optional[float]
            Timeout in seconds.

        Returns
        -------
        Optional[Any]
            Task result, or None if timeout/cancelled.
        """
        async_task = self._running_tasks.get(bg_task_id)
        if async_task:
            try:
                if timeout:
                    await asyncio.wait_for(async_task, timeout=timeout)
                else:
                    await async_task
            except asyncio.TimeoutError:
                return None
            except asyncio.CancelledError:
                return None

        bg_task = self._tasks.get(bg_task_id)
        return bg_task.result if bg_task else None

    async def wait_for_all(self) -> None:
        """Wait for all running tasks to complete."""
        if self._running_tasks:
            await asyncio.gather(*self._running_tasks.values(), return_exceptions=True)

    async def shutdown(self) -> None:
        """Cancel all running tasks and cleanup."""
        for bg_task_id in list(self._running_tasks.keys()):
            await self.cancel(bg_task_id)
        await self.wait_for_all()
        self._tasks.clear()
        self._running_tasks.clear()