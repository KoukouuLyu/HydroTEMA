"""
Agent abstract base class.

Defines the interface for all agents in the multi-agent system.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional

from hydroautoscientist.domain.task import Task


class AgentCapability(str, Enum):
    """Agent capabilities."""
    ARCHITECTURE_SEARCH = "architecture_search"
    CONFIG_GENERATION = "config_generation"
    MODEL_IMPLEMENTATION = "model_implementation"
    TRAINING = "training"
    EVALUATION = "evaluation"
    ANALYSIS = "analysis"


@dataclass
class AgentResult:
    """Result returned by an agent after execution."""
    success: bool
    data: Dict[str, Any]
    message: str
    recommendations: Optional[list] = None


class BaseAgent(ABC):
    """
    Abstract base class for all agents.

    Each agent in the system inherits from this class and implements
    specific capabilities for the hydrological model design workflow.
    """

    name: str = "base_agent"
    description: str = "Base agent class"
    capabilities: list[AgentCapability] = []

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the agent.

        Parameters
        ----------
        config : Optional[Dict[str, Any]]
            Agent-specific configuration.
        """
        self.config = config or {}

    @abstractmethod
    async def execute(self, task: Task) -> AgentResult:
        """
        Execute the agent's main function.

        Parameters
        ----------
        task : Task
            The task to process.

        Returns
        -------
        AgentResult
            Result of the agent execution.
        """
        pass

    @abstractmethod
    def validate_input(self, task: Task) -> bool:
        """
        Validate if the task input is suitable for this agent.

        Parameters
        ----------
        task : Task
            The task to validate.

        Returns
        -------
        bool
            True if the task is valid for this agent.
        """
        pass

    def has_capability(self, capability: AgentCapability) -> bool:
        """
        Check if this agent has a specific capability.

        Parameters
        ----------
        capability : AgentCapability
            The capability to check.

        Returns
        -------
        bool
            True if the agent has the capability.
        """
        return capability in self.capabilities

    def get_info(self) -> Dict[str, Any]:
        """
        Get agent information.

        Returns
        -------
        Dict[str, Any]
            Agent name, description, and capabilities.
        """
        return {
            "name": self.name,
            "description": self.description,
            "capabilities": [c.value for c in self.capabilities],
        }