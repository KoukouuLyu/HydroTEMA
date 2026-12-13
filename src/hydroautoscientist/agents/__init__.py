"""
Agents module - Agent abstract interfaces.

Defines the base interface for all agents in the multi-agent system:
- BaseAgent: Abstract base class for all agents
- PlannerAgent: Planning agent interface (architecture design)
- ExperimenterAgent: Experiment agent interface (implementation & execution)
- EvaluatorAgent: Evaluation agent interface (result assessment)
- NavigatorAgent: Workflow coordination agent implementation
"""

from hydroautoscientist.agents.base import BaseAgent
from hydroautoscientist.agents.planner import PlannerAgent
from hydroautoscientist.agents.experimenter import ExperimenterAgent
from hydroautoscientist.agents.evaluator import EvaluatorAgent
from hydroautoscientist.agents.navigator import NavigatorAgent

__all__ = ["BaseAgent", "PlannerAgent", "ExperimenterAgent", "EvaluatorAgent", "NavigatorAgent"]
