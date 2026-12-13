"""
Navigator Agent implementation.

The central coordinator of the multi-agent system.
"""

import asyncio
import hashlib
import json
import math
import re
import threading
import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from pydantic import BaseModel, Field

from hydroautoscientist.artifacts import ArtifactPaths, ArchitectureSearchSpaceCache, RetentionPolicy, write_task_manifest
from hydroautoscientist.domain.architecture_semantics import (
    HYBRID_COUPLING_STRATEGIES,
    INTERNAL_COUPLING_STRATEGIES,
    canonical_component_token,
    component_identity,
    gr4j_input_support_issue,
    physics_formula_token,
    normalize_coupling_config,
    semantic_issue_to_replan_policy,
    validate_coupling_constraints,
)
from hydroautoscientist.agents.base import AgentResult
from hydroautoscientist.agents.planner import PlannerAgent, PlaceholderPlannerAgent
from hydroautoscientist.agents.experimenter import ExperimenterAgent
from hydroautoscientist.agents.evaluator import EvaluatorAgent
from hydroautoscientist.config.settings import Settings, get_settings
from hydroautoscientist.data.dataset_capabilities import DatasetCapabilityStore
from hydroautoscientist.model_clients.base import LLMClient
from hydroautoscientist.model_clients.openai_compatible import OpenAICompatibleClient
from hydroautoscientist.domain.experiment import Experiment
from hydroautoscientist.domain.result import Metrics, Result
from hydroautoscientist.domain.task import (
    DataConfig,
    Task,
    TaskConfig,
    TaskStatus,
)
from hydroautoscientist.domain.workflow import AgentName, AgentStateStatus, WorkflowState
from hydroautoscientist.evaluation.learned_value import LearnedValueEstimator
from hydroautoscientist.evaluation.future_performance import FuturePerformanceEstimator
from hydroautoscientist.evaluation.path_value import PathValueEstimator
from hydroautoscientist.evaluation.completed_decision import arbitrate_completed_graph_decision
from hydroautoscientist.experimentation.evidence import build_evidence_package
from hydroautoscientist.experimentation.protocol import experiment_protocol_from_constraints
from hydroautoscientist.experimentation.progressive import (
    EXTENDED_PROXY_STAGE,
    PROXY_STAGE,
    build_adaptive_budget_ladder,
    next_progressive_budget,
)
from hydroautoscientist.memory.fingerprints import build_experiment_fingerprint_payload, make_experiment_fingerprint
from hydroautoscientist.experimentation.module_library import get_module_registry
from hydroautoscientist.experimentation.mechanism_graph.action_mapping import (
    FunctionalActionRegistry,
    build_default_functional_action_enumerator,
)
from hydroautoscientist.experimentation.mechanism_graph.canonical import (
    canonicalize_graph,
)
from hydroautoscientist.experimentation.mechanism_graph.legacy import (
    LegacyArchitectureToHydroGraph,
)
from hydroautoscientist.experimentation.mechanism_graph.online_preflight import (
    FunctionalActionOnlinePreflight,
)
from hydroautoscientist.experimentation.mechanism_graph.runtime_package import (
    write_hydrograph_runtime_package,
)
from hydroautoscientist.experimentation.mechanism_graph.search_space import (
    build_graph_search_space, candidate_architecture, graph_search_enabled,
    validate_graph_identity,
)
from hydroautoscientist.experimentation.mechanism_graph.search_expansion import (
    GRAPH_EXPANSION_VERSION, expand_native_graph, merge_graph_expansion,
)
from hydroautoscientist.domain.mechanism_graph import (
    CanonicalGraphIR,
    GraphPreflightReport,
    architecture_graph_hash,
)
from hydroautoscientist.memory.basin_regime import BasinRegimeProfiler
from hydroautoscientist.memory.experience_memory import (
    DEFICIT_TO_METRIC,
    DEFAULT_MECHANISM_LABEL_RULE,
    ExperienceMemory,
    OBSERVATION_TAG_TO_DEFICIT,
    PHYSICS_METRIC_KEYS,
    POSITIVE_FULL_NSE_FLOOR,
    canonical_experience_hash,
    proxy_full_pair_key,
    derive_mechanism_arm,
    experience_identity_key,
    load_deduplicated_experiences,
    outcome_label_is_success,
    _finite_float as _finite_float_value,
)
from hydroautoscientist.memory.proxy_calibration import matched_continuation_pairs
from hydroautoscientist.memory.applicability import effective_historical_memory_mode
from hydroautoscientist.memory.hydrologic_vector import (
    HYDROLOGIC_VECTOR_COLUMNS,
    HYDROLOGIC_VECTOR_SCHEMA,
    HydrologicMemorySnapshot,
    coerce_hydrologic_vector,
    vector_from_basin_profile,
)
from hydroautoscientist.memory.intervention_evidence import (
    InterventionEvidenceSnapshot,
    build_conditional_action_evidence,
    summarize_vector_pairings,
)
from hydroautoscientist.experimentation.feature_aliases import (
    canonical_dynamic_input_sequence,
)
from hydroautoscientist.memory.meta_learner import MetaLearnerStore
from hydroautoscientist.memory.scientific_memory import MemoryEvidenceBuilder, normalize_architecture_signature
from hydroautoscientist.memory.workflow_store import GlobalMemoryStore
from hydroautoscientist.workflow.session import Session
from hydroautoscientist.workflow.task_manager import TaskManager
from hydroautoscientist.workflow.checkpoint import WorkflowCheckpoint, WorkflowCheckpointStore
from hydroautoscientist.workflow.task_identity import reserve_task_workspace
from hydroautoscientist.workflow.transition_policy import WorkflowTransitionPolicy
from hydroautoscientist.search.reporting import write_value_guided_search_report
from hydroautoscientist.search.novelty import classify_architecture_novelty
from hydroautoscientist.search.candidate_experience_shadow import (
    append_candidate_experience,
    build_candidate_experience,
)
from hydroautoscientist.search.controlled_test_scheduler import (
    append_controlled_test_schedule,
    build_controlled_test_schedule,
    write_controlled_test_schedule,
)
from hydroautoscientist.search.controlled_research_v1 import (
    ControlledResearchV1Settings,
    ControlledResearchV1Store,
)
from hydroautoscientist.search.memory_policy import (
    annotate_search_space_with_memory_policy,
    candidate_bounded_memory_prior,
    candidate_requires_memory_override,
    normalize_historical_memory_mode,
    RESPONSE_POSITIVE_SHORTLIST_POLICY,
    reorder_immutable_memory_shortlist,
)
from hydroautoscientist.search.action_context import ActionContextBuilder
from hydroautoscientist.search.intervention_bridge import (
    BRIDGE_REGISTRY_VERSION,
    bridge_intervention_targets,
)
from hydroautoscientist.search.contracts import (
    CandidateAction,
    DefectContext,
    ExperienceRecord,
    ModelPathState,
    PlannerPolicyOutput,
)
from hydroautoscientist.search.functional_action_shadow import (
    FunctionalActionShadowPipeline,
    FunctionalActionShadowResult,
)
from hydroautoscientist.search.functional_action_frontier import (
    FunctionalActionPlannerGate,
)
from hydroautoscientist.search.policy_activation import (
    ConditionalPolicyActivationDecision,
)
from hydroautoscientist.search.policy import (
    STRUCTURE_ACTIONS,
    TERMINAL_ACTIONS,
    TRAINING_ACTIONS,
    annotate_candidate_action,
    build_default_candidate_actions,
)
from hydroautoscientist.search.promotion import decide_progressive_promotion
from hydroautoscientist.search.search_tree import (
    ACTIVE_STATUSES,
    EXPANDABLE_PARENT_STATUSES,
    SearchTreeManager,
)
from hydroautoscientist.skills.loader import get_skill_loader
from hydroautoscientist.utils.llm_logger import save_llm_logs, clear_llm_logs


class NavigatorResponse(BaseModel):
    """Response from Navigator Agent."""
    message: str
    action: str  # created_task, running_experiment, status_update, etc.
    data: Dict[str, Any] = {}
    requires_input: bool = False


def _is_real_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


class TaskAssignment(BaseModel):
    """Task assignment from Navigator to other agents."""
    target_agent: str = Field(
        default="",
        description="Target agent for the assignment"
    )
    task_type: str = Field(
        default="",
        description="Type of task to perform"
    )
    task_data: Dict[str, Any] = Field(
        default_factory=dict,
        description="Data/parameters for the task"
    )
    description: str = Field(
        default="",
        description="Human-readable task description"
    )
    # Store parsed assignment details
    planner_task: Dict[str, Any] = Field(
        default_factory=dict,
        description="Task assignment for Planner Agent"
    )
    experimenter_task: Dict[str, Any] = Field(
        default_factory=dict,
        description="Task assignment for Experimenter Agent"
    )
    evaluator_task: Dict[str, Any] = Field(
        default_factory=dict,
        description="Task assignment for Evaluator Agent"
    )
    workflow_plan: str = Field(
        default="",
        description="Overall workflow plan description from LLM"
    )


class WorkflowDecision(str, Enum):
    """Navigator's decision after receiving evaluation results."""
    CONTINUE_TO_PLANNER = "continue_to_planner"      # Need architecture redesign
    CONTINUE_TO_EXPERIMENTER = "continue_to_experimenter"  # Need parameter tuning
    COMPLETE_SUCCESS = "complete_success"            # Iteration budget completed
    COMPLETE_FAILED = "complete_failed"              # Cannot proceed, abort
    MAX_ITERATIONS = "max_iterations"                # Exceeded max iterations


class ProgressCallback(BaseModel):
    """Progress update callback data."""
    workflow_state: WorkflowState
    agent: AgentName
    status: AgentStateStatus
    action: str
    log_message: Optional[str] = None


class NavigatorAgent:
    """
    Navigator Agent - Central coordinator of the multi-agent system.

    Responsibilities:
    - Receive human instructions and understand scientific problems
    - Task decomposition and coordination
    - Dispatch tasks to other agents (Planner/Experimenter/Evaluator)
    - Monitor overall progress
    - Summarize results and report to humans
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        settings: Optional[Settings] = None,
        planner: Optional[PlannerAgent] = None,
        experimenter: Optional[ExperimenterAgent] = None,
        evaluator: Optional[EvaluatorAgent] = None,
    ):
        """
        Initialize Navigator Agent.

        Parameters
        ----------
        llm_client : Optional[LLMClient]
            LLM client for generating responses. Defaults to OpenAICompatibleClient.
        settings : Optional[Settings]
            Application settings.
        planner : Optional[PlannerAgent]
            Planner agent instance. Defaults to the real planner.
        experimenter : Optional[ExperimenterAgent]
            Experimenter agent instance. Defaults to the real experimenter.
        evaluator : Optional[EvaluatorAgent]
            Evaluator agent instance. Defaults to the real evaluator.
        """
        self.settings = settings or get_settings()

        # Initialize LLM client lazily (may fail if no API key)
        self._llm_client_provided = llm_client is not None
        self._llm_client = llm_client
        self.task_manager = TaskManager()

        # Use real agents if not provided (will use LLM)
        self.planner = planner or PlannerAgent()
        self.experimenter = experimenter or ExperimenterAgent()
        self.evaluator = evaluator or EvaluatorAgent()

        # Current session
        self.session: Optional[Session] = None

        # Workflow state for progress tracking
        self._workflow_state: Optional[WorkflowState] = None
        self._progress_callback: Optional[Callable[[WorkflowState], None]] = None
        self._memory_store = GlobalMemoryStore(self.settings.workspace_path / "memory")
        self._meta_learner_store = MetaLearnerStore(self.settings.workspace_path)
        self._retention_policy = RetentionPolicy.from_config(self.settings.project_config)
        self._module_registry = get_module_registry()
        self._dataset_capability_store = DatasetCapabilityStore(settings=self.settings)
        self._path_value_estimator = PathValueEstimator()
        self._latest_task: Optional[Task] = None
        self._latest_workflow_history: List[Dict[str, Any]] = []
        self._latest_eval_result: Optional[Dict[str, Any]] = None
        self._latest_iteration: int = 0
        self._checkpoint_store = WorkflowCheckpointStore(self.settings.tasks_path)
        self._resume_append_llm_logs = False
        self._current_checkpoint_phase = "created"
        self._current_checkpoint_architecture: Optional[Dict[str, Any]] = None
        self._current_checkpoint_path_info: Optional[Dict[str, Any]] = None
        self._current_checkpoint_pending_decision = "initial_design"
        self._current_checkpoint_max_iterations: Optional[int] = None
        self._workflow_search_round_count = 0
        self._workflow_training_run_count = 0
        self._workflow_max_search_rounds: Optional[int] = None
        self._workflow_max_training_runs: Optional[int] = None
        self._workflow_search_candidate_keys: set[str] = set()
        self._current_checkpoint_incomplete_experiment_id: Optional[str] = None
        self._last_checkpoint_heartbeat_at: Optional[datetime] = None
        self._hydrologic_memory_snapshots: Dict[
            Tuple[str, str], HydrologicMemorySnapshot
        ] = {}
        self._intervention_evidence_snapshots: Dict[
            Tuple[str, str], InterventionEvidenceSnapshot
        ] = {}

        # Load skill configuration
        self._skill = get_skill_loader().load_skill("navigator")

    def _workspace_root_for_task(self, task_workspace: Optional[Path] = None) -> Path:
        settings = getattr(self, "settings", None)
        if settings is not None and getattr(settings, "workspace_path", None) is not None:
            return Path(settings.workspace_path)
        if task_workspace is not None:
            task_workspace = Path(task_workspace)
            if task_workspace.parent.name == "tasks":
                return task_workspace.parent.parent
            return task_workspace.parent
        return get_settings().workspace_path

    def _current_retention_policy(self) -> RetentionPolicy:
        policy = getattr(self, "_retention_policy", None)
        if policy is not None:
            return policy
        settings = getattr(self, "settings", None)
        config = getattr(settings, "project_config", {}) if settings is not None else {}
        return RetentionPolicy.from_config(config)

    @property
    def system_prompt(self) -> str:
        """Get system prompt from skill configuration."""
        return self._skill.system_prompt

    @property
    def llm_client(self) -> LLMClient:
        """Get LLM client, initializing if needed."""
        if self._llm_client is None:
            self._llm_client = OpenAICompatibleClient(
                provider=self.settings.get_llm_provider_for_agent("navigator"),
                model=self.settings.get_llm_model_for_agent("navigator"),
                timeout=self.settings.get_llm_timeout_for_agent("navigator"),
            )
        return self._llm_client

    async def start_session(self) -> Session:
        """
        Start a new interactive session.

        Returns
        -------
        Session
            New session instance.
        """
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.session = Session(id=session_id)
        self.session.add_message("system", self.system_prompt)

        # Save session file
        session_path = self.settings.sessions_path / f"{session_id}.json"
        session_path.parent.mkdir(parents=True, exist_ok=True)
        self.session.save(session_path)

        return self.session

    async def load_session(self, session_id: str) -> Optional[Session]:
        """
        Load an existing session.

        Parameters
        ----------
        session_id : str
            Session ID to load.

        Returns
        -------
        Optional[Session]
            Loaded session, or None if not found.
        """
        session_path = self.settings.sessions_path / f"{session_id}.json"
        if session_path.exists():
            self.session = Session.load(session_path)
            return self.session
        return None

    async def process_input(self, user_input: str) -> NavigatorResponse:
        """
        Process user input and generate response.

        Parameters
        ----------
        user_input : str
            User's input message.

        Returns
        -------
        NavigatorResponse
            Response from the navigator.
        """
        if self.session is None:
            await self.start_session()

        # Add user message to history
        self.session.add_message("user", user_input)

        # Build context for LLM
        context = self._build_context()

        # Generate response using LLM
        response_text = await self.llm_client.chat(
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                *self._get_conversation_for_llm(),
            ],
            temperature=0.7,
        )

        # Add assistant response to history
        self.session.add_message("assistant", response_text)

        # Parse response and determine action
        action, data = self._parse_response_action(response_text, user_input)

        # Execute action if needed
        if action == "create_task":
            response = await self._handle_create_task(data)
        elif action == "run_experiment":
            response = await self._handle_run_experiment()
        elif action == "show_status":
            response = await self._handle_show_status()
        else:
            response = NavigatorResponse(
                message=response_text,
                action="response",
                data=data,
                requires_input=True,
            )

        # Save session
        self._save_session()

        return response

    def _build_context(self) -> str:
        """Build context string for LLM."""
        context_parts = []

        if self.session.current_task:
            context_parts.append(
                f"Current task: {self.session.current_task.name} "
                f"(status: {self.session.current_task.status.value})"
            )
            context_parts.append(
                f"Task summary: {self.session.current_task.config.display_summary()}"
            )

        if self.session.active_experiments:
            exp_names = [exp.name for exp in self.session.active_experiments.values()]
            context_parts.append(f"Active experiments: {', '.join(exp_names)}")

        return "\n".join(context_parts) if context_parts else "No active task."

    def _get_conversation_for_llm(self) -> List[Dict[str, str]]:
        """Get conversation history formatted for LLM."""
        # Limit to last N messages to avoid context overflow
        max_messages = 20
        messages = self.session.conversation_history[-max_messages:]
        return [
            {"role": msg.role, "content": msg.content}
            for msg in messages
        ]

    def _parse_response_action(self, response: str, user_input: str) -> Tuple[str, Dict[str, Any]]:
        """
        Parse response to determine action.

        Parameters
        ----------
        response : str
            LLM response text.
        user_input : str
            Original user input.

        Returns
        -------
        Tuple[str, Dict[str, Any]]
            Action name and extracted data.
        """
        action = "response"
        data = {}

        # Simple keyword-based action detection
        input_lower = user_input.lower()

        if "create" in input_lower and "task" in input_lower:
            action = "create_task"
            # Extract task name from input
            words = user_input.split()
            for i, word in enumerate(words):
                if word.lower() in ["create", "new", "start"] and i + 1 < len(words):
                    data["task_name"] = words[i + 1]
                    break
            if "task_name" not in data:
                data["task_name"] = f"task_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        elif "run" in input_lower and "experiment" in input_lower:
            action = "run_experiment"

        elif "status" in input_lower or "progress" in input_lower:
            action = "show_status"

        return action, data

    async def _handle_create_task(self, data: Dict[str, Any]) -> NavigatorResponse:
        """Handle task creation."""
        config = TaskConfig(task_type="runoff_prediction", time_scale="daily")
        task = await self.create_task(str(data.get("task_name") or "new_task"), config=config)
        task_workspace = task.workspace_path
        task_config_path = task_workspace / "task_config.yaml"

        message = (
            f"Created task '{task.name}' (ID: {task.id})\n"
            f"Workspace: {task_workspace}\n"
            f"Task type: {config.task_type}\n"
            f"Research notes: {config.research_notes or '-'}\n"
            f"Time scale: {config.time_scale}\n\n"
            f"To modify the task configuration, edit: {task_config_path}\n"
            f"To run an experiment, type: run experiment"
        )

        return NavigatorResponse(
            message=message,
            action="created_task",
            data={"task_id": task.id, "task_name": task.name, "workspace": str(task_workspace)},
            requires_input=True,
        )

    async def _handle_run_experiment(self) -> NavigatorResponse:
        """Handle experiment execution."""
        if not self.session.current_task:
            return NavigatorResponse(
                message="No current task. Create a task first with: create task <name>",
                action="error",
                requires_input=True,
            )

        task = self.session.current_task
        message = (
            f"Task '{task.name}' is ready, but the interactive 'run experiment' shortcut "
            "no longer creates placeholder experiments. Use the CLI workflow command "
            f"`has run {task.name}` so Planner, Experimenter, and Evaluator all execute."
        )

        return NavigatorResponse(
            message=message,
            action="workflow_required",
            data={"task_id": task.id, "task_name": task.name},
            requires_input=True,
        )

    async def _handle_show_status(self) -> NavigatorResponse:
        """Handle status display."""
        status_parts = []

        status_parts.append(self.session.get_summary())

        if self.session.current_task:
            task = self.session.current_task
            status_parts.append(
                f"\nCurrent task '{task.name}':\n"
                f"  - Status: {task.status.value}\n"
                f"  - Experiments: {task.get_experiment_count()}\n"
                f"  - Task summary: {task.config.display_summary()}"
            )

            for exp_id in task.experiments:
                exp = self.session.active_experiments.get(exp_id)
                if exp:
                    status_parts.append(
                        f"\n  Experiment {exp_id}:\n"
                        f"    - Status: {exp.status.value}\n"
                        f"    - Model: {exp.model_type}"
                    )

        # Background tasks
        bg_tasks = await self.task_manager.list_running()
        if bg_tasks:
            status_parts.append(f"\nRunning background tasks: {len(bg_tasks)}")

        message = "\n".join(status_parts)

        return NavigatorResponse(
            message=message,
            action="status_update",
            data={"tasks": await self.task_manager.list_all()},
            requires_input=True,
        )

    def _save_task_config(self, task: Task, path: Path) -> None:
        """Save task configuration to YAML."""
        from ruamel.yaml import YAML
        yaml = YAML()

        config_dict = {
            "task_id": task.id,
            "task_name": task.name,
            "task_type": task.config.task_type,
            "research_notes": task.config.research_notes,
            "objective": task.config.objective,
            "time_scale": task.config.time_scale,
            "data_config": task.config.data_config.model_dump(mode="json"),
            "model_type_preference": task.config.model_type_preference,
            "constraints": task.config.constraints,
            "created_at": task.created_at.isoformat(),
        }

        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(config_dict, f)

    def _save_architecture_design_for_task(self, task: Task, architecture: Dict[str, Any]) -> Optional[Path]:
        """Persist the current architecture design using the v2 artifact layout."""
        if not task.workspace_path or not isinstance(architecture, dict) or not architecture:
            return None
        from ruamel.yaml import YAML

        artifact_paths = ArtifactPaths.for_task(
            task.workspace_path,
            workspace_root=self._workspace_root_for_task(task.workspace_path),
        )
        path = artifact_paths.architecture_design_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        yaml = YAML()
        with path.open("w", encoding="utf-8") as f:
            yaml.dump(architecture, f)
        return path

    def _save_session(self) -> None:
        """Save current session."""
        if self.session:
            session_path = self.settings.workspace_path / "sessions" / f"{self.session.id}.json"
            self.session.save(session_path)

    async def create_task(self, name: str, config: Optional[TaskConfig] = None) -> Task:
        """
        Create a new modeling task.

        Parameters
        ----------
        name : str
            Task name.
        config : Optional[TaskConfig]
            Task configuration. Uses default if not provided.

        Returns
        -------
        Task
            Created task.
        """
        if self.session is None:
            await self.start_session()

        # Ensure workspace directories exist
        self.settings.ensure_workspace_dirs()

        # Use provided config or create default
        task_config = config or TaskConfig(task_type="runoff_prediction")

        task_id = f"task_{uuid.uuid4().hex[:8]}"
        reservation = reserve_task_workspace(self.settings.tasks_path, name, task_id)
        task = Task(
            id=task_id,
            name=reservation.task_name,
            config=task_config,
            workspace_path=reservation.path,
        )

        self.session.set_current_task(task)

        # Save task config to workspace
        task_workspace = reservation.path
        task_config_path = task_workspace / "task_config.yaml"
        self._save_task_config(task, task_config_path)

        # Create experiments directory
        (task_workspace / "experiments").mkdir(exist_ok=True)
        self._write_task_manifest(task)

        self._save_session()

        return task

    async def run_experiment(self, task: Task) -> Experiment:
        """
        Run an experiment for a task.

        Parameters
        ----------
        task : Task
            Task to run experiment for.

        Returns
        -------
        Experiment
            Created experiment.
        """
        raise RuntimeError(
            "NavigatorAgent.run_experiment placeholder API was removed. "
            "Use the workflow execution path so generated configs, training, and evaluation are real."
        )

    def _load_task_from_workspace(
        self,
        task_workspace: Path,
        fallback_config: Optional[TaskConfig] = None,
        fallback_task_id: Optional[str] = None,
    ) -> Task:
        """Rebuild a Task object from an existing task workspace."""
        config_path = task_workspace / "task_config.yaml"
        data: Dict[str, Any] = {}
        if config_path.exists():
            from ruamel.yaml import YAML

            yaml = YAML()
            with config_path.open(encoding="utf-8") as f:
                data = yaml.load(f) or {}
        task_config = fallback_config or TaskConfig()
        data_config_raw = data.get("data_config") or {}
        data_config_payload = task_config.data_config.model_dump()
        data_config_payload.update(data_config_raw)
        data_config = DataConfig(**data_config_payload)
        task_config = TaskConfig(
            task_type=data.get("task_type", task_config.task_type),
            research_notes=data.get("research_notes", task_config.research_notes),
            objective=data.get("objective", task_config.objective),
            time_scale=data.get("time_scale", task_config.time_scale),
            data_config=data_config,
            model_type_preference=data.get("model_type_preference", task_config.model_type_preference),
            constraints=dict(data.get("constraints") or task_config.constraints or {}),
        )
        created_at = datetime.now()
        created_value = data.get("created_at")
        if created_value:
            try:
                created_at = datetime.fromisoformat(str(created_value))
            except ValueError:
                created_at = datetime.now()
        task = Task(
            id=str(data.get("task_id") or fallback_task_id or f"task_{uuid.uuid4().hex[:8]}"),
            name=str(data.get("task_name") or task_workspace.name),
            config=task_config,
            created_at=created_at,
            workspace_path=task_workspace,
        )
        task.experiments = self._merge_experiment_ids(task_workspace, [])
        return task

    def _merge_experiment_ids(self, task_workspace: Optional[Path], stored_ids: List[str]) -> List[str]:
        """Merge stored experiment ids with exp_NNN directories on disk."""
        ids = set(str(exp_id) for exp_id in stored_ids if exp_id)
        experiments_dir = Path(task_workspace) / "experiments" if task_workspace else None
        if experiments_dir and experiments_dir.exists():
            for item in experiments_dir.iterdir():
                if item.is_dir() and re.fullmatch(r"exp_\d+", item.name):
                    ids.add(item.name)
        return sorted(ids)

    def _latest_experiment_history_result(
        self,
        workflow_history: Optional[List[Dict[str, Any]]],
    ) -> Optional[Dict[str, Any]]:
        """Return the latest complete experiment result from workflow history."""
        for item in reversed(workflow_history or []):
            if item.get("agent") == "experimenter" and item.get("action") in {
                "run_experiment",
                "skip_repeat_run",
            }:
                result = item.get("result")
                if isinstance(result, dict):
                    return result
        return None

    def _predict_next_experiment_id(self, task: Task) -> Optional[str]:
        """Predict the experiment id about to be created, for interruption markers."""
        if task.workspace_path is None:
            return None
        numbers = []
        for exp_id in task.experiments:
            match = re.fullmatch(r"exp_(\d+)", str(exp_id))
            if match:
                numbers.append(int(match.group(1)))
        experiments_dir = task.workspace_path / "experiments"
        if experiments_dir.exists():
            for item in experiments_dir.iterdir():
                match = re.fullmatch(r"exp_(\d+)", item.name)
                if item.is_dir() and match:
                    numbers.append(int(match.group(1)))
        next_number = (max(numbers) + 1) if numbers else 1
        return f"exp_{next_number:03d}"

    def _save_llm_logs_for_task(self, task: Task) -> Optional[Path]:
        """Save LLM logs without overwriting pre-resume logs."""
        if task.workspace_path is None:
            return None
        if self._current_retention_policy().retention == "minimal":
            return None
        paths = ArtifactPaths.for_task(task.workspace_path, workspace_root=self._workspace_root_for_task(task.workspace_path))
        llm_log_path = paths.llm_interactions_path()
        llm_log_path.parent.mkdir(parents=True, exist_ok=True)
        save_llm_logs(llm_log_path, append=self._resume_append_llm_logs)
        return llm_log_path

    def _workflow_log_path_for_task(self, task: Task) -> Optional[Path]:
        if task.workspace_path is None:
            return None
        paths = ArtifactPaths.for_task(task.workspace_path, workspace_root=self._workspace_root_for_task(task.workspace_path))
        return paths.workflow_log_path()

    def _save_workflow_logs_for_task(self, task: Task) -> Optional[Path]:
        if self._workflow_state is None:
            return None
        log_path = self._workflow_log_path_for_task(task)
        if log_path is None:
            return None
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._workflow_state.save_logs(log_path)
        return log_path

    def _write_task_manifest(self, task: Task) -> None:
        if task.workspace_path is None:
            return
        write_task_manifest(
            task,
            workspace_root=self._workspace_root_for_task(task.workspace_path),
            retention_policy=self._current_retention_policy(),
        )

    def _save_workflow_checkpoint(
        self,
        *,
        task: Task,
        phase: str,
        iteration: int,
        max_iterations: Optional[int],
        architecture: Optional[Dict[str, Any]],
        workflow_history: List[Dict[str, Any]],
        eval_result: Optional[Dict[str, Any]],
        current_path_info: Optional[Dict[str, Any]],
        pending_path_decision_type: str,
        status: str = "running",
        incomplete_experiment_id: Optional[str] = None,
    ) -> None:
        """Persist the current workflow boundary for interruption-safe resume."""
        if task.workspace_path is None or self._workflow_state is None:
            return
        if status in {"completed", "failed", "interrupted"}:
            self._workflow_state.finish_active_segment()
        else:
            self._workflow_state.touch_active_time()
            self._workflow_state.start_or_resume_active_segment()
        self._current_checkpoint_phase = phase
        self._current_checkpoint_architecture = architecture
        self._current_checkpoint_path_info = current_path_info
        self._current_checkpoint_pending_decision = pending_path_decision_type
        self._current_checkpoint_max_iterations = max_iterations
        self._current_checkpoint_incomplete_experiment_id = incomplete_experiment_id
        search_tree_path = None
        active_search_node_id = None
        best_search_node_id = None
        if task.workspace_path is not None:
            artifact_paths = ArtifactPaths.for_task(task.workspace_path, workspace_root=self._workspace_root_for_task(task.workspace_path))
            candidate_tree_path = artifact_paths.existing_search_tree_path()
            if candidate_tree_path.exists():
                search_tree_path = str(candidate_tree_path)
                try:
                    tree_data = json.loads(candidate_tree_path.read_text(encoding="utf-8"))
                    active_search_node_id = tree_data.get("active_node_id")
                    best_search_node_id = tree_data.get("best_node_id")
                except (OSError, json.JSONDecodeError):
                    pass
        checkpoint = WorkflowCheckpoint(
            task_name=task.name,
            task_workspace=str(task.workspace_path),
            task=task.model_dump(mode="json"),
            status=status,
            phase=phase,
            iteration=iteration,
            max_iterations=max_iterations,
            search_round_count=int(getattr(self, "_workflow_search_round_count", 0) or 0),
            max_search_rounds=getattr(self, "_workflow_max_search_rounds", None),
            training_run_count=int(getattr(self, "_workflow_training_run_count", 0) or 0),
            max_training_runs=getattr(self, "_workflow_max_training_runs", None),
            search_candidate_keys=sorted(
                getattr(self, "_workflow_search_candidate_keys", set()) or set()
            ),
            architecture=architecture,
            workflow_history=list(workflow_history or []),
            eval_result=eval_result,
            current_path_info=current_path_info,
            pending_path_decision_type=pending_path_decision_type,
            search_tree_path=search_tree_path,
            active_search_node_id=active_search_node_id,
            best_search_node_id=best_search_node_id,
            workflow_state=self._workflow_state,
            task_experiments=list(task.experiments),
            incomplete_experiment_id=incomplete_experiment_id,
        )
        checkpoint_store = getattr(self, "_checkpoint_store", None)
        if checkpoint_store is None:
            checkpoint_store = WorkflowCheckpointStore(self.settings.tasks_path)
            self._checkpoint_store = checkpoint_store
        checkpoint_store.save(checkpoint)
        self._last_checkpoint_heartbeat_at = datetime.now()

    def _get_value_guided_output_dir(self, task: Task) -> Optional[Path]:
        if task.workspace_path is None:
            return None
        output_dir = ArtifactPaths.for_task(task.workspace_path, workspace_root=self._workspace_root_for_task(task.workspace_path)).debug_latest_dir()
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def _write_json_artifact(self, task: Task, filename: str, payload: Dict[str, Any]) -> Optional[Path]:
        if task.workspace_path is None:
            return None
        artifact_name, iteration = self._debug_artifact_name_and_iteration(filename)
        paths = ArtifactPaths.for_task(task.workspace_path, workspace_root=self._workspace_root_for_task(task.workspace_path))
        return self._current_retention_policy().write_debug_artifact(
            paths,
            artifact_name,
            payload,
            iteration=iteration,
        )

    def _debug_artifact_name_and_iteration(self, filename: str) -> tuple[str, int]:
        stem = Path(filename).stem
        match = re.match(r"(.+?)_iter_(\d+)$", stem)
        if match:
            return match.group(1), int(match.group(2))
        return stem, 0

    def _relative_to_task(self, task: Task, path: Optional[Path]) -> Optional[str]:
        if path is None:
            return None
        if task.workspace_path is None:
            return str(path)
        try:
            return str(path.relative_to(task.workspace_path)).replace("\\", "/")
        except ValueError:
            return str(path)

    def _get_search_tree_manager(self, task: Task) -> Optional[SearchTreeManager]:
        if task.workspace_path is None:
            return None
        paths = ArtifactPaths.for_task(task.workspace_path, workspace_root=self._workspace_root_for_task(task.workspace_path))
        tree_path = paths.existing_search_tree_path()
        if not tree_path.exists():
            tree_path = paths.search_tree_path()
        manager = SearchTreeManager(tree_path, task_id=task.id)
        manager.ensure_root(state_id=f"{task.id}_root")
        return manager

    def _refresh_workflow_search_tree_snapshot(self, manager: Optional[SearchTreeManager]) -> None:
        """Copy the latest search tree into WorkflowState for live CLI rendering."""
        workflow_state = getattr(self, "_workflow_state", None)
        if workflow_state is None or manager is None:
            return
        setter = getattr(workflow_state, "set_search_tree_snapshot", None)
        if callable(setter):
            setter(manager.tree)

    def _restore_value_guided_search_tree_from_checkpoint(
        self,
        task: Task,
        checkpoint: WorkflowCheckpoint,
    ) -> Optional[SearchTreeManager]:
        """Restore the persisted search-tree selection before resuming workflow work."""
        if task.workspace_path is None:
            return None
        artifact_paths = ArtifactPaths.for_task(task.workspace_path, workspace_root=self._workspace_root_for_task(task.workspace_path))
        tree_path = Path(checkpoint.search_tree_path) if checkpoint.search_tree_path else artifact_paths.existing_search_tree_path()
        if not tree_path.is_absolute():
            tree_path = task.workspace_path / tree_path
        if not tree_path.exists():
            return None

        manager = SearchTreeManager(tree_path, task_id=task.id)
        manager.ensure_root(state_id=f"{task.id}_root")
        nodes = manager.tree.get("nodes") or {}
        if checkpoint.active_search_node_id in nodes:
            manager.tree["active_node_id"] = checkpoint.active_search_node_id
        if checkpoint.best_search_node_id in nodes:
            manager.tree["best_node_id"] = checkpoint.best_search_node_id
        manager.save()
        self._refresh_workflow_search_tree_snapshot(manager)
        task.config.constraints["latest_search_tree_path"] = str(tree_path)
        task.config.constraints["latest_search_node_id"] = manager.tree.get("active_node_id")
        return manager

    def _build_value_guided_state_id(
        self,
        task: Task,
        path_info: Optional[Dict[str, Any]],
        iteration: int,
    ) -> str:
        path_id = (path_info or {}).get("path_id") or f"path_{iteration:03d}"
        return f"{task.id}_{path_id}_iter_{iteration:03d}"

    def _write_planner_policy_prior_artifact(
        self,
        *,
        task: Task,
        architecture: Dict[str, Any],
        iteration: int,
        path_info: Optional[Dict[str, Any]],
        eval_result: Optional[Dict[str, Any]],
        planner_candidate_actions: Optional[List[Dict[str, Any]]] = None,
        planner_architecture_hypotheses: Optional[List[Dict[str, Any]]] = None,
        planner_replan_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Save Planner candidate actions and register them in the search tree."""
        path_id = (path_info or {}).get("path_id") or f"path_{iteration:03d}"
        state_id = self._build_value_guided_state_id(task, path_info, iteration)
        architecture_family = self._infer_path_type(architecture)
        protocol = experiment_protocol_from_constraints(task.config.constraints)
        memory_scope = protocol.memory_scope if protocol.enabled else "combined"
        historical_success_rates: Dict[str, float] = {}
        if (
            self._historical_memory_mode(task) != "disabled"
            and memory_scope != "frozen_vector"
        ):
            memories = self._value_guided_experience_memories(
                task,
                scope=memory_scope,
            )
            for action_type in (
                "fine_tune",
                "local_redesign",
                "add_physics_constraint",
            ):
                rate = self._combined_action_success_rate(
                    memories,
                    action_type,
                    architecture_family=architecture_family,
                )
                if rate is not None:
                    historical_success_rates[action_type] = rate
        memory_support = self._build_memory_support(
            task,
            architecture,
            {"curve_features": {}},
            historical_success_rates=historical_success_rates,
            iteration=iteration,
            write_artifact=True,
        )
        historical_success_rates = dict(
            memory_support.get("historical_success_rates") or {}
        )
        candidate_actions = self._normalize_planner_candidate_actions(planner_candidate_actions)
        if not candidate_actions:
            candidate_actions = build_default_candidate_actions(
                architecture=architecture,
                evaluator_feedback=eval_result,
                historical_success_rates=historical_success_rates,
            )
        architecture_hypotheses = self._normalize_planner_architecture_hypotheses(
            planner_architecture_hypotheses,
            fallback_architecture=architecture,
        )
        architecture_hypotheses = self._merge_planner_hypotheses_with_layer_frontier(
            task,
            architecture_hypotheses,
        )
        manager = self._get_search_tree_manager(task)
        if (
            manager is not None
            and not architecture_hypotheses
            and not self._root_has_architecture_hypotheses(manager)
        ):
            raise ValueError(
                "Planner output missing architecture_hypotheses; "
                "root-first value-guided workflow requires Planner-generated architecture hypotheses."
            )
        policy_output = {
            "planner_output_id": f"planner_{task.id}_iter_{iteration:03d}",
            "iteration": iteration,
            "state_id": state_id,
            "candidate_actions": candidate_actions,
            "architecture_hypotheses": architecture_hypotheses,
            "selected_default_action": candidate_actions[0]["action_id"] if candidate_actions else None,
            "candidate_action_source": "planner" if planner_candidate_actions else "navigator_fallback",
            "memory_support": memory_support,
            "generation_constraints": {
                "must_respect_search_space": True,
                "must_use_available_modules_first": True,
                "avoid_repeated_paths": True,
            },
        }

        if manager is not None and architecture_hypotheses:
            root_id = manager.tree.get("root_id") or "root"
            root_has_hypotheses = self._root_has_architecture_hypotheses(manager)
            parent_id = root_id
            deferred_sweep_node: Optional[Dict[str, Any]] = None
            if root_has_hypotheses:
                deferred_sweep_node = manager.select_next_incomplete_proxy_sweep_node()
                if deferred_sweep_node is None:
                    parent_id = self._planner_hypothesis_parent_id(manager)
                if parent_id is None:
                    parent_id = root_id

            if deferred_sweep_node is not None:
                selected_node_id = str(deferred_sweep_node.get("node_id") or "")
                if selected_node_id:
                    manager.tree["active_node_id"] = selected_node_id
                selected_action = deferred_sweep_node.get("action_from_parent") or {}
                policy_output["selected_default_action"] = selected_action.get("action_id")
                policy_output["selected_default_hypothesis"] = (deferred_sweep_node.get("hypothesis") or {}).get("hypothesis_id")
                policy_output["architecture_hypotheses_deferred_reason"] = "pending_proxy_sweep"
                policy_output["candidate_action_source"] = "search_tree_pending_sweep"
                manager.save()
                self._refresh_workflow_search_tree_snapshot(manager)
                task.config.constraints["latest_search_tree_path"] = str(manager.tree_path)
                task.config.constraints["latest_search_node_id"] = selected_node_id or manager.tree.get("active_node_id")
                if selected_action:
                    task.config.constraints["value_guided_selected_action"] = dict(selected_action)
            else:
                expansion_batches: List[Tuple[str, List[Dict[str, Any]], bool]] = []
                replan_context = (
                    planner_replan_context
                    if isinstance(planner_replan_context, dict)
                    else task.config.constraints.get("planner_replan_context")
                    or {}
                )
                forced_parent_id = str(replan_context.get("search_tree_parent_node_id") or "") if isinstance(replan_context, dict) else ""
                force_child_scope = bool((replan_context or {}).get("force_child_hypothesis_scope")) if isinstance(replan_context, dict) else False
                if graph_search_enabled(task.config.constraints) or task.config.constraints.get('flat_architecture_catalog'):
                    expansion_batches.append((root_id, architecture_hypotheses, False))
                    policy_output["architecture_hypotheses_scope"] = "native_graph_catalog"
                elif force_child_scope and forced_parent_id in (manager.tree.get("nodes") or {}):
                    parent_id = forced_parent_id
                    policy_output["architecture_hypotheses_forced_parent_id"] = forced_parent_id
                    policy_output["architecture_hypotheses_scope"] = "selected_search_tree_subtree"
                    expansion_batches.append((parent_id, architecture_hypotheses, parent_id == root_id))
                elif root_has_hypotheses and parent_id != root_id:
                    parent_node = (manager.tree.get("nodes") or {}).get(parent_id) or {}
                    parent_depth = manager._node_depth(parent_node) if hasattr(manager, "_node_depth") else None
                    local_hypotheses, sibling_hypotheses, skipped_hypotheses = self._split_hypotheses_by_parent_scope(
                        architecture_hypotheses,
                        parent_node,
                        parent_depth=parent_depth,
                        return_skipped=True,
                    )
                    if skipped_hypotheses:
                        policy_output.setdefault("search_tree_layer_skipped_hypotheses", []).extend(skipped_hypotheses)
                    sibling_parent_id = str(parent_node.get("parent_id") or root_id)
                    if sibling_hypotheses:
                        expansion_batches.append((sibling_parent_id, sibling_hypotheses, sibling_parent_id == root_id))
                        if local_hypotheses:
                            policy_output["deferred_local_hypothesis_count"] = len(local_hypotheses)
                            policy_output["architecture_hypotheses_deferred_reason"] = "pending_proxy_sweep"
                            policy_output["candidate_action_source"] = "search_tree_pending_sweep"
                            local_hypotheses = []
                    if local_hypotheses:
                        expansion_batches.append((parent_id, local_hypotheses, False))
                else:
                    expansion_batches.append((parent_id, architecture_hypotheses, root_has_hypotheses and parent_id == root_id))
                expanded_node_count = 0
                for batch_parent_id, batch_hypotheses, batch_scope_root in expansion_batches:
                    if graph_search_enabled(task.config.constraints) or task.config.constraints.get('flat_architecture_catalog'):
                        layer_hypotheses, layer_skipped = batch_hypotheses, []
                    else:
                        layer_hypotheses, layer_skipped = self._filter_hypotheses_for_search_layer(
                            manager, batch_parent_id, batch_hypotheses,
                        )
                    if layer_skipped:
                        policy_output.setdefault("search_tree_layer_skipped_hypotheses", []).extend(layer_skipped)
                    if not layer_hypotheses:
                        continue
                    hypotheses_to_expand = self._with_scoped_hypothesis_node_ids(
                        layer_hypotheses,
                        parent_id=batch_parent_id,
                        iteration=iteration,
                        scope_root=batch_scope_root,
                    )
                    expanded_nodes = manager.expand_architecture_hypotheses(
                        parent_id=batch_parent_id,
                        iteration=iteration,
                        state_id=state_id,
                        hypotheses=hypotheses_to_expand,
                    )
                    expanded_node_count += len(expanded_nodes)
                    if len(expanded_nodes) < len(hypotheses_to_expand):
                        policy_output["architecture_hypothesis_duplicate_count"] = (
                            int(policy_output.get("architecture_hypothesis_duplicate_count") or 0)
                            + len(hypotheses_to_expand)
                            - len(expanded_nodes)
                        )
                policy_output["architecture_hypotheses_expanded_count"] = expanded_node_count
                if expansion_batches and expanded_node_count == 0:
                    saturated_parent_id = expansion_batches[0][0]
                    if saturated_parent_id == root_id:
                        root = (manager.tree.get("nodes") or {}).get(root_id) or {}
                        root["status"] = "subtree_exhausted"
                        root["exhausted_reason"] = "planner_hypotheses_produced_no_new_architecture"
                        manager.tree["active_node_id"] = None
                        manager.tree["status"] = "exhausted"
                        policy_output["search_tree_exhausted"] = True
                    else:
                        manager.mark_subtree_exhausted(
                            saturated_parent_id,
                            reason="planner_hypotheses_produced_no_new_architecture",
                        )
                        policy_output["search_tree_replan_required"] = True
                    policy_output["search_tree_saturated_parent_id"] = saturated_parent_id
                selected_node_id = manager.tree.get("active_node_id")
                selected_node = (manager.tree.get("nodes") or {}).get(selected_node_id) or {}
                if policy_output.get("search_tree_replan_required") or policy_output.get("search_tree_exhausted"):
                    selected_action = {}
                    policy_output["selected_default_action"] = None
                    policy_output["selected_default_hypothesis"] = None
                    task.config.constraints.pop("value_guided_selected_action", None)
                else:
                    selected_action = selected_node.get("action_from_parent") or {}
                    policy_output["selected_default_action"] = selected_action.get("action_id")
                    policy_output["selected_default_hypothesis"] = (
                        selected_node.get("hypothesis") or {}
                    ).get("hypothesis_id")
                manager.save()
                self._refresh_workflow_search_tree_snapshot(manager)
                task.config.constraints["latest_search_tree_path"] = str(manager.tree_path)
                task.config.constraints["latest_search_node_id"] = selected_node_id
                if selected_action:
                    task.config.constraints["value_guided_selected_action"] = dict(selected_action)
        elif manager is not None and candidate_actions:
            parent_id = manager.tree.get("active_node_id") or manager.tree.get("root_id") or "root"
            if parent_id != "root" and manager.tree["nodes"].get(parent_id, {}).get("iteration") == iteration:
                parent_id = manager.tree.get("root_id") or "root"
            manager.expand_candidate_actions(
                parent_id=parent_id,
                path_id=path_id,
                iteration=iteration,
                state_id=state_id,
                architecture=architecture,
                candidate_actions=candidate_actions,
            )
            selected_node_id = manager.tree.get("active_node_id")
            selected_node = (manager.tree.get("nodes") or {}).get(selected_node_id) or {}
            parent_node = (manager.tree.get("nodes") or {}).get(parent_id) or {}
            execution_action = self._best_pending_training_action(parent_node)
            selected_action = (
                self._best_pending_training_action(selected_node)
                or selected_node.get("action_from_parent")
                or execution_action
                or (candidate_actions[0] if candidate_actions else {})
            )
            policy_output["selected_default_action"] = selected_action.get("action_id")
            manager.save()
            self._refresh_workflow_search_tree_snapshot(manager)
            task.config.constraints["latest_search_tree_path"] = str(manager.tree_path)
            if execution_action:
                task.config.constraints["latest_search_node_id"] = parent_id
                task.config.constraints["value_guided_selected_action"] = dict(execution_action)
            else:
                task.config.constraints["latest_search_node_id"] = (
                    selected_node_id if selected_node.get("node_id") != manager.tree.get("root_id") else parent_id
                )
                if selected_action:
                    task.config.constraints["value_guided_selected_action"] = dict(selected_action)

        output_path = self._write_json_artifact(
            task,
            f"planner_policy_prior_iter_{iteration:03d}.json",
            policy_output,
        )
        if output_path:
            policy_output["artifact_path"] = str(output_path)

        return policy_output

    def _controlled_research_v1_store(
        self,
        task: Task,
    ) -> ControlledResearchV1Store:
        if task.workspace_path is None:
            raise ValueError("controlled research V1 requires a task workspace")
        paths = ArtifactPaths.for_task(
            task.workspace_path,
            workspace_root=self._workspace_root_for_task(task.workspace_path),
        )
        return ControlledResearchV1Store(
            paths.controlled_research_v1_state_path(),
            paths.controlled_research_v1_report_path(),
        )

    @staticmethod
    def _controlled_research_v1_route_from_architecture(
        architecture: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not isinstance(architecture, dict):
            return {}
        execution = architecture.get("hydrograph_execution")
        if not isinstance(execution, dict):
            body = architecture.get("architecture")
            execution = (
                body.get("hydrograph_execution")
                if isinstance(body, dict)
                else {}
            )
        execution = dict(execution or {})
        child_id = str(
            execution.get("controlled_research_child_id") or ""
        ).strip()
        stage = str(execution.get("controlled_research_stage") or "").strip()
        if not child_id or stage not in {"g6", "full_run"}:
            return {}
        return {
            "child_id": child_id,
            "stage": stage,
            "schedule_id": execution.get("schedule_id"),
            "shared_parent_id": execution.get("shared_parent_id"),
        }

    def _prepare_controlled_research_v1_route(
        self,
        task: Task,
    ) -> Optional[Dict[str, Any]]:
        settings = ControlledResearchV1Settings.from_constraints(
            task.config.constraints
        )
        if not settings.enabled or task.workspace_path is None:
            return None
        route = self._controlled_research_v1_store(task).prepare_next_route(
            settings
        )
        if route is None:
            return None
        constraints = dict(task.config.constraints or {})
        constraints.update(dict(route.get("constraints_patch") or {}))
        task.config.constraints = constraints
        return route

    def _record_controlled_research_v1_result(
        self,
        *,
        task: Task,
        architecture: Optional[Dict[str, Any]],
        exp_result: Dict[str, Any],
        eval_result: Optional[Dict[str, Any]],
        succeeded: bool,
        iteration: int,
    ) -> Dict[str, Any]:
        route = self._controlled_research_v1_route_from_architecture(
            architecture
        )
        if not route or task.workspace_path is None:
            return {"status": "not_controlled_route"}
        settings = ControlledResearchV1Settings.from_constraints(
            task.config.constraints
        )
        store = self._controlled_research_v1_store(task)
        status = store.record_result(
            child_id=route["child_id"],
            stage=route["stage"],
            experiment_output=exp_result,
            evaluation=eval_result,
            succeeded=succeeded,
            settings=settings,
        )
        constraints = dict(task.config.constraints or {})
        constraints.pop("controlled_research_v1_active_route", None)
        task.config.constraints = constraints
        if route["stage"] == "full_run" and status.get("status") == "passed":
            child = store.child_snapshot(route["child_id"])
            evidence = build_evidence_package(
                task_id=task.id,
                path_id=str(route["child_id"]),
                iteration=iteration,
                action_id=str((child.get("action") or {}).get("action_id") or ""),
                run_level="full_run",
                experiment_output=exp_result,
            )
            parent_anchor = dict(child.get("parent_anchor") or {})
            parent_node = {
                "node_id": child.get("shared_parent_id"),
                "architecture": parent_anchor.get("architecture") or {},
                "canonical_graph_hash": child.get("parent_graph_hash"),
                "metric_snapshot": parent_anchor.get("metrics") or {},
                "budget_stage": "full_run",
                "run_level": "full_run",
                "training_attempts": [
                    {
                        "training_parameters": parent_anchor.get("training_setup")
                        or {},
                        "metrics": parent_anchor.get("metrics") or {},
                        "budget_stage": "full_run",
                        "run_level": "full_run",
                        "run_dir": parent_anchor.get("run_dir"),
                    }
                ],
            }
            child_node = {
                "node_id": child.get("child_id"),
                "parent_id": child.get("shared_parent_id"),
                "architecture": child.get("architecture") or {},
                "canonical_graph_hash": child.get("canonical_graph_hash"),
                "candidate_graph_id": child.get("candidate_graph_id"),
                "action_family": child.get("action_family"),
                "action_from_parent": child.get("action") or {},
            }
            record = build_candidate_experience(
                task_id=task.id,
                task_name=task.name,
                iteration=iteration,
                child_architecture=child.get("architecture") or {},
                child_node=child_node,
                parent_node=parent_node,
                evidence=evidence,
                experiment_output=exp_result,
                selected_action=child.get("action") or {},
                parent_evidence={
                    "evidence_id": parent_anchor.get("evidence_id"),
                    "metric_snapshot": parent_anchor.get("metrics") or {},
                    "failure_observations": (
                        parent_anchor.get("evaluation") or {}
                    ).get("failure_observations")
                    or {},
                    "failure_attribution": (
                        parent_anchor.get("evaluation") or {}
                    ).get("failure_attribution")
                    or {},
                },
                basin_regime_profile=self._build_basin_regime_profile(task),
                task_data_contract=self._candidate_task_data_contract(task),
            )
            paths = ArtifactPaths.for_task(
                task.workspace_path,
                workspace_root=self._workspace_root_for_task(task.workspace_path),
            )
            appended = append_candidate_experience(
                paths.candidate_experiences_path(),
                record,
            )
            status["candidate_experience"] = {
                "status": "recorded" if appended else "already_recorded",
                "candidate_experience_id": record.get("candidate_experience_id"),
                "formal_memory_written": False,
            }
        return status

    @staticmethod
    def _controlled_research_v1_g6_evaluation(
        exp_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "decision": "fine_tune",
            "effective_decision": "fine_tune",
            "reason_code": "controlled_research_v1_g6_complete",
            "transition_reason_code": "controlled_research_v1_g6_complete",
            "transition_log_markers": ["controlled_research_v1_g6"],
            "metrics": dict(exp_result.get("metrics") or {}),
            "suggestions": [
                "G6 engineering admission completed; run the same Child from a fresh checkpoint at the frozen Parent budget."
            ],
            "reasoning": (
                "This is a one-epoch trainability gate, not scientific effect evidence."
            ),
            "experiment_status": "controlled_research_v1_g6",
            "metrics_source": "validation_engineering_smoke",
        }

    def _write_functional_action_shadow_artifacts(
        self,
        *,
        task: Task,
        architecture: Dict[str, Any],
        eval_result: Dict[str, Any],
        planner_policy_output: Optional[Dict[str, Any]],
        iteration: int,
        exp_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Write I5 shadow artifacts and, when opted in, a separate V1 queue.

        The legacy Planner/search-tree state is never changed here.  An enabled
        controlled-research V1 controller may persist audited task-local
        children; Phase D still requires its explicit active authorization
        before one of those children becomes executable.
        """

        status: Dict[str, Any] = {
            "schema_version": 1,
            "mode": "shadow",
            "authoritative": False,
            "iteration": int(iteration),
            "status": "not_run",
            "reason_code": "uninitialized",
            "search_ranking_changed": False,
            "runtime_memory_written": False,
            "candidate_executed": False,
        }

        def finish(reason_code: str, **extra: Any) -> Dict[str, Any]:
            status.update({"reason_code": reason_code, **extra})
            path = self._write_json_artifact(
                task,
                f"conditional_action_shadow_status_iter_{int(iteration):03d}.json",
                status,
            )
            if path is not None:
                status["artifact_path"] = self._relative_to_task(task, path)
            return status

        activation_root = (
            self.settings.workspace_path
            / "analysis"
            / "conditional_action_policy"
        )
        configured_activation = str(
            (task.config.constraints or {}).get(
                "conditional_action_activation_path"
            )
            or ""
        ).strip()
        if configured_activation:
            activation_path = Path(configured_activation)
            if not activation_path.is_absolute():
                activation_path = self.settings.workspace_path / activation_path
        else:
            activation_candidates = sorted(
                activation_root.glob("i5_activation_*/decision.json")
            )
            activation_path = (
                activation_candidates[-1]
                if activation_candidates
                else activation_root / "activation_missing.json"
            )
        if not activation_path.is_file():
            return finish("activation_decision_missing")
        try:
            activation = ConditionalPolicyActivationDecision.model_validate_json(
                activation_path.read_text(encoding="utf-8")
            )
        except Exception as exc:
            return finish(
                "activation_decision_invalid",
                error=f"{type(exc).__name__}: {exc}",
            )
        if not activation.shadow_mode_allowed or activation.automatic_apply_allowed:
            return finish(
                "activation_boundary_not_shadow_only",
                activation=activation.model_dump(mode="json"),
            )

        raw_defect = eval_result.get("defect_context")
        if not isinstance(raw_defect, dict) or not raw_defect:
            return finish("defect_context_missing")
        try:
            defect_context = DefectContext.model_validate(raw_defect)
        except Exception as exc:
            return finish(
                "defect_context_invalid",
                error=f"{type(exc).__name__}: {exc}",
            )
        targets = sorted(set(defect_context.functional_targets))
        intervention_bridge_summary: Dict[str, Any] = {
            "bridge_version": BRIDGE_REGISTRY_VERSION,
            "applied": False,
            "source": "defect_context" if targets else None,
        }
        failure_attribution = (
            eval_result.get("failure_attribution")
            if isinstance(eval_result.get("failure_attribution"), dict)
            else {}
        )
        if not targets:
            bridge_result = bridge_intervention_targets(
                failure_attribution.get("intervention_targets") or [],
                registered_families=set(
                    FunctionalActionRegistry().list_action_families()
                ),
            )
            intervention_bridge_summary.update(
                {
                    "applied": bool(bridge_result.functional_targets),
                    "source": (
                        "failure_attribution_bridge"
                        if bridge_result.functional_targets
                        else "bridge_empty"
                    ),
                    "functional_targets": list(bridge_result.functional_targets),
                    "bridged_from": [dict(item) for item in bridge_result.bridged],
                    "unmapped_targets": list(bridge_result.unmapped_targets),
                    "unregistered_families": list(
                        bridge_result.unregistered_families
                    ),
                }
            )
            if not bridge_result.functional_targets:
                return finish(
                    "functional_targets_missing",
                    intervention_bridge=intervention_bridge_summary,
                )
            targets = list(bridge_result.functional_targets)
            defect_context = defect_context.model_copy(
                update={"functional_targets": targets}
            )

        tested_hypotheses_by_family: Dict[str, List[str]] = {
            family: sorted(
                {
                    hypothesis.hypothesis
                    for hypothesis in defect_context.mechanism_hypotheses
                    if family in hypothesis.functional_targets
                }
            )
            for family in targets
        }
        if intervention_bridge_summary.get("source") == "failure_attribution_bridge":
            primary_cause = str(
                failure_attribution.get("primary_cause") or ""
            ).strip()
            if primary_cause:
                for family in targets:
                    tested_hypotheses_by_family.setdefault(family, []).append(
                        primary_cause
                    )
                    tested_hypotheses_by_family[family] = sorted(
                        set(tested_hypotheses_by_family[family])
                    )

        data_summary = self._ensure_dataset_capability_summary(task)
        dynamic_inputs = list(data_summary.get("dynamic_inputs") or [])
        static_attributes = list(data_summary.get("static_attributes") or [])
        target_variables = list(data_summary.get("target_variables") or [])
        module_plan = self._module_registry.build_module_plan(
            architecture,
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )
        controlled_settings = ControlledResearchV1Settings.from_constraints(
            task.config.constraints
        )
        prior_execution = architecture.get("hydrograph_execution")
        if not isinstance(prior_execution, dict):
            nested_architecture = architecture.get("architecture")
            prior_execution = (
                nested_architecture.get("hydrograph_execution")
                if isinstance(nested_architecture, dict)
                else {}
            )
        prior_execution = dict(prior_execution or {})
        controlled_depth = int(prior_execution.get("depth") or 0) + 1
        try:
            if isinstance(prior_execution.get("canonical_graph_ir"), dict):
                parent_graph = CanonicalGraphIR.model_validate(
                    prior_execution["canonical_graph_ir"]
                )
            else:
                parent_graph = LegacyArchitectureToHydroGraph(
                    self._module_registry
                ).translate(architecture, module_plan=module_plan)
        except Exception as exc:
            return finish(
                "parent_graph_translation_failed",
                error=f"{type(exc).__name__}: {exc}",
            )
        parent_hash = (
            parent_graph.canonical_graph_hash
            if isinstance(parent_graph, CanonicalGraphIR)
            else canonicalize_graph(parent_graph).canonical_graph_hash
        )
        basin_profile = self._build_basin_regime_profile(task)
        try:
            vector = vector_from_basin_profile(basin_profile)
            vector_values = [vector[column] for column in HYDROLOGIC_VECTOR_COLUMNS]
        except ValueError:
            vector_values = []
        representation = basin_profile.get("continuous_basin_representation")
        representation_schema = (
            str(representation.get("vector_schema") or HYDROLOGIC_VECTOR_SCHEMA)
            if isinstance(representation, dict)
            else None
        )
        context = ActionContextBuilder().build(
            hydrologic_vector=vector_values,
            static_basin_attributes=(
                basin_profile.get("attribute_summary")
                if isinstance(basin_profile.get("attribute_summary"), dict)
                else {}
            ),
            representation_schema=representation_schema,
            defect_context=defect_context,
            parent_architecture_signature=self._architecture_signature_text(architecture),
            parent_graph_hash=parent_hash,
            mechanism_stack={
                "selected_module_ids": list(module_plan.get("selected_module_ids") or []),
                "coupling_strategy": module_plan.get("coupling_strategy"),
            },
            training_sufficiency="unknown",
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
            target_variables=target_variables,
            split_signature=str(
                (task.config.constraints or {}).get("split_signature") or ""
            )
            or None,
        )

        raw_policy = planner_policy_output or {}
        candidate_actions = []
        for raw in raw_policy.get("candidate_actions", []) or []:
            try:
                action = CandidateAction.model_validate(raw)
            except Exception:
                continue
            if action.action_family in targets:
                if not action.tested_hypotheses:
                    action = action.model_copy(
                        update={
                            "tested_hypotheses": tested_hypotheses_by_family.get(
                                str(action.action_family),
                                [],
                            )
                        }
                    )
                candidate_actions.append(action)
        planner_functional_action_count = len(candidate_actions)
        planner_declared_families = {
            action.action_family for action in candidate_actions if action.action_family
        }
        policy_derived_families: list[str] = []
        for family in targets:
            if family in planner_declared_families:
                continue
            policy_derived_families.append(family)
            candidate_actions.append(
                CandidateAction(
                    action_id=f"policy_{family}",
                    action_type="local_redesign",
                    description=(
                        f"policy-selected functional action family {family}; "
                        "real Planner did not emit this family"
                    ),
                    target_component=family,
                    action_family=family,
                    tested_hypotheses=tested_hypotheses_by_family.get(family, []),
                    policy_prior=0.5,
                    rationale=(
                        "policy_derived_bridge_because_planner_functional_action_missing"
                    ),
                )
            )
        planner_output = PlannerPolicyOutput(
            planner_output_id=str(
                raw_policy.get("planner_output_id")
                or f"planner_shadow_unranked_{task.id}_iter_{int(iteration):03d}"
            ),
            state_id=str(
                raw_policy.get("state_id")
                or self._build_value_guided_state_id(task, None, iteration)
            ),
            candidate_actions=candidate_actions,
            selected_default_action=(
                raw_policy.get("selected_default_action")
                if planner_functional_action_count
                else None
            ),
            generation_constraints={
                "shadow_only": True,
                "functional_action_ranking_available": bool(
                    planner_functional_action_count
                ),
                "policy_derived_action_families": policy_derived_families,
            },
        )
        evidence = {
            family: build_conditional_action_evidence(
                action_family=family,
                parent_scope=context.parent_context.architecture_signature,
                rows=[],
            )
            for family in targets
        }
        metadata = {
            family: {
                "scientifically_plausible": True,
                "information_value": "medium",
                "experiment_cost": "unknown",
                "leakage_safe": True,
            }
            for family in targets
        }
        try:
            enumerator = build_default_functional_action_enumerator()
            pipeline = FunctionalActionShadowPipeline(enumerator)
            result = pipeline.run(
                parent_graph=parent_graph,
                action_context=context,
                planner_output=planner_output,
                evidence_by_action_family=evidence,
                action_metadata=metadata,
                dataset_capabilities={
                    **data_summary,
                    "dynamic_inputs": dynamic_inputs,
                    "static_attributes": static_attributes,
                    "target_variables": target_variables,
                    "hidden_size": int(
                        (architecture.get("data_driven_model") or {}).get("hidden_size")
                        or architecture.get("hidden_size")
                        or 64
                    ),
                },
            )
        except Exception as exc:
            return finish(
                "shadow_pipeline_failed",
                error=f"{type(exc).__name__}: {exc}",
                parent_graph_hash=parent_hash,
                functional_targets=targets,
            )
        output_root = self._get_value_guided_output_dir(task)
        if output_root is None:
            return finish("task_workspace_missing")
        output_dir = output_root / f"conditional_action_shadow_iter_{int(iteration):03d}"
        controlled_preflight_summary: Dict[str, Any] = {
            "status": "not_run",
            "reason_code": (
                "controlled_research_v1_disabled"
                if not controlled_settings.enabled
                else "depth_limit_reached"
                if controlled_depth > controlled_settings.max_depth
                else "uninitialized"
            ),
        }
        if (
            controlled_settings.enabled
            and controlled_depth <= controlled_settings.max_depth
        ):
            try:
                audited_graph_sets, controlled_preflight_summary = (
                    FunctionalActionOnlinePreflight(
                        validator=enumerator.validator,
                        module_registry=enumerator.modules,
                    ).audit(
                        result.graph_sets,
                        data_context=context.data_context,
                        hidden_size=int(
                            (architecture.get("data_driven_model") or {}).get(
                                "hidden_size"
                            )
                            or architecture.get("hidden_size")
                            or 64
                        ),
                        output_dir=output_dir / "g4_g5_online",
                    )
                )
                audited_frontier = FunctionalActionPlannerGate().build_frontier(
                    planner_output,
                    result.decision_packet,
                    audited_graph_sets,
                )
                result = FunctionalActionShadowResult(
                    action_context=result.action_context,
                    graph_sets=audited_graph_sets,
                    decision_packet=result.decision_packet,
                    planner_frontier=audited_frontier,
                )
                controlled_preflight_summary["reason_code"] = (
                    "g4_g5_online_preflight_completed"
                )
            except Exception as exc:
                return finish(
                    "controlled_research_v1_preflight_failed",
                    error=f"{type(exc).__name__}: {exc}",
                    parent_graph_hash=parent_hash,
                    controlled_depth=controlled_depth,
                )
        FunctionalActionShadowPipeline.write_artifacts(result, output_dir)
        experiment_output = dict(exp_result or {})
        parent_evidence = {
            "evidence_id": experiment_output.get("evidence_id"),
            "run_level": self._infer_run_level(experiment_output),
            "budget_stage": experiment_output.get("budget_stage"),
            "metric_split": experiment_output.get("metric_split")
            or experiment_output.get("evaluation_period"),
            "observed_epochs": experiment_output.get("observed_epochs")
            or (experiment_output.get("training_curve_summary") or {}).get("final_epoch"),
            "target_full_epochs": experiment_output.get("target_full_epochs"),
            "early_stopped": experiment_output.get("early_stopped"),
            "early_stopping_floor_epochs": experiment_output.get(
                "early_stopping_floor_epochs"
            ),
            "execution_mode": experiment_output.get("execution_mode"),
            "independent_sample": experiment_output.get("independent_sample"),
            "checkpoint_reused": experiment_output.get("checkpoint_reused"),
            "effective_config_hash": experiment_output.get("effective_config_hash"),
            "metric_snapshot": experiment_output.get("metrics") or {},
            "run_dir": experiment_output.get("run_dir"),
            "duplicate_experiment": experiment_output.get("duplicate_experiment") or {},
            "failure": experiment_output.get("failure") or experiment_output.get("error"),
        }
        raw_max_children = (task.config.constraints or {}).get(
            "controlled_test_max_children",
            2,
        )
        try:
            max_children = max(1, min(3, int(raw_max_children)))
        except (TypeError, ValueError):
            max_children = 2
        controlled_schedule = build_controlled_test_schedule(
            task_id=task.id,
            iteration=iteration,
            parent_evidence=parent_evidence,
            experiment_output=experiment_output,
            decision_packet=result.decision_packet,
            graph_sets=result.graph_sets,
            planner_output=planner_output,
            max_children=max_children,
            require_g4_g5_passed=controlled_settings.enabled,
            basin_context=(
                basin_profile.get("continuous_basin_representation")
                if isinstance(
                    basin_profile.get("continuous_basin_representation"),
                    dict,
                )
                else {}
            ),
        )
        controlled_schedule_path = write_controlled_test_schedule(
            controlled_schedule,
            output_dir / "controlled_test_schedule.json",
        )
        controlled_schedule_ledger = ArtifactPaths.for_task(
            task.workspace_path,
            workspace_root=self._workspace_root_for_task(task.workspace_path),
        ).controlled_test_schedules_path()
        controlled_schedule_appended = append_controlled_test_schedule(
            controlled_schedule_ledger,
            controlled_schedule,
        )
        controlled_runtime_packages: Dict[str, Dict[str, Any]] = {}
        controlled_queue_status: Dict[str, Any] = {
            "status": "not_run",
            "reason_code": (
                "controlled_research_v1_disabled"
                if not controlled_settings.enabled
                else "depth_limit_reached"
                if controlled_depth > controlled_settings.max_depth
                else "no_selected_child"
            ),
        }
        if (
            controlled_settings.enabled
            and controlled_depth <= controlled_settings.max_depth
        ):
            candidates_by_id = {
                candidate.candidate_graph_id: candidate
                for graph_set in result.graph_sets
                for candidate in graph_set.candidates
            }
            family_by_candidate = {
                candidate.candidate_graph_id: graph_set.action_family
                for graph_set in result.graph_sets
                for candidate in graph_set.candidates
            }
            parent_training_config = self._load_experiment_settings(
                experiment_output
            )
            if not parent_training_config:
                return finish(
                    "controlled_research_v1_parent_config_missing",
                    parent_graph_hash=parent_hash,
                    controlled_depth=controlled_depth,
                )
            for scheduled_child in controlled_schedule.get("children") or []:
                candidate_id = str(
                    scheduled_child.get("candidate_graph_id") or ""
                )
                candidate = candidates_by_id.get(candidate_id)
                if candidate is None or candidate.preflight_status != "passed":
                    continue
                family = family_by_candidate[candidate_id]
                preflight_path = (
                    output_dir
                    / "g4_g5_online"
                    / re.sub(r"[^a-zA-Z0-9_-]+", "_", family).strip("_")
                    / str(candidate.preflight_evidence_ref)
                )
                try:
                    preflight = GraphPreflightReport.model_validate_json(
                        preflight_path.read_text(encoding="utf-8")
                    )
                    controlled_runtime_packages[candidate_id] = (
                        write_hydrograph_runtime_package(
                            candidate=candidate,
                            validator=enumerator.validator,
                            preflight=preflight,
                            output_dir=(
                                output_dir / "runtime_packages" / candidate_id
                            ),
                            schedule_id=str(
                                controlled_schedule.get("schedule_id")
                            ),
                            shared_parent_id=str(
                                (
                                    controlled_schedule.get("shared_parent")
                                    or {}
                                ).get("shared_parent_id")
                            ),
                            parent_architecture=architecture,
                            parent_training_config=parent_training_config,
                            depth=controlled_depth,
                        )
                    )
                except Exception as exc:
                    return finish(
                        "controlled_research_v1_runtime_package_failed",
                        error=f"{type(exc).__name__}: {exc}",
                        candidate_graph_id=candidate_id,
                        controlled_depth=controlled_depth,
                    )
            controlled_store = self._controlled_research_v1_store(task)
            try:
                controlled_queue_status = controlled_store.enqueue(
                    schedule=controlled_schedule,
                    runtime_packages=controlled_runtime_packages,
                    parent_architecture=architecture,
                    parent_evaluation=eval_result,
                    depth=controlled_depth,
                    settings=controlled_settings,
                )
            except Exception as exc:
                return finish(
                    "controlled_research_v1_queue_failed",
                    error=f"{type(exc).__name__}: {exc}",
                    controlled_depth=controlled_depth,
                )
        roles = sorted(
            {
                item.decision_role
                for item in result.decision_packet.decisions
            }
        )
        forbidden_roles = set(roles) - set(activation.allowed_decision_roles)
        if forbidden_roles:
            return finish(
                "activation_role_boundary_violated",
                forbidden_roles=sorted(forbidden_roles),
            )
        status.update(
            {
                "status": "completed",
                "reason_code": "non_authoritative_shadow_written",
                "functional_targets": targets,
                "intervention_bridge": intervention_bridge_summary,
                "planner_functional_action_protocol": {
                    "planner_functional_action_count": planner_functional_action_count,
                    "policy_derived_action_families": policy_derived_families,
                },
                "parent_graph_hash": parent_hash,
                "graph_candidate_count": sum(
                    len(item.candidates) for item in result.graph_sets
                ),
                "decision_roles": roles,
                "planner_functional_action_count": len(candidate_actions),
                "planner_frontier_count": len(result.planner_frontier.candidates),
                "controlled_test_schedule_status": controlled_schedule.get("status"),
                "controlled_test_child_count": len(controlled_schedule.get("children") or []),
                "controlled_test_schedule_path": self._relative_to_task(
                    task,
                    controlled_schedule_path,
                ),
                "controlled_test_schedule_ledger_path": self._relative_to_task(
                    task,
                    controlled_schedule_ledger,
                ),
                "controlled_test_schedule_appended": controlled_schedule_appended,
                "controlled_research_v1": {
                    "enabled": controlled_settings.enabled,
                    "mode": controlled_settings.mode,
                    "training_authorized": controlled_settings.training_authorized,
                    "depth": controlled_depth,
                    "preflight": controlled_preflight_summary,
                    "runtime_package_count": len(controlled_runtime_packages),
                    "queue": controlled_queue_status,
                },
                "output_dir": self._relative_to_task(task, output_dir),
            }
        )
        return finish(status["reason_code"])

    def _normalize_planner_architecture_hypotheses(
        self,
        hypotheses: Optional[List[Dict[str, Any]]],
        *,
        fallback_architecture: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Normalize optional Planner architecture hypotheses for root-level sweep."""
        if not hypotheses:
            return []
        normalized: List[Dict[str, Any]] = []
        seen_tree_ids: Dict[str, int] = {}
        for index, raw in enumerate(hypotheses, start=1):
            if not isinstance(raw, dict):
                continue
            architecture = raw.get("architecture")
            if not isinstance(architecture, dict) or not architecture:
                architecture = fallback_architecture
            architecture = dict(architecture or {})
            planner_hypothesis_id = str(raw.get("hypothesis_id") or raw.get("action_id") or f"h{index}").strip()
            if not planner_hypothesis_id:
                planner_hypothesis_id = f"h{index}"
            architecture_signature = self._architecture_signature_text(architecture)
            architecture_display_name = self._architecture_display_name(architecture)
            tree_hypothesis_base = self._architecture_tree_id(architecture) or self._slug_text(planner_hypothesis_id, fallback=f"h{index}")
            seen_tree_ids[tree_hypothesis_base] = seen_tree_ids.get(tree_hypothesis_base, 0) + 1
            tree_hypothesis_id = (
                tree_hypothesis_base
                if seen_tree_ids[tree_hypothesis_base] == 1
                else f"{tree_hypothesis_base}_{seen_tree_ids[tree_hypothesis_base]}"
            )
            normalized.append(
                {
                    "hypothesis_id": planner_hypothesis_id,
                    "tree_hypothesis_id": tree_hypothesis_id,
                    "planner_hypothesis_id": planner_hypothesis_id,
                    "architecture": architecture,
                    "architecture_signature": architecture_signature,
                    "architecture_display_name": architecture_display_name,
                    "policy_prior": self._clamp01(raw.get("policy_prior", 0.5)),
                    "description": str(raw.get("description") or raw.get("rationale") or "architecture hypothesis"),
                    "rationale": raw.get("rationale"),
                    "candidate_id": raw.get("candidate_id"),
                    "memory_override_reason": raw.get("memory_override_reason"),
                }
            )
        return normalized

    def _root_has_architecture_hypotheses(self, manager: SearchTreeManager) -> bool:
        root_id = manager.tree.get("root_id") or "root"
        return any(
            node.get("parent_id") == root_id and node.get("node_type") == "architecture_hypothesis"
            for node in (manager.tree.get("nodes") or {}).values()
        )

    def _planner_hypothesis_parent_id(self, manager: SearchTreeManager) -> Optional[str]:
        nodes = manager.tree.get("nodes") or {}
        root_id = manager.tree.get("root_id") or "root"
        for candidate_id in (manager.tree.get("active_node_id"), manager.tree.get("best_node_id")):
            if candidate_id and candidate_id != root_id and candidate_id in nodes:
                frontier_node = self._search_node_expandable_frontier_node(manager, nodes, nodes[candidate_id])
                if frontier_node is not None:
                    return str(frontier_node.get("node_id"))
        root_frontier_nodes = [
            frontier_node
            for node in nodes.values()
            if node.get("parent_id") == root_id and node.get("node_type") == "architecture_hypothesis"
            for frontier_node in [self._search_node_expandable_frontier_node(manager, nodes, node)]
            if frontier_node is not None
        ]
        if not root_frontier_nodes:
            return None
        return str(max(root_frontier_nodes, key=lambda node: float(node.get("value_score") or 0.0)).get("node_id"))

    def _search_node_expandable_frontier_node(
        self,
        manager: SearchTreeManager,
        nodes: Dict[str, Dict[str, Any]],
        node: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if (
            not self._search_node_can_expand(node)
            or not self._search_node_sibling_sweep_completed(manager, node)
            or self._search_node_has_blocked_ancestor(nodes, node)
        ):
            return None
        node_id = str(node.get("node_id") or "")
        children = manager._children_of(node_id) if node_id else []
        if children:
            if not manager._node_proxy_sweep_completed(node_id):
                return None
            child_frontier = [
                frontier_node
                for child in children
                for frontier_node in [self._search_node_expandable_frontier_node(manager, nodes, child)]
                if frontier_node is not None
            ]
            if not child_frontier:
                return None
            return max(child_frontier, key=lambda child: float(child.get("value_score") or 0.0))
        return node

    def _search_node_can_expand(self, node: Dict[str, Any]) -> bool:
        return str((node or {}).get("status") or "") in EXPANDABLE_PARENT_STATUSES

    def _search_node_sibling_sweep_completed(
        self,
        manager: SearchTreeManager,
        node: Dict[str, Any],
    ) -> bool:
        parent_id = (node or {}).get("parent_id")
        if not parent_id:
            return True
        return manager._node_proxy_sweep_completed(str(parent_id))

    def _search_node_has_blocked_ancestor(
        self,
        nodes: Dict[str, Dict[str, Any]],
        node: Dict[str, Any],
    ) -> bool:
        blocked = {"hard_pruned", "pruned", "stopped", "terminal", "redesign_failed", "failed"}
        parent_id = node.get("parent_id")
        seen: set[str] = set()
        while parent_id:
            parent_key = str(parent_id)
            if parent_key in seen:
                return True
            seen.add(parent_key)
            parent = nodes.get(parent_id) or nodes.get(parent_key)
            if not isinstance(parent, dict):
                return False
            if str(parent.get("status") or "") in blocked:
                return True
            parent_id = parent.get("parent_id")
        return False

    def _search_tree_layer_locks(
        self,
        manager: SearchTreeManager,
        parent_node_id: str,
    ) -> Dict[str, Any]:
        nodes = manager.tree.get("nodes") or {}
        node = nodes.get(parent_node_id) or nodes.get(str(parent_node_id)) or {}
        if not isinstance(node, dict) or not node:
            return {"parent_depth": 0, "locked_fields": [], "locked_values": {}, "instruction": ""}
        if hasattr(manager, "_node_depth"):
            parent_depth = manager._node_depth(node)
        else:
            parent_depth = 0
            parent_id = node.get("parent_id")
            seen: set[str] = set()
            while parent_id:
                parent_key = str(parent_id)
                if parent_key in seen:
                    break
                seen.add(parent_key)
                parent = nodes.get(parent_id) or nodes.get(parent_key)
                if not isinstance(parent, dict):
                    break
                parent_depth += 1
                parent_id = parent.get("parent_id")
        architecture = node.get("architecture") if isinstance(node.get("architecture"), dict) else {}
        signature = self._architecture_scope_signature(architecture if isinstance(architecture, dict) else {})
        locked_fields: List[str] = []
        locked_values: Dict[str, str] = {}

        def add_lock(field: str, signature_key: str) -> None:
            value = str(signature.get(signature_key) or "").strip()
            if value and value != "none":
                locked_fields.append(field)
                locked_values[field] = value

        if parent_depth >= 1:
            add_lock("data_driven_model", "data_driven_backbone")
        if parent_depth >= 2:
            if signature.get("conceptual_module") and signature.get("conceptual_module") != "none":
                add_lock("conceptual_model", "conceptual_module")
            else:
                add_lock("physics_module", "physics_module")

        if parent_depth <= 0:
            allowed_change_axis = "data_driven_backbone"
            instruction = (
                "Generate the top-ranked few first-layer hypotheses from history, memory, and the task search space; "
                "use different data-driven backbones and do not enumerate every available backbone."
            )
        elif parent_depth == 1:
            allowed_change_axis = "mechanism_or_physics_formula"
            instruction = (
                "Keep the parent data-driven model fixed; choose the top-ranked few distinct mechanism/physics-formula "
                "variants from history and memory. Coupling fields may change only as needed to make each mechanism executable."
            )
        elif parent_depth == 2:
            allowed_change_axis = "coupling_strategy"
            instruction = (
                "Keep the parent data-driven and mechanism/physics modules fixed; choose the top-ranked few distinct coupling "
                "variants from history and memory."
            )
        else:
            allowed_change_axis = "coupling_strategy"
            instruction = (
                "Keep locked components unchanged; focus on coupling, budget, and local training variants under this subtree."
            )

        return {
            "parent_depth": parent_depth,
            "locked_fields": locked_fields,
            "locked_values": locked_values,
            "allowed_change_axis": allowed_change_axis,
            "selection_policy": "memory_history_guided_top_k_not_enumeration",
            "uniqueness_policy": "one_architecture_signature_one_search_tree_node",
            "instruction": instruction,
        }

    def _planner_layer_top_k(self, task: Task) -> int:
        raw_value = (task.config.constraints or {}).get("planner_layer_top_k", 3)
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            value = 3
        return max(1, min(5, value))

    def _planner_root_min_backbones(self, task: Task) -> int:
        raw_value = (task.config.constraints or {}).get("planner_root_min_backbones", 2)
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            value = 2
        return max(1, min(5, value))

    def _historical_memory_mode(self, task: Task) -> str:
        constraints = task.config.constraints if isinstance(task.config.constraints, dict) else {}
        protocol = experiment_protocol_from_constraints(constraints)
        if protocol.enabled:
            return effective_historical_memory_mode(constraints, protocol.historical_memory_mode)
        planner_constraints = constraints.get("planner") if isinstance(constraints.get("planner"), dict) else {}
        configured = constraints.get("historical_memory_mode") or planner_constraints.get(
            "historical_memory_mode"
        )
        if not configured:
            try:
                settings = getattr(self, "settings", None) or get_settings()
                configured = settings.get_project_config(
                    "agents",
                    "planner",
                    "historical_memory_mode",
                    default=None,
                )
            except Exception:
                configured = None
        return effective_historical_memory_mode(
            constraints, normalize_historical_memory_mode(configured, default="advisory")
        )

    def _root_architecture_hypothesis_count(self, manager: SearchTreeManager) -> int:
        root_id = str(manager.tree.get("root_id") or "root")
        return sum(
            1
            for node in (manager.tree.get("nodes") or {}).values()
            if isinstance(node, dict)
            and node.get("parent_id") == root_id
            and node.get("node_type") == "architecture_hypothesis"
        )

    def _planner_memory_override_reason(
        self,
        candidate: Dict[str, Any],
        *,
        scope: str,
    ) -> str:
        guidance = candidate.get("memory_guidance") if isinstance(candidate.get("memory_guidance"), dict) else {}
        if (
            not candidate_requires_memory_override(candidate)
            or str(guidance.get("memory_status") or "").strip().lower() != "downweighted"
        ):
            return ""
        return (
            "Navigator bounded exploration override: this executable candidate is retained as a "
            f"lower-priority {scope} comparison despite weak historical proxy evidence."
        )

    def _planner_layer_candidate_rank(self, candidate: Dict[str, Any]) -> tuple[int, float, float, float, float]:
        guidance = candidate.get("memory_guidance") if isinstance(candidate.get("memory_guidance"), dict) else {}
        history_status = str(candidate.get("history_status") or "unknown").strip().lower()
        memory_status = str(
            guidance.get("memory_status")
            or candidate.get("memory_status")
            or history_status
            or "unknown"
        ).strip().lower()
        status_rank = {
            "recommended": 7,
            "novel_applicable": 6,
            "untried": 5,
            "neutral": 4,
            "unknown": 3,
            "historical_best_seed": 2,
            "historical_trained": 1,
            "downweighted": 0,
            "blocked": 0,
        }.get(memory_status, {"untried": 5, "historical_best_seed": 2}.get(history_status, 3))
        historical_metrics = (
            candidate.get("historical_metrics")
            if isinstance(candidate.get("historical_metrics"), dict)
            else {}
        )
        try:
            historical_score = self._score_metrics({"metrics": historical_metrics}) if historical_metrics else 0.0
        except (TypeError, ValueError):
            historical_score = 0.0
        try:
            policy_prior = float(candidate.get("policy_prior") or 0.0)
        except (TypeError, ValueError):
            policy_prior = 0.0
        try:
            search_priority = float(candidate.get("search_priority") or 0.0)
        except (TypeError, ValueError):
            search_priority = 0.0
        return status_rank, historical_score, candidate_bounded_memory_prior(candidate), policy_prior, search_priority

    def _current_deficit_signatures(
        self,
        task: Task,
        attribution: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Extract normalized deficit signatures from a failure attribution.

        ``attribution`` wins when supplied (e.g. the parent search-tree node's
        stored attribution); otherwise fall back to the task-level replan
        context.
        """
        if not isinstance(attribution, dict) or not attribution:
            attribution = self._current_failure_attribution(task)
        deficits: List[str] = []
        cause = str(attribution.get("primary_cause") or "").strip().lower()
        if cause in DEFICIT_TO_METRIC and DEFICIT_TO_METRIC[cause] is not None:
            deficits.append(cause)
        for tag in list(attribution.get("supporting_observations") or []):
            normalized_tag = str(tag or "").strip().lower()
            mapped = OBSERVATION_TAG_TO_DEFICIT.get(normalized_tag)
            if mapped and mapped not in deficits:
                deficits.append(mapped)
        return deficits

    def _current_failure_attribution(self, task: Task) -> Dict[str, Any]:
        constraints = task.config.constraints if isinstance(task.config.constraints, dict) else {}
        replan_context = (
            constraints.get("planner_replan_context")
            if isinstance(constraints.get("planner_replan_context"), dict)
            else {}
        )
        attribution = (
            replan_context.get("failure_attribution")
            if isinstance(replan_context.get("failure_attribution"), dict)
            else {}
        )
        if attribution:
            return attribution
        diagnosis = (
            replan_context.get("evaluator_diagnosis")
            if isinstance(replan_context.get("evaluator_diagnosis"), dict)
            else {}
        )
        attribution = (
            diagnosis.get("failure_attribution")
            if isinstance(diagnosis.get("failure_attribution"), dict)
            else {}
        )
        if attribution:
            return attribution
        return self._search_tree_failure_attribution(task)

    def _search_tree_failure_attribution(self, task: Task) -> Dict[str, Any]:
        """Fall back to the persisted search-tree node attribution.

        Planner replan context is popped after each Planner round, so the
        durable per-node failure attribution lives on search-tree nodes.
        Prefer the active node, then the best node, then any architecture
        hypothesis child of the root with stored attribution.
        """
        manager = self._get_search_tree_manager(task)
        if manager is None:
            return {}
        nodes = manager.tree.get("nodes") or {}
        preferred_ids = [
            manager.tree.get("active_node_id"),
            manager.tree.get("best_node_id"),
            (task.config.constraints or {}).get("latest_search_node_id"),
        ]
        for node_id in preferred_ids:
            node = nodes.get(str(node_id)) if node_id else None
            attribution = (
                node.get("failure_attribution")
                if isinstance(node, dict)
                and isinstance(node.get("failure_attribution"), dict)
                and node.get("failure_attribution")
                else {}
            )
            if attribution:
                return dict(attribution)
        root_id = str(manager.tree.get("root_id") or "root")
        for node in nodes.values():
            if (
                isinstance(node, dict)
                and str(node.get("parent_id") or "") == root_id
                and isinstance(node.get("failure_attribution"), dict)
                and node.get("failure_attribution")
            ):
                return dict(node["failure_attribution"])
        return {}

    def _deficit_mechanism_recommendations(
        self,
        task: Task,
        memory_packet: Dict[str, Any],
        attribution: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return deficit-driven mechanism recommendations from the ledger.

        Score = deficit_match (0/1) x strength x basin_similarity.
        Only same-type verified/excluded evidence participates; unknown deficit
        or absent ledger degrades to an empty recommendation set. ``attribution``
        (usually the parent node's) is used when supplied.
        """
        deficits = self._current_deficit_signatures(task, attribution)
        if not deficits:
            return {
                "schema_version": 1,
                "deficits": [],
                "recommended_arms": [],
                "blocked_arms": [],
                "reason": "no_matching_deficit_signature",
            }
        if self._historical_memory_mode(task) == "disabled":
            return {
                "schema_version": 1,
                "deficits": deficits,
                "recommended_arms": [],
                "blocked_arms": [],
                "reason": "memory_disabled",
            }
        mechanism = memory_packet.get("mechanism_evidence") or {}
        mechanism = mechanism if isinstance(mechanism, dict) else {}
        pairings = mechanism.get("pairings") or {}
        group_pairings = mechanism.get("group_pairings") or {}
        response_cluster = str(mechanism.get("response_cluster") or "").strip()

        recommended: List[Dict[str, Any]] = []
        blocked: List[Dict[str, Any]] = []
        for deficit in deficits:
            metric = DEFICIT_TO_METRIC.get(deficit)
            if metric is None:
                continue
            same_rows = [
                value
                for value in pairings.values()
                if isinstance(value, dict)
                and str(value.get("metric") or "") == metric
            ]
            group_rows = [
                value
                for value in group_pairings.values()
                if isinstance(value, dict)
                and str(value.get("metric") or "") == metric
                and response_cluster
                and str(value.get("response_cluster") or "") == response_cluster
            ]
            for row in same_rows:
                arm = str(row.get("arm") or "")
                status = str(row.get("mapping_status") or "candidate").strip().lower()
                if not arm:
                    continue
                try:
                    seeds = int(row.get("seeds") or 0)
                    improved = int(row.get("improved_seeds") or 0)
                except (TypeError, ValueError):
                    seeds, improved = 0, 0
                ratio = improved / seeds if seeds else 0.0
                strength = (0.5 + 0.5 * min(seeds / 3.0, 1.0)) * ratio
                entry = {
                    "arm": arm,
                    "deficit": deficit,
                    "metric": metric,
                    "evidence_scope": "same_basin",
                    "mapping_status": status,
                    "seeds": seeds,
                    "improved_seeds": improved,
                    "improved_ratio": round(ratio, 4),
                    "strength": round(strength, 4),
                }
                (recommended if status == "verified" else blocked if status == "excluded" else []).append(entry)
            for row in group_rows:
                arm = str(row.get("arm") or "")
                status = str(row.get("mapping_status") or "candidate").strip().lower()
                if not arm:
                    continue
                try:
                    basins = int(row.get("basin_count") or 0)
                    improved = int(row.get("improved_basins") or 0)
                except (TypeError, ValueError):
                    basins, improved = 0, 0
                ratio = improved / basins if basins else 0.0
                strength = (0.4 + 0.4 * min(basins / 3.0, 1.0)) * ratio
                entry = {
                    "arm": arm,
                    "deficit": deficit,
                    "metric": metric,
                    "evidence_scope": "group",
                    "mapping_status": status,
                    "basin_count": basins,
                    "improved_basins": improved,
                    "improved_ratio": round(ratio, 4),
                    "strength": round(strength, 4),
                }
                (recommended if status == "verified" else blocked if status == "excluded" else []).append(entry)
        recommended.sort(key=lambda item: item.get("strength", 0.0), reverse=True)
        blocked.sort(key=lambda item: item.get("strength", 0.0), reverse=True)
        return {
            "schema_version": 1,
            "deficits": deficits,
            "recommended_arms": recommended,
            "blocked_arms": blocked,
            "reason": "deficit_driven_ledger_recommendation",
        }

    def _deficit_recommendation_score(
        self,
        task: Task,
        candidate: Dict[str, Any],
        memory_packet: Dict[str, Any],
        attribution: Optional[Dict[str, Any]] = None,
    ) -> float:
        """Return the deficit-driven recommendation score for one candidate arm."""
        recommendations = self._deficit_mechanism_recommendations(
            task,
            memory_packet,
            attribution,
        )
        arm = derive_mechanism_arm(candidate)
        if not arm:
            return 0.0
        best = 0.0
        for entry in recommendations.get("recommended_arms") or []:
            if str(entry.get("arm") or "") == arm:
                best = max(best, float(entry.get("strength") or 0.0))
        return round(best, 6)

    def _planner_evaluator_intervention_targets(
        self,
        task: Task,
        attribution: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return Evaluator intervention targets for alignment scoring.

        ``attribution`` (usually the parent search-tree node's stored
        attribution) wins when supplied; otherwise fall back to the task-level
        replan context.
        """
        if not isinstance(attribution, dict) or not attribution:
            attribution = self._current_failure_attribution(task)
        if not isinstance(attribution, dict) or not attribution:
            return []
        constraints = task.config.constraints if isinstance(task.config.constraints, dict) else {}
        replan_context = (
            constraints.get("planner_replan_context")
            if isinstance(constraints.get("planner_replan_context"), dict)
            else {}
        )
        if not isinstance(attribution, dict) or not attribution:
            attribution = (
                replan_context.get("failure_attribution")
                if isinstance(replan_context.get("failure_attribution"), dict)
                else {}
            )
        if not isinstance(attribution, dict) or not attribution:
            diagnosis = (
                replan_context.get("evaluator_diagnosis")
                if isinstance(replan_context.get("evaluator_diagnosis"), dict)
                else {}
            )
            attribution = (
                diagnosis.get("failure_attribution")
                if isinstance(diagnosis.get("failure_attribution"), dict)
                else {}
            )
        return [
            dict(item)
            for item in list(attribution.get("intervention_targets") or [])
            if isinstance(item, dict) and str(item.get("target") or "").strip()
        ]

    def _planner_evaluator_alignment_score(
        self,
        task: Task,
        candidate: Dict[str, Any],
        attribution: Optional[Dict[str, Any]] = None,
    ) -> float:
        family = canonical_component_token(candidate.get("architecture_family"))
        conceptual = canonical_component_token(candidate.get("conceptual_module"))
        coupling = canonical_component_token(candidate.get("coupling_strategy"))
        coupling_level = canonical_component_token(candidate.get("coupling_level"))
        score = 0.0
        for item in self._planner_evaluator_intervention_targets(task, attribution):
            target = str(item.get("target") or "").strip().lower()
            try:
                priority = float(item.get("priority") or 0.0)
            except (TypeError, ValueError):
                priority = 0.0
            matches = False
            if target == "physics_loss_constraint":
                matches = family == "physics_guided" and coupling == "physics_constraint_loss"
            elif target == "state_coupling":
                matches = family == "hybrid" and (
                    coupling_level == "state"
                    or coupling == "serial_cascade"
                )
            elif target == "differentiable_process_embedding":
                matches = family == "hybrid" and (
                    coupling == "differentiable_embedding"
                    or conceptual.startswith("differentiable_")
                )
            elif target == "parameter_dynamic":
                matches = family == "hybrid" and coupling == "dynamic_parameterization"
            elif target == "output_correction":
                matches = family == "hybrid" and coupling == "residual_correction"
            if matches:
                score = max(score, priority)
        return score

    def _planner_layer_candidate_priority(
        self,
        task: Task,
        candidate: Dict[str, Any],
        memory_packet: Optional[Dict[str, Any]] = None,
        attribution: Optional[Dict[str, Any]] = None,
        *,
        include_memory: bool = True,
    ) -> tuple[int, float, float, float, float, float, float]:
        (
            status_rank, historical_score, bounded_memory_prior,
            policy_prior, search_priority,
        ) = self._planner_layer_candidate_rank(candidate)
        if not include_memory:
            # Baseline ordering must not depend on cross-task memory.  Task
            # deficit/evaluator alignment remains active below; only the
            # historical status/metrics and bounded memory prior are removed.
            status_rank = 0
            historical_score = 0.0
            bounded_memory_prior = 0.0
        return (
            status_rank,
            self._deficit_recommendation_score(
                task, candidate, memory_packet or {}, attribution
            ),
            self._planner_evaluator_alignment_score(
                task, candidate, attribution
            ),
            historical_score,
            bounded_memory_prior,
            policy_prior,
            search_priority,
        )

    def _planner_b_layer_family(self, candidate: Dict[str, Any]) -> str:
        family = canonical_component_token(candidate.get("architecture_family"))
        return family if family in {"hybrid", "physics_guided"} else ""

    def _planner_layer_diverse_top_k(
        self,
        ordered: List[Dict[str, Any]],
        *,
        limit: int,
        parent_depth: int,
    ) -> List[Dict[str, Any]]:
        selected = list(ordered[:limit])
        if parent_depth != 1 or limit < 2:
            return selected
        available_families = {
            self._planner_b_layer_family(candidate)
            for candidate in ordered
            if self._planner_b_layer_family(candidate)
        }
        if available_families != {"hybrid", "physics_guided"}:
            return selected
        selected_families = {
            self._planner_b_layer_family(candidate)
            for candidate in selected
            if self._planner_b_layer_family(candidate)
        }
        missing_families = available_families - selected_families
        if not missing_families:
            return selected
        missing_family = next(
            family
            for family in ("hybrid", "physics_guided")
            if family in missing_families
        )
        replacement = next(
            (
                candidate
                for candidate in ordered
                if self._planner_b_layer_family(candidate) == missing_family
                and candidate not in selected
            ),
            None,
        )
        if replacement is None:
            return selected
        family_counts = {
            family: sum(
                1 for candidate in selected if self._planner_b_layer_family(candidate) == family
            )
            for family in available_families
        }
        for index in range(len(selected) - 1, -1, -1):
            family = self._planner_b_layer_family(selected[index])
            if family_counts.get(family, 0) > 1:
                selected[index] = replacement
                break
        return selected

    def _planner_layer_exploration_floor(
        self,
        ordered: List[Dict[str, Any]],
        selected: List[Dict[str, Any]],
        *,
        limit: int,
        parent_depth: int,
    ) -> List[Dict[str, Any]]:
        """Guarantee at least one non-recommended candidate per mechanism layer.

        When the memory-guided top-k is entirely occupied by recommended arms,
        swap in the highest-priority non-recommended candidate so the search
        retains a bounded exploration floor. This prevents verified arms from
        monopolizing the layer budget and stalling on suboptimal structures
        (e.g. 06339100 in the 20-round A/M ablation).
        """
        if parent_depth < 1 or len(selected) < 2 or len(selected) >= len(ordered):
            return selected
        selected_ids = {str(c.get("candidate_id") or "") for c in selected}
        has_exploration = any(
            str(
                (c.get("memory_guidance") or {}).get("memory_status") or ""
            ).strip().lower()
            != "recommended"
            for c in selected
        )
        if has_exploration:
            return selected
        replacement = next(
            (
                candidate
                for candidate in ordered
                if str(candidate.get("candidate_id") or "") not in selected_ids
                and str(
                    (candidate.get("memory_guidance") or {}).get("memory_status") or ""
                ).strip().lower()
                != "recommended"
            ),
            None,
        )
        if replacement is None:
            return selected
        return list(selected[:-1]) + [replacement]

    def _planner_layer_candidate_allowed(
        self,
        candidate: Dict[str, Any],
        *,
        failed_records: List[Dict[str, Any]],
        blocked_signatures: List[Dict[str, Any]],
        existing_signatures: List[Dict[str, Any]],
    ) -> bool:
        status = str(candidate.get("history_status") or "").strip().lower()
        if status in {"duplicate_blocked", "failed_in_task", "data_excluded_failed_in_task"}:
            return False
        guidance = candidate.get("memory_guidance") if isinstance(candidate.get("memory_guidance"), dict) else {}
        if str(guidance.get("memory_status") or "").strip().lower() == "blocked":
            return False

        if self._failed_record_for_candidate(candidate, failed_records) is not None:
            return False
        signature = self._candidate_to_duplicate_signature(candidate)
        if any(
            self._same_duplicate_signature(signature, blocked)
            for blocked in blocked_signatures
            if isinstance(blocked, dict)
        ):
            return False
        return not any(
            self._same_duplicate_signature(signature, existing)
            for existing in existing_signatures
        )

    def _planner_layer_frontier_candidates(
        self,
        task: Task,
        manager: SearchTreeManager,
        parent_node_id: str,
        *,
        restrict_to_pool: bool = True,
    ) -> List[Dict[str, Any]]:
        constraints = task.config.constraints or {}
        memory_packet = (
            constraints.get("memory_evidence_packet")
            if isinstance(constraints.get("memory_evidence_packet"), dict)
            else {}
        )
        search_space = constraints.get("architecture_search_space")
        if not isinstance(search_space, dict):
            return []
        runtime_policy_name = str(
            search_space.get("memory_policy_name") or ""
        ).strip()
        immutable_shortlist = runtime_policy_name == RESPONSE_POSITIVE_SHORTLIST_POLICY and bool(
            (search_space.get("memory_policy_contract") or {}).get(
                "baseline_shortlist_immutable", False
            )
        )
        nodes = manager.tree.get("nodes") or {}
        parent = nodes.get(parent_node_id) or nodes.get(str(parent_node_id)) or {}
        if not isinstance(parent, dict):
            return []
        parent_depth = manager._node_depth(parent) if hasattr(manager, "_node_depth") else 0
        parent_architecture = parent.get("architecture") if isinstance(parent.get("architecture"), dict) else {}
        parent_attribution = (
            parent.get("failure_attribution")
            if isinstance(parent.get("failure_attribution"), dict)
            and parent.get("failure_attribution")
            else None
        )
        if parent_depth >= 3:
            # Root + backbone + mechanism/formula + coupling is the complete
            # architecture hierarchy. Further work belongs to node-local training.
            return []
        parent_signature = self._architecture_scope_signature(parent_architecture)
        candidate_pool_ids = {
            str(candidate_id).strip()
            for candidate_id in list(parent.get("layer_candidate_pool_ids") or [])
            if str(candidate_id or "").strip()
        }
        restricted_candidate_ids = candidate_pool_ids if restrict_to_pool else set()
        seen_axes = self._existing_child_layer_axes(
            manager,
            parent_node_id,
            parent_depth,
            parent_signature,
        )
        failed_records = self._task_failed_architecture_records(task)
        blocked_signatures = [
            item
            for item in list(constraints.get("blocked_architecture_signatures") or [])
            if isinstance(item, dict)
        ]
        existing_signatures = [
            self._architecture_duplicate_signature(node.get("architecture") or {})
            for node in nodes.values()
            if isinstance(node, dict)
            and node.get("node_type") in {"architecture_hypothesis", "architecture_redesign"}
            and isinstance(node.get("architecture"), dict)
            and node.get("architecture")
        ]
        best_by_axis: Dict[str, Dict[str, Any]] = {}
        for raw_candidate in list(search_space.get("available_candidates") or []):
            if not isinstance(raw_candidate, dict) or not raw_candidate.get("candidate_id"):
                continue
            candidate_id = str(raw_candidate.get("candidate_id") or "").strip()
            if restricted_candidate_ids and candidate_id not in restricted_candidate_ids:
                continue
            candidate = dict(raw_candidate)
            if parent_depth <= 0 and canonical_component_token(candidate.get("architecture_family")) != "pure_data_driven":
                continue
            if not self._planner_layer_candidate_allowed(
                candidate,
                failed_records=failed_records,
                blocked_signatures=blocked_signatures,
                existing_signatures=existing_signatures,
            ):
                continue
            architecture = self._architecture_from_search_candidate(candidate)
            child_signature = self._architecture_scope_signature(architecture)
            relation = self._search_layer_relation(
                parent_signature,
                child_signature,
                parent_depth=parent_depth,
            )
            if parent_depth > 0 and relation != "local":
                continue
            axis = self._layer_axis_value(child_signature, parent_depth)
            if not self._axis_value_present(axis) or axis in seen_axes:
                continue
            previous = best_by_axis.get(axis)
            candidate_priority = self._planner_layer_candidate_priority(
                task,
                candidate,
                memory_packet,
                parent_attribution,
                include_memory=not immutable_shortlist,
            )
            if (
                previous is None
                or candidate_priority
                > self._planner_layer_candidate_priority(
                    task,
                    previous,
                    memory_packet,
                    parent_attribution,
                    include_memory=not immutable_shortlist,
                )
            ):
                best_by_axis[axis] = candidate

        def sort_key(
            candidate: Dict[str, Any],
            *,
            include_memory: bool = True,
        ) -> tuple[float, float, float, float, float, float, float, str]:
            (
                status_rank,
                deficit_score,
                evaluator_alignment,
                historical_score,
                bounded_memory_prior,
                policy_prior,
                search_priority,
            ) = self._planner_layer_candidate_priority(
                task,
                candidate,
                memory_packet,
                parent_attribution,
                include_memory=include_memory,
            )
            return (
                -float(status_rank),
                -deficit_score,
                -evaluator_alignment,
                -historical_score,
                -bounded_memory_prior,
                -policy_prior,
                -search_priority,
                str(candidate.get("candidate_id") or ""),
            )

        limit = (
            len(restricted_candidate_ids)
            if restricted_candidate_ids
            else (
                max(self._planner_layer_top_k(task), self._planner_root_min_backbones(task))
                if parent_depth <= 0
                else self._planner_layer_top_k(task)
            )
        )
        ordered = sorted(
            best_by_axis.values(),
            key=(
                (lambda candidate: sort_key(candidate, include_memory=False))
                if immutable_shortlist
                else sort_key
            ),
        )
        if immutable_shortlist:
            for baseline_rank, candidate in enumerate(ordered, start=1):
                candidate["baseline_rank"] = baseline_rank
        selected = self._planner_layer_diverse_top_k(
            ordered,
            limit=limit,
            parent_depth=parent_depth,
        )
        selected = self._planner_layer_exploration_floor(
            ordered,
            selected,
            limit=limit,
            parent_depth=parent_depth,
        )
        if not immutable_shortlist:
            return selected

        policy_top_k = search_space.get("memory_policy_top_k")
        try:
            policy_top_k = max(1, int(policy_top_k or limit))
        except (TypeError, ValueError):
            policy_top_k = max(1, limit)
        # The baseline frontier is already frozen above.  Reindex only the
        # selected frontier so the helper can reorder it without allowing an
        # unselected candidate to enter the layer.
        policy_candidates = []
        for baseline_rank, candidate in enumerate(selected, start=1):
            candidate = dict(candidate)
            candidate["baseline_rank"] = baseline_rank
            policy_candidates.append(candidate)
        reordered, audit = reorder_immutable_memory_shortlist(
            policy_candidates,
            top_k=min(policy_top_k, len(policy_candidates)),
            policy_name=runtime_policy_name,
        )
        audit.update(
            {
                "parent_node_id": str(parent_node_id),
                "parent_depth": parent_depth,
                "baseline_rank_source": "planner_layer_memory_free_priority",
                "selected_frontier_size": len(selected),
            }
        )
        history = list(constraints.get("memory_policy_audit_history") or [])
        history.append(audit)
        constraints["memory_policy_audit_history"] = history[-32:]
        search_space["memory_policy_audit"] = audit
        task.config.constraints = constraints
        return reordered

    def _record_planner_layer_candidate_batch(
        self,
        manager: SearchTreeManager,
        parent_node_id: str,
        candidates: List[Dict[str, Any]],
    ) -> List[str]:
        nodes = manager.tree.get("nodes") or {}
        parent = nodes.get(parent_node_id) or nodes.get(str(parent_node_id)) or {}
        if not isinstance(parent, dict):
            return []
        pool_ids = [
            str(candidate_id).strip()
            for candidate_id in list(parent.get("layer_candidate_pool_ids") or [])
            if str(candidate_id or "").strip()
        ]
        new_ids = [
            str(candidate.get("candidate_id") or "").strip()
            for candidate in candidates
            if str(candidate.get("candidate_id") or "").strip()
            and str(candidate.get("candidate_id") or "").strip() not in pool_ids
        ]
        if not new_ids:
            return []
        pool_ids.extend(new_ids)
        parent["layer_candidate_pool_ids"] = pool_ids
        batches = list(parent.get("layer_candidate_batches") or [])
        batches.append(
            {
                "batch_index": len(batches) + 1,
                "candidate_ids": new_ids,
                "selection_policy": "memory_history_guided_top_k_not_enumeration",
            }
        )
        parent["layer_candidate_batches"] = batches
        parent["layer_candidate_selection_policy"] = "memory_history_guided_top_k_not_enumeration"
        return new_ids

    def _replenish_planner_layer_candidate_pool(
        self,
        task: Task,
        manager: SearchTreeManager,
        parent_node_id: str,
    ) -> List[Dict[str, Any]]:
        candidates = self._planner_layer_frontier_candidates(
            task,
            manager,
            parent_node_id,
            restrict_to_pool=False,
        )
        if not candidates:
            return []
        new_ids = set(
            self._record_planner_layer_candidate_batch(
                manager,
                parent_node_id,
                candidates,
            )
        )
        return [
            candidate
            for candidate in candidates
            if str(candidate.get("candidate_id") or "") in new_ids
        ]

    def _planner_parent_with_legal_frontier(
        self,
        task: Task,
        manager: SearchTreeManager,
        *,
        excluded_node_ids: Optional[set[str]] = None,
    ) -> Optional[str]:
        nodes = manager.tree.get("nodes") or {}
        root_id = str(manager.tree.get("root_id") or "root")
        active_id = str(manager.tree.get("active_node_id") or "")
        candidates: List[Dict[str, Any]] = []
        excluded = {str(node_id) for node_id in (excluded_node_ids or set())}
        for node in nodes.values():
            if not isinstance(node, dict):
                continue
            node_id = str(node.get("node_id") or "")
            if not node_id:
                continue
            if node_id in excluded:
                continue
            if node_id == root_id:
                if str(node.get("status") or "") not in ACTIVE_STATUSES:
                    continue
            elif (
                not self._search_node_can_expand(node)
                or not self._search_node_sibling_sweep_completed(manager, node)
                or self._search_node_has_blocked_ancestor(nodes, node)
            ):
                continue
            if (
                not self._planner_layer_frontier_candidates(task, manager, node_id)
                and not self._planner_layer_frontier_candidates(
                    task,
                    manager,
                    node_id,
                    restrict_to_pool=False,
                )
            ):
                continue
            candidates.append(node)
        if not candidates:
            return None

        def parent_rank(node: Dict[str, Any]) -> tuple[int, float, int]:
            node_id = str(node.get("node_id") or "")
            value_score = float(node.get("value_score") or 0.0)
            depth = manager._node_depth(node) if hasattr(manager, "_node_depth") else 0
            return int(node_id == active_id), value_score, depth

        return str(max(candidates, key=parent_rank).get("node_id") or "") or None

    def _planner_layer_frontier_hypotheses(self, task: Task) -> List[Dict[str, Any]]:
        constraints = task.config.constraints or {}
        candidate_ids = [
            str(candidate_id).strip()
            for candidate_id in list(constraints.get("planner_layer_candidate_ids") or [])
            if str(candidate_id or "").strip()
        ]
        search_space = constraints.get("architecture_search_space")
        if not candidate_ids or not isinstance(search_space, dict):
            return []
        candidates = {
            str(candidate.get("candidate_id") or "").strip(): candidate
            for candidate in list(search_space.get("available_candidates") or [])
            if isinstance(candidate, dict) and candidate.get("candidate_id")
        }
        hypotheses: List[Dict[str, Any]] = []
        for candidate_id in candidate_ids:
            candidate = candidates.get(candidate_id)
            if candidate is None:
                continue
            hypotheses.append(
                {
                    "hypothesis_id": f"frontier_{self._fallback_hypothesis_id(candidate)}",
                    "candidate_id": candidate_id,
                    "architecture": self._architecture_from_search_candidate(candidate),
                    "policy_prior": candidate.get("policy_prior") or 0.5,
                    "description": (
                        "Navigator layer-frontier candidate selected from task memory, "
                        "history, and the legal architecture search space."
                    ),
                    "memory_override_reason": self._planner_memory_override_reason(
                        candidate,
                        scope="layer-frontier",
                    ),
                    "layer_frontier_candidate": True,
                }
            )
        return hypotheses

    def _merge_planner_hypotheses_with_layer_frontier(
        self,
        task: Task,
        hypotheses: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if graph_search_enabled(task.config.constraints):
            return hypotheses
        frontier = self._normalize_planner_architecture_hypotheses(
            self._planner_layer_frontier_hypotheses(task),
            fallback_architecture={},
        )
        if not frontier:
            return hypotheses
        allowed_signatures = [
            self._architecture_duplicate_signature(item.get("architecture") or {})
            for item in frontier
        ]
        selected: List[Dict[str, Any]] = []
        seen: List[Dict[str, Any]] = []
        for hypothesis in hypotheses:
            architecture = hypothesis.get("architecture") if isinstance(hypothesis.get("architecture"), dict) else {}
            signature = self._architecture_duplicate_signature(architecture)
            if not any(self._same_duplicate_signature(signature, allowed) for allowed in allowed_signatures):
                continue
            if any(self._same_duplicate_signature(signature, existing) for existing in seen):
                continue
            selected.append(hypothesis)
            seen.append(signature)
        constraints = task.config.constraints or {}
        parent_id = str(constraints.get("planner_layer_parent_node_id") or "")
        manager = self._get_search_tree_manager(task)
        root_id = str(manager.tree.get("root_id") or "root") if manager is not None else "root"
        minimum_new = 1
        if manager is not None and parent_id == root_id:
            minimum_new = max(
                1,
                self._planner_root_min_backbones(task)
                - self._root_architecture_hypothesis_count(manager),
            )
        desired_count = len(selected) if selected else 1
        if manager is not None and parent_id == root_id:
            desired_count = max(desired_count, minimum_new)
        target_count = min(len(frontier), desired_count)
        for fallback in frontier:
            if len(selected) >= target_count:
                break
            signature = self._architecture_duplicate_signature(fallback.get("architecture") or {})
            if any(self._same_duplicate_signature(signature, existing) for existing in seen):
                continue
            selected.append(fallback)
            seen.append(signature)
        return selected[:target_count]

    def _expand_native_graph_frontier(self, task: Task, manager: SearchTreeManager) -> None:
        constraints = task.config.constraints
        options = constraints.get("graph_search") or {}
        if not options.get("expand_evaluated_graphs", True):
            return
        history = list(constraints.get("graph_expansion_history") or [])
        completed = {row["parent_graph_hash"] for row in history
                     if row.get("expansion_version") == GRAPH_EXPANSION_VERSION}
        space = constraints["architecture_search_space"]
        for node in (manager.tree.get("nodes") or {}).values():
            architecture = node.get("architecture") or {}
            graph_hash = architecture_graph_hash(architecture)
            if not graph_hash or graph_hash in completed:
                continue
            # A pruned predictor can still be a useful parent for a graph edit.
            # Require observed model evidence, not success of its current form.
            metrics = node.get("last_metric_snapshot") or node.get("metric_snapshot") or {}
            if not metrics:
                continue
            feedback = {
                "experiment_id": (node.get("last_training_attempt") or {}).get("experiment_id"),
                "metrics": metrics, "failure_attribution": node.get("failure_attribution") or {},
                "evidence_path": node.get("evidence_path"),
                "evaluator_output_path": node.get("evaluator_output_path"),
                "training_state": {"run_dir": node.get("latest_run_dir"),
                                   "observed_epochs": node.get("observed_epochs"),
                                   "last_evidence_iteration": node.get("last_evidence_iteration"),
                                   "last_training_attempt": node.get("last_training_attempt")},
            }
            expansion = expand_native_graph(
                architecture=architecture, module_registry=self._module_registry,
                dataset_summary=self._ensure_dataset_capability_summary(task),
                options=options, feedback=feedback, parent_node_id=node.get("node_id"),
            )
            added = merge_graph_expansion(space, expansion)
            if "proposal_relation_base_ids" in space:
                # Evaluated edits are ordinary roots; proposal-only overlays
                # are not automatically expanded into another speculative tier.
                space["proposal_relation_base_ids"] = sorted(set(space["proposal_relation_base_ids"]) |
                    {row["candidate_id"] for row in expansion["candidates"]})
            history.append({
                key: value for key, value in expansion.items() if key != "candidates"
            } | {"candidate_count": len(expansion["candidates"]), "new_graph_count": added,
                 "candidate_ids": [row["candidate_id"] for row in expansion["candidates"]]})
            completed.add(graph_hash)
        constraints["graph_expansion_history"] = history
        constraints["architecture_search_space"] = space

    def _prepare_planner_layer_frontier(self, task: Task) -> Dict[str, Any]:
        """Prepare a legal top-k frontier or deterministically backtrack."""
        manager = self._get_search_tree_manager(task)
        if manager is None:
            return {"status": "unmanaged"}
        constraints = task.config.constraints or {}
        if constraints.get('flat_architecture_catalog'):
            # The adapter supplies complete architectures, not the legacy
            # backbone -> one process -> coupling hierarchy. It owns its legal
            # vocabulary; the original tree still owns evidence and routing.
            constraints.pop('planner_layer_candidate_ids', None)
            constraints.pop('planner_layer_parent_node_id', None)
            context = constraints.get('planner_replan_context') or {}
            context.pop('search_tree_layer_locks', None)
            context['force_child_hypothesis_scope'] = False
            return {'status': 'ready', 'representation': 'flat_architecture_catalog'}
        search_space = constraints.get("architecture_search_space")
        available_candidates = (
            list(search_space.get("available_candidates") or [])
            if isinstance(search_space, dict)
            else []
        )
        if not available_candidates:
            constraints.pop("planner_layer_candidate_ids", None)
            constraints.pop("planner_layer_parent_node_id", None)
            task.config.constraints = constraints
            return {"status": "unmanaged"}
        raw_replan_context = constraints.get("planner_replan_context")
        replan_context = dict(raw_replan_context) if isinstance(raw_replan_context, dict) else {}
        pending = manager.select_next_incomplete_proxy_sweep_node()
        if pending is not None:
            node_id = str(pending.get("node_id") or "")
            manager.tree["active_node_id"] = node_id
            constraints["latest_search_node_id"] = node_id
            constraints["value_guided_selected_path_id"] = pending.get("path_id")
            constraints.pop("planner_layer_candidate_ids", None)
            constraints.pop("planner_layer_parent_node_id", None)
            task.config.constraints = constraints
            manager.save()
            self._refresh_workflow_search_tree_snapshot(manager)
            return {"status": "execute_existing_node", "node_id": node_id}

        if graph_search_enabled(constraints):
            self._expand_native_graph_frontier(task, manager)
            explored = {
                architecture_graph_hash(node.get("architecture") or {})
                for node in (manager.tree.get("nodes") or {}).values()
            }
            if (constraints["graph_search"].get("proposal_relations") or {}).get("enabled"):
                from hydroautoscientist.experimentation.mechanism_graph.proposal_relations import prepare_graph_relations

                constraints["graph_proposal_relations"] = prepare_graph_relations(
                    search_space=constraints["architecture_search_space"], module_registry=self._module_registry,
                    dataset_summary=self._ensure_dataset_capability_summary(task),
                    options=constraints["graph_search"], excluded_hashes=explored,
                )
            available_candidates = constraints["architecture_search_space"]["available_candidates"]
            remaining = [item for item in available_candidates
                         if item.get("canonical_graph_hash") not in explored]
            constraints["planner_graph_candidate_ids"] = [item["candidate_id"] for item in remaining]
            constraints.pop("planner_layer_candidate_ids", None)
            constraints.pop("planner_layer_parent_node_id", None)
            if replan_context.get("search_tree_layer_locks"):
                # The legacy tree locks a backbone before choosing one module.
                # Native graphs have a common configured frontier; the selected
                # reference describes the decision, not a locked tree layer.
                replan_context["previous_tree_layer_locks"] = replan_context.pop("search_tree_layer_locks")
                replan_context["previous_tree_retry_instruction"] = replan_context.get("retry_instruction")
                replan_context["force_child_hypothesis_scope"] = False
                replan_context["retry_instruction"] = (
                    "Choose any remaining registered graph in the configured native graph frontier. "
                    "The recorded reference node supplies model evidence for this decision. "
                    "Backbone, process modules, coupling and constraints may change when the listed graph permits it."
                )
                constraints["planner_replan_context"] = replan_context
            task.config.constraints = constraints
            if not remaining:
                return {"status": "tree_exhausted", "reason": "native_graph_catalog_exhausted"}
            return {"status": "ready", "candidate_count": len(remaining), "representation": "hydrograph"}

        root_id = str(manager.tree.get("root_id") or "root")
        nodes = manager.tree.get("nodes") or {}
        forced_parent_id = str(replan_context.get("search_tree_parent_node_id") or "")
        forced_parent = nodes.get(forced_parent_id) if forced_parent_id else None
        forced_parent_is_valid = bool(
            isinstance(forced_parent, dict)
            and (
                forced_parent_id == root_id
                or (
                    self._search_node_can_expand(forced_parent)
                    and self._search_node_sibling_sweep_completed(manager, forced_parent)
                    and not self._search_node_has_blocked_ancestor(nodes, forced_parent)
                )
            )
        )
        root_minimum_pending = (
            self._root_architecture_hypothesis_count(manager)
            < self._planner_root_min_backbones(task)
        )
        if not self._root_has_architecture_hypotheses(manager) or root_minimum_pending:
            parent_id = root_id
        elif forced_parent_is_valid:
            parent_id = forced_parent_id
        else:
            parent_id = self._planner_hypothesis_parent_id(manager)
            if not parent_id:
                parent_id = self._planner_parent_with_legal_frontier(task, manager)

        attempted_parent_ids: set[str] = set()
        candidates: List[Dict[str, Any]] = []
        while parent_id:
            candidates = self._planner_layer_frontier_candidates(task, manager, parent_id)
            if not candidates:
                candidates = self._replenish_planner_layer_candidate_pool(
                    task,
                    manager,
                    parent_id,
                )
            if candidates:
                break

            attempted_parent_ids.add(parent_id)
            constraints.pop("planner_layer_candidate_ids", None)
            constraints.pop("planner_layer_parent_node_id", None)
            if not self._replan_context_has_evaluator_route(replan_context):
                constraints.pop("planner_replan_context", None)
                replan_context = {}
            if parent_id == root_id:
                parent_id = None
                break

            parent_node = nodes.get(parent_id) or {}
            if str(parent_node.get("status") or "") != "full_evaluated":
                manager.mark_subtree_exhausted(
                    parent_id,
                    reason="no_legal_layer_candidate",
                )
            parent_id = self._planner_hypothesis_parent_id(manager)
            if not parent_id or parent_id in attempted_parent_ids:
                parent_id = self._planner_parent_with_legal_frontier(
                    task,
                    manager,
                    excluded_node_ids=attempted_parent_ids,
                )

        if not parent_id or not candidates:
            root = nodes.get(root_id) or {}
            root["status"] = "subtree_exhausted"
            root["exhausted_reason"] = "no_expandable_architecture_frontier"
            root["root_backbone_count"] = self._root_architecture_hypothesis_count(manager)
            root["root_backbone_minimum"] = self._planner_root_min_backbones(task)
            manager.tree["active_node_id"] = None
            manager.tree["status"] = "exhausted"
            task.config.constraints = constraints
            manager.save()
            self._refresh_workflow_search_tree_snapshot(manager)
            return {
                "status": "tree_exhausted",
                "reason": "no_expandable_architecture_frontier",
                "root_backbone_count": root["root_backbone_count"],
                "root_backbone_minimum": root["root_backbone_minimum"],
                "backtracked_parent_ids": sorted(attempted_parent_ids),
            }

        parent = nodes.get(parent_id) or {}
        if isinstance(parent, dict):
            self._record_planner_layer_candidate_batch(
                manager,
                parent_id,
                candidates,
            )
        candidate_ids = [str(candidate.get("candidate_id")) for candidate in candidates]
        layer_locks = self._search_tree_layer_locks(manager, parent_id)
        replan_context.update(
            {
                "search_tree_parent_node_id": parent_id,
                "force_child_hypothesis_scope": True,
                "search_tree_layer_locks": layer_locks,
                "planner_layer_candidate_ids": candidate_ids,
                "retry_instruction": (
                    f"Choose hypotheses only from these Navigator-ranked layer candidates: {candidate_ids}. "
                    "Do not repeat an existing architecture signature."
                ),
            }
        )
        constraints["planner_layer_candidate_ids"] = candidate_ids
        constraints["planner_layer_parent_node_id"] = parent_id
        constraints["planner_layer_frontier"] = {
            "parent_node_id": parent_id,
            "parent_depth": layer_locks.get("parent_depth"),
            "allowed_change_axis": layer_locks.get("allowed_change_axis"),
            "candidate_ids": candidate_ids,
            "selection_policy": "memory_history_guided_top_k_not_enumeration",
        }
        constraints["planner_replan_context"] = replan_context
        task.config.constraints = constraints
        manager.save()
        self._refresh_workflow_search_tree_snapshot(manager)
        return {
            "status": "ready",
            "parent_node_id": parent_id,
            "candidate_ids": candidate_ids,
        }

    def _split_hypotheses_by_parent_scope(
        self,
        hypotheses: List[Dict[str, Any]],
        parent_node: Dict[str, Any],
        *,
        parent_depth: Optional[int] = None,
        return_skipped: bool = False,
    ) -> Any:
        parent_architecture = parent_node.get("architecture") if isinstance(parent_node, dict) else {}
        if not isinstance(parent_architecture, dict) or not parent_architecture:
            local_all = list(hypotheses or [])
            return (local_all, [], []) if return_skipped else (local_all, [])
        local: List[Dict[str, Any]] = []
        siblings: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []
        for hypothesis in hypotheses or []:
            if not isinstance(hypothesis, dict):
                continue
            architecture = hypothesis.get("architecture") if isinstance(hypothesis.get("architecture"), dict) else {}
            relation = self._classify_hypothesis_parent_scope(
                parent_architecture,
                architecture,
                hypothesis,
                parent_depth=parent_depth,
            )
            if relation == "local":
                local.append(hypothesis)
            elif relation == "sibling":
                siblings.append(hypothesis)
            else:
                skipped.append(self._annotate_search_layer_skip(hypothesis, relation, parent_node))
        return (local, siblings, skipped) if return_skipped else (local, siblings)

    def _classify_hypothesis_parent_scope(
        self,
        parent_architecture: Dict[str, Any],
        child_architecture: Dict[str, Any],
        hypothesis: Optional[Dict[str, Any]] = None,
        *,
        parent_depth: Optional[int] = None,
    ) -> str:
        if self._hypothesis_allows_layer_escape(hypothesis or {}):
            return "local"
        parent_sig = self._architecture_scope_signature(parent_architecture)
        child_sig = self._architecture_scope_signature(child_architecture)
        return self._search_layer_relation(parent_sig, child_sig, parent_depth=parent_depth)

    def _hypothesis_is_local_child(
        self,
        parent_architecture: Dict[str, Any],
        child_architecture: Dict[str, Any],
        *,
        parent_depth: Optional[int] = None,
    ) -> bool:
        parent_sig = self._architecture_scope_signature(parent_architecture)
        child_sig = self._architecture_scope_signature(child_architecture)
        return self._search_layer_relation(parent_sig, child_sig, parent_depth=parent_depth) == "local"

    def _search_layer_relation(
        self,
        parent_sig: Dict[str, str],
        child_sig: Dict[str, str],
        *,
        parent_depth: Optional[int],
    ) -> str:
        if parent_depth is None:
            parent_family = parent_sig.get("architecture_family")
            child_family = child_sig.get("architecture_family")
            if parent_family and child_family and parent_family != child_family:
                return "sibling"
            changed_groups = []
            for group, keys in {
                "data_driven": ("data_driven_backbone",),
                "conceptual": ("conceptual_module",),
                "physics": ("physics_module", "physics_formula"),
                "coupling": ("coupling_strategy", "coupling_level", "coupling_object", "coupling_constraint_type"),
            }.items():
                if any(parent_sig.get(key, "") != child_sig.get(key, "") for key in keys):
                    changed_groups.append(group)
            return "local" if len(changed_groups) <= 1 else "sibling"

        if parent_depth <= 0:
            return "local"

        parent_backbone = self._component_axis_value(parent_sig.get("data_driven_backbone"))
        child_backbone = self._component_axis_value(child_sig.get("data_driven_backbone"))
        if parent_backbone != child_backbone:
            return "sibling"

        parent_mechanism = self._mechanism_axis_value(parent_sig)
        child_mechanism = self._mechanism_axis_value(child_sig)
        if parent_depth == 1:
            if not self._axis_value_present(child_mechanism):
                return "layer_requires_mechanism_or_physics_formula"
            if parent_mechanism == child_mechanism:
                return "layer_requires_new_mechanism_or_physics_formula"
            return "local"

        if parent_mechanism != child_mechanism:
            return "sibling" if self._axis_value_present(child_mechanism) else "layer_requires_locked_mechanism_or_physics_formula"
        parent_coupling = self._coupling_axis_value(parent_sig)
        child_coupling = self._coupling_axis_value(child_sig)
        if not self._axis_value_present(child_coupling):
            return "layer_requires_coupling"
        if parent_coupling == child_coupling:
            return "layer_requires_new_coupling"
        return "local"

    def _filter_hypotheses_for_search_layer(
        self,
        manager: SearchTreeManager,
        parent_id: str,
        hypotheses: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        nodes = manager.tree.get("nodes") or {}
        parent_node = nodes.get(parent_id) or nodes.get(str(parent_id)) or {}
        parent_depth = manager._node_depth(parent_node) if isinstance(parent_node, dict) and hasattr(manager, "_node_depth") else 0
        parent_sig = self._architecture_scope_signature(parent_node.get("architecture") if isinstance(parent_node, dict) else {})
        seen_axes = self._existing_child_layer_axes(manager, parent_id, parent_depth, parent_sig)
        allowed: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []
        for hypothesis in hypotheses or []:
            if not isinstance(hypothesis, dict):
                continue
            architecture = hypothesis.get("architecture") if isinstance(hypothesis.get("architecture"), dict) else {}
            child_sig = self._architecture_scope_signature(architecture)
            if self._hypothesis_allows_layer_escape(hypothesis):
                allowed.append(hypothesis)
                continue
            relation = self._search_layer_relation(parent_sig, child_sig, parent_depth=parent_depth)
            if relation not in {"local", "sibling"} or (parent_depth > 0 and relation != "local"):
                skipped.append(self._annotate_search_layer_skip(hypothesis, relation, parent_node))
                continue
            axis = self._layer_axis_value(child_sig, parent_depth)
            if not self._axis_value_present(axis):
                skipped.append(self._annotate_search_layer_skip(hypothesis, "missing_layer_axis", parent_node))
                continue
            if axis in seen_axes:
                skipped.append(self._annotate_search_layer_skip(hypothesis, f"duplicate_layer_axis:{axis}", parent_node))
                continue
            seen_axes.add(axis)
            allowed.append(hypothesis)
        return allowed, skipped

    def _existing_child_layer_axes(
        self,
        manager: SearchTreeManager,
        parent_id: str,
        parent_depth: int,
        parent_sig: Dict[str, str],
    ) -> set[str]:
        axes: set[str] = set()
        children = manager._children_of(parent_id) if hasattr(manager, "_children_of") else [
            node for node in (manager.tree.get("nodes") or {}).values() if isinstance(node, dict) and node.get("parent_id") == parent_id
        ]
        for child in children:
            architecture = child.get("architecture") if isinstance(child, dict) else {}
            child_sig = self._architecture_scope_signature(architecture if isinstance(architecture, dict) else {})
            relation = self._search_layer_relation(parent_sig, child_sig, parent_depth=parent_depth)
            if parent_depth > 0 and relation != "local":
                continue
            axis = self._layer_axis_value(child_sig, parent_depth)
            if self._axis_value_present(axis):
                axes.add(axis)
        return axes

    def _layer_axis_value(self, signature: Dict[str, str], parent_depth: int) -> str:
        if parent_depth <= 0:
            return self._component_axis_value(signature.get("data_driven_backbone"))
        if parent_depth == 1:
            return self._mechanism_axis_value(signature)
        return self._coupling_axis_value(signature)

    def _mechanism_axis_value(self, signature: Dict[str, str]) -> str:
        conceptual = self._component_axis_value(signature.get("conceptual_module"))
        if self._axis_value_present(conceptual):
            return conceptual
        physics_formula = self._component_axis_value(signature.get("physics_formula"))
        if self._axis_value_present(physics_formula):
            return physics_formula
        return self._component_axis_value(signature.get("physics_module"))

    def _coupling_axis_value(self, signature: Dict[str, str]) -> str:
        values = [
            self._component_axis_value(signature.get("coupling_strategy")),
            self._component_axis_value(signature.get("coupling_level")),
            self._component_axis_value(signature.get("coupling_object")),
            self._component_axis_value(signature.get("coupling_constraint_type")),
        ]
        return ":".join(value for value in values if self._axis_value_present(value))

    def _component_axis_value(self, value: Any) -> str:
        token = canonical_component_token(value)
        return str(token or "").strip().lower()

    def _axis_value_present(self, value: Any) -> bool:
        return str(value or "").strip().lower() not in {"", "none", "null"}

    def _hypothesis_allows_layer_escape(self, hypothesis: Dict[str, Any]) -> bool:
        return bool(
            hypothesis.get("allow_layer_escape")
            or hypothesis.get("search_tree_layer_escape")
            or str(hypothesis.get("layer_escape_reason") or "").strip()
        )

    def _annotate_search_layer_skip(
        self,
        hypothesis: Dict[str, Any],
        reason: str,
        parent_node: Dict[str, Any],
    ) -> Dict[str, Any]:
        item = {
            "hypothesis_id": hypothesis.get("hypothesis_id") or hypothesis.get("action_id"),
            "tree_hypothesis_id": hypothesis.get("tree_hypothesis_id"),
            "architecture_display_name": hypothesis.get("architecture_display_name"),
            "architecture_signature": hypothesis.get("architecture_signature"),
            "reason": reason,
            "parent_node_id": parent_node.get("node_id") if isinstance(parent_node, dict) else None,
        }
        return {key: value for key, value in item.items() if value not in (None, "", [], {})}

    def _architecture_scope_signature(self, architecture: Dict[str, Any]) -> Dict[str, str]:
        architecture = architecture or {}
        coupling = architecture.get("coupling") if isinstance(architecture.get("coupling"), dict) else {}
        physics_module = component_identity(
            architecture.get("physics_module")
            or architecture.get("physics_model")
            or architecture.get("physics_module_type"),
            "module_type",
            "model_type",
            "physics_module",
            "physics_module_type",
        )
        coupling_object = component_identity(
            coupling.get("object") if isinstance(coupling, dict) else architecture.get("coupling_object"),
            "object",
            "coupling_object",
        )
        coupling_constraint_type = component_identity(
            coupling.get("constraint_type") if isinstance(coupling, dict) else architecture.get("coupling_constraint_type"),
            "constraint_type",
            "coupling_constraint_type",
        )
        physics_formula = canonical_component_token(
            architecture.get("physics_formula")
            or physics_formula_token(physics_module, coupling_object, coupling_constraint_type)
        )
        return {
            "architecture_family": component_identity(
                architecture.get("architecture_type") or architecture.get("architecture_family"),
                "architecture_type",
                "architecture_family",
            ),
            "data_driven_backbone": component_identity(
                architecture.get("data_driven_model")
                or architecture.get("data_driven_backbone")
                or architecture.get("data_driven_model_type"),
                "model_type",
                "data_driven_backbone",
                "data_driven_model_type",
            ),
            "conceptual_module": component_identity(
                architecture.get("conceptual_model")
                or architecture.get("conceptual_module")
                or architecture.get("conceptual_model_type"),
                "model_type",
                "module_type",
                "conceptual_module",
                "conceptual_model_type",
            ),
            "physics_module": physics_module,
            "physics_formula": physics_formula,
            "coupling_strategy": component_identity(
                coupling or architecture.get("coupling_strategy"),
                "strategy",
                "coupling_strategy",
            ),
            "coupling_level": component_identity(
                coupling.get("level") if isinstance(coupling, dict) else architecture.get("coupling_level"),
                "level",
                "coupling_level",
            ),
            "coupling_object": coupling_object,
            "coupling_constraint_type": coupling_constraint_type,
        }

    def _with_scoped_hypothesis_node_ids(
        self,
        hypotheses: List[Dict[str, Any]],
        *,
        parent_id: str,
        iteration: int,
        scope_root: bool = False,
    ) -> List[Dict[str, Any]]:
        if parent_id == "root" and not scope_root:
            return hypotheses
        scoped: List[Dict[str, Any]] = []
        parent_slug = re.sub(r"[^a-zA-Z0-9_]+", "_", str(parent_id)).strip("_") or "node"
        for index, hypothesis in enumerate(hypotheses, start=1):
            item = dict(hypothesis)
            architecture = item.get("architecture") if isinstance(item.get("architecture"), dict) else {}
            hypothesis_id = (
                str(item.get("tree_hypothesis_id") or "").strip()
                or str(item.get("architecture_display_name") or "").strip()
                or self._architecture_tree_id(architecture)
                or str(item.get("hypothesis_id") or f"h{index}")
            )
            hypo_slug = self._slug_text(hypothesis_id, fallback=f"h{index}")
            item.setdefault("path_id", f"{parent_slug}_{hypo_slug}_iter_{iteration:03d}")
            item["node_id"] = f"{parent_slug}_{hypo_slug}_iter_{iteration:03d}_hypothesis"
            scoped.append(item)
        return scoped


    def _clamp01(self, value: Any) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, numeric))

    def _score_curve_status_for_gain(self, status: str) -> float:
        return {
            "still_improving": 0.9,
            "undertrained": 0.8,
            "stable": 0.65,
            "unknown": 0.5,
            "plateau": 0.25,
            "overfitting": 0.1,
            "degrading": 0.05,
        }.get(str(status or "").strip().lower(), 0.5)

    def _score_physical_feasibility_for_gain(self, status: str, risk: str) -> float:
        if str(risk or "").strip().lower() == "physical_inconsistency":
            return 0.15
        return {
            "promising": 0.9,
            "mixed": 0.55,
            "unknown": 0.5,
            "weak": 0.15,
        }.get(str(status or "").strip().lower(), 0.5)

    def _normalize_planner_candidate_actions(
        self,
        candidate_actions: Optional[List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        if not candidate_actions:
            return []
        normalized: List[Dict[str, Any]] = []
        for index, raw_action in enumerate(candidate_actions, start=1):
            if not isinstance(raw_action, dict):
                continue
            action_type = str(raw_action.get("action_type") or "").strip()
            if not action_type:
                continue
            target_component = str(raw_action.get("target_component") or raw_action.get("target") or "").strip()
            if not target_component and action_type in {"prune", "stop"}:
                target_component = "search_path"
            if not target_component:
                continue
            action = dict(raw_action)
            action.setdefault("action_id", f"a{index}")
            action["target_component"] = target_component
            action.setdefault("description", action_type)
            action.setdefault("expected_effect", "improve value-guided search evidence")
            action.setdefault("risk", "unknown")
            action.setdefault("rationale", "planner-generated candidate action")
            action = annotate_candidate_action(action)
            try:
                action["policy_prior"] = round(max(0.0, min(1.0, float(action.get("policy_prior", 0.5)))), 4)
            except (TypeError, ValueError):
                action["policy_prior"] = 0.5
            try:
                normalized.append(CandidateAction(**action).model_dump(exclude_none=True))
            except ValueError:
                continue
        return normalized

    def _effective_next_agent_from_decision(
        self,
        effective_decision: str,
        *,
        planner_allowed: bool = True,
    ) -> str:
        decision = str(effective_decision or "").strip().lower()
        if (
            decision in {"redesign", "local_redesign", "global_redesign", "add_physics_constraint"}
            and planner_allowed
        ):
            return "planner"
        if decision in {"stop", "prune", "abort"}:
            return "terminal"
        return "experimenter"

    def _should_allow_max_iteration_promotion(
        self,
        *,
        evidence: Dict[str, Any],
    ) -> bool:
        if str((evidence or {}).get("run_level") or "").strip().lower() != "proxy_run":
            return False
        promotion = (evidence or {}).get("promotion")
        if not isinstance(promotion, dict):
            return False
        action = str(promotion.get("action") or "").strip().lower()
        original_action = str(promotion.get("original_action") or "").strip().lower()
        promotable_actions = {"promote", "promote_budget", "exploration_promotion"}
        if action not in promotable_actions:
            if not (action == "suppressed_by_proxy_quality_gate" and original_action in promotable_actions):
                return False
        history = list(getattr(self, "_latest_workflow_history", []) or [])
        evidence_path_id = str(
            (evidence or {}).get("path_id")
            or ((evidence or {}).get("path_history") or {}).get("path_id")
            or ""
        ).strip()
        evidence_node_id = str(
            (evidence or {}).get("search_node_id")
            or (evidence or {}).get("search_node")
            or ""
        ).strip()

        def matches_current_evidence(result: Dict[str, Any]) -> bool:
            result_path_id = str(
                (result or {}).get("path_id")
                or ((result or {}).get("path_info") or {}).get("path_id")
                or ""
            ).strip()
            result_node_id = str(
                (result or {}).get("search_node_id")
                or (result or {}).get("search_node")
                or ""
            ).strip()
            if evidence_path_id:
                return not result_path_id or result_path_id == evidence_path_id
            if evidence_node_id:
                return not result_node_id or result_node_id == evidence_node_id
            return True

        return not any(
            isinstance(item, dict)
            and isinstance(item.get("result"), dict)
            and self._result_is_full_equivalent(item.get("result") or {})
            and matches_current_evidence(item.get("result") or {})
            for item in history
        )

    def _normalize_value_guided_output_for_artifacts(
        self,
        task: Task,
        value_output: Dict[str, Any],
        eval_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        normalized = dict(value_output or {})
        raw_value_decision = str(normalized.get("decision") or "").strip()
        workflow_evaluator_decision = str((eval_result or {}).get("decision") or "").strip()
        preview_transition = WorkflowTransitionPolicy.from_evaluation(
            eval_result or {},
            current_iteration=int(normalized.get("iteration") or getattr(self, "_latest_iteration", 0) or 0),
            max_iterations=getattr(self, "_current_checkpoint_max_iterations", None),
            value_guided_output=normalized,
        )
        workflow_effective_decision = str(preview_transition.effective_decision or raw_value_decision).strip()
        planner_allowed_value = (eval_result or {}).get("planner_allowed")
        planner_allowed = planner_allowed_value is not False
        normalized["raw_value_decision"] = raw_value_decision
        normalized["workflow_evaluator_decision"] = workflow_evaluator_decision
        normalized["workflow_effective_decision"] = workflow_effective_decision
        normalized["workflow_transition_reason"] = preview_transition.reason_code
        normalized["workflow_planner_allowed"] = planner_allowed
        if isinstance((eval_result or {}).get("path_context"), dict) and "path_context" not in normalized:
            normalized["path_context"] = dict((eval_result or {}).get("path_context") or {})
        if isinstance((eval_result or {}).get("failure_attribution"), dict):
            diagnosis = normalized.get("diagnosis") if isinstance(normalized.get("diagnosis"), dict) else {}
            if "failure_attribution" not in diagnosis:
                normalized["diagnosis"] = {
                    **diagnosis,
                    "failure_attribution": dict((eval_result or {}).get("failure_attribution") or {}),
                }
        normalized["effective_next_agent"] = self._effective_next_agent_from_decision(
            workflow_effective_decision,
            planner_allowed=planner_allowed,
        )
        constraints = task.config.constraints or {}
        constraints["latest_evaluator_decision"] = workflow_effective_decision
        task.config.constraints = constraints
        return normalized

    def _apply_layer_aware_root_backbone_decision(
        self,
        *,
        search_node: Optional[Dict[str, Any]],
        root_id: str,
        evidence: Dict[str, Any],
        value_output: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Preserve a root backbone when its weakness calls for process expansion."""
        normalized = dict(value_output or {})
        if (
            not isinstance(search_node, dict)
            or search_node.get("node_type") != "architecture_hypothesis"
            or str(search_node.get("parent_id") or "") != str(root_id or "root")
            or str(normalized.get("decision") or "").strip().lower() != "prune"
            or self._evidence_has_failure(evidence or {})
            or not self._is_pure_data_root_backbone(search_node)
        ):
            return normalized

        diagnosis = dict(normalized.get("diagnosis") or {})
        attribution = diagnosis.get("failure_attribution")
        if not isinstance(attribution, dict):
            attribution = {}
        primary_cause = str(attribution.get("primary_cause") or "").strip().lower()
        try:
            confidence = float(attribution.get("confidence") or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        structural_causes = {
            "physical_constraint_insufficient",
            "missing_process_representation",
            "weak_peak_flow_response",
            "weak_low_flow_response",
            "water_balance_violation",
        }
        attribution_supports_expansion = (
            primary_cause in structural_causes and confidence >= 0.75
        )
        override_reason = (
            "root_backbone_requires_mechanism_expansion"
            if attribution_supports_expansion
            else "root_backbone_prune_deferred_to_layer_selection"
        )

        original_promotion = dict(normalized.get("promotion") or {})
        diagnosis["layer_aware_prune_override"] = {
            "applied": True,
            "reason": override_reason,
            "primary_cause": primary_cause,
            "confidence": confidence,
            "attribution_supports_expansion": attribution_supports_expansion,
            "next_layer": "mechanism_or_physics",
        }
        normalized.update(
            {
                "pre_layer_aware_decision": "prune",
                "decision": "local_redesign",
                "budget_level": "diagnostic_or_redesign",
                "main_reason": (
                    "A root data-driven result ranks the backbone but cannot invalidate "
                    "its mechanism/physics descendants; retain it for layer selection."
                ),
                "diagnosis": diagnosis,
                "redesign_target": "mechanism_or_physics_layer",
                "prune_reason": None,
                "promotion": {
                    "action": "redirect_to_structural_expansion",
                    "reason": override_reason,
                    "original_action": original_promotion.get("action"),
                    "original_reason": original_promotion.get("reason"),
                },
            }
        )
        return normalized

    @staticmethod
    def _is_pure_data_root_backbone(search_node: Dict[str, Any]) -> bool:
        architecture = (
            search_node.get("architecture")
            if isinstance(search_node.get("architecture"), dict)
            else {}
        )
        if isinstance(architecture.get("architecture"), dict):
            architecture = architecture["architecture"]
        family = str(
            architecture.get("architecture_type")
            or architecture.get("architecture_family")
            or ""
        ).strip().lower()
        if family and family != "pure_data_driven":
            return False
        conceptual = (
            architecture.get("conceptual_model")
            if isinstance(architecture.get("conceptual_model"), dict)
            else {}
        )
        physics = (
            architecture.get("physics_module")
            if isinstance(architecture.get("physics_module"), dict)
            else {}
        )
        coupling = architecture.get("coupling")
        data_model = (
            architecture.get("data_driven_model")
            if isinstance(architecture.get("data_driven_model"), dict)
            else {}
        )
        return bool(
            data_model.get("enabled", True)
            and data_model.get("model_type")
            and not conceptual.get("enabled")
            and not conceptual.get("model_type")
            and not physics.get("enabled")
            and not physics.get("model_type")
            and not coupling
        )

    def _prepare_constraints_for_next_agent(self, task: Task, *, next_agent: str) -> None:
        constraints = task.config.constraints or {}
        if str(next_agent or "").strip().lower() == "planner":
            constraints.pop("experiment_budget", None)
            constraints.pop("experiment_budget_reason", None)
            constraints.pop("resume_run_dir", None)
        task.config.constraints = constraints

    def _write_value_guided_iteration_artifacts(
        self,
        *,
        task: Task,
        iteration: int,
        architecture: Dict[str, Any],
        exp_result: Dict[str, Any],
        eval_result: Dict[str, Any],
        path_info: Optional[Dict[str, Any]],
        planner_policy_output: Optional[Dict[str, Any]],
        memory_path: Optional[Path],
        previous_best: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Save evidence/value artifacts, experience replay, search tree, and report."""
        path_id = (path_info or {}).get("path_id") or f"path_{iteration:03d}"
        selected_action = self._current_value_guided_action(task, planner_policy_output)
        evidence = self._build_memory_evidence_from_experiment_output(
            task=task,
            iteration=iteration,
            architecture=architecture,
            exp_result=exp_result,
            path_info=path_info,
            planner_policy_output=planner_policy_output,
        )
        if isinstance(eval_result.get("failure_observations"), dict) and eval_result.get("failure_observations"):
            evidence["failure_observations"] = dict(eval_result["failure_observations"])
        if isinstance(eval_result.get("failure_attribution"), dict) and eval_result.get("failure_attribution"):
            evidence["failure_attribution"] = dict(eval_result["failure_attribution"])
        if self._proxy_evidence_allows_future_prediction(evidence):
            try:
                future = FuturePerformanceEstimator().estimate(
                    evidence=evidence,
                    historical_best_nse=((previous_best or {}).get("metrics") or {}).get("NSE"),
                    calibration_records=self._load_proxy_full_calibration_records(task, architecture, evidence),
                    previous_stage_evidence=self._load_previous_stage_evidence(task, evidence),
                )
            except Exception as exc:
                future = {
                    "estimation_method": "fallback_existing_path_value",
                    "estimation_error": str(exc),
                    "prediction_confidence": 0.0,
                }
            constraints = task.config.constraints or {}
            opportunity = int(constraints.get("value_guided_promotion_opportunity") or 0) + 1
            constraints["value_guided_promotion_opportunity"] = opportunity
            task.config.constraints = constraints
            evidence["future_performance"] = future
            if future.get("prediction_interval"):
                evidence["promotion"] = decide_progressive_promotion(
                    future_performance=future,
                    historical_best_nse=((previous_best or {}).get("metrics") or {}).get("NSE"),
                    promotion_opportunity=opportunity,
                    run_level=str(evidence.get("run_level") or "proxy_run"),
                    budget_stage=str(evidence.get("budget_stage") or ""),
                )
        evidence_path = self._write_json_artifact(
            task,
            f"experimenter_evidence_iter_{iteration:03d}.json",
            evidence,
        )
        search_state = self._build_value_guided_state(
            task=task,
            architecture=architecture,
            evidence=evidence,
            path_info=path_info,
        )
        # Attach fine-tune history from search node for diminishing-returns check
        search_node = self._active_search_node(task)
        if isinstance(search_node, dict):
            ft_attempts = max(
                0,
                int(search_node.get("fine_tune_attempt_count") or 0)
                or int(search_node.get("visit_count") or 0) - 1,
            )
            ft_prev = float(search_node.get("value_score") or 0.0)
            path_history = search_state.setdefault("path_history", {})
            path_history["fine_tune_attempts"] = ft_attempts
            path_history["best_previous_value"] = ft_prev
        state_path = self._write_json_artifact(
            task,
            f"search_state_iter_{iteration:03d}.json",
            search_state,
        )

        memory_support = self._build_memory_support(
            task,
            architecture,
            evidence,
            iteration=iteration,
            write_artifact=True,
        )
        learned_model_path = self._attach_learned_value_prediction(
            task=task,
            iteration=iteration,
            architecture=architecture,
            evidence=evidence,
            memory_support=memory_support,
            planner_policy_output=planner_policy_output,
            selected_action=selected_action,
        )
        path_value_estimator = getattr(self, "_path_value_estimator", None)
        if path_value_estimator is None:
            path_value_estimator = PathValueEstimator()
            self._path_value_estimator = path_value_estimator
        value_path_history = dict(search_state.get("path_history") or {})
        if isinstance(eval_result.get("path_context"), dict):
            value_path_history.update(eval_result.get("path_context") or {})
        difficulty_multiplier = self._compute_difficulty_multiplier(task) if task else 1.0
        protocol = experiment_protocol_from_constraints(task.config.constraints)
        value_output = path_value_estimator.estimate(
            evidence=evidence,
            historical_best=previous_best,
            memory_support=memory_support,
            path_history=value_path_history,
            difficulty_multiplier=difficulty_multiplier,
            attribution_mode=(protocol.attribution_mode if protocol.enabled else "physical"),
        )
        manager = self._get_search_tree_manager(task)
        value_output = self._apply_layer_aware_root_backbone_decision(
            search_node=search_node,
            root_id=str((manager.tree if manager is not None else {}).get("root_id") or "root"),
            evidence=evidence,
            value_output=value_output,
        )
        if architecture_graph_hash(architecture):
            value_output = arbitrate_completed_graph_decision(
                value_output=value_output, evaluation=eval_result, evidence=evidence,
                source=str(((task.config.constraints or {}).get("graph_search") or {}).get(
                    "completed_decision_source", "path_value")),
            )
        if self._should_allow_max_iteration_promotion(evidence=evidence):
            value_output["allow_max_iteration_promotion"] = True
        value_output = self._normalize_value_guided_output_for_artifacts(task, value_output, eval_result)
        value_output["memory_support"] = memory_support
        value_output["navigator_gain_signals"] = self._navigator_gain_signals(
            value_output=value_output,
            selected_node=None,
        )
        if learned_model_path:
            value_output["learned_value_model_path"] = self._relative_to_task(task, learned_model_path)
        value_path = self._write_json_artifact(
            task,
            f"evaluator_value_iter_{iteration:03d}.json",
            value_output,
        )

        experience_path = self._append_value_guided_experience(
            task=task,
            architecture=architecture,
            evidence=evidence,
            value_output=value_output,
            eval_result=eval_result,
            exp_result=exp_result,
            planner_policy_output=planner_policy_output,
            selected_action=selected_action,
        )

        bandit_path = None
        candidate_experience_status: Dict[str, Any] = {
            "mode": "shadow",
            "authoritative": False,
            "status": "not_recorded",
            "reason_code": "search_node_unavailable",
            "formal_memory_written": False,
            "planner_ranking_changed": False,
        }
        search_node_id = None
        search_action_type = None
        selected_arm_id = None
        if manager is not None:
            node_id = self._resolve_evaluated_search_node_id(
                manager,
                task=task,
                path_info=path_info,
                iteration=iteration,
                planner_policy_output=planner_policy_output,
            )
            search_node_id = node_id
            value_output["search_node_id"] = node_id
            value_path = self._write_json_artifact(
                task,
                f"evaluator_value_iter_{iteration:03d}.json",
                value_output,
            )
            if node_id in manager.tree["nodes"]:
                search_node = manager.tree["nodes"][node_id]
                parent_node = (
                    manager.tree["nodes"].get(search_node.get("parent_id"))
                    if search_node.get("parent_id")
                    else None
                )
                candidate_experience_status = self._append_candidate_experience_shadow(
                    task=task,
                    iteration=iteration,
                    architecture=architecture,
                    evidence=evidence,
                    exp_result=exp_result,
                    child_node=search_node,
                    parent_node=parent_node,
                    selected_action=selected_action,
                    planner_policy_output=planner_policy_output,
                )
                node_action = (search_node.get("action_from_parent") or {})
                search_action_type = node_action.get("action_type")
                search_status = self._search_status_from_evidence(
                    evidence=evidence,
                    value_decision=value_output.get("decision"),
                    search_node=search_node,
                )
                experiment_fingerprint = str(
                    (exp_result.get("experiment_signature") or {}).get("fingerprint")
                    or ""
                ).strip()
                repeat_config_blocked = bool(exp_result.get("repeat_config_blocked"))
                search_node["fine_tune_space_exhausted"] = bool(
                    exp_result.get("fine_tune_space_exhausted")
                    or eval_result.get("fine_tune_space_exhausted")
                    or (eval_result.get("path_context") or {}).get("fine_tune_space_exhausted")
                )
                node_has_evidence = bool(
                    int(search_node.get("visit_count") or 0) > 0
                    or search_node.get("metric_snapshot")
                    or search_node.get("best_metric_snapshot")
                    or str(search_node.get("status") or "") not in ACTIVE_STATUSES
                )
                if repeat_config_blocked and node_has_evidence:
                    manager.record_blocked_training_attempt(
                        node_id,
                        experiment_fingerprint=experiment_fingerprint,
                        iteration=iteration,
                        reason=exp_result.get("repeat_skip_reason"),
                    )
                else:
                    node_attribution = (
                        (value_output.get("diagnosis") or {}).get("failure_attribution")
                        if isinstance(value_output.get("diagnosis"), dict)
                        else None
                    )
                    if not isinstance(node_attribution, dict) or not node_attribution:
                        node_attribution = (
                            eval_result.get("failure_attribution")
                            if isinstance(eval_result.get("failure_attribution"), dict)
                            else None
                        )
                    manager.update_node_after_evaluation(
                        node_id,
                        iteration=iteration,
                        evidence_path=self._relative_to_task(task, evidence_path),
                        evaluator_output_path=self._relative_to_task(task, value_path),
                        value_score=value_output.get("path_value"),
                        value_confidence=value_output.get("value_confidence"),
                        metric_snapshot=(
                            evidence.get("metric_snapshot")
                            if isinstance(evidence.get("metric_snapshot"), dict)
                            else None
                        ),
                        decision=value_output.get("decision"),
                        status=search_status,
                        run_level=evidence.get("run_level"),
                        budget_stage=evidence.get("budget_stage"),
                        observed_epochs=evidence.get("observed_epochs"),
                        target_full_epochs=evidence.get("target_full_epochs"),
                        run_dir=exp_result.get("run_dir"),
                        failure_attribution=node_attribution,
                    )
                if experiment_fingerprint and not exp_result.get("repeat_config_blocked"):
                    manager.record_training_attempt(
                        node_id,
                        experiment_fingerprint=experiment_fingerprint,
                        experiment_id=exp_result.get("experiment_id"),
                        iteration=iteration,
                        training_parameters=(
                            exp_result.get("training_setup")
                            if isinstance(exp_result.get("training_setup"), dict)
                            else {}
                        ),
                        metrics=evidence.get("metric_snapshot") or {},
                        run_level=evidence.get("run_level"),
                        budget_stage=evidence.get("budget_stage"),
                        run_dir=exp_result.get("run_dir"),
                    )
                if value_output.get("decision") == "promote_budget":
                    self._queue_value_guided_promotion(
                        task=task,
                        manager=manager,
                        node_id=node_id,
                        evidence=evidence,
                        exp_result=exp_result,
                    )
                if (
                    evidence.get("evidence_role") == "historical_duplicate_reference"
                    and bool(evidence.get("metric_snapshot"))
                    and search_node.get("node_type") == "architecture_hypothesis"
                    and search_node.get("parent_id") == manager.tree.get("root_id")
                ):
                    manager.mark_node_proxy_equivalent(
                        node_id,
                        reason="historical_duplicate_reference",
                    )
                if value_output.get("decision") == "prune":
                    manager.prune_node_and_select_next(
                        node_id,
                        prune_reason=value_output.get("prune_reason"),
                    )
                elif value_output.get("decision") == "stop":
                    stop_reason = self._value_guided_stop_reason(value_output)
                    manager.stop_node(node_id, stop_reason=stop_reason)
                    constraints = task.config.constraints or {}
                    constraints["latest_evaluator_decision"] = "stop"
                    constraints["value_guided_stop_requested"] = True
                    constraints["value_guided_stop_reason"] = stop_reason
                    task.config.constraints = constraints
            priority_decision = self._record_value_guided_priority_selection(task, manager, value_output=value_output)
            if not priority_decision:
                self._apply_value_guided_planner_route(task, value_output)
            manager.save()
            self._refresh_workflow_search_tree_snapshot(manager)
            bandit_state = manager.to_bandit_state()
            selected_arm = bandit_state.select_arm()
            selected_arm_id = (selected_arm or {}).get("arm_id")
            bandit_output = bandit_state.to_dict()
            bandit_output["selected_arm"] = selected_arm_id
            bandit_path = self._write_json_artifact(
                task,
                f"bandit_search_iter_{iteration:03d}.json",
                bandit_output,
            )

        report_path = None
        if task.workspace_path and manager is not None:
            report_path = write_value_guided_search_report(
                task.workspace_path,
                search_tree=manager.tree,
                planner_outputs=[planner_policy_output] if planner_policy_output else [],
                evidence_outputs=[evidence],
                value_outputs=[value_output],
                memory_path=str(experience_path or memory_path or ""),
            )

        eval_result["value_guided_output"] = value_output
        eval_result["value_guided_state_path"] = str(state_path) if state_path else None
        eval_result["value_guided_evidence_path"] = str(evidence_path) if evidence_path else None
        eval_result["value_guided_value_path"] = str(value_path) if value_path else None
        eval_result["value_guided_experience_path"] = str(experience_path) if experience_path else None
        eval_result["value_guided_bandit_path"] = str(bandit_path) if bandit_path else None
        eval_result["value_guided_report_path"] = str(report_path) if report_path else None
        eval_result["candidate_experience_shadow"] = candidate_experience_status
        self._update_value_guided_live_entry(
            iteration=iteration,
            evidence=evidence,
            value_output=value_output,
            priority_decision=priority_decision,
            search_node_id=search_node_id,
            search_action_type=search_action_type,
            selected_arm_id=selected_arm_id,
        )
        return {
            "evidence": evidence,
            "search_state": search_state,
            "state_path": state_path,
            "value_output": value_output,
            "evidence_path": evidence_path,
            "value_path": value_path,
            "experience_path": experience_path,
            "bandit_path": bandit_path,
            "learned_model_path": learned_model_path,
            "report_path": report_path,
            "candidate_experience_shadow": candidate_experience_status,
        }

    def _append_candidate_experience_shadow(
        self,
        *,
        task: Task,
        iteration: int,
        architecture: Dict[str, Any],
        evidence: Dict[str, Any],
        exp_result: Dict[str, Any],
        child_node: Dict[str, Any],
        parent_node: Optional[Dict[str, Any]],
        selected_action: Optional[Dict[str, Any]],
        planner_policy_output: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Append a non-authoritative candidate without touching formal memory."""

        status: Dict[str, Any] = {
            "mode": "shadow",
            "authoritative": False,
            "status": "not_recorded",
            "reason_code": "uninitialized",
            "formal_memory_written": False,
            "planner_ranking_changed": False,
        }
        if task.workspace_path is None:
            status["reason_code"] = "task_workspace_missing"
            return status
        try:
            paths = ArtifactPaths.for_task(
                task.workspace_path,
                workspace_root=self._workspace_root_for_task(task.workspace_path),
            )
            parent_evidence = self._load_candidate_parent_evidence(task, parent_node)
            record = build_candidate_experience(
                task_id=task.id,
                task_name=task.name,
                iteration=iteration,
                child_architecture=architecture,
                child_node=child_node,
                parent_node=parent_node,
                evidence=evidence,
                experiment_output=exp_result,
                selected_action=selected_action,
                planner_policy_output=planner_policy_output,
                parent_evidence=parent_evidence,
                basin_regime_profile=self._build_basin_regime_profile(task),
                task_data_contract=self._candidate_task_data_contract(task),
            )
            ledger_path = paths.candidate_experiences_path()
            appended = append_candidate_experience(ledger_path, record)
            admission = record.get("admission") or {}
            status.update(
                {
                    "status": "recorded" if appended else "already_recorded",
                    "reason_code": (
                        "candidate_experience_appended"
                        if appended
                        else "candidate_experience_deduplicated"
                    ),
                    "candidate_experience_id": record.get("candidate_experience_id"),
                    "candidate_status": admission.get("status"),
                    "precheck_status": admission.get("precheck_status"),
                    "ledger_path": str(ledger_path),
                }
            )
        except Exception as exc:
            status.update(
                {
                    "status": "write_failed",
                    "reason_code": "candidate_experience_shadow_write_failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
        return status

    @staticmethod
    def _candidate_task_data_contract(task: Task) -> Dict[str, Any]:
        data = task.config.data_config
        return {
            "dataset": data.dataset,
            "basin_file": str(data.basin_file) if data.basin_file else None,
            "train_start_date": data.train_start_date,
            "train_end_date": data.train_end_date,
            "validation_start_date": data.validation_start_date,
            "validation_end_date": data.validation_end_date,
            "test_start_date": data.test_start_date,
            "test_end_date": data.test_end_date,
            "dynamic_inputs": list(data.dynamic_inputs or []),
            "static_attributes": list(data.static_attributes or []),
            "time_scale": task.config.time_scale,
        }

    @staticmethod
    def _load_candidate_parent_evidence(
        task: Task,
        parent_node: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if task.workspace_path is None or not isinstance(parent_node, dict):
            return {}
        reference = str(parent_node.get("evidence_path") or "").strip()
        if not reference:
            return {}
        workspace = Path(task.workspace_path).resolve()
        candidate = Path(reference)
        if not candidate.is_absolute():
            candidate = workspace / candidate
        try:
            resolved = candidate.resolve()
            resolved.relative_to(workspace)
        except (OSError, ValueError):
            return {}
        if not resolved.is_file():
            return {}
        try:
            payload = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            return {}
        return dict(payload) if isinstance(payload, dict) else {}

    def _update_value_guided_live_entry(
        self,
        *,
        iteration: int,
        evidence: Dict[str, Any],
        value_output: Dict[str, Any],
        priority_decision: Optional[Dict[str, Any]],
        search_node_id: Optional[str],
        search_action_type: Optional[str],
        selected_arm_id: Optional[str],
    ) -> None:
        """Expose value-guided budget/search decisions in live and final summaries."""
        if self._workflow_state is None:
            return
        failure = evidence.get("failure") or {}
        self._workflow_state.update_iteration_result(
            iteration,
            run_level=evidence.get("run_level"),
            budget_stage=evidence.get("budget_stage") or evidence.get("run_level"),
            evidence_role=evidence.get("evidence_role"),
            path_value=value_output.get("path_value"),
            value_confidence=value_output.get("value_confidence"),
            value_decision=value_output.get("decision"),
            value_reason=value_output.get("main_reason"),
            workflow_phase=self._value_guided_workflow_phase(
                evidence=evidence,
                priority_decision=priority_decision,
                search_action_type=search_action_type,
            ),
            continue_gain=(priority_decision or {}).get("continue_gain"),
            redesign_gain=(priority_decision or {}).get("redesign_gain"),
            gain_route=(priority_decision or {}).get("gain_route"),
            search_node=search_node_id,
            search_action=search_action_type,
            bandit_selected_arm=selected_arm_id,
            failure_category=failure.get("failure_category") if isinstance(failure, dict) else None,
        )

    def _value_guided_workflow_phase(
        self,
        *,
        evidence: Dict[str, Any],
        priority_decision: Optional[Dict[str, Any]],
        search_action_type: Optional[str],
    ) -> str:
        run_level = str(evidence.get("run_level") or "").strip()
        if run_level == "static_check":
            return "static_check"
        if run_level == "full_run":
            return "full_run"
        if run_level == "proxy_run" and str(search_action_type or "") == "diagnostic_only":
            return "proxy_sweep"
        route = str((priority_decision or {}).get("gain_route") or "")
        if route == "planner":
            return "search_tree_redesign_selection"
        if route == "experimenter":
            return "progressive_budget_or_tuning"
        return run_level or "value_guided_search"

    def _build_value_guided_state(
        self,
        *,
        task: Task,
        architecture: Dict[str, Any],
        evidence: Dict[str, Any],
        path_info: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        return ModelPathState(
            state_id=evidence.get("state_id"),
            task_id=task.id,
            path_id=evidence.get("path_id"),
            iteration=int(evidence.get("iteration") or 1),
            task_profile=self._build_task_profile(task),
            data_conditions=self._build_data_conditions(task),
            architecture=self._build_value_architecture_signature(architecture),
            latest_metrics=self._numeric_metrics(evidence.get("metric_snapshot") or {}),
            curve_features=evidence.get("curve_features") or {},
            physics_diagnostics=evidence.get("physics_diagnostics") or {},
            path_history=self._build_value_guided_path_history(path_info, evidence),
        ).model_dump()

    def _numeric_metrics(self, metrics: Dict[str, Any]) -> Dict[str, float]:
        numeric: Dict[str, float] = {}
        for key, value in (metrics or {}).items():
            parsed = self._optional_float(value)
            if parsed is not None:
                numeric[str(key)] = parsed
        return numeric

    def _build_value_guided_path_history(
        self,
        path_info: Optional[Dict[str, Any]],
        evidence: Dict[str, Any],
    ) -> Dict[str, Any]:
        recorded = self._record_path_trial_evidence(path_info, evidence)
        return {
            "path_id": evidence.get("path_id") or (path_info or {}).get("path_id"),
            "parent_path_id": (path_info or {}).get("parent_path_id"),
            "num_trials": max(1, int((path_info or {}).get("num_trials") or 0)),
            "num_failed_trials": recorded["num_failed_trials"],
            "tried_actions": recorded["tried_actions"],
            "decision_type": (path_info or {}).get("decision_type"),
            "path_type": (path_info or {}).get("path_type"),
        }

    def _record_path_trial_evidence(
        self,
        path_info: Optional[Dict[str, Any]],
        evidence: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Accumulate path-local action and failure history once per evidence artifact."""
        current = path_info if isinstance(path_info, dict) else {}
        action_id = str(evidence.get("action_id") or "").strip()
        evidence_key = f"{int(evidence.get('iteration') or 0)}:{action_id}"
        if current.get("last_recorded_evidence_key") != evidence_key:
            tried_actions = list(current.get("tried_actions") or [])
            if action_id:
                tried_actions.append(action_id)
            current["tried_actions"] = tried_actions
            current["num_failed_trials"] = int(current.get("num_failed_trials") or 0) + (
                1 if evidence.get("failure") else 0
            )
            current["last_recorded_evidence_key"] = evidence_key
        return {
            "num_failed_trials": int(current.get("num_failed_trials") or 0),
            "tried_actions": list(current.get("tried_actions") or []),
        }

    def _mark_path_trial_started(
        self,
        path_info: Optional[Dict[str, Any]],
        *,
        iteration: int,
    ) -> Dict[str, Any]:
        """Count one experiment attempt per path without double counting resume."""
        updated = dict(path_info or {})
        if int(updated.get("last_trial_iteration") or 0) == int(iteration):
            return updated
        updated["num_trials"] = int(updated.get("num_trials") or 0) + 1
        updated["last_trial_iteration"] = int(iteration)
        return updated

    def _selected_search_node_id(
        self,
        path_info: Optional[Dict[str, Any]],
        iteration: int,
        planner_policy_output: Optional[Dict[str, Any]],
    ) -> str:
        path_id = (path_info or {}).get("path_id") or f"path_{iteration:03d}"
        action_id = (planner_policy_output or {}).get("selected_default_action") or "a1"
        return f"{path_id}_iter_{iteration:03d}_{action_id}"

    def _resolve_evaluated_search_node_id(
        self,
        manager: SearchTreeManager,
        *,
        task: Task,
        path_info: Optional[Dict[str, Any]],
        iteration: int,
        planner_policy_output: Optional[Dict[str, Any]],
    ) -> str:
        """Reuse an existing path node when fine-tuning proceeds without a Planner expansion."""
        selected_node_id = self._selected_search_node_id(path_info, iteration, planner_policy_output)
        nodes = manager.tree.get("nodes") or {}
        if selected_node_id in nodes:
            return selected_node_id

        path_id = (path_info or {}).get("path_id") or f"path_{iteration:03d}"
        action_id = (planner_policy_output or {}).get("selected_default_action") or "a1"
        matching_nodes = [
            node
            for node in nodes.values()
            if node.get("path_id") == path_id
            and (node.get("action_from_parent") or {}).get("action_id") == action_id
        ]
        if not matching_nodes:
            # The action that led to the just-finished run is stored before the
            # Experimenter call.  Use it only when it belongs to the current
            # path; stale latest ids from a previous path must not receive the
            # new evaluation.
            latest_node_id = (task.config.constraints or {}).get("latest_search_node_id")
            latest_node = nodes.get(latest_node_id)
            if isinstance(latest_node, dict) and latest_node.get("path_id") == path_id:
                return str(latest_node_id)
            return selected_node_id
        return max(matching_nodes, key=lambda node: int(node.get("iteration") or 0))["node_id"]

    def _current_value_guided_action(
        self,
        task: Task,
        planner_policy_output: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        selected_action = (task.config.constraints or {}).get("value_guided_selected_action")
        if isinstance(selected_action, dict) and selected_action.get("action_type"):
            return dict(selected_action)
        if planner_policy_output:
            selected = planner_policy_output.get("selected_default_action")
            for action in planner_policy_output.get("candidate_actions") or []:
                if action.get("action_id") == selected:
                    return dict(action)
        return {"action_id": "a1", "action_type": "fine_tune", "description": "current workflow iteration"}

    def _build_memory_evidence_from_experiment_output(
        self,
        *,
        task: Task,
        iteration: int,
        architecture: Dict[str, Any],
        exp_result: Dict[str, Any],
        path_info: Optional[Dict[str, Any]],
        planner_policy_output: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        path_id = (path_info or {}).get("path_id") or f"path_{iteration:03d}"
        selected_action = self._current_value_guided_action(task, planner_policy_output)
        return build_evidence_package(
            task_id=task.id,
            path_id=path_id,
            iteration=iteration,
            action_id=selected_action.get("action_id") or "a1",
            run_level=self._infer_run_level(exp_result),
            experiment_output=exp_result,
            state_id=self._build_value_guided_state_id(task, path_info, iteration),
        )

    def _record_value_guided_priority_selection(
        self,
        task: Task,
        manager: SearchTreeManager,
        *,
        value_output: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Persist the formula-selected next action as Navigator's routing source."""
        constraints = task.config.constraints or {}
        if constraints.get("value_guided_stop_requested") or manager.tree.get("status") == "stopped":
            constraints.pop("value_guided_priority_decision", None)
            task.config.constraints = constraints
            return None
        self._align_active_search_priors_with_value_decision(manager, value_output or {})
        selected_node = manager.select_next_active_node()
        if (
            not isinstance(selected_node, dict)
            or (
                selected_node.get("node_id") == manager.tree.get("root_id")
                and not selected_node.get("pending_training_actions")
            )
        ):
            constraints.pop("value_guided_priority_decision", None)
            task.config.constraints = constraints
            return None

        gain_decision = self._navigator_gain_decision(
            value_output=value_output or {},
            selected_node=selected_node,
        )
        if not value_output:
            action_hint = self._best_pending_training_action(selected_node) or selected_node.get("action_from_parent") or {}
            inferred_route = self._gain_route_for_action(action_hint)
            if inferred_route:
                gain_decision = {
                    **gain_decision,
                    "gain_route": inferred_route,
                    "gain_reason": "selected_action_route_without_value_output",
                }
        if not manager.root_proxy_sweep_completed():
            action = (
                self._best_pending_training_action(selected_node)
                or dict(selected_node.get("action_from_parent") or {})
            )
            gain_decision = {
                **gain_decision,
                "gain_route": "experimenter",
                "gain_reason": "root_proxy_sweep_barrier",
            }
        else:
            fallback_node = selected_node
            if str(gain_decision.get("gain_route") or "").strip().lower() == "planner":
                fallback_node = self._latest_evidence_search_node(task, manager) or selected_node
            selected_pair = self._select_route_compatible_search_candidate(
                manager,
                gain_route=str(gain_decision.get("gain_route") or ""),
                value_output=value_output or {},
                fallback_node=fallback_node,
            )
            if selected_pair is None:
                constraints.pop("value_guided_priority_decision", None)
                task.config.constraints = constraints
                return None
            selected_node, action = selected_pair
        if not isinstance(action, dict) or not action:
            constraints.pop("value_guided_priority_decision", None)
            task.config.constraints = constraints
            return None

        node_id = selected_node.get("node_id")
        decision_iteration = int((value_output or {}).get("iteration") or selected_node.get("iteration") or 0)
        priority_decision = {
            "iteration": decision_iteration,
            "selected_node_id": node_id,
            "selected_action_id": action.get("action_id"),
            "selected_action_type": action.get("action_type"),
            "search_priority": selected_node.get("search_priority"),
            "value_score": selected_node.get("value_score"),
            "policy_prior": selected_node.get("policy_prior"),
            "path_trials": int(selected_node.get("visit_count") or 0),
            "total_trials": manager._total_visit_count(),
            "formula": "0.8*value_score + 0.2*policy_prior + exploration_bonus",
            **gain_decision,
        }
        if decision_iteration > 0:
            decision_path = self._write_json_artifact(
                task,
                f"value_guided_priority_decision_iter_{decision_iteration:03d}.json",
                priority_decision,
            )
            if decision_path:
                priority_decision["artifact_path"] = str(decision_path)
        manager.tree["active_node_id"] = node_id
        constraints["latest_search_node_id"] = node_id
        constraints["value_guided_selected_path_id"] = selected_node.get("path_id")
        constraints["value_guided_selected_action"] = action
        constraints["value_guided_priority_decision"] = priority_decision
        if str(gain_decision.get("gain_route") or "").strip().lower() == "experimenter":
            action_type = str(action.get("action_type") or "").strip().lower()
            if action_type in TRAINING_ACTIONS:
                constraints["experiment_budget"] = self._experiment_budget_from_search_action(action, task=task)
        constraints.pop("value_guided_planner_route_requested", None)
        task.config.constraints = constraints
        manager.save()
        self._refresh_workflow_search_tree_snapshot(manager)
        return priority_decision

    def _latest_evidence_search_node(
        self,
        task: Task,
        manager: SearchTreeManager,
    ) -> Optional[Dict[str, Any]]:
        node_id = str((task.config.constraints or {}).get("latest_search_node_id") or "").strip()
        if not node_id:
            return None
        node = (manager.tree.get("nodes") or {}).get(node_id)
        if not isinstance(node, dict):
            return None
        if str(node.get("status") or "") in {"hard_pruned", "pruned", "stopped", "terminal", "failed"}:
            return None
        return node

    def _gain_route_for_action(self, action: Dict[str, Any]) -> str:
        action_type = str((action or {}).get("action_type") or "").strip().lower()
        if action_type in TRAINING_ACTIONS:
            return "experimenter"
        if action_type in STRUCTURE_ACTIONS:
            return "planner"
        if action_type in TERMINAL_ACTIONS:
            return "terminal"
        return ""

    def _select_route_compatible_search_candidate(
        self,
        manager: SearchTreeManager,
        *,
        gain_route: str,
        value_output: Dict[str, Any],
        fallback_node: Dict[str, Any],
    ) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """Choose the highest-priority search candidate that matches Navigator's gain route."""
        route = str(gain_route or "").strip().lower()
        candidates: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        if route == "experimenter":
            root_node = (manager.tree.get("nodes") or {}).get(manager.tree.get("root_id"))
            if isinstance(root_node, dict):
                root_action = self._route_action_for_node(root_node, route, value_output=value_output)
                if root_action:
                    candidates.append((root_node, root_action))
        for node in manager._active_non_root_nodes():
            action = self._route_action_for_node(node, route, value_output=value_output)
            if action:
                candidates.append((node, action))
        if candidates:
            return max(candidates, key=lambda item: float(item[0].get("search_priority") or 0.0))

        if route == "planner" and fallback_node.get("node_type") == "architecture_hypothesis":
            return fallback_node, self._planner_fallback_action(value_output or {}, fallback_node)
        fallback_action = self._route_action_for_node(fallback_node, route, value_output=value_output)
        if fallback_action:
            return fallback_node, fallback_action
        return None

    def _route_action_for_node(
        self,
        node: Dict[str, Any],
        gain_route: str,
        *,
        value_output: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return an action that is compatible with the requested route for this node."""
        route = str(gain_route or "").strip().lower()
        action = node.get("action_from_parent") if isinstance(node.get("action_from_parent"), dict) else {}
        action = annotate_candidate_action(dict(action or {})) if action else {}
        action_type = str(action.get("action_type") or "").strip().lower()
        if route == "experimenter":
            pending = self._best_pending_training_action(node)
            if pending:
                return pending
            status = str(node.get("status") or "").strip().lower()
            if node.get("node_type") == "architecture_hypothesis":
                if status in {"full_evaluated", "fine_tuned"}:
                    return self._full_run_finetune_action(node)
                if status in {
                    "proxy_evaluated",
                    "history_evaluated",
                    "proxy_equivalent",
                    "extended_proxy_evaluated",
                }:
                    return self._full_run_promotion_action(node)
            if action_type in TRAINING_ACTIONS:
                return action
            return None
        if route == "planner":
            if action_type in STRUCTURE_ACTIONS:
                return action
            return None
        if route in {"terminal", "stop", "prune"}:
            return action if action_type in TERMINAL_ACTIONS else None
        if action_type in TRAINING_ACTIONS | STRUCTURE_ACTIONS | TERMINAL_ACTIONS:
            return action
        return self._best_pending_training_action(node)

    def _best_pending_training_action(self, node: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        pending = [
            annotate_candidate_action(dict(action))
            for action in list(node.get("pending_training_actions") or [])
            if isinstance(action, dict)
        ]
        if not pending:
            return None
        obligations = [action for action in pending if action.get("promotion_obligation")]
        if obligations:
            pending = obligations
        return max(
            pending,
            key=lambda action: (
                float(action.get("search_priority") or 0.0),
                float(action.get("policy_prior") or 0.0),
            ),
        )

    def _queue_value_guided_promotion(
        self,
        *,
        task: Task,
        manager: SearchTreeManager,
        node_id: str,
        evidence: Dict[str, Any],
        exp_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Persist the next budget stage on the node that earned promotion."""

        protocol = experiment_protocol_from_constraints(task.config.constraints)
        if protocol.enabled and protocol.budget_mode == "full_run":
            return annotate_candidate_action(
                {
                    "action_id": "full_run_no_promotion",
                    "action_type": "adjust_training_budget",
                    "target_component": "experiment_budget",
                    "description": "promotion skipped because the ablation uses full-run budgets",
                    "policy_prior": 0.0,
                    "constraints": {
                        "level": "full_run",
                        "budget_stage": "full_run",
                        "promotion_skipped": True,
                    },
                }
            )

        current_stage = str(
            evidence.get("budget_stage")
            or exp_result.get("budget_stage")
            or EXTENDED_PROXY_STAGE
        )
        target_epochs = int(evidence.get("target_full_epochs") or exp_result.get("target_full_epochs") or 30)
        next_budget = self._apply_sealed_evaluation_budget(
            task,
            next_progressive_budget(
                current_stage,
                target_full_epochs=target_epochs,
                budget_ladder=self._adaptive_budget_ladder(task),
            ),
        )
        run_dir = str(exp_result.get("run_dir") or "").strip()
        if run_dir and next_budget.get("budget_stage") in {EXTENDED_PROXY_STAGE, "full_run"}:
            next_budget["resume_run_dir"] = run_dir
            next_budget["stage_promotion_continuation"] = True
        next_stage = str(next_budget.get("budget_stage") or next_budget.get("level") or "next")
        action = annotate_candidate_action(
            {
                "action_id": f"promote_{next_stage}",
                "action_type": "adjust_training_budget",
                "target_component": "experiment_budget",
                "description": f"continue the evaluated node at {next_stage}",
                "policy_prior": 1.0,
                "tree_effect": "update_current_node",
                "promotion_obligation": True,
                "constraints": next_budget,
            }
        )
        manager.queue_training_action(node_id, action)
        return action

    def _full_run_promotion_action(self, node: Dict[str, Any]) -> Dict[str, Any]:
        constraints = {"level": "full_run", "budget_stage": "full_run"}
        resume_run_dir = self._resume_run_dir_from_node(node)
        if resume_run_dir:
            constraints["resume_run_dir"] = resume_run_dir
            constraints["stage_promotion_continuation"] = True
        return annotate_candidate_action(
            {
                "action_id": "promote_full_run",
                "action_type": "adjust_training_budget",
                "target_component": "experiment_budget",
                "description": "promote the current proxy-evaluated architecture to full budget",
                "policy_prior": node.get("policy_prior") or 0.5,
                "constraints": constraints,
            }
        )

    def _full_run_finetune_action(self, node: Dict[str, Any]) -> Dict[str, Any]:
        constraints = {"level": "full_run", "budget_stage": "full_run"}
        resume_run_dir = self._resume_run_dir_from_node(node)
        if resume_run_dir:
            constraints["resume_run_dir"] = resume_run_dir
            # This is a full-run -> full-run continuation. It must resume
            # the checkpoint while still allowing evaluator-driven updates;
            # proxy-to-full promotions use stage_promotion_continuation.
            constraints["full_run_finetune_continuation"] = True
        return annotate_candidate_action(
            {
                "action_id": "continue_full_run",
                "action_type": "adjust_training_budget",
                "target_component": "experiment_budget",
                "description": "continue fine-tuning from the current full-run checkpoint",
                "policy_prior": node.get("policy_prior") or 0.5,
                "constraints": constraints,
            }
        )

    def _resume_run_dir_from_node(self, node: Dict[str, Any]) -> str:
        for key in ("full_run_dir", "latest_run_dir", "extended_proxy_run_dir", "proxy_run_dir"):
            value = str((node or {}).get(key) or "").strip()
            if value:
                return value
        return ""

    def _planner_fallback_action(self, value_output: Dict[str, Any], node: Dict[str, Any]) -> Dict[str, Any]:
        decision = str((value_output or {}).get("decision") or "").strip().lower()
        action_type = decision if decision in STRUCTURE_ACTIONS else "local_redesign"
        target_component = "physics_module" if action_type == "add_physics_constraint" else "architecture"
        return annotate_candidate_action(
            {
                "action_id": f"evaluator_{action_type}",
                "action_type": action_type,
                "target_component": target_component,
                "description": "redesign the current architecture from Evaluator value feedback",
                "policy_prior": node.get("policy_prior") or 0.5,
                "constraints": {
                    "evaluator_signals": dict((value_output or {}).get("navigator_gain_signals") or {}),
                    "diagnosis": dict((value_output or {}).get("diagnosis") or {}),
                },
            }
        )

    def _align_active_search_priors_with_value_decision(
        self,
        manager: SearchTreeManager,
        value_output: Dict[str, Any],
    ) -> None:
        """Refresh policy priors with the latest Evaluator value decision before selection."""
        decision = str((value_output or {}).get("decision") or "").strip()
        if not decision:
            return
        for node in (manager.tree.get("nodes") or {}).values():
            if node.get("status") not in {"created", "active"}:
                continue
            action = node.get("action_from_parent") if isinstance(node.get("action_from_parent"), dict) else {}
            action_type = str(action.get("action_type") or "").strip()
            if not action_type:
                continue
            if self._value_decision_matches_search_action(decision, action_type):
                node["policy_prior"] = max(float(node.get("policy_prior") or 0.0), 0.9)
                node["policy_prior_update_reason"] = f"value_decision_match:{decision}"
            elif decision in {"redesign", "local_redesign", "global_redesign", "add_physics_constraint"}:
                node["policy_prior"] = min(float(node.get("policy_prior") or 0.0), 0.45)
                node["policy_prior_update_reason"] = f"value_decision_mismatch:{decision}"

    def _navigator_gain_decision(
        self,
        *,
        value_output: Dict[str, Any],
        selected_node: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        signals = self._navigator_gain_signals(
            value_output=value_output,
            selected_node=selected_node,
        )
        continue_gain = round(
            0.40 * signals["future_potential"]
            + 0.25 * signals["curve_potential"]
            + 0.20 * signals["tuning_potential"]
            + 0.15 * signals["physical_feasibility"]
            - 0.10 * signals["cost_penalty"],
            6,
        )
        redesign_gain = round(
            0.35 * signals["structural_bottleneck"]
            + 0.30 * signals["node_promise"]
            + 0.20 * signals["physics_redesign_need"]
            + 0.15 * signals["diversity_gain"]
            - 0.10 * signals["depth_penalty"],
            6,
        )
        margin = 0.08
        attribution_gate = self._failure_attribution_gain_gate(value_output)
        if attribution_gate.get("active"):
            route = "planner"
            reason = str(attribution_gate.get("reason") or "locked_failure_attribution_requires_redesign")
        elif (value_output.get("completed_decision_arbitration") or {}).get("applied"):
            route = value_output["completed_decision_arbitration"]["route"]
            reason = "existing_evaluator_full_stage_advice"
        elif continue_gain >= redesign_gain + margin:
            route = "experimenter"
            reason = "continue_gain_exceeds_redesign_gain"
        elif redesign_gain >= continue_gain + margin:
            route = "planner"
            reason = "redesign_gain_exceeds_continue_gain"
        else:
            route, reason = self._navigator_gain_tie_breaker(value_output, signals)
        return {
            "continue_gain": continue_gain,
            "redesign_gain": redesign_gain,
            "gain_route": route,
            "gain_margin": margin,
            "gain_reason": reason,
            "gain_signals": signals,
            "failure_attribution_gate": attribution_gate if attribution_gate.get("applicable") else None,
            "gain_formula": {
                "continue_gain": (
                    "0.40*future_potential + 0.25*curve_potential + "
                    "0.20*tuning_potential + 0.15*physical_feasibility - 0.10*cost_penalty"
                ),
                "redesign_gain": (
                    "0.35*structural_bottleneck + 0.30*node_promise + "
                    "0.20*physics_redesign_need + 0.15*diversity_gain - 0.10*depth_penalty"
                ),
            },
        }

    def _navigator_gain_signals(
        self,
        *,
        value_output: Dict[str, Any],
        selected_node: Optional[Dict[str, Any]],
    ) -> Dict[str, float]:
        explicit = (
            value_output.get("navigator_gain_signals")
            if isinstance(value_output.get("navigator_gain_signals"), dict)
            else {}
        )
        diagnosis = value_output.get("diagnosis") if isinstance(value_output.get("diagnosis"), dict) else {}
        future = value_output.get("future_performance") if isinstance(value_output.get("future_performance"), dict) else {}
        decision = str(value_output.get("decision") or "").strip()
        path_value = self._clamp01(value_output.get("path_value", 0.5))
        curve_status = str(diagnosis.get("curve_status") or "").strip().lower()
        physics_status = str(diagnosis.get("physics_status") or "").strip().lower()
        risk = str(diagnosis.get("risk") or "").strip().lower()
        attribution_gate = self._failure_attribution_gain_gate(value_output)

        future_potential = self._clamp01(future.get("predicted_full_nse", path_value))
        curve_potential = self._score_curve_status_for_gain(curve_status)
        physical_feasibility = self._score_physical_feasibility_for_gain(physics_status, risk)
        tuning_potential = 0.8 if decision in {"continue_fine_tune", "request_diagnostic"} else 0.25
        if curve_potential >= 0.75 and decision not in {"local_redesign", "global_redesign", "add_physics_constraint"}:
            tuning_potential = max(tuning_potential, 0.7)
        structural_bottleneck = 0.8 if decision in {"local_redesign", "global_redesign", "add_physics_constraint"} else 0.2
        if curve_status in {"plateau", "degrading", "overfitting"}:
            structural_bottleneck = max(structural_bottleneck, 0.65)
        physics_redesign_need = 0.9 if physics_status == "weak" or risk == "physical_inconsistency" else 0.2
        action = (selected_node or {}).get("action_from_parent") if isinstance((selected_node or {}).get("action_from_parent"), dict) else {}
        action_type = str(action.get("action_type") or "").strip().lower()
        diversity_gain = 0.6 if action_type in STRUCTURE_ACTIONS else 0.4
        if attribution_gate.get("active"):
            tuning_potential = min(tuning_potential, 0.15)
            future_potential = min(future_potential, max(path_value, 0.55))
            structural_bottleneck = max(structural_bottleneck, 0.9)
            physics_redesign_need = max(physics_redesign_need, 0.85)
            diversity_gain = max(diversity_gain, 0.75)

        signals = {
            "future_potential": future_potential,
            "curve_potential": curve_potential,
            "tuning_potential": tuning_potential,
            "physical_feasibility": physical_feasibility,
            "cost_penalty": self._clamp01(diagnosis.get("runtime_cost_score", 0.0)),
            "structural_bottleneck": structural_bottleneck,
            "node_promise": path_value,
            "physics_redesign_need": physics_redesign_need,
            "diversity_gain": diversity_gain,
            "depth_penalty": self._search_node_depth_penalty(selected_node),
        }
        for key in list(signals):
            if key in explicit:
                signals[key] = self._clamp01(explicit.get(key))
            else:
                signals[key] = self._clamp01(signals[key])
        return signals

    def _navigator_gain_tie_breaker(
        self,
        value_output: Dict[str, Any],
        signals: Dict[str, float],
    ) -> Tuple[str, str]:
        diagnosis = value_output.get("diagnosis") if isinstance(value_output.get("diagnosis"), dict) else {}
        if str(diagnosis.get("physics_status") or "").strip().lower() == "weak":
            return "planner", "tie_breaker_physics_risk"
        if signals.get("curve_potential", 0.0) >= 0.75:
            return "experimenter", "tie_breaker_curve_still_improving"
        return "experimenter", "tie_breaker_proxy_evidence_first"

    def _failure_attribution_gain_gate(self, value_output: Dict[str, Any]) -> Dict[str, Any]:
        diagnosis = value_output.get("diagnosis") if isinstance(value_output.get("diagnosis"), dict) else {}
        attribution = diagnosis.get("failure_attribution")
        if not isinstance(attribution, dict) or not attribution:
            attribution = value_output.get("failure_attribution")
        if not isinstance(attribution, dict) or not attribution:
            return {"applicable": False, "active": False}
        existing_gate = diagnosis.get("failure_attribution_gate")
        if isinstance(existing_gate, dict) and existing_gate.get("active"):
            gate = dict(existing_gate)
            gate.setdefault("reason", "locked_failure_attribution_requires_redesign")
            return gate

        confidence = self._clamp01(attribution.get("confidence", 0.0))
        locked = bool(attribution.get("locked"))
        primary_cause = str(attribution.get("primary_cause") or "").strip().lower()
        structural_causes = {
            "physical_constraint_insufficient",
            "missing_process_representation",
            "weak_peak_flow_response",
            "weak_low_flow_response",
            "water_balance_violation",
            "data_support_gap",
        }
        if not locked or confidence < 0.75 or primary_cause not in structural_causes:
            return {
                "applicable": True,
                "active": False,
                "reason": "attribution_not_locked_structural_failure",
                "primary_cause": primary_cause,
                "confidence": confidence,
                "locked": locked,
            }
        path_context = value_output.get("path_context") if isinstance(value_output.get("path_context"), dict) else {}
        curve_status = str(
            diagnosis.get("curve_status")
            or path_context.get("training_curve_diagnosis")
            or ""
        ).strip().lower()
        tuning_exhausted = bool(
            path_context.get("fine_tune_space_exhausted")
            or path_context.get("should_stop_finetune")
            or diagnosis.get("search_budget_exhausted")
        )
        active = tuning_exhausted or curve_status in {"plateau", "degrading", "overfitting"}
        return {
            "applicable": True,
            "active": active,
            "reason": (
                "locked_failure_attribution_requires_redesign"
                if active
                else "locked_failure_attribution_without_tuning_exhaustion"
            ),
            "primary_cause": primary_cause,
            "confidence": confidence,
            "locked": locked,
            "curve_status": curve_status,
            "tuning_exhausted": tuning_exhausted,
        }

    def _search_node_depth_penalty(self, selected_node: Optional[Dict[str, Any]]) -> float:
        depth = int((selected_node or {}).get("depth") or 0)
        if depth <= 0 and selected_node and selected_node.get("parent_id"):
            depth = 1
        return self._clamp01(depth / 3.0)

    def _value_decision_matches_search_action(self, decision: str, action_type: str) -> bool:
        if decision in {"continue_fine_tune", "request_diagnostic"}:
            return action_type in {"fine_tune", "continue_fine_tune", "diagnostic_only", "adjust_training_budget"}
        if decision == "add_physics_constraint":
            return action_type == "add_physics_constraint"
        if decision in {"redesign", "local_redesign", "global_redesign"}:
            return action_type in STRUCTURE_ACTIONS
        return decision == action_type

    def _infer_run_level(self, exp_result: Dict[str, Any]) -> str:
        explicit = str(exp_result.get("run_level") or "").strip().lower()
        if explicit in {"static_check", "proxy_run", "full_run"}:
            return explicit
        stage = str(exp_result.get("budget_stage") or "").strip().lower()
        if stage in {"proxy_5", "extended_proxy_15"}:
            return "proxy_run"
        if stage in {"static_check", "full_run"}:
            return stage
        status = str(exp_result.get("experiment_status") or exp_result.get("status") or "").strip().lower()
        if status in {"skipped_duplicate", "duplicate"}:
            return "static_check"
        if exp_result.get("proxy_run"):
            return "proxy_run"
        return "full_run"

    def _load_proxy_full_calibration_records(
        self,
        task: Task,
        architecture: Dict[str, Any],
        evidence: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Return de-duplicated comparable calibration pairs."""
        signature = self._architecture_signature_text(architecture)
        legacy_signature = self._legacy_architecture_signature_text(architecture)
        signatures = [signature]
        if legacy_signature and legacy_signature not in signatures:
            signatures.append(legacy_signature)
        stage = str(evidence.get("budget_stage") or EXTENDED_PROXY_STAGE)
        calibration_scope = self._proxy_full_calibration_scope(task)
        combined = []
        seen = set()
        for memory in self._value_guided_experience_memories(task):
            matching_items = []
            for candidate_signature in signatures:
                matching_items.extend(memory.find_proxy_full_pairs(
                    candidate_signature,
                    stage,
                    calibration_scope=calibration_scope or None,
                ))
            for item in matching_items:
                key = proxy_full_pair_key(item)
                if key in seen:
                    continue
                seen.add(key)
                combined.append(item)
        return combined

    def _proxy_full_calibration_scope(self, task: Task) -> Dict[str, Any]:
        config = getattr(task, "config", None)
        data_config = getattr(config, "data_config", None)
        if config is None or data_config is None:
            return {}
        scope = {
            "dataset_profile": {
                "dataset": str(data_config.dataset or ""),
                "time_step": str(config.time_scale or ""),
            }
        }
        try:
            memory_store = getattr(self, "_memory_store", None)
            if memory_store is None:
                root = Path(getattr(task, "workspace_path", None) or ".") / "memory"
                memory_store = GlobalMemoryStore(root)
            task_signature = memory_store.build_task_condition_signature(task)
        except Exception:
            task_signature = {}
        for key in ("basin_signature", "basin_hash_algorithm"):
            value = task_signature.get(key)
            if value not in (None, "", [], {}):
                scope[key] = value
        return scope

    def _load_previous_stage_evidence(self, task: Task, evidence: Dict[str, Any]) -> Dict[str, Any]:
        if task.workspace_path is None:
            return {}
        path_id = evidence.get("path_id")
        candidates = []
        paths = ArtifactPaths.for_task(task.workspace_path, workspace_root=self._workspace_root_for_task(task.workspace_path))
        global_records_path = paths.global_meta_learner_records_path()
        for record_path in [paths.meta_learner_records_path(), global_records_path]:
            if not record_path.exists():
                continue
            for line in record_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record_path == global_records_path:
                    record_task = (
                        record.get("task") if isinstance(record, dict) else {}
                    )
                    if str((record_task or {}).get("task_id") or "") != str(
                        task.id
                    ):
                        continue
                loaded = record.get("evidence") if isinstance(record, dict) else {}
                if loaded.get("path_id") == path_id and loaded.get("budget_stage") in {"proxy_5", "extended_proxy_15"}:
                    candidates.append(loaded)
        for path in sorted(paths.debug_iterations_dir().glob("experimenter_evidence_iter_*.json")):
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if loaded.get("path_id") == path_id and loaded.get("budget_stage") in {"proxy_5", "extended_proxy_15"}:
                candidates.append(loaded)
        legacy_outputs = task.workspace_path / "agent_outputs"
        for path in sorted(legacy_outputs.glob("experimenter_evidence_iter_*.json")):
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if loaded.get("path_id") == path_id and loaded.get("budget_stage") in {"proxy_5", "extended_proxy_15"}:
                candidates.append(loaded)
        return candidates[-1] if candidates else {}

    def _apply_value_guided_budget_route(
        self,
        task: Task,
        *,
        eval_result: Dict[str, Any],
        exp_result: Dict[str, Any],
    ) -> None:
        """Feed value-guided budget advice back into the next Experimenter call."""
        value_output = (eval_result or {}).get("value_guided_output") or {}
        decision = str(value_output.get("decision") or "").strip()
        budget_level = str(value_output.get("budget_level") or "").strip()
        run_level = self._infer_run_level(exp_result or {})
        constraints = task.config.constraints or {}
        current_budget = dict(constraints.get("experiment_budget") or {})
        protocol = experiment_protocol_from_constraints(constraints)
        if protocol.enabled and protocol.budget_mode == "full_run":
            constraints["experiment_budget"] = self._experiment_budget_from_search_action(
                {
                    "target_component": "experiment_budget",
                    "constraints": {
                        **current_budget,
                        "level": "full_run",
                        "budget_stage": "full_run",
                    },
                },
                task=task,
            )
            task.config.constraints = constraints
            return
        priority_decision = constraints.get("value_guided_priority_decision")

        # Detect whether the NEXT selected node is different from the
        # JUST-COMPLETED experiment's architecture path. If nodes differ,
        # the previous node's promotion budget and resume_run_dir must NOT
        # leak to the new node.
        node_switched = False
        evidence_path_id = str(exp_result.get("path_id") or "")
        selected_path_id_from_priority = str(
            (priority_decision or {}).get("selected_node_id") or ""
        )
        if not evidence_path_id:
            # Fallback: read path_id from the constraints that were set
            # when this experiment was dispatched.
            evidence_path_id = str(constraints.get("latest_path_id") or "")
        if evidence_path_id and priority_decision:
            # selected_node_id looks like "path_<path_id>_hypothesis";
            # extract the path_id portion for comparison.
            pd_path = str(priority_decision.get("selected_node_id") or "")
            pd_selected_path = str(constraints.get("value_guided_selected_path_id") or "")
            # Compare evidence path_id against both the priority's
            # selected_node_id substring and explicit selected_path_id.
            evidence_matches_selected = (
                evidence_path_id in pd_path
                or (pd_selected_path and evidence_path_id == pd_selected_path)
            )
            if not evidence_matches_selected:
                node_switched = True

        if node_switched:
            # Nodes have switched. The just-completed experiment belonged
            # to a different architecture path than the next selected node.
            # Clear any promotion budget leaked from the previous node and
            # fall through to set the correct budget for the new node.
            current_budget.pop("resume_run_dir", None)
            current_budget.pop("budget_stage", None)
            current_budget.pop("level", None)
            current_budget.pop("max_epochs", None)
            current_budget.pop("target_full_epochs", None)
            constraints["experiment_budget"] = current_budget if current_budget else {}
            # For a new node, use its action_from_parent budget
            # (extended_proxy_15),
            # NOT the previous node's promotion.
            selected_action = constraints.get("value_guided_selected_action") or {}
            if isinstance(selected_action, dict) and selected_action.get("action_type"):
                constraints["experiment_budget"] = self._experiment_budget_from_search_action(
                    selected_action, task=task
                )
            task.config.constraints = constraints
            return

        current_budget.pop("resume_run_dir", None)
        if current_budget:
            constraints["experiment_budget"] = current_budget

        if decision == "request_diagnostic":
            constraints["experiment_budget"] = self._apply_sealed_evaluation_budget(
                task,
                next_progressive_budget(
                    str((constraints.get("experiment_budget") or {}).get("budget_stage") or "static_check"),
                    target_full_epochs=int(exp_result.get("target_full_epochs") or 30),
                    budget_ladder=self._adaptive_budget_ladder(task),
                ),
            )
        elif (
            decision in {"continue_fine_tune", "promote_budget"}
            and budget_level in {"proxy_or_full", "full_run", "promote_to_full"}
            and run_level == "proxy_run"
        ):
            # "promote_to_full" skips extended_proxy_15 and goes directly to full_run.
            # Only apply when the next selected node is the SAME as the experiment's node.
            skip_extended = budget_level == "promote_to_full"
            target_epochs = int(exp_result.get("target_full_epochs") or 30)
            current_stage = str(exp_result.get("budget_stage") or EXTENDED_PROXY_STAGE)
            if skip_extended and current_stage == "proxy_5":
                # Jump directly to full_run, resuming from proxy checkpoint.
                ladder = self._adaptive_budget_ladder(task)
                full_budget = self._apply_sealed_evaluation_budget(
                    task, dict(ladder.get("full_run") or {})
                )
                full_budget["budget_stage"] = "full_run"
                full_budget["level"] = "full_run"
                if exp_result.get("run_dir"):
                    full_budget["resume_run_dir"] = exp_result["run_dir"]
                constraints["experiment_budget"] = full_budget
            else:
                next_budget = self._apply_sealed_evaluation_budget(
                    task,
                    next_progressive_budget(
                        current_stage,
                        target_full_epochs=target_epochs,
                        budget_ladder=self._adaptive_budget_ladder(task),
                    ),
                )
                if exp_result.get("run_dir") and next_budget.get("budget_stage") in {"extended_proxy_15", "full_run"}:
                    next_budget["resume_run_dir"] = exp_result["run_dir"]
                constraints["experiment_budget"] = next_budget

        task.config.constraints = constraints

    def _value_guided_budget_promotion_pending(self, task: Task) -> bool:
        budget = (task.config.constraints or {}).get("experiment_budget")
        if not isinstance(budget, dict):
            return False
        level = str(budget.get("level") or "").strip().lower()
        stage = str(budget.get("budget_stage") or "").strip().lower()
        if budget.get("resume_run_dir"):
            return True
        if level == "full_run" or stage == "full_run":
            return True
        return level == "proxy_run" and stage == "extended_proxy_15"

    def _value_guided_root_proxy_sweep_pending(self, task: Task) -> bool:
        manager = self._get_search_tree_manager(task)
        if manager is None:
            return False
        return not manager.root_proxy_sweep_completed()

    @staticmethod
    def _budget_promotion_can_override_transition(
        transition: Any,
        *,
        planner_route_requested: bool = False,
    ) -> bool:
        if planner_route_requested:
            return False
        return (
            str(getattr(transition, "next_action", "") or "")
            == WorkflowTransitionPolicy.CONTINUE_TO_EXPERIMENTER
            and str(getattr(transition, "effective_decision", "") or "")
            in {"promote_budget", "fine_tune", "continue_fine_tune", "request_diagnostic"}
        )

    def _hard_prune_static_failed_root_child(
        self,
        *,
        task: Task,
        failed_result: Dict[str, Any],
        failure_message: str,
    ) -> Optional[Dict[str, Any]]:
        """Hard-prune a root architecture hypothesis when static validation rejects it."""
        manager = self._get_search_tree_manager(task)
        if manager is None:
            return None
        constraints = task.config.constraints or {}
        node_id = constraints.get("latest_search_node_id") or manager.tree.get("active_node_id")
        node = (manager.tree.get("nodes") or {}).get(node_id)
        if not isinstance(node, dict):
            return None
        if node.get("node_type") != "architecture_hypothesis" or node.get("parent_id") != manager.tree.get("root_id"):
            return None
        if not self._is_static_validation_failure(failed_result, failure_message):
            return None

        prune_reason = str(
            failure_message
            or failed_result.get("error")
            or failed_result.get("failure_type")
            or "static_check_failed"
        )
        manager.mark_node_hard_pruned(str(node_id), prune_reason=prune_reason)
        next_node = manager.select_next_active_node()
        if isinstance(next_node, dict):
            manager.tree["active_node_id"] = next_node.get("node_id")
            constraints["latest_search_node_id"] = next_node.get("node_id")
            next_action = next_node.get("action_from_parent") if isinstance(next_node.get("action_from_parent"), dict) else {}
            if next_action:
                constraints["value_guided_selected_action"] = dict(next_action)
                constraints["experiment_budget"] = self._experiment_budget_from_search_action(next_action, task=task)
            constraints["value_guided_selected_path_id"] = next_node.get("path_id")
        else:
            constraints.pop("latest_search_node_id", None)
            constraints.pop("value_guided_selected_action", None)
        constraints.pop("value_guided_priority_decision", None)
        constraints.pop("value_guided_planner_route_requested", None)
        task.config.constraints = constraints
        manager.save()
        self._refresh_workflow_search_tree_snapshot(manager)
        return next_node if isinstance(next_node, dict) else None

    def _hard_prune_failed_search_node_for_replan(
        self,
        *,
        task: Task,
        failure_message: str,
    ) -> Optional[Dict[str, Any]]:
        """Remove a failed architecture from routing before Planner redesign."""
        manager = self._get_search_tree_manager(task)
        if manager is None:
            return None
        constraints = task.config.constraints or {}
        node_id = constraints.get("latest_search_node_id") or manager.tree.get("active_node_id")
        node = (manager.tree.get("nodes") or {}).get(node_id)
        if not isinstance(node, dict) or node.get("node_type") not in {
            "architecture_hypothesis",
            "architecture_redesign",
        }:
            return None
        if str(node.get("status") or "") in {
            "hard_pruned",
            "pruned",
            "failed",
            "subtree_exhausted",
        }:
            return None
        manager.mark_node_hard_pruned(
            str(node_id),
            prune_reason=failure_message or "experiment_architecture_failed",
        )
        next_node = manager.select_next_active_node()
        manager.tree["active_node_id"] = next_node.get("node_id") if isinstance(next_node, dict) else None
        if isinstance(next_node, dict):
            constraints["latest_search_node_id"] = next_node.get("node_id")
            constraints["value_guided_selected_path_id"] = next_node.get("path_id")
        else:
            constraints.pop("latest_search_node_id", None)
            constraints.pop("value_guided_selected_path_id", None)
        constraints.pop("value_guided_selected_action", None)
        task.config.constraints = constraints
        manager.save()
        self._refresh_workflow_search_tree_snapshot(manager)
        return next_node if isinstance(next_node, dict) else None

    def _is_static_validation_failure(self, failed_result: Dict[str, Any], failure_message: str) -> bool:
        static_check = failed_result.get("static_check") if isinstance(failed_result.get("static_check"), dict) else {}
        if static_check.get("passed") is False:
            return True
        run_level = self._infer_run_level(failed_result or {})
        if run_level == "static_check":
            return True
        text = " ".join(
            [
                failure_message or "",
                str((failed_result or {}).get("error") or ""),
                str((failed_result or {}).get("failure_type") or ""),
                str((failed_result or {}).get("failure_category") or ""),
            ]
        ).lower()
        return "static" in text and any(token in text for token in {"fail", "invalid", "validation"})

    def _handle_planner_design_failure(
        self,
        *,
        task: Task,
        planner_result: Dict[str, Any],
        failure_message: str,
    ) -> bool:
        """Convert infeasible redesign output into a search action failure."""
        constraints = task.config.constraints or {}
        replan_context = (
            constraints.get("planner_replan_context")
            if isinstance(constraints.get("planner_replan_context"), dict)
            else {}
        )
        replan_decision = str((replan_context or {}).get("value_guided_decision") or "").strip().lower()
        route_requested = (
            bool(constraints.get("value_guided_planner_route_requested"))
            or bool(constraints.get("force_planner_redesign"))
            or replan_decision in {"add_physics_constraint", "local_redesign", "global_redesign"}
        )
        if not route_requested:
            return False
        if not self._is_planner_search_space_failure(planner_result, failure_message):
            return False

        manager = self._get_search_tree_manager(task)
        if manager is None:
            return False
        node_id = constraints.get("latest_search_node_id") or manager.tree.get("active_node_id")
        node = (manager.tree.get("nodes") or {}).get(node_id)
        if not isinstance(node, dict):
            return False
        action = node.get("action_from_parent") if isinstance(node.get("action_from_parent"), dict) else {}
        action_type = str(action.get("action_type") or "").strip().lower()
        selected_action = (
            constraints.get("value_guided_selected_action")
            if isinstance(constraints.get("value_guided_selected_action"), dict)
            else {}
        )
        selected_action_type = str((selected_action or {}).get("action_type") or "").strip().lower()
        if action_type in STRUCTURE_ACTIONS:
            failed_action = dict(action)
            manager.mark_node_redesign_failed(str(node_id), failure_reason=failure_message)
        elif selected_action_type in STRUCTURE_ACTIONS:
            failed_action = dict(selected_action or {})
            manager.record_failed_redesign_action(
                str(node_id),
                action=failed_action,
                failure_reason=failure_message,
                planner_error=str((planner_result or {}).get("error") or ""),
            )
        else:
            return False

        next_node = manager.select_next_active_node()
        if isinstance(next_node, dict):
            manager.tree["active_node_id"] = next_node.get("node_id")
            constraints["latest_search_node_id"] = next_node.get("node_id")
            next_action = (
                next_node.get("action_from_parent")
                if isinstance(next_node.get("action_from_parent"), dict)
                else {}
            )
            if next_action:
                constraints["value_guided_selected_action"] = dict(next_action)
                constraints["experiment_budget"] = self._experiment_budget_from_search_action(next_action, task=task)
            else:
                constraints.pop("value_guided_selected_action", None)
            constraints["value_guided_selected_path_id"] = next_node.get("path_id")
        else:
            constraints.pop("latest_search_node_id", None)
            constraints.pop("value_guided_selected_action", None)

        constraints["value_guided_failed_redesign_action"] = {
            "node_id": str(node_id),
            "action": dict(failed_action),
            "failure_reason": failure_message,
            "planner_error": str((planner_result or {}).get("error") or ""),
        }
        constraints.pop("value_guided_priority_decision", None)
        constraints.pop("value_guided_planner_route_requested", None)
        constraints.pop("force_planner_redesign", None)
        # Keep planner_replan_context across Planner retries so that
        # force_child_hypothesis_scope and search_tree_parent_node_id
        # survive failed attempts and direct subsequent retries to the
        # correct subtree parent (instead of falling back to root).
        task.config.constraints = constraints
        manager.save()
        self._refresh_workflow_search_tree_snapshot(manager)
        return True

    def _mark_planner_failure_step_not_counted(
        self,
        *,
        iteration: int,
        max_iterations: Optional[int],
        reason: str,
    ) -> int:
        failed_iteration = iteration
        iteration = max(0, iteration - 1)
        self._latest_iteration = iteration
        if self._workflow_state is not None:
            limit_text = str(max_iterations) if max_iterations is not None else "unlimited"
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                "Iteration "
                f"{failed_iteration} planner_failure_step_not_counted: "
                f"{reason}; step budget remains {iteration}/{limit_text}",
            )
        return iteration

    def _is_planner_search_space_failure(self, planner_result: Dict[str, Any], failure_message: str) -> bool:
        text_parts = [
            failure_message or "",
            str((planner_result or {}).get("error") or ""),
            str((planner_result or {}).get("message") or ""),
        ]
        for item in list((planner_result or {}).get("planner_trace") or []):
            if isinstance(item, dict):
                text_parts.append(str(item.get("error") or ""))
        text = " ".join(text_parts).lower()
        return any(
            token in text
            for token in [
                "architecture_search_space",
                "outside the task architecture",
                "invalid architecture semantics",
                "invalid architecture replan",
                "strict evaluator redesign target",
                "no exact architecture_search_space candidate",
                "blocked duplicate architecture signature",
                "duplicate experiment fingerprint",
                "non-duplicate training configuration",
            ]
        )

    def _prepare_value_guided_failed_experiment_route(
        self,
        *,
        task: Task,
        iteration: int,
        architecture: Dict[str, Any],
        failed_result: Dict[str, Any],
        failure_message: str,
        path_info: Optional[Dict[str, Any]],
        planner_policy_output: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Record failed evidence and prepare its value-guided recovery route."""
        experiment_output = {
            **failed_result,
            "error": failed_result.get("error") or failure_message,
            "failure_type": failed_result.get("failure_type") or "runtime_error",
            "failure_category": failed_result.get("failure_category") or "engineering_failure",
        }
        self._record_failed_architecture_candidate(
            task=task,
            architecture=architecture or {},
            failed_result=experiment_output,
            failure_message=failure_message,
            iteration=iteration,
        )
        eval_result = {
            "decision": "error",
            "effective_decision": "error",
            "metrics": experiment_output.get("metrics") or {},
            "reasoning": failure_message,
            "error": failure_message,
            "failure_category": experiment_output["failure_category"],
        }
        self._write_value_guided_iteration_artifacts(
            task=task,
            iteration=iteration,
            architecture=architecture,
            exp_result=experiment_output,
            eval_result=eval_result,
            path_info=path_info,
            planner_policy_output=planner_policy_output,
            memory_path=None,
            previous_best=None,
        )
        value_output = eval_result.get("value_guided_output") or {}
        decision = str(value_output.get("decision") or "").strip()
        if decision in {"local_redesign", "global_redesign", "add_physics_constraint"}:
            self._apply_value_guided_planner_route(task, value_output)
            return eval_result
        if decision != "fix_engineering_failure":
            return None

        constraints = task.config.constraints or {}
        max_retries_raw = constraints.get("max_value_guided_engineering_failure_retries")
        max_retries = 1 if max_retries_raw in (None, "") else int(max_retries_raw)
        node_id = str(
            constraints.get("latest_search_node_id")
            or constraints.get("latest_path_id")
            or (path_info or {}).get("path_id")
            or (architecture or {}).get("model_name")
            or "unknown_candidate"
        )
        budget_stage = str(
            (constraints.get("experiment_budget") or {}).get("budget_stage")
            or failed_result.get("budget_stage")
            or failed_result.get("run_level")
            or "unknown_stage"
        )
        retry_route = self._register_engineering_failure(
            task=task,
            node_id=node_id,
            budget_stage=budget_stage,
            failure_type=experiment_output["failure_type"],
            failure_message=failure_message,
            max_retries=max_retries,
        )
        if retry_route["action"] == "abort_systemic":
            constraints["systemic_engineering_failure"] = retry_route
            task.config.constraints = constraints
            return None
        if retry_route["action"] == "abandon_candidate":
            manager = self._get_search_tree_manager(task)
            pending_sweep_after_failure = False
            if manager is not None and node_id in manager.tree.get("nodes", {}):
                manager.update_node_after_evaluation(
                    node_id,
                    decision="engineering_failure",
                    status="failed",
                )
                pending_sweep_after_failure = manager.select_next_incomplete_proxy_sweep_node() is not None
                manager.save()
                self._refresh_workflow_search_tree_snapshot(manager)
            eval_result["decision"] = "redesign"
            eval_result["effective_decision"] = "redesign"
            eval_result["reason_code"] = "candidate_engineering_failure_exhausted"
            if pending_sweep_after_failure:
                constraints.pop("value_guided_planner_route_requested", None)
                constraints.pop("planner_replan_context", None)
                constraints["latest_evaluator_decision"] = "fine_tune"
                task.config.constraints = constraints
            else:
                self._apply_value_guided_planner_route(
                    task,
                    {
                        **value_output,
                        "decision": "local_redesign",
                        "main_reason": "candidate_engineering_failure_exhausted",
                    },
                )
            return eval_result

        constraints = task.config.constraints or {}
        constraints["latest_evaluator_decision"] = "fix_engineering_failure"
        constraints["experiment_budget"] = {"level": "static_check"}
        constraints["value_guided_engineering_failure_retry"] = {
            "iteration": iteration,
            "failure_type": experiment_output["failure_type"],
            "failure_message": failure_message,
            "failure_signature": retry_route["failure_signature"],
            "node_id": node_id,
            "budget_stage": budget_stage,
            "retry_count": retry_route["retry_count"],
        }
        task.config.constraints = constraints
        return eval_result

    def _should_record_failed_architecture_candidate(
        self,
        failed_result: Dict[str, Any],
        failure_message: str,
    ) -> bool:
        generation_source = str((failed_result or {}).get("generation_source") or "").strip().lower()
        generation_mode = str((failed_result or {}).get("generation_mode") or "").strip().lower()
        failure_type = str((failed_result or {}).get("failure_type") or "").strip().lower()
        failure_category = str((failed_result or {}).get("failure_category") or "").strip().lower()
        text = " ".join(
            [
                str(failure_message or ""),
                str((failed_result or {}).get("error") or ""),
                str(((failed_result or {}).get("validation_report") or {}).get("status") or ""),
            ]
        ).lower()
        return (
            generation_source == "invalid_blueprint"
            or generation_mode == "invalid_blueprint"
            or "invalid model blueprint" in text
            or "model preflight failed" in text
            or "runtime_preflight_error" in text
            or failure_type in {"static_check_failed", "model_generation_failure", "preflight_failure"}
            or failure_category in {"static_validation", "model_generation_failure", "preflight_failure"}
        )

    def _architecture_candidate_id_from_failure(
        self,
        architecture: Dict[str, Any],
        failed_result: Dict[str, Any],
    ) -> str:
        body = architecture.get("architecture") if isinstance((architecture or {}).get("architecture"), dict) else architecture or {}
        module_plan = body.get("module_plan") if isinstance(body.get("module_plan"), dict) else {}
        outer_plan = architecture.get("module_plan") if isinstance((architecture or {}).get("module_plan"), dict) else {}
        failed_plan = failed_result.get("module_plan") if isinstance((failed_result or {}).get("module_plan"), dict) else {}
        for source in [module_plan, outer_plan, failed_plan, failed_result or {}]:
            for key in ("candidate_id", "canonical_candidate_key"):
                value = source.get(key) if isinstance(source, dict) else None
                if value:
                    return str(value).strip()
        return ""

    def _record_failed_architecture_candidate(
        self,
        *,
        task: Task,
        architecture: Dict[str, Any],
        failed_result: Dict[str, Any],
        failure_message: str,
        iteration: Optional[int] = None,
    ) -> None:
        if not self._should_record_failed_architecture_candidate(failed_result, failure_message):
            return
        constraints = task.config.constraints or {}
        candidate_id = self._architecture_candidate_id_from_failure(architecture or {}, failed_result or {})
        signature = self._architecture_duplicate_signature(architecture or {})
        if not candidate_id and not any(str(value or "").strip() for value in signature.values()):
            return
        record = {
            "candidate_id": candidate_id,
            "canonical_candidate_id": self._canonical_architecture_candidate_id(candidate_id),
            "architecture_signature": signature,
            "failure_reason": str(failure_message or (failed_result or {}).get("error") or "architecture candidate failed"),
            "failure_type": str((failed_result or {}).get("failure_type") or "runtime_error"),
            "failure_category": str((failed_result or {}).get("failure_category") or "engineering_failure"),
            "generation_source": str((failed_result or {}).get("generation_source") or ""),
            "generation_mode": str((failed_result or {}).get("generation_mode") or ""),
            "iteration": iteration,
            "recorded_at": datetime.now().isoformat(timespec="seconds"),
        }
        records = [item for item in list(constraints.get("failed_architecture_candidates") or []) if isinstance(item, dict)]
        canonical_id = record["canonical_candidate_id"]
        replaced = False
        for index, existing in enumerate(records):
            existing_id = self._canonical_architecture_candidate_id(
                existing.get("canonical_candidate_id") or existing.get("candidate_id")
            )
            existing_signature = self._normalize_failed_architecture_signature(existing.get("architecture_signature") or {})
            if (canonical_id and existing_id == canonical_id) or (
                existing_signature and self._same_duplicate_signature(signature, existing_signature)
            ):
                records[index] = record
                replaced = True
                break
        if not replaced:
            records.append(record)
        constraints["failed_architecture_candidates"] = records[-50:]
        search_space = constraints.get("architecture_search_space")
        if isinstance(search_space, dict):
            self._apply_failed_architecture_record_to_search_space(search_space, record)
            constraints["architecture_search_space"] = search_space
        task.config.constraints = constraints

    def _apply_failed_architecture_record_to_search_space(
        self,
        search_space: Dict[str, Any],
        record: Dict[str, Any],
    ) -> None:
        failed_records = [
            {
                **record,
                "candidate_id": self._canonical_architecture_candidate_id(record.get("candidate_id")),
                "architecture_signature": self._normalize_failed_architecture_signature(
                    record.get("architecture_signature") or {}
                ),
            }
        ]
        for bucket in ("available_candidates", "excluded_candidates"):
            for candidate in list(search_space.get(bucket) or []):
                if not isinstance(candidate, dict):
                    continue
                failed_record = self._failed_record_for_candidate(candidate, failed_records)
                if failed_record is not None:
                    self._attach_failed_candidate_guidance(candidate, failed_record)

    def _register_engineering_failure(
        self,
        *,
        task: Task,
        node_id: str,
        budget_stage: str,
        failure_type: str,
        failure_message: str,
        max_retries: int,
    ) -> Dict[str, Any]:
        """Track retries per candidate-stage and detect cross-candidate systemic failures."""
        normalized_message = re.sub(r"[0-9]+(?:\.[0-9]+)?", "#", str(failure_message or "").lower())
        normalized_message = re.sub(r"\s+", " ", normalized_message).strip()
        signature_source = f"{str(failure_type).lower()}|{normalized_message}"
        signature = hashlib.sha256(signature_source.encode("utf-8")).hexdigest()[:16]
        constraints = task.config.constraints or {}

        signature_records = dict(constraints.get("engineering_failure_signatures") or {})
        signature_record = dict(signature_records.get(signature) or {})
        node_ids = list(signature_record.get("node_ids") or [])
        if node_id not in node_ids:
            node_ids.append(node_id)
        signature_record.update(
            {
                "failure_type": failure_type,
                "normalized_message": normalized_message,
                "node_ids": node_ids,
                "distinct_candidate_count": len(node_ids),
            }
        )
        signature_records[signature] = signature_record
        constraints["engineering_failure_signatures"] = signature_records

        retry_key = f"{node_id}|{budget_stage}|{signature}"
        retry_counts = dict(constraints.get("engineering_failure_retry_counts") or {})
        retry_count = int(retry_counts.get(retry_key) or 0)
        if len(node_ids) >= 2:
            action = "abort_systemic"
        elif retry_count < max(0, int(max_retries)):
            retry_count += 1
            retry_counts[retry_key] = retry_count
            action = "retry_candidate"
        else:
            action = "abandon_candidate"
        constraints["engineering_failure_retry_counts"] = retry_counts
        task.config.constraints = constraints
        return {
            "action": action,
            "failure_signature": signature,
            "retry_count": retry_count,
            "node_id": node_id,
            "budget_stage": budget_stage,
            "distinct_candidate_count": len(node_ids),
        }

    def _selected_action_for_active_node(
        self,
        constraints: Dict[str, Any],
        active_node: Dict[str, Any],
    ) -> Dict[str, Any]:
        priority_decision = constraints.get("value_guided_priority_decision")
        selected_action = constraints.get("value_guided_selected_action")
        active_node_id = active_node.get("node_id")
        if (
            isinstance(priority_decision, dict)
            and priority_decision.get("selected_node_id") == active_node_id
            and isinstance(selected_action, dict)
            and selected_action.get("action_type")
        ):
            return annotate_candidate_action(dict(selected_action))
        pending = self._best_pending_training_action(active_node)
        if pending:
            return pending
        action = active_node.get("action_from_parent")
        if isinstance(action, dict) and action.get("action_type"):
            return annotate_candidate_action(dict(action))
        return {}

    def _consume_pending_training_action(
        self,
        manager: SearchTreeManager,
        node: Dict[str, Any],
        action: Dict[str, Any],
    ) -> None:
        action_id = str((action or {}).get("action_id") or "")
        if not action_id:
            return
        pending = list(node.get("pending_training_actions") or [])
        remaining = [item for item in pending if str(item.get("action_id") or "") != action_id]
        if len(remaining) == len(pending):
            return
        node["pending_training_actions"] = remaining
        consumed = list(node.get("consumed_training_actions") or [])
        consumed.append(dict(action))
        node["consumed_training_actions"] = consumed
        node["updated_at"] = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
        manager.save()
        self._refresh_workflow_search_tree_snapshot(manager)

    def _comparison_minimum_retry_route(
        self, task: Task, architecture: Dict[str, Any], exp_result: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Bind a required retry to the executed graph, never the post-evaluation cursor."""
        from hydroautoscientist.experimentation.comparison_limits import minimum_retry_required

        constraints = task.config.constraints
        if not minimum_retry_required(
            constraints, architecture, exp_result,
            int(getattr(self, "_workflow_training_run_count", 0)),
        ):
            return None
        manager = self._get_search_tree_manager(task)
        graph_hash = architecture_graph_hash(architecture)
        nodes = (manager.tree.get("nodes") or {}) if manager else {}
        matches = [node for node in nodes.values()
                   if architecture_graph_hash(node.get("architecture") or {}) == graph_hash]
        executed_node = nodes.get((exp_result.get("path_info") or {}).get("search_node_id"))
        if executed_node is not None and executed_node in matches:
            node = executed_node
        elif len(matches) == 1:
            node = matches[0]
        else:
            raise RuntimeError(f"Cannot bind minimum configuration opportunity to graph {graph_hash}")
        # Evaluator may already have pruned this node and moved the cursor.
        # Preserve that recommendation, but defer performance elimination.
        node.setdefault("comparison_deferred_decisions", []).append({
            "status": node.get("status"), "decision": node.get("decision"),
            "prune_reason": node.get("prune_reason"),
            "reason": "minimum_configuration_opportunity",
        })
        node["status"] = "full_evaluated"
        node["decision"] = "fine_tune"
        node.pop("prune_reason", None)
        node.pop("stop_reason", None)
        manager.tree["status"] = "active"
        for key in ("value_guided_stop_requested", "value_guided_stop_reason",
                    "value_guided_priority_decision", "value_guided_selected_action",
                    "value_guided_planner_route_requested", "force_planner_redesign",
                    "planner_replan_context"):
            constraints.pop(key, None)
        retry_budget = {'level': 'full_run', 'budget_stage': 'full_run',
                        'max_epochs': int(constraints.get('comparison_full_run_epoch_budget', 200))}
        from hydroautoscientist.experimentation.study_budget import enabled
        if enabled(constraints) and experiment_protocol_from_constraints(constraints).budget_mode == 'progressive':
            retry_budget = dict(self._adaptive_budget_ladder(task)['extended_proxy_15'])
        return manager._route_for_node(
            node, route="experimenter", phase="train",
            reason="comparison_minimum_configuration_opportunity",
            action_override={"action_id": "comparison_minimum_retry", "action_type": "fine_tune",
                             "constraints": retry_budget},
        )

    def _resolve_search_tree_route_override(
        self,
        *,
        task: Task,
        navigator_decision: WorkflowDecision,
        architecture: Optional[Dict[str, Any]],
        pending_path_decision_type: str,
        closeout_only: bool = False,
        forced_route: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Apply the search tree's authoritative route before workflow transitions.

        This is the handoff point between value scoring and execution: the
        search tree decides which subtree action is legal next, while Navigator
        writes the workflow constraints needed by Planner or Experimenter.
        """
        result = {
            "applied": False,
            "navigator_decision": navigator_decision,
            "architecture": architecture,
            "pending_path_decision_type": pending_path_decision_type,
            "route": None,
        }
        if forced_route is None and navigator_decision not in {
            WorkflowDecision.CONTINUE_TO_PLANNER,
            WorkflowDecision.CONTINUE_TO_EXPERIMENTER,
        }:
            return result

        manager = self._get_search_tree_manager(task)
        if manager is None or not hasattr(manager, "select_next_route"):
            return result
        protocol = experiment_protocol_from_constraints(task.config.constraints)
        tuning_only = bool(
            closeout_only
            and (task.config.constraints.get("comparison_limits") or {}).get("enabled")
            and self._workflow_search_budget_exhausted()
            and int(getattr(self, "_workflow_training_run_count", 0))
            < int(getattr(self, "_workflow_max_training_runs", 0) or 0)
        )
        if forced_route is not None:
            route = forced_route
        elif tuning_only:
            from hydroautoscientist.search.local_trial_portfolio import known_graph_opportunities
            route = manager.select_existing_graph_tuning_route(
                graph_opportunities=known_graph_opportunities(task.config.constraints),
                max_epochs=int(task.config.constraints.get("comparison_full_run_epoch_budget", 200)),
                selection_key=(f"{protocol.experiment_seed}|{task.id}|{len(task.experiments)}"
                               if protocol.enabled and protocol.search_selection_mode == "uniform" else None),
            )
        elif protocol.enabled and protocol.search_selection_mode == "uniform":
            selection_key = "|".join(
                [
                    str(protocol.experiment_seed or 0),
                    protocol.common_start_id or str(task.id),
                    str(len(task.experiments)),
                    str((task.config.constraints or {}).get("current_iteration") or 0),
                ]
            )
            if closeout_only and hasattr(manager, "select_uniform_closeout_route"):
                route = manager.select_uniform_closeout_route(selection_key)
            else:
                route = manager.select_uniform_route(selection_key)
        else:
            route_selector = (
                manager.select_closeout_route
                if closeout_only and hasattr(manager, "select_closeout_route")
                else manager.select_next_route
            )
            route = route_selector()
        if not isinstance(route, dict) or not route.get("route"):
            return result

        route_name = str(route.get("route") or "").strip().lower()
        action = annotate_candidate_action(dict(route.get("action") or {}))
        action_type = str(action.get("action_type") or "").strip().lower()
        if route_name == "stop" and action_type == "stop" and route.get("reason") == "search_tree_exhausted":
            return result

        node_id = str(route.get("node_id") or "")
        node = (manager.tree.get("nodes") or {}).get(node_id) if node_id else None
        if not isinstance(node, dict):
            return result

        constraints = task.config.constraints or {}
        manager.tree["active_node_id"] = node_id
        constraints["latest_search_tree_path"] = str(manager.tree_path)
        constraints["latest_search_node_id"] = node_id
        constraints["value_guided_selected_path_id"] = node.get("path_id")
        constraints["value_guided_selected_action"] = dict(action)
        constraints["value_guided_search_route"] = {
            "route": route_name,
            "phase": route.get("phase"),
            "reason": route.get("reason"),
            "node_id": node_id,
            "parent_id": route.get("parent_id"),
        }

        node_architecture = node.get("architecture")
        selected_architecture = dict(node_architecture) if isinstance(node_architecture, dict) and node_architecture else architecture

        if route_name == "experimenter" or action_type in TRAINING_ACTIONS:
            if tuning_only or forced_route is not None:
                for key in ("value_guided_stop_requested", "value_guided_stop_reason",
                            "value_guided_priority_decision", "value_guided_planner_route_requested",
                            "force_planner_redesign", "planner_replan_context"):
                    constraints.pop(key, None)
            constraints["latest_evaluator_decision"] = "fine_tune"
            constraints["experiment_budget"] = self._experiment_budget_from_search_action(action, task=task)
            task.config.constraints = constraints
            self._consume_pending_training_action(manager, node, action)
            manager.save()
            self._refresh_workflow_search_tree_snapshot(manager)
            result.update(
                {
                    "applied": True,
                    "navigator_decision": WorkflowDecision.CONTINUE_TO_EXPERIMENTER,
                    "architecture": selected_architecture,
                    "pending_path_decision_type": "fine_tune",
                    "route": route,
                }
            )
            return result

        if route_name == "planner" or action_type in STRUCTURE_ACTIONS:
            priority_decision = constraints.get("value_guided_priority_decision")
            priority_gain_route = (
                str(priority_decision.get("gain_route") or "").strip().lower()
                if isinstance(priority_decision, dict)
                else ""
            )
            planner_route_allowed = (
                priority_gain_route == "planner"
                or bool(constraints.get("value_guided_planner_route_requested"))
                or str(constraints.get("latest_evaluator_decision") or "").strip().lower() in {"redesign", "local_redesign", "global_redesign"}
            )
            if not planner_route_allowed:
                return result
            constraints["latest_evaluator_decision"] = "redesign"
            constraints["experiment_budget"] = {"level": "static_check"}
            replan_context = dict(constraints.get("planner_replan_context") or {})
            replan_context["navigator_redesign_request"] = self._redesign_target_from_search_action(action)
            replan_context["value_guided_action_id"] = str(action.get("action_id") or "")
            replan_context["value_guided_decision"] = action_type or "local_redesign"
            replan_context["search_tree_parent_node_id"] = node_id
            replan_context["search_tree_route_reason"] = route.get("reason")
            replan_context["force_child_hypothesis_scope"] = True
            replan_context["search_tree_layer_locks"] = self._search_tree_layer_locks(manager, node_id)
            if isinstance(priority_decision, dict):
                replan_context["value_guided_search_priority"] = priority_decision.get("search_priority")
                replan_context["evaluator_signals"] = dict(priority_decision.get("gain_signals") or {})
                replan_context["navigator_gain_reason"] = priority_decision.get("gain_reason")
            replan_context["retry_instruction"] = (
                "Generate child hypotheses for the selected search-tree node only. "
                "Do not create sibling/root hypotheses while this subtree is active."
            )
            constraints.pop("value_guided_priority_decision", None)
            constraints["planner_replan_context"] = replan_context
            constraints["value_guided_planner_route_requested"] = True
            constraints["force_planner_redesign"] = True
            task.config.constraints = constraints
            manager.save()
            self._refresh_workflow_search_tree_snapshot(manager)
            result.update(
                {
                    "applied": True,
                    "navigator_decision": WorkflowDecision.CONTINUE_TO_PLANNER,
                    "architecture": None,
                    "pending_path_decision_type": "redesign",
                    "route": route,
                }
            )
            return result

        if route_name == "stop" or action_type in TERMINAL_ACTIONS:
            constraints["latest_evaluator_decision"] = "stop"
            constraints["value_guided_stop_requested"] = True
            constraints["value_guided_stop_reason"] = route.get("reason") or action.get("description") or "search_tree_stop"
            task.config.constraints = constraints
            manager.save()
            self._refresh_workflow_search_tree_snapshot(manager)
            result.update(
                {
                    "applied": True,
                    "navigator_decision": WorkflowDecision.COMPLETE_SUCCESS,
                    "architecture": selected_architecture,
                    "pending_path_decision_type": "stop",
                    "route": route,
                }
            )
            return result

        task.config.constraints = constraints
        manager.save()
        self._refresh_workflow_search_tree_snapshot(manager)
        return result

    def _apply_active_search_node_route(
        self,
        task: Task,
        architecture: Optional[Dict[str, Any]],
        pending_path_decision_type: str,
    ) -> tuple[Optional[Dict[str, Any]], str]:
        """Route the next workflow step from the selected search-tree action."""
        constraints = task.config.constraints or {}
        manager = self._get_search_tree_manager(task)
        if manager is None:
            if (constraints.get("experiment_budget") or {}).get("resume_run_dir"):
                constraints["latest_evaluator_decision"] = "fine_tune"
                task.config.constraints = constraints
                return architecture, "fine_tune"
            return architecture, pending_path_decision_type

        active_node_id = manager.tree.get("active_node_id")
        active_node = (manager.tree.get("nodes") or {}).get(active_node_id)
        if not isinstance(active_node, dict):
            return architecture, pending_path_decision_type

        node_architecture = active_node.get("architecture")
        if (
            constraints.get("force_planner_redesign")
        ):
            # Navigator-triggered redesign: Planner must run — do NOT
            # overwrite architecture with the active node's stale blueprint.
            constraints.pop("force_planner_redesign", None)
            task.config.constraints = constraints
            return None, "redesign"
        if (
            active_node.get("node_type") == "architecture_hypothesis"
            and isinstance(node_architecture, dict)
            and node_architecture
        ):
            architecture = dict(node_architecture)

        if (
            (constraints.get("experiment_budget") or {}).get("resume_run_dir")
            and not self._value_guided_root_proxy_sweep_pending(task)
        ):
            # A promoted budget stage must finish evaluating the same path.
            constraints["latest_evaluator_decision"] = "fine_tune"
            if active_node_id != manager.tree.get("root_id") or active_node.get("pending_training_actions"):
                constraints["latest_search_node_id"] = active_node_id
                constraints["value_guided_selected_path_id"] = active_node.get("path_id")
            task.config.constraints = constraints
            return architecture, "fine_tune"
        if active_node_id == manager.tree.get("root_id") and not active_node.get("pending_training_actions"):
            return architecture, pending_path_decision_type

        priority_decision = constraints.get("value_guided_priority_decision")
        gain_route = (
            str(priority_decision.get("gain_route") or "").strip().lower()
            if isinstance(priority_decision, dict)
            else ""
        )
        action = self._selected_action_for_active_node(constraints, active_node)
        if gain_route == "experimenter" and str(action.get("action_type") or "").strip().lower() not in TRAINING_ACTIONS:
            action = self._best_pending_training_action(active_node) or self._full_run_promotion_action(active_node)
        elif (
            gain_route == "planner"
            and str(action.get("action_type") or "").strip().lower() not in (STRUCTURE_ACTIONS | TERMINAL_ACTIONS)
        ):
            action = self._planner_fallback_action({}, active_node)
        if not isinstance(action, dict) or not action:
            return architecture, pending_path_decision_type

        action_type = str(action.get("action_type") or "").strip().lower()
        constraints["latest_search_node_id"] = active_node_id
        constraints["value_guided_selected_path_id"] = active_node.get("path_id")
        constraints["value_guided_selected_action"] = dict(action)

        if action_type == "prune":
            prune_reason = str(
                action.get("prune_reason")
                or action.get("rationale")
                or action.get("description")
                or "value-guided active action requested pruning"
            )
            constraints["latest_evaluator_decision"] = "prune"
            constraints["value_guided_pruned_action"] = dict(action)
            task.config.constraints = constraints
            next_active = manager.prune_node_and_select_next(active_node_id, prune_reason=prune_reason)
            manager.save()
            self._refresh_workflow_search_tree_snapshot(manager)
            if next_active is None:
                constraints["latest_evaluator_decision"] = "stop"
                constraints["value_guided_stop_requested"] = True
                constraints["value_guided_stop_reason"] = "search_tree_exhausted_after_prune"
                task.config.constraints = constraints
                return architecture, "stop"
            return self._apply_active_search_node_route(
                task=task,
                architecture=architecture,
                pending_path_decision_type=pending_path_decision_type,
            )

        if action_type == "stop":
            stop_reason = str(
                action.get("stop_reason")
                or action.get("rationale")
                or action.get("description")
                or "value-guided active action requested final report"
            )
            constraints["latest_evaluator_decision"] = "stop"
            constraints["value_guided_stop_requested"] = True
            constraints["value_guided_stop_reason"] = stop_reason
            task.config.constraints = constraints
            manager.stop_node(active_node_id, stop_reason=stop_reason)
            manager.save()
            self._refresh_workflow_search_tree_snapshot(manager)
            return architecture, "stop"

        if action_type in {"fine_tune", "continue_fine_tune"}:
            constraints["latest_evaluator_decision"] = "fine_tune"
            task.config.constraints = constraints
            self._consume_pending_training_action(manager, active_node, action)
            return architecture, "fine_tune"

        if action_type == "promote_budget":
            constraints["latest_evaluator_decision"] = "fine_tune"
            constraints["experiment_budget"] = self._experiment_budget_from_search_action(action, task=task)
            task.config.constraints = constraints
            self._consume_pending_training_action(manager, active_node, action)
            return architecture, "fine_tune"

        if action_type in {"diagnostic_only", "adjust_training_budget"}:
            constraints["latest_evaluator_decision"] = "fine_tune"
            constraints["experiment_budget"] = self._experiment_budget_from_search_action(action, task=task)
            task.config.constraints = constraints
            self._consume_pending_training_action(manager, active_node, action)
            return architecture, "fine_tune"

        if action_type in {
            "local_redesign",
            "global_redesign",
            "add_physics_constraint",
            "replace_coupling",
            "replace_backbone",
            "replace_conceptual_module",
        }:
            constraints["latest_evaluator_decision"] = "redesign"
            constraints["experiment_budget"] = {"level": "static_check"}
            replan_context = dict(constraints.get("planner_replan_context") or {})
            replan_context["navigator_redesign_request"] = self._redesign_target_from_search_action(action)
            replan_context["value_guided_action_id"] = str(action.get("action_id") or "")
            replan_context["value_guided_decision"] = action_type
            replan_context["search_tree_parent_node_id"] = active_node_id
            replan_context["force_child_hypothesis_scope"] = True
            replan_context["search_tree_layer_locks"] = self._search_tree_layer_locks(manager, active_node_id)
            priority_decision = constraints.get("value_guided_priority_decision")
            if isinstance(priority_decision, dict):
                replan_context["value_guided_search_priority"] = priority_decision.get("search_priority")
                replan_context["evaluator_signals"] = dict(priority_decision.get("gain_signals") or {})
                replan_context["navigator_gain_reason"] = priority_decision.get("gain_reason")
            replan_context["retry_instruction"] = (
                "Use the Navigator redesign request and Evaluator signals as high-level search guidance. "
                "Planner must generate legal architecture hypotheses from the task search space."
            )
            constraints["planner_replan_context"] = replan_context
            task.config.constraints = constraints
            return None, "redesign"

        task.config.constraints = constraints
        return architecture, pending_path_decision_type

    def _active_search_node(self, task: Task) -> Optional[Dict[str, Any]]:
        manager = self._get_search_tree_manager(task)
        if manager is None:
            return None
        node_id = (task.config.constraints or {}).get("latest_search_node_id") or manager.tree.get("active_node_id")
        node = (manager.tree.get("nodes") or {}).get(node_id)
        return node if isinstance(node, dict) else None

    def _architecture_from_active_search_node(
        self,
        task: Task,
        *,
        fallback: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        node = self._active_search_node(task)
        architecture = (node or {}).get("architecture")
        if isinstance(architecture, dict) and architecture:
            return dict(architecture)
        return fallback

    def _path_info_from_selected_search_node(
        self,
        *,
        task: Task,
        fallback_path_info: Optional[Dict[str, Any]],
        architecture: Optional[Dict[str, Any]],
        iteration: int,
        decision_type: str,
    ) -> Optional[Dict[str, Any]]:
        node = self._active_search_node(task)
        path_id = (node or {}).get("path_id")
        if not path_id:
            return fallback_path_info
        if (fallback_path_info or {}).get("path_id") == path_id:
            return fallback_path_info
        source_architecture = architecture if isinstance(architecture, dict) else {}
        created = self._create_path_info(
            architecture=source_architecture,
            iteration=iteration,
            decision_type=decision_type,
            previous_path_info=None,
        )
        created["path_id"] = path_id
        created["search_node_id"] = (node or {}).get("node_id")
        created["node_type"] = (node or {}).get("node_type")
        created["architecture_signature"] = self._architecture_signature_text(source_architecture)
        return created

    def _validate_selected_node_experiment_contract(
        self,
        *,
        task: Task,
        architecture: Optional[Dict[str, Any]],
        path_info: Optional[Dict[str, Any]],
    ) -> None:
        node = self._active_search_node(task)
        if not isinstance(node, dict) or not isinstance(architecture, dict) or not architecture:
            return
        node_architecture = node.get("architecture")
        if not isinstance(node_architecture, dict) or not node_architecture:
            return
        node_signature = self._architecture_signature_text(node_architecture)
        architecture_signature = self._architecture_signature_text(architecture)
        if node_signature != architecture_signature:
            # When the active search node was selected from a different
            # architecture hypothesis than the current Planner output (e.g.
            # after an engineering failure on the previous hypothesis),
            # trust the node's stored architecture over the stale Planner
            # output.  The node's architecture reflects the hypothesis that
            # was registered at expand_architecture_hypotheses time.
            try:
                if self._workflow_state is not None:
                    self._workflow_state.add_log(
                        AgentName.NAVIGATOR,
                        f"Architecture mismatch self-healed: node_id={node.get('node_id')} "
                        f"node_signature={node_signature} architecture_signature={architecture_signature}"
                    )
            except (AttributeError, TypeError):
                pass
            architecture.clear()
            architecture.update(node_architecture)
        path_signature = (path_info or {}).get("architecture_signature")
        if path_signature and str(path_signature) != self._architecture_signature_text(architecture):
            # Same self-healing: trust the updated architecture over the stale
            # path_info signature when the active node has changed.
            try:
                if self._workflow_state is not None:
                    self._workflow_state.add_log(
                        AgentName.NAVIGATOR,
                        f"Path architecture mismatch self-healed: "
                        f"node_id={node.get('node_id')} "
                        f"path_signature={path_signature} "
                        f"architecture_signature={self._architecture_signature_text(architecture)}"
                    )
            except (AttributeError, TypeError):
                pass
            if isinstance(path_info, dict):
                path_info["architecture_signature"] = self._architecture_signature_text(architecture)
                path_info["branch_tags"] = self._extract_branch_tags(architecture)
                path_info["coupling_info"] = self._extract_coupling_info(architecture)

    def _apply_selected_search_action_budget(self, task: Task) -> None:
        """Apply Experimenter-consumable budget actions immediately after selection."""
        manager = self._get_search_tree_manager(task)
        if manager is None:
            return
        active_node = (manager.tree.get("nodes") or {}).get(manager.tree.get("active_node_id"))
        if not isinstance(active_node, dict):
            return
        action = self._route_action_for_node(active_node, "experimenter", value_output={}) or self._selected_action_for_active_node(
            task.config.constraints or {},
            active_node,
        )
        if not isinstance(action, dict):
            return
        action_type = str(action.get("action_type") or "").strip().lower()
        if action_type not in {"diagnostic_only", "adjust_training_budget"}:
            return
        constraints = task.config.constraints or {}
        current_budget = constraints.get("experiment_budget") if isinstance(constraints.get("experiment_budget"), dict) else {}
        if str((current_budget or {}).get("level") or "").strip().lower() == "static_check":
            return
        constraints["latest_search_node_id"] = active_node.get("node_id")
        constraints["value_guided_selected_path_id"] = active_node.get("path_id")
        constraints["value_guided_selected_action"] = dict(action)
        constraints["latest_evaluator_decision"] = "fine_tune"
        constraints["experiment_budget"] = self._experiment_budget_from_search_action(action, task=task)
        task.config.constraints = constraints

    def _experiment_budget_from_search_action(self, action: Dict[str, Any], task: Optional[Task] = None) -> Dict[str, Any]:
        target = str(action.get("target") or action.get("target_component") or "").strip().lower()
        raw_constraints = action.get("constraints") if isinstance(action.get("constraints"), dict) else {}
        action_id = str(action.get("action_id") or "").strip().lower()
        requested_level = str(raw_constraints.get("level") or raw_constraints.get("budget_level") or target).strip().lower()
        adaptive_ladder = self._adaptive_budget_ladder(task) if task is not None else {}
        protocol = (
            experiment_protocol_from_constraints(task.config.constraints)
            if task is not None
            else None
        )
        if protocol is not None and protocol.enabled and protocol.budget_mode == "full_run":
            budget = dict(
                adaptive_ladder.get("full_run")
                or {
                    "level": "full_run",
                    "budget_stage": "full_run",
                    "max_epochs": 30,
                }
            )
            budget["level"] = "full_run"
            budget["budget_stage"] = "full_run"
            budget["budget_source"] = "experiment_protocol_full_run"
            if raw_constraints.get("max_epochs") or raw_constraints.get("epochs"):
                budget["max_epochs"] = int(
                    raw_constraints.get("max_epochs") or raw_constraints.get("epochs")
                )
            if raw_constraints.get("resume_run_dir"):
                budget["resume_run_dir"] = str(raw_constraints.get("resume_run_dir"))
            self._copy_resume_intent_to_budget(
                budget,
                raw_constraints=raw_constraints,
                action_id=action_id,
            )
            return budget
        if requested_level == "static_check":
            return {"level": "static_check"}
        if requested_level == "full_run" or str(raw_constraints.get("budget_stage") or "").strip().lower() == "full_run":
            budget = dict(adaptive_ladder.get("full_run") or {
                "level": "full_run",
                "budget_stage": "full_run",
                "max_epochs": 30,
            })
            if raw_constraints.get("max_epochs") or raw_constraints.get("epochs"):
                budget["max_epochs"] = int(raw_constraints.get("max_epochs") or raw_constraints.get("epochs"))
                budget["budget_source"] = "action_constraint_override"
            if raw_constraints.get("resume_run_dir"):
                budget["resume_run_dir"] = str(raw_constraints.get("resume_run_dir"))
            self._copy_resume_intent_to_budget(
                budget,
                raw_constraints=raw_constraints,
                action_id=action_id,
            )
            return budget
        stage = str(
            raw_constraints.get("budget_stage") or EXTENDED_PROXY_STAGE
        ).strip().lower()
        budget = dict(adaptive_ladder.get(EXTENDED_PROXY_STAGE) or {})
        if not budget:
            budget = {
                "level": "proxy_run",
                "budget_stage": stage if stage in {PROXY_STAGE, EXTENDED_PROXY_STAGE} else EXTENDED_PROXY_STAGE,
                "max_epochs": 15,
                "basin_subset_size": 20,
                "time_window": "short",
                "early_stop": True,
                "max_minutes": 60,
            }
        if raw_constraints.get("max_epochs"):
            budget["max_epochs"] = int(raw_constraints["max_epochs"])
            budget["budget_source"] = "action_constraint_override"
        if raw_constraints.get("basin_subset_size"):
            budget["basin_subset_size"] = int(raw_constraints["basin_subset_size"])
            budget["budget_source"] = "action_constraint_override"
        if raw_constraints.get("time_window"):
            budget["time_window"] = raw_constraints["time_window"]
        if raw_constraints.get("early_stop") is not None:
            budget["early_stop"] = bool(raw_constraints.get("early_stop"))
        if raw_constraints.get("max_minutes"):
            budget["max_minutes"] = int(raw_constraints["max_minutes"])
        if raw_constraints.get("resume_run_dir"):
            budget["resume_run_dir"] = str(raw_constraints.get("resume_run_dir"))
        return budget

    @staticmethod
    def _copy_resume_intent_to_budget(
        budget: Dict[str, Any],
        *,
        raw_constraints: Dict[str, Any],
        action_id: str,
    ) -> None:
        """Preserve the distinction between promotion and full-run tuning."""
        if action_id == "continue_full_run":
            budget.pop("stage_promotion_continuation", None)
            budget["full_run_finetune_continuation"] = True
            return
        if action_id == "promote_full_run":
            budget.pop("full_run_finetune_continuation", None)
            budget["stage_promotion_continuation"] = True
            return
        if raw_constraints.get("full_run_finetune_continuation"):
            budget["full_run_finetune_continuation"] = True
            budget.pop("stage_promotion_continuation", None)
        elif raw_constraints.get("stage_promotion_continuation"):
            budget["stage_promotion_continuation"] = True
            budget.pop("full_run_finetune_continuation", None)

    @staticmethod
    def _apply_sealed_evaluation_budget(task: "Task", budget: Dict[str, Any]) -> Dict[str, Any]:
        """Stamp task-level evaluation-period and seed seals into a budget.

        When the task constraints declare ``evaluation_period`` (for example
        ``validation`` to keep the search off the sealed test split), every
        progressive budget carries it so no stage can default to the test
        split.  The task seed is stamped alongside so controlled-scheduling
        parent eligibility can verify identity.
        """

        constraints = (task.config.constraints or {}) if task is not None else {}
        period = str(constraints.get("evaluation_period") or "").strip().lower()
        seed = constraints.get("seed_override") or constraints.get(
            "experiment_seed"
        )
        stamped = dict(budget or {})
        if period in {"train", "validation"}:
            stamped["evaluation_period"] = period
        if seed not in (None, ""):
            stamped.setdefault("experiment_seed", seed)
        from hydroautoscientist.experimentation.study_budget import stage_budget
        return stage_budget(constraints, stamped)

    def _adaptive_budget_ladder(self, task: Optional[Task]) -> Dict[str, Any]:
        if task is None or task.config is None:
            return {}
        constraints = task.config.constraints or {}
        basin_count = self._task_effective_basin_count(task)
        train_days = self._task_train_days(task.config.data_config)
        seq_length = constraints.get("seq_length_override") or constraints.get("seq_length") or 365
        difficulty_multiplier = self._compute_difficulty_multiplier(task)
        ladder = build_adaptive_budget_ladder(
            effective_basin_count=basin_count,
            train_days=train_days,
            seq_length=int(seq_length),
            run_profile=str(constraints.get("run_profile") or "auto"),
            difficulty_multiplier=difficulty_multiplier,
        )
        from hydroautoscientist.experimentation.study_budget import stage_budget
        for stage in ('proxy_5', 'extended_proxy_15', 'full_run'):
            ladder[stage] = stage_budget(constraints, ladder[stage])
        return ladder

    def _task_effective_basin_count(self, task: Task) -> int:
        constraints = task.config.constraints or {}
        for key in ("effective_basin_count", "basin_count"):
            value = constraints.get(key)
            if value not in (None, ""):
                try:
                    return max(1, int(value))
                except (TypeError, ValueError):
                    pass
        basin_file = task.config.data_config.basin_file if task.config and task.config.data_config else None
        if basin_file in (None, ""):
            return 1
        path = Path(basin_file)
        candidates = [path]
        if not path.is_absolute() and task.workspace_path is not None:
            candidates.insert(0, task.workspace_path / path)
            if len(task.workspace_path.parents) >= 2:
                candidates.append(task.workspace_path.parents[1] / path)
        for candidate in candidates:
            try:
                if candidate.exists():
                    return max(
                        1,
                        len([
                            line
                            for line in candidate.read_text(encoding="utf-8").splitlines()
                            if line.strip() and not line.lstrip().startswith("#")
                        ]),
                    )
            except OSError:
                continue
        return 1

    def _task_train_days(self, data_config: Optional[DataConfig]) -> Optional[int]:
        if data_config is None:
            return None
        start = self._parse_task_date(data_config.train_start_date)
        end = self._parse_task_date(data_config.train_end_date)
        if start is None or end is None or end < start:
            return None
        return (end - start).days + 1

    def _compute_difficulty_multiplier(self, task: Task) -> float:
        """Estimate modelling difficulty from continuous basin attributes.

        Returns a regime-agnostic multiplier in [1.0, 2.5] based on aridity,
        snow fraction, and flashiness — each derived from the actual basin
        attribute mean, not a discrete regime label.  When clustering is
        introduced later, this method can be replaced without touching the
        budget ladder.
        """
        try:
            profile = BasinRegimeProfiler().profile_task(task)
        except Exception:
            return 1.0

        summary = profile.get("attribute_summary") or {}
        if not summary:
            return 1.0

        multiplier = 1.0

        # ── aridity ──
        # Above 2.0 the runoff ratio collapses; every extra unit of aridity
        # roughly halves the flow, making signal extraction much harder.
        aridity = summary.get("aridity_mean")
        if aridity is not None and aridity > 2.0:
            multiplier += min(1.0, 0.4 * (aridity - 2.0))

        # ── snow ──
        # Snow accumulation/melt adds a phase-change process that needs
        # longer lookback to resolve.
        frac_snow = summary.get("frac_snow_mean")
        if frac_snow is not None and frac_snow > 0.2:
            multiplier += min(0.6, 0.3 * (frac_snow - 0.2) / 0.2)

        # ── flashiness ──
        # Very flashy catchments need more epochs to learn rapid transitions.
        high_prec = summary.get("high_prec_freq_mean")
        if high_prec is not None and high_prec > 0.058:
            multiplier += min(0.4, 0.2 * (high_prec - 0.058) / 0.05)

        return round(max(1.0, min(multiplier, 2.5)), 2)

    def _parse_task_date(self, value: Any) -> Optional[datetime]:
        text = str(value or "").strip()
        if not text:
            return None
        for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                continue
        return None

    def _temporal_split_audit(self, task: Task) -> Dict[str, Any]:
        data_config = task.config.data_config
        dates = {
            "train_start": self._parse_task_date(data_config.train_start_date),
            "train_end": self._parse_task_date(data_config.train_end_date),
            "validation_start": self._parse_task_date(data_config.validation_start_date),
            "validation_end": self._parse_task_date(data_config.validation_end_date),
            "test_start": self._parse_task_date(data_config.test_start_date),
            "test_end": self._parse_task_date(data_config.test_end_date),
        }
        if any(value is None for value in dates.values()):
            return {
                "status": "incomplete_temporal_split",
                "message": "One or more temporal split dates are missing or invalid; dates were not changed.",
            }
        evaluation_end = max(dates["validation_end"], dates["test_end"])
        if evaluation_end < dates["train_start"]:
            return {
                "status": "backcasting_temporal_split",
                "message": "Validation/test periods precede training; this is audited as backcasting and left unchanged.",
            }
        return {
            "status": "configured_temporal_split",
            "message": "Temporal split retained as configured.",
        }

    def _redesign_target_from_search_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        raw_constraints = action.get("constraints") if isinstance(action.get("constraints"), dict) else {}
        component = (
            action.get("component_to_change")
            or action.get("target_component")
            or action.get("target")
            or "architecture_component"
        )
        return {
            "change_type": str(component),
            "component_to_change": str(component),
            "avoid": list(raw_constraints.get("avoid") or action.get("avoid") or []),
            "prefer": list(raw_constraints.get("prefer") or action.get("prefer") or []),
            "keep": list(raw_constraints.get("keep") or action.get("keep") or []),
            "reason": str(action.get("rationale") or action.get("description") or "value-guided active action"),
            "source": "search_tree_active_action",
        }

    def _mechanism_evidence_packet_payload(
        self,
        task: Task,
        basin_profile: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Collect verified mechanism-evidence status for the task basin.

        Merges task-local and global ledger status tables and narrows them to
        the current basin (same-basin pairings) and its response cluster
        (group pairings) so Planner receives only the evidence it can act on.
        """
        memories: List[ExperienceMemory] = []
        seen: set[str] = set()
        if task.workspace_path is not None:
            try:
                local = ArtifactPaths.for_task(
                    task.workspace_path,
                    workspace_root=self._workspace_root_for_task(task.workspace_path),
                ).experiences_path()
                resolved = str(local.resolve())
                if resolved not in seen:
                    memories.append(ExperienceMemory(local))
                    seen.add(resolved)
            except Exception:
                pass
        settings = getattr(self, "settings", None)
        workspace_path = getattr(settings, "workspace_path", None)
        if workspace_path is not None:
            global_path = Path(workspace_path) / "memory" / "global_experiences.jsonl"
            resolved = str(global_path.resolve())
            if resolved not in seen:
                memories.append(ExperienceMemory(global_path))
                seen.add(resolved)
        pairings: Dict[str, Any] = {}
        group_pairings: Dict[str, Any] = {}
        basin_response_cluster: Dict[str, str] = {}
        for memory in memories:
            if not memory.mechanism_status_path.exists():
                continue
            try:
                status = memory.mechanism_mapping_status()
            except Exception:
                continue
            pairings.update(status.get("pairings") or {})
            group_pairings.update(status.get("group_pairings") or {})
            basin_response_cluster.update(status.get("basin_response_cluster") or {})
        representation = (
            (basin_profile or {}).get("continuous_basin_representation")
            if isinstance(basin_profile, dict)
            else {}
        )
        representation = representation if isinstance(representation, dict) else {}
        basin_id = str(representation.get("basin_id") or "").strip()
        response_cluster = str((basin_profile or {}).get("response_cluster") or "").strip()
        filtered_pairings = {
            key: value
            for key, value in pairings.items()
            if str(value.get("basin_id") or "") == basin_id
        }
        filtered_groups = {
            key: value
            for key, value in group_pairings.items()
            if response_cluster
            and str(value.get("response_cluster") or "") == response_cluster
        }
        return {
            "schema_version": 2,
            "basin_id": basin_id,
            "response_cluster": response_cluster,
            "deficit_signatures": self._current_deficit_signatures(task),
            "pairings": filtered_pairings,
            "group_pairings": filtered_groups,
            "basin_response_cluster": (
                {basin_id: response_cluster}
                if basin_id and response_cluster
                else {}
            ),
        }

    def _load_intervention_evidence_packet(
        self,
        task: Task,
        basin_profile: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Load frozen counterfactual evidence through basin-vector kNN.

        This is deliberately an override for the legacy mechanism ledger, not
        an additive merge.  Once a protocol pins a formal intervention
        snapshot, Planner must not accidentally mix its causal evidence with
        retrospective status labels from the broad replay memory.
        """

        protocol = experiment_protocol_from_constraints(task.config.constraints, strict=True)
        if not protocol.intervention_snapshot_path:
            return None
        manifest_path = self.settings.resolve_project_path(
            protocol.intervention_snapshot_path
        )
        if manifest_path is None:
            raise ValueError("intervention evidence requires intervention_snapshot_path")
        cache_key = (
            str(Path(manifest_path).expanduser().resolve()),
            protocol.intervention_snapshot_id,
        )
        snapshot_cache = getattr(self, "_intervention_evidence_snapshots", None)
        if not isinstance(snapshot_cache, dict):
            snapshot_cache = {}
            self._intervention_evidence_snapshots = snapshot_cache
        snapshot = snapshot_cache.get(cache_key)
        if snapshot is None:
            snapshot = InterventionEvidenceSnapshot(
                manifest_path,
                expected_snapshot_id=protocol.intervention_snapshot_id,
            )
            snapshot_cache[cache_key] = snapshot
        deficits = self._current_deficit_signatures(task)
        queried = snapshot.query(
            vector_from_basin_profile(basin_profile),
            deficit_signatures=deficits,
            top_k=protocol.memory_top_k,
            max_per_source_basin=protocol.memory_max_per_basin,
        )
        representation = (
            (basin_profile or {}).get("continuous_basin_representation")
            if isinstance(basin_profile, dict)
            else {}
        )
        representation = representation if isinstance(representation, dict) else {}
        runtime_policy = snapshot.manifest.get("runtime_policy")
        runtime_policy = runtime_policy if isinstance(runtime_policy, dict) else {}
        return {
            "schema_version": 3,
            "source": "frozen_controlled_intervention_snapshot",
            "snapshot_id": snapshot.snapshot_id,
            "snapshot_manifest": str(manifest_path),
            "runtime_policy": dict(runtime_policy),
            "basin_id": str(representation.get("basin_id") or ""),
            "deficit_signatures": deficits,
            "pairings": {},
            "group_pairings": {},
            "vector_pairings": summarize_vector_pairings(queried),
            "retrieval": dict(snapshot.last_query_audit),
            "response_cluster": "",
            "hard_cluster_labels_used": False,
        }

    def _build_memory_support(
        self,
        task: Task,
        architecture: Dict[str, Any],
        evidence: Dict[str, Any],
        historical_success_rates: Optional[Dict[str, float]] = None,
        iteration: Optional[int] = None,
        write_artifact: bool = False,
        artifact_context: Optional[str] = None,
    ) -> Dict[str, Any]:
        if task.workspace_path is None:
            return {
                "similar_success_rate": None,
                "similar_count": 0,
                "support_status": "no_support",
                "similar_experiences": [],
                "historical_success_rates": historical_success_rates or {},
                "memory_scope": "unavailable",
            }

        historical_memory_mode = self._historical_memory_mode(task)
        protocol = experiment_protocol_from_constraints(task.config.constraints)
        memory_scope = protocol.memory_scope if protocol.enabled else "combined"
        basin_profile = self._build_basin_regime_profile(task)
        memories: List[ExperienceMemory] = []
        experiences: List[Dict[str, Any]] = []
        snapshot_audit: Dict[str, Any] = {}

        # Query the fixed policy afresh even when the previous query abstained.
        # The downstream effective mode stays disabled until evidence qualifies.
        if protocol.memory_applicability:
            historical_memory_mode = protocol.historical_memory_mode

        if historical_memory_mode != "disabled":
            if memory_scope == "frozen_vector":
                experiences, snapshot_audit = self._load_frozen_vector_experiences(
                    task,
                    basin_profile,
                )
            else:
                memories = self._value_guided_experience_memories(
                    task,
                    scope=memory_scope,
                )
                experiences = self._load_value_guided_experiences(memories)

        if protocol.memory_applicability and not experiences:
            historical_memory_mode = "disabled"

        architecture_family = (
            self._infer_path_type(architecture) if architecture else None
        )
        success_rates = (
            {}
            if historical_memory_mode == "disabled" or protocol.memory_source_selection
            else {
                str(key): float(value)
                for key, value in (historical_success_rates or {}).items()
                if value is not None
            }
        )
        if historical_memory_mode != "disabled":
            for action_type in (
                "fine_tune",
                "local_redesign",
                "add_physics_constraint",
            ):
                if action_type in success_rates:
                    continue
                rate = self._action_success_rate_from_experiences(
                    experiences,
                    action_type,
                    architecture_family=architecture_family,
                )
                if rate is not None:
                    success_rates[action_type] = rate

        if memory_scope == "frozen_vector" and experiences:
            similar = [
                {
                    **item,
                    "similarity": item.get("hydrologic_vector_similarity"),
                }
                for item in experiences[:5]
            ]
            vector_similar = [
                {
                    **item,
                    "vector_similarity": item.get("hydrologic_vector_similarity"),
                }
                for item in experiences[:5]
            ]
        else:
            similar = self._find_similar_value_guided_experiences(
                memories,
                task_profile=self._build_task_profile(task),
                architecture=self._build_value_architecture_signature(architecture),
                curve_features=evidence.get("curve_features") or {},
                top_k=5,
            )
            vector_similar = self._find_vector_similar_value_guided_experiences(
                memories,
                task_profile=self._build_task_profile(task),
                architecture=self._build_value_architecture_signature(architecture),
                curve_features=evidence.get("curve_features") or {},
                top_k=5,
            )
        if similar:
            successful = sum(
                1
                for item in similar
                if outcome_label_is_success(item.get("outcome_label"))
            )
            action_success = round(successful / len(similar), 4)
        else:
            action_success = None

        if historical_memory_mode == "disabled":
            memory_evidence_packet = {
                "schema_version": 1,
                "historical_memory_mode": "disabled",
                "memory_scope": "disabled",
                "retrieval_scope": "disabled",
                "task_memory_context": {
                    "dataset": task.config.data_config.dataset,
                    "basin_count": basin_profile.get("basin_count"),
                    "basin_signature": basin_profile.get("basin_signature"),
                },
                "basin_regime_profile": {},
                "top_prototypes": [],
                "retrieval_evidence": {
                    "retrieval_scope": "disabled",
                    "similar_experience_count": 0,
                    "similar_regime_success_patterns": [],
                    "incompatible_or_weak_matches": [],
                },
                "regime_recommendations": {},
                "meta_prior": {
                    "available": False,
                    "method": "disabled",
                    "architecture_prior": [],
                },
                "evidence_gaps": [],
            }
        else:
            memory_evidence_packet = MemoryEvidenceBuilder().build_packet(
                task=task,
                basin_regime_profile=basin_profile,
                architecture=self._build_value_architecture_signature(architecture),
                experiences=experiences,
                current_evidence=evidence,
                iteration=iteration,
                write_artifact=False,
                artifact_context=artifact_context,
                strict=self._strict_basin_memory_enabled(task),
                historical_memory_mode=historical_memory_mode,
            )
            memory_evidence_packet["memory_scope"] = memory_scope
            memory_evidence_packet["canonical_deduped_experience_count"] = len(
                experiences
            )
            if snapshot_audit:
                retrieval_scope = str(snapshot_audit["retrieval_scope"])
                memory_evidence_packet["retrieval_scope"] = retrieval_scope
                memory_evidence_packet["snapshot_retrieval"] = snapshot_audit
                retrieval_evidence = memory_evidence_packet.setdefault(
                    "retrieval_evidence",
                    {},
                )
                retrieval_evidence["retrieval_scope"] = retrieval_scope
                retrieval_evidence["snapshot_id"] = snapshot_audit["snapshot_id"]
                retrieval_evidence["hard_cluster_labels_used"] = False

        if protocol.memory_source_selection:
            memory_evidence_packet["source_selection"] = dict(protocol.memory_source_selection)

        task_memory_context = memory_evidence_packet.setdefault(
            "task_memory_context",
            {},
        )
        task_memory_context["primary_dynamic_input_contract"] = (
            canonical_dynamic_input_sequence(
                task.config.data_config.dynamic_inputs
                if task.config and task.config.data_config
                else []
            )
        )

        if (historical_memory_mode != "disabled" and not protocol.memory_applicability
                and not protocol.memory_source_selection):
            intervention_packet = self._load_intervention_evidence_packet(
                task,
                basin_profile,
            )
            memory_evidence_packet["mechanism_evidence"] = (
                intervention_packet
                if intervention_packet is not None
                else self._mechanism_evidence_packet_payload(task, basin_profile)
            )
        else:
            memory_evidence_packet["mechanism_evidence"] = {
                "schema_version": 2,
                "basin_id": (basin_profile or {}).get("basin_id", ""),
                "response_cluster": "",
                "deficit_signatures": [],
                "pairings": {},
                "group_pairings": {},
                "basin_response_cluster": {},
                "reason": ("source_selection_excludes_auxiliary_history"
                           if protocol.memory_source_selection else
                           "applicability_scope_excludes_auxiliary_history"
                           if protocol.memory_applicability else "memory_disabled"),
            }

        if snapshot_audit and protocol.memory_applicability:
            memory_evidence_packet["snapshot_retrieval"] = snapshot_audit
            memory_evidence_packet["applicability"] = snapshot_audit.get("applicability", {})

        if write_artifact and iteration is not None:
            if artifact_context:
                filename = (
                    f"memory_evidence_packet_{artifact_context}_"
                    f"iter_{int(iteration):03d}.json"
                )
            else:
                filename = f"memory_evidence_packet_iter_{int(iteration):03d}.json"
            artifact_path = self._write_json_artifact(
                task,
                filename,
                memory_evidence_packet,
            )
            if artifact_path is not None:
                memory_evidence_packet["artifact_path"] = self._relative_to_task(
                    task,
                    artifact_path,
                )
        constraints = task.config.constraints or {}
        constraints["basin_regime_profile"] = basin_profile
        constraints["memory_evidence_packet"] = memory_evidence_packet
        if snapshot_audit:
            constraints["memory_snapshot_retrieval"] = snapshot_audit
        search_space = constraints.get("architecture_search_space")
        if isinstance(search_space, dict):
            manager = self._get_search_tree_manager(task)
            search_tree = manager.tree if manager is not None else {}
            annotated_search_space = annotate_search_space_with_memory_policy(
                search_space,
                memory_evidence_packet,
                search_tree,
                historical_memory_mode=historical_memory_mode,
            )
            constraints["architecture_search_space"] = annotated_search_space
            memory_evidence_packet["candidate_memory_guidance"] = (
                annotated_search_space.get("candidate_memory_guidance", {})
            )
            memory_evidence_packet["historical_memory_mode"] = (
                annotated_search_space.get("historical_memory_mode")
            )
            constraints["memory_evidence_packet"] = memory_evidence_packet
        if memory_evidence_packet.get("artifact_path"):
            constraints["latest_memory_evidence_packet_path"] = (
                memory_evidence_packet.get("artifact_path")
            )
        task.config.constraints = constraints
        workflow_state = getattr(self, "_workflow_state", None)
        setter = getattr(workflow_state, "set_memory_evidence_snapshot", None)
        if callable(setter):
            setter(memory_evidence_packet)
        return {
            "similar_success_rate_definition": (
                "fraction_of_retrieved_records_with_validated_positive_full_"
                "or_legacy_success_outcome"
            ),
            "similar_success_rate": action_success,
            "similar_count": len(similar),
            "support_status": "supported" if similar else "no_support",
            "similar_experiences": [
                self._summarize_similar_experience(item) for item in similar
            ],
            "vector_similar_count": len(vector_similar),
            "vector_similar_experiences": [
                self._summarize_vector_similar_experience(item)
                for item in vector_similar
            ],
            "historical_success_rates": success_rates,
            "memory_scope": memory_scope,
            "snapshot_retrieval": snapshot_audit,
            "memory_evidence_packet": memory_evidence_packet,
        }
    def _build_basin_regime_profile(self, task: Task) -> Dict[str, Any]:
        profile = BasinRegimeProfiler().profile_task(task)
        constraints = task.config.constraints or {}
        representation = constraints.get("basin_representation")
        if not isinstance(representation, dict):
            return profile

        basin_id = str(representation.get("basin_id") or "").strip()
        if basin_id:
            expected_signature = hashlib.sha256(
                basin_id.encode("utf-8")
            ).hexdigest()[:12]
            actual_signature = str(profile.get("basin_signature") or "")
            if actual_signature not in {"", "unknown", expected_signature}:
                gaps = list(profile.get("evidence_gaps") or [])
                gaps.append(
                    {
                        "type": "basin_representation_signature_mismatch",
                        "expected_basin_id": basin_id,
                        "expected_signature": expected_signature,
                        "actual_signature": actual_signature,
                    }
                )
                profile["evidence_gaps"] = gaps
                return profile

        raw_embedding = representation.get("continuous_embedding")
        try:
            embedding = coerce_hydrologic_vector(raw_embedding or {})
        except ValueError:
            projection: Dict[str, float] = {}
            if isinstance(raw_embedding, dict):
                for key in (
                    "context_map_x",
                    "context_map_y",
                    "response_map_x",
                    "response_map_y",
                ):
                    try:
                        value = float(raw_embedding.get(key))
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(value):
                        projection[key] = value
            gaps = list(profile.get("evidence_gaps") or [])
            if len(projection) == 4:
                attribute_summary = (
                    dict(profile.get("attribute_summary") or {})
                    if isinstance(profile.get("attribute_summary"), dict)
                    else {}
                )
                for key, value in projection.items():
                    attribute_summary[f"{key}_mean"] = value
                profile["attribute_summary"] = attribute_summary
                profile["continuous_basin_representation"] = {
                    "schema_version": 1,
                    "vector_schema": "basin_multiview_projection_v1",
                    "basin_id": basin_id,
                    "embedding": projection,
                    "source": representation.get("source"),
                    "role": "projection_only",
                    "retrieval_eligible": False,
                    "hard_cluster_labels_used": False,
                }
                gaps.append(
                    {
                        "type": "projection_only_not_eligible_for_frozen_vector_retrieval",
                        "available_fields": sorted(projection),
                        "required_vector_schema": HYDROLOGIC_VECTOR_SCHEMA,
                    }
                )
            else:
                gaps.append(
                    {
                        "type": "incomplete_continuous_basin_representation",
                        "available_fields": (
                            sorted(raw_embedding) if isinstance(raw_embedding, dict) else []
                        ),
                        "required_fields": list(HYDROLOGIC_VECTOR_COLUMNS),
                    }
                )
            profile["evidence_gaps"] = gaps
            profile["context_cluster"] = representation.get("context_cluster")
            profile["response_cluster"] = representation.get("response_cluster")
            profile["hard_cluster_role"] = "stratification_only"
            return profile

        attribute_summary = (
            dict(profile.get("attribute_summary") or {})
            if isinstance(profile.get("attribute_summary"), dict)
            else {}
        )
        for key, value in embedding.items():
            attribute_summary[f"{key}_mean"] = value
        profile["attribute_summary"] = attribute_summary
        profile["continuous_basin_representation"] = {
            "schema_version": 2,
            "vector_schema": HYDROLOGIC_VECTOR_SCHEMA,
            "basin_id": basin_id,
            "embedding": embedding,
            "source": representation.get("source"),
            "role": "hydrologic_knn",
            "retrieval_eligible": True,
            "hard_cluster_labels_used": False,
        }
        profile["context_cluster"] = representation.get("context_cluster")
        profile["response_cluster"] = representation.get("response_cluster")
        profile["hard_cluster_role"] = "stratification_only"
        return profile
    def _strict_basin_memory_enabled(self, task: Task) -> bool:
        constraints = task.config.constraints or {}
        strict = str(constraints.get("strict_basin_memory") or "").strip().lower()
        if strict not in {"1", "true", "yes", "on"}:
            return False
        value = str(constraints.get("allow_incomplete_memory_evidence") or "").strip().lower()
        if value in {"1", "true", "yes", "on"}:
            return False
        data_config = task.config.data_config if task.config else None
        return bool(data_config and data_config.basin_file)

    def _load_frozen_vector_experiences(
        self,
        task: Task,
        basin_profile: Dict[str, Any],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        protocol = experiment_protocol_from_constraints(
            task.config.constraints,
            strict=True,
        )
        if protocol.memory_scope != "frozen_vector":
            raise ValueError("frozen memory retrieval requires memory_scope=frozen_vector")
        manifest_path = self.settings.resolve_project_path(
            protocol.memory_snapshot_path
        )
        if manifest_path is None:
            raise ValueError("frozen memory retrieval requires memory_snapshot_path")
        cache_key = (
            str(Path(manifest_path).expanduser().resolve()),
            protocol.history_snapshot_id,
        )
        snapshot_cache = getattr(self, "_hydrologic_memory_snapshots", None)
        if not isinstance(snapshot_cache, dict):
            snapshot_cache = {}
            self._hydrologic_memory_snapshots = snapshot_cache
        snapshot = snapshot_cache.get(cache_key)
        if snapshot is None:
            snapshot = HydrologicMemorySnapshot(
                manifest_path,
                expected_snapshot_id=protocol.history_snapshot_id,
            )
            snapshot_cache[cache_key] = snapshot
        if protocol.memory_source_selection:
            from hydroautoscientist.memory.source_selection import validate_selected_snapshot

            validate_selected_snapshot(snapshot, protocol.memory_source_selection)
        query_vector = vector_from_basin_profile(basin_profile)
        experiences = snapshot.query(
            query_vector,
            top_k=protocol.memory_top_k,
            max_per_basin=protocol.memory_max_per_basin,
            applicability=protocol.memory_applicability or None,
            query_context=((task.config.constraints or {}).get("basin_representation", {}).get("source") or {}),
            query_basin_id=str(
                (task.config.constraints or {})
                .get("basin_representation", {})
                .get("basin_id", "")
            ),
        )
        return experiences, dict(snapshot.last_query_audit)

    def _load_value_guided_experiences(
        self,
        memories: List[ExperienceMemory],
    ) -> List[Dict[str, Any]]:
        return load_deduplicated_experiences(memories)

    def _value_guided_experience_memories(
        self,
        task: Task,
        scope: Optional[str] = None,
    ) -> List[ExperienceMemory]:
        config = getattr(task, "config", None)
        constraints = getattr(config, "constraints", {}) or {}
        protocol = experiment_protocol_from_constraints(constraints)
        memory_scope = scope or (protocol.memory_scope if protocol.enabled else "combined")
        memories: List[ExperienceMemory] = []
        seen_paths = set()
        if task.workspace_path is not None:
            local_path = ArtifactPaths.for_task(
                task.workspace_path,
                workspace_root=self._workspace_root_for_task(task.workspace_path),
            ).experiences_path()
            memories.append(ExperienceMemory(local_path))
            seen_paths.add(str(local_path.resolve()))
        memory_disabled = bool(
            config is not None and self._historical_memory_mode(task) == "disabled"
        )
        if memory_scope != "combined" or memory_disabled:
            return memories
        settings = getattr(self, "settings", None)
        workspace_path = getattr(settings, "workspace_path", None)
        if workspace_path is not None:
            global_path = Path(workspace_path) / "memory" / "global_experiences.jsonl"
            resolved = str(global_path.resolve())
            if resolved not in seen_paths:
                memories.append(ExperienceMemory(global_path))
        return memories

    def _action_success_rate_from_experiences(
        self,
        experiences: List[Dict[str, Any]],
        action_type: str,
        *,
        architecture_family: Optional[str] = None,
    ) -> Optional[float]:
        action = str(action_type or "").strip().lower()
        expected_family = str(architecture_family or "").strip().lower()
        matches: List[Dict[str, Any]] = []
        seen = set()
        for entry in experiences:
            identity = str(
                entry.get("canonical_experience_hash")
                or experience_identity_key(entry)
            )
            if identity in seen:
                continue
            seen.add(identity)
            entry_action = (entry.get("action") or {}).get("action_type")
            if str(entry_action or "").strip().lower() != action:
                continue
            if expected_family:
                family = (entry.get("architecture") or {}).get(
                    "architecture_family"
                )
                if str(family or "").strip().lower() != expected_family:
                    continue
            matches.append(entry)
        if not matches:
            return None
        successes = sum(
            1
            for entry in matches
            if outcome_label_is_success(entry.get("outcome_label"))
        )
        return round(successes / len(matches), 4)

    def _combined_action_success_rate(
        self,
        memories: List[ExperienceMemory],
        action_type: str,
        *,
        architecture_family: Optional[str] = None,
    ) -> Optional[float]:
        return self._action_success_rate_from_experiences(
            self._load_value_guided_experiences(memories),
            action_type,
            architecture_family=architecture_family,
        )

    def _find_similar_value_guided_experiences(
        self,
        memories: List[ExperienceMemory],
        *,
        task_profile: Dict[str, Any],
        architecture: Dict[str, Any],
        curve_features: Dict[str, Any],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        combined: List[Dict[str, Any]] = []
        seen = set()
        for memory in memories:
            for item in memory.find_similar_experiences(
                task_profile=task_profile,
                architecture=architecture,
                curve_features=curve_features,
                top_k=top_k,
            ):
                dedupe_key = str(
                    item.get("canonical_experience_hash")
                    or experience_identity_key(item)
                )
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                combined.append(item)
        return sorted(
            combined,
            key=lambda item: float(item.get("similarity") or 0.0),
            reverse=True,
        )[: max(0, top_k)]

    def _find_vector_similar_value_guided_experiences(
        self,
        memories: List[ExperienceMemory],
        *,
        task_profile: Dict[str, Any],
        architecture: Dict[str, Any],
        curve_features: Dict[str, Any],
        top_k: int,
    ) -> List[Dict[str, Any]]:
        query = {
            "task_profile": task_profile,
            "architecture": architecture,
            "curve_features": curve_features,
        }
        combined: List[Dict[str, Any]] = []
        seen = set()
        for memory in memories:
            for item in memory.find_similar_by_vector(query, top_k=top_k):
                dedupe_key = str(
                    item.get("canonical_experience_hash")
                    or experience_identity_key(item)
                )
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                combined.append(item)
        return sorted(
            combined,
            key=lambda item: float(item.get("vector_similarity") or 0.0),
            reverse=True,
        )[: max(0, top_k)]
    def _attach_learned_value_prediction(
        self,
        *,
        task: Task,
        iteration: int,
        architecture: Dict[str, Any],
        evidence: Dict[str, Any],
        memory_support: Dict[str, Any],
        planner_policy_output: Optional[Dict[str, Any]],
        selected_action: Optional[Dict[str, Any]] = None,
    ) -> Optional[Path]:
        if self._historical_memory_mode(task) == "disabled":
            return None
        protocol = experiment_protocol_from_constraints(task.config.constraints)
        if protocol.enabled and protocol.memory_scope == "frozen_vector":
            basin_profile = (task.config.constraints or {}).get(
                "basin_regime_profile"
            )
            if not isinstance(basin_profile, dict):
                basin_profile = self._build_basin_regime_profile(task)
            experiences, _ = self._load_frozen_vector_experiences(
                task,
                basin_profile,
            )
        else:
            memories = self._value_guided_experience_memories(
                task,
                scope=protocol.memory_scope if protocol.enabled else "combined",
            )
            experiences = self._load_value_guided_experiences(memories)
        if not experiences:
            return None
        learned_estimator = LearnedValueEstimator.train(experiences)
        model_path = self._write_json_artifact(
            task,
            f"learned_value_model_iter_{iteration:03d}.json",
            learned_estimator.model,
        )
        prediction = learned_estimator.predict(
            evidence=evidence,
            action=self._selected_candidate_action(
                planner_policy_output,
                selected_action=selected_action,
            ),
            architecture=self._build_value_architecture_signature(architecture),
        )
        if model_path:
            prediction["model_path"] = self._relative_to_task(task, model_path)
        prediction["memory_scope"] = (
            protocol.memory_scope if protocol.enabled else "combined"
        )
        memory_support["learned_value_prediction"] = prediction
        return model_path
    def _summarize_similar_experience(self, experience: Dict[str, Any]) -> Dict[str, Any]:
        action = experience.get("action") if isinstance(experience.get("action"), dict) else {}
        evaluator_output = experience.get("evaluator_output") if isinstance(experience.get("evaluator_output"), dict) else {}
        return {
            "experience_id": experience.get("experience_id"),
            "canonical_experience_hash": experience.get(
                "canonical_experience_hash"
            ),
            "similarity": experience.get("similarity"),
            "memory_retrieval": experience.get("memory_retrieval"),
            "action_type": action.get("action_type"),
            "outcome_label": experience.get("outcome_label"),
            "path_value": evaluator_output.get("path_value"),
            "decision": evaluator_output.get("decision"),
        }

    def _summarize_vector_similar_experience(self, experience: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "experience_id": experience.get("experience_id"),
            "canonical_experience_hash": experience.get(
                "canonical_experience_hash"
            ),
            "vector_similarity": experience.get("vector_similarity"),
            "memory_retrieval": experience.get("memory_retrieval"),
            "action_type": experience.get("action_type") or (experience.get("action") or {}).get("action_type"),
            "outcome_label": experience.get("outcome_label"),
            "path_value": experience.get("path_value") or (experience.get("evaluator_output") or {}).get("path_value"),
            "decision": (experience.get("evaluator_output") or {}).get("decision"),
        }

    def _append_workflow_memory_entry_best_effort(
        self,
        *,
        task: Task,
        architecture: Dict[str, Any],
        experiment_settings: Dict[str, Any],
        evaluation: Dict[str, Any],
        tuning_metadata: Optional[Dict[str, Any]],
        path_info: Dict[str, Any],
    ) -> Optional[Path]:
        try:
            return self._memory_store.append_entry(
                task=task,
                architecture=architecture,
                experiment_settings=experiment_settings,
                evaluation=evaluation,
                tuning_metadata=tuning_metadata,
                path_info=path_info,
            )
        except (TimeoutError, OSError) as exc:
            warning = self._record_nonfatal_memory_write_warning(
                task,
                operation="workflow_memory_append",
                exc=exc,
            )
            evaluation["memory_write_warning"] = warning
            return None

    def _finalize_workflow_memory_best_effort(
        self,
        task: Task,
    ) -> Optional[Dict[str, Any]]:
        """Keep auxiliary memory finalization from invalidating a completed task."""

        try:
            return self._memory_store.finalize_task_selection_status(task)
        except (TimeoutError, OSError) as exc:
            self._record_nonfatal_memory_write_warning(
                task,
                operation="workflow_memory_finalize",
                exc=exc,
            )
            return None

    def _record_nonfatal_memory_write_warning(
        self,
        task: Optional[Task],
        *,
        operation: str,
        exc: BaseException,
    ) -> Dict[str, Any]:
        warning = {
            "operation": operation,
            "type": self._memory_write_warning_type(exc),
            "message": str(exc),
            "created_at": datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
        }
        if task is not None and getattr(task, "config", None) is not None:
            constraints = task.config.constraints or {}
            constraints["latest_memory_write_warning"] = warning
            task.config.constraints = constraints
        return warning

    @staticmethod
    def _memory_write_warning_type(exc: BaseException) -> str:
        message = str(exc).lower()
        if isinstance(exc, TimeoutError) or "timed out acquiring memory lock" in message:
            return "memory_lock_timeout"
        return "memory_write_error"

    def _append_value_guided_experience(
        self,
        *,
        task: Task,
        architecture: Dict[str, Any],
        evidence: Dict[str, Any],
        value_output: Dict[str, Any],
        eval_result: Dict[str, Any],
        exp_result: Dict[str, Any],
        planner_policy_output: Optional[Dict[str, Any]],
        selected_action: Optional[Dict[str, Any]] = None,
    ) -> Optional[Path]:
        if task.workspace_path is None:
            return None
        paths = ArtifactPaths.for_task(task.workspace_path, workspace_root=self._workspace_root_for_task(task.workspace_path))
        memory = ExperienceMemory(paths.experiences_path())
        action = self._selected_candidate_action(planner_policy_output, selected_action=selected_action)
        lifecycle = self._memory_action_lifecycle(memory, evidence, value_output, eval_result)
        experience = ExperienceRecord(
            task_id=task.id,
            task_name=task.name,
            task_profile=self._build_task_profile(task),
            basin_regime_profile=self._build_basin_regime_profile(task),
            architecture=self._build_value_architecture_signature(architecture),
            data_conditions=self._build_data_conditions(task),
            state={
                "path_id": evidence.get("path_id"),
                "architecture_signature": self._architecture_signature_text(architecture),
            },
            action=action,
            early_evidence={
                **dict(evidence.get("metric_snapshot") or {}),
                **dict(evidence.get("curve_features") or {}),
                **dict(evidence.get("physics_diagnostics") or {}),
            },
            final_outcome=eval_result.get("metrics") or {},
            evaluator_output={
                "path_value": value_output.get("path_value"),
                "decision": value_output.get("decision"),
                "workflow_decision": eval_result.get("decision"),
            },
            outcome_label=self._value_guided_outcome_label(value_output, eval_result, evidence=evidence),
            budget_stage=evidence.get("budget_stage"),
            future_performance=evidence.get("future_performance") or {},
            promotion=evidence.get("promotion") or {},
            checkpoint_reused=exp_result.get("checkpoint_reused"),
        ).model_dump(exclude_none=True)
        evidence_artifacts = evidence.get("artifacts") if isinstance(evidence.get("artifacts"), dict) else {}
        experience.update(
            {
                "evidence_id": evidence.get("evidence_id"),
                "source_evidence_id": evidence.get("source_evidence_id"),
                "execution_mode": evidence.get("execution_mode") or "unknown",
                "independent_sample": bool(evidence.get("independent_sample", False)),
                "effective_config_hash": evidence.get("effective_config_hash"),
                "run_dir": evidence.get("run_dir") or evidence_artifacts.get("run_dir"),
                "training_context": {
                    key: evidence.get(key) for key in (
                        "target_full_epochs", "observed_epochs", "metric_split",
                        "selected_checkpoint_epoch", "execution_mode",
                    )
                },
                **lifecycle,
            }
        )
        if evidence.get("failure"):
            experience["failure"] = evidence.get("failure")
        fingerprint_payload = self._build_value_guided_fingerprint_payload(
            task=task,
            architecture=architecture,
            action=action,
            exp_result=exp_result,
        )
        fingerprint = make_experiment_fingerprint(fingerprint_payload)
        experience["experiment_fingerprint"] = fingerprint
        experience["canonical_experience_hash"] = canonical_experience_hash(experience)
        experience["experience_id"] = memory.add_experience(experience)
        mechanism_rows = self._record_mechanism_evidence_if_applicable(
            memory=memory,
            task=task,
            architecture=architecture,
            evidence=evidence,
            exp_result=exp_result,
            experience=experience,
        )
        memory.add_fingerprint(fingerprint, fingerprint_payload)
        config_fingerprint = str(
            (exp_result.get("experiment_signature") or {}).get("fingerprint")
            or ""
        ).strip()
        config_metrics = (
            eval_result.get("metrics")
            if isinstance(eval_result.get("metrics"), dict)
            else {}
        )
        if config_fingerprint and config_metrics and not exp_result.get("repeat_config_blocked"):
            memory.add_fingerprint(
                config_fingerprint,
                {
                    "fingerprint_kind": "training_config",
                    "task_id": task.id,
                    "task_name": task.name,
                    "experiment_id": exp_result.get("experiment_id"),
                    "architecture": dict(architecture or {}),
                    "experiment_settings": dict(exp_result.get("training_setup") or {}),
                    "training_setup": dict(exp_result.get("training_setup") or {}),
                    "path_info": {
                        "path_id": evidence.get("path_id"),
                        "iteration": evidence.get("iteration"),
                    },
                    "evaluation": {"metrics": dict(config_metrics)},
                    "run_dir": exp_result.get("run_dir"),
                },
            )
        if self._current_retention_policy().write_meta_learner_dataset:
            meta_learner_store = getattr(self, "_meta_learner_store", None)
            if meta_learner_store is None:
                meta_learner_store = MetaLearnerStore(self._workspace_root_for_task(task.workspace_path))
                self._meta_learner_store = meta_learner_store
            meta_evidence = dict(evidence)
            meta_evidence.update(lifecycle)
            try:
                meta_learner_store.append_iteration_record(
                    task=task,
                    architecture=architecture,
                    evidence=meta_evidence,
                    value_output=value_output,
                    eval_result=eval_result,
                    action=action,
                    experiment_fingerprint=fingerprint,
                )
            except (TimeoutError, OSError) as exc:
                self._record_nonfatal_memory_write_warning(
                    task,
                    operation="meta_learner_memory_append",
                    exc=exc,
                )
        architecture_signature = self._architecture_signature_text(architecture)
        self._append_proxy_full_calibration_pairs(
            memory,
            evidence=evidence,
            architecture_signature=architecture_signature,
            task=task,
        )
        self._append_global_value_guided_experience(
            experience,
            task=task,
            evidence=evidence,
            architecture_signature=architecture_signature,
            mechanism_rows=mechanism_rows,
        )
        return memory.experience_path

    def _memory_action_lifecycle(
        self,
        memory: ExperienceMemory,
        evidence: Dict[str, Any],
        value_output: Dict[str, Any],
        eval_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        path_history = evidence.get("path_history") if isinstance(evidence.get("path_history"), dict) else {}
        executed_action = str(
            evidence.get("executed_action") or path_history.get("decision_type") or "initial_design"
        ).strip().lower()
        recommended_action = str(
            eval_result.get("recommended_next_action")
            or value_output.get("decision")
            or eval_result.get("decision")
            or "unknown"
        ).strip().lower()
        parent_evidence_id = evidence.get("parent_evidence_id") or evidence.get("source_evidence_id")
        parent_path_id = path_history.get("parent_path_id")
        if not parent_evidence_id and parent_path_id:
            for previous in reversed(memory.load_experiences()):
                if (previous.get("state") or {}).get("path_id") == parent_path_id:
                    parent_evidence_id = previous.get("evidence_id")
                    break
        return {
            "recommended_action": recommended_action,
            "executed_action": executed_action,
            "parent_evidence_id": parent_evidence_id,
            "intervention_executed": executed_action == "redesign",
        }

    def _append_proxy_full_calibration_pairs(
        self,
        memory: ExperienceMemory,
        *,
        evidence: Dict[str, Any],
        architecture_signature: str,
        task: Optional[Task] = None,
    ) -> None:
        for pair in matched_continuation_pairs(
            memory.load_experiences(), evidence=evidence,
            architecture_signature=architecture_signature,
        ):
            if task is not None:
                pair.update(self._proxy_full_calibration_scope(task))
            memory.add_proxy_full_pair(pair)

    def _build_value_guided_fingerprint_payload(
        self,
        *,
        task: Task,
        architecture: Dict[str, Any],
        action: Dict[str, Any],
        exp_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        data_config = task.config.data_config
        training_setup = exp_result.get("training_setup") if isinstance(exp_result.get("training_setup"), dict) else {}
        if not training_setup:
            training_setup = exp_result.get("training_config") if isinstance(exp_result.get("training_config"), dict) else {}
        return build_experiment_fingerprint_payload(
            task_id=task.id,
            dataset_split={
                "dataset": data_config.dataset,
                "basin_file": str(data_config.basin_file) if data_config.basin_file else None,
                "train_start_date": data_config.train_start_date,
                "train_end_date": data_config.train_end_date,
                "validation_start_date": data_config.validation_start_date,
                "validation_end_date": data_config.validation_end_date,
                "test_start_date": data_config.test_start_date,
                "test_end_date": data_config.test_end_date,
            },
            architecture=self._build_value_architecture_signature(architecture),
            action=action,
            training_config=training_setup,
            random_seed=training_setup.get("seed") or exp_result.get("seed"),
        )

    def _record_mechanism_evidence_if_applicable(
        self,
        *,
        memory: ExperienceMemory,
        task: Task,
        architecture: Dict[str, Any],
        evidence: Dict[str, Any],
        exp_result: Dict[str, Any],
        experience: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Append full-run mechanism-metric evidence for an intervention that
        descends from a parent evidence record (autonomous memory accretion).

        Only full-run evidence with reliable physics diagnostics and an
        identifiable parent contributes rows. Returns the appended rows so the
        caller can mirror them into the global store; transient failures are
        recorded as nonfatal memory warnings.
        """
        rows: List[Dict[str, Any]] = []
        try:
            arm = derive_mechanism_arm(architecture)
            source_evidence_id = evidence.get("source_evidence_id")
            physics = evidence.get("physics_diagnostics") or {}
            if (
                not arm
                or not source_evidence_id
                or str(evidence.get("budget_stage") or "").strip().lower() != "full_run"
                or not isinstance(physics, dict)
                or physics.get("reliable") is False
                or str(physics.get("status") or "").strip().lower() == "unavailable"
            ):
                return rows
            parent = self._find_experience_by_evidence_id(
                memory, str(source_evidence_id)
            )
            if parent is None:
                return rows
            parent_physics = parent.get("early_evidence") or {}
            parent_physics = parent_physics if isinstance(parent_physics, dict) else {}
            seed = (
                (exp_result.get("training_setup") or {}).get("seed")
                or exp_result.get("seed")
            )
            if seed is None:
                return rows
            profile = experience.get("basin_regime_profile") or {}
            profile = profile if isinstance(profile, dict) else {}
            representation = profile.get("continuous_basin_representation") or {}
            representation = representation if isinstance(representation, dict) else {}
            basin_id = str(representation.get("basin_id") or "").strip()
            if not basin_id:
                return rows
            embedding = representation.get("embedding") or {}
            if not isinstance(embedding, dict):
                embedding = {}
            config_family_hash = self._config_family_hash_from_setup(exp_result)
            response_cluster = str(profile.get("response_cluster") or "").strip()
            for key in PHYSICS_METRIC_KEYS:
                child_value = _finite_float_value(physics.get(key))
                parent_value = _finite_float_value(parent_physics.get(key))
                if child_value is None or parent_value is None:
                    continue
                rows.append(
                    {
                        "basin_id": basin_id,
                        "arm": arm,
                        "metric": f"abs_{key}",
                        "seed": str(seed),
                        "improved": bool(abs(child_value) < abs(parent_value)),
                        "stage": "full_run",
                        "config_family_hash": config_family_hash,
                        "basin_vector": embedding or None,
                        "response_cluster": response_cluster or None,
                        "cluster_consensus": None,
                        "experience_id": experience.get("experience_id"),
                        "parent_experience_id": parent.get("experience_id"),
                        "label_rule": dict(DEFAULT_MECHANISM_LABEL_RULE),
                    }
                )
            for row in rows:
                memory.record_mechanism_evidence(row)
        except Exception as exc:
            self._record_nonfatal_memory_write_warning(
                task,
                operation="mechanism_evidence_append",
                exc=exc,
            )
            return []
        return rows

    @staticmethod
    def _find_experience_by_evidence_id(
        memory: ExperienceMemory,
        evidence_id: str,
    ) -> Optional[Dict[str, Any]]:
        expected = str(evidence_id or "").strip()
        if not expected:
            return None
        for entry in reversed(memory.load_experiences()):
            if str(entry.get("evidence_id") or "").strip() == expected:
                return entry
        return None

    @staticmethod
    def _config_family_hash_from_setup(exp_result: Dict[str, Any]) -> str:
        """Hash a training configuration excluding seed and runtime-only keys.

        This is the ``same experiment family`` identity used to decide whether
        multiple seeds are genuine repeats of one configuration. It mirrors
        ``TrainingRunner.immutable_config_hash`` intent without reading config
        files on every write.
        """
        setup = exp_result.get("training_setup")
        if not isinstance(setup, dict) or not setup:
            setup = exp_result.get("training_config")
        if not isinstance(setup, dict) or not setup:
            return ""
        runtime_keys = {
            "seed",
            "run_dir",
            "checkpoint_path",
            "experiment_name",
            "budget_stage",
            "budget_label",
            "budget_source",
            "budget_rationale",
            "save_weights_every",
            "validate_every",
            "number_of_basins",
            "basin_file",
            "train_basin_file",
            "validation_basin_file",
            "test_basin_file",
            "package_version",
        }
        stable = {
            str(key): value
            for key, value in setup.items()
            if str(key) not in runtime_keys and value is not None
        }
        payload = json.dumps(
            stable,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def _append_global_value_guided_experience(
        self,
        experience: Dict[str, Any],
        *,
        task: Optional[Task] = None,
        evidence: Optional[Dict[str, Any]] = None,
        architecture_signature: Optional[str] = None,
        mechanism_rows: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[Path]:
        settings = getattr(self, "settings", None)
        workspace_path = getattr(settings, "workspace_path", None)
        if workspace_path is None:
            return None
        memory = ExperienceMemory(Path(workspace_path) / "memory" / "global_experiences.jsonl")
        try:
            memory.add_experience(dict(experience))
            for row in mechanism_rows or ():
                memory.record_mechanism_evidence(row)
            if evidence is not None and architecture_signature:
                self._append_proxy_full_calibration_pairs(
                    memory,
                    evidence=evidence,
                    architecture_signature=architecture_signature,
                    task=task,
                )
        except (TimeoutError, OSError) as exc:
            self._record_nonfatal_memory_write_warning(
                task,
                operation="global_value_guided_experience",
                exc=exc,
            )
            return None
        return memory.experience_path

    def _selected_candidate_action(
        self,
        planner_policy_output: Optional[Dict[str, Any]],
        *,
        selected_action: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if isinstance(selected_action, dict) and selected_action.get("action_type"):
            return {
                "action_type": selected_action.get("action_type"),
                "content": selected_action.get("description") or selected_action.get("target_component"),
            }
        if not planner_policy_output:
            return {"action_type": "fine_tune", "content": "current_workflow_iteration"}
        selected = planner_policy_output.get("selected_default_action")
        for action in planner_policy_output.get("candidate_actions") or []:
            if action.get("action_id") == selected:
                return {"action_type": action.get("action_type"), "content": action.get("description")}
        return {"action_type": "fine_tune", "content": "current_workflow_iteration"}

    def _build_task_profile(self, task: Task) -> Dict[str, Any]:
        return {
            "target": task.config.task_type,
            "dataset": task.config.data_config.dataset,
            "time_step": task.config.time_scale,
            "forecast_horizon": task.config.time_scale,
        }

    def _build_data_conditions(self, task: Task) -> Dict[str, Any]:
        data_config = task.config.data_config
        dynamic_inputs = [str(item).lower() for item in (data_config.dynamic_inputs or [])]
        static_attributes = list(data_config.static_attributes or [])
        return {
            "has_precipitation": any("prcp" in item or "precip" in item for item in dynamic_inputs),
            "has_temperature": any("temp" in item or "tmax" in item or "tmin" in item for item in dynamic_inputs),
            "has_pet": any("pet" in item for item in dynamic_inputs),
            "has_static_attributes": bool(static_attributes),
        }

    def _build_value_architecture_signature(self, architecture: Dict[str, Any]) -> Dict[str, Any]:
        source = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
        source = source if isinstance(source, dict) else {}
        normalized = normalize_architecture_signature(source)
        graph_hash = architecture_graph_hash(architecture)
        return {
            **({"canonical_graph_hash": graph_hash} if graph_hash else {}),
            "architecture_family": normalized["architecture_family"],
            "data_driven_backbone": normalized["data_driven_backbone"],
            "conceptual_module": normalized["conceptual_module"],
            "physics_formula": normalized["physics_formula"],
            "coupling_strategy": normalized["coupling_strategy"],
            "physics_module": normalized["physics_module_type"],
            "coupling_level": normalized["coupling_level"],
            "coupling_object": normalized["coupling_object"],
            "coupling_constraint_type": normalized["coupling_constraint_type"],
            "generation_mode": (source.get("module_plan") or architecture.get("module_plan") or {}).get("generation_mode"),
        }

    def _architecture_signature_text(self, architecture: Dict[str, Any]) -> str:
        graph_hash = architecture_graph_hash(architecture)
        if graph_hash:
            return "hydrograph_" + graph_hash
        signature = self._build_value_architecture_signature(architecture)
        display_keys = [
            "data_driven_backbone",
            "conceptual_module",
            "physics_formula",
            "coupling_strategy",
            "generation_mode",
        ]
        return "_".join(
            str(signature.get(key) or "").strip().lower()
            for key in display_keys
            if str(signature.get(key) or "").strip()
        )

    def _architecture_display_name(self, architecture: Dict[str, Any]) -> str:
        signature = self._build_value_architecture_signature(architecture)
        display_keys = [
            "data_driven_backbone",
            "conceptual_module",
            "physics_formula",
            "coupling_strategy",
        ]
        values = [str(signature.get(key) or "").strip().lower() for key in display_keys]
        if not any(value and value != "none" for value in values):
            return ""
        return "_".join(value for value in values if value)

    def _architecture_tree_id(self, architecture: Dict[str, Any]) -> str:
        graph_hash = architecture_graph_hash(architecture)
        if graph_hash:
            return "hydrograph_" + graph_hash
        display_name = self._architecture_display_name(architecture)
        if not display_name:
            return ""
        return self._slug_text(display_name, fallback="architecture")[:120]

    @staticmethod
    def _slug_text(value: Any, *, fallback: str = "item") -> str:
        slug = re.sub(r"[^a-zA-Z0-9_]+", "_", str(value or "")).strip("_").lower()
        return slug or fallback

    @staticmethod
    def _legacy_architecture_signature_text(architecture: Dict[str, Any]) -> str:
        source = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
        family = source.get("architecture_type") or source.get("architecture_family") or "unknown"
        data_driven = source.get("data_driven_model") if isinstance(source.get("data_driven_model"), dict) else {}
        backbone = data_driven.get("model_type") or source.get("data_driven_backbone") or "none"
        return f"{family}_{backbone}".strip().lower()

    def _value_guided_outcome_label(
        self,
        value_output: Dict[str, Any],
        eval_result: Dict[str, Any],
        evidence: Optional[Dict[str, Any]] = None,
    ) -> str:
        evidence = evidence or {}
        if self._evidence_has_failure(evidence):
            failure = evidence.get("failure") if isinstance(evidence.get("failure"), dict) else {}
            if failure.get("is_scientific_failure") or failure.get("failure_category") == "scientific_failure":
                return "failed_scientific_hypothesis"
            return "failed_engineering_execution"
        evidence_role = str(evidence.get("evidence_role") or "").strip()
        if evidence_role == "historical_duplicate_reference":
            return "duplicate_reference"
        if evidence_role == "historical_duplicate_reference_missing_metrics":
            return "inconclusive"
        budget_stage = str(
            evidence.get("budget_stage") or evidence.get("run_level") or ""
        ).strip().lower()
        metric_snapshot = (
            evidence.get("metric_snapshot")
            if isinstance(evidence.get("metric_snapshot"), dict)
            else eval_result.get("metrics")
            if isinstance(eval_result.get("metrics"), dict)
            else {}
        )
        if budget_stage == "full_run" and _is_real_number(metric_snapshot.get("NSE")):
            return (
                "validated_full_positive"
                if float(metric_snapshot["NSE"]) >= POSITIVE_FULL_NSE_FLOOR
                else "validated_full_nonpositive"
            )
        executed_action = str(
            evidence.get("executed_action")
            or (evidence.get("path_history") or {}).get("decision_type")
            or ""
        ).strip().lower()
        decision = str(value_output.get("decision") or "").strip().lower()
        workflow_decision = str(eval_result.get("decision") or "").strip().lower()
        if executed_action == "redesign":
            return "redesign_evaluated"
        if decision in {"local_redesign", "global_redesign", "add_physics_constraint"} or workflow_decision == "redesign":
            return "redesign_recommended"
        if decision == "continue_fine_tune" or workflow_decision == "fine_tune":
            return "continuation_evaluated" if executed_action == "fine_tune" else "continuation_recommended"
        if decision == "fix_engineering_failure":
            return "failed_engineering_execution"
        if decision == "prune":
            return "low_value_pruned"
        return "inconclusive"

    def _search_status_from_value_decision(self, decision: Any) -> str:
        decision_text = str(decision or "").strip()
        if decision_text == "prune":
            return "pruned"
        if decision_text == "stop":
            return "stopped"
        if decision_text == "fix_engineering_failure":
            return "failed"
        if decision_text in {"local_redesign", "global_redesign", "add_physics_constraint"}:
            return "redesigned"
        return "evaluated"

    def _search_status_from_evidence(
        self,
        *,
        evidence: Dict[str, Any],
        value_decision: Any,
        search_node: Dict[str, Any],
    ) -> str:
        run_level = str((evidence or {}).get("run_level") or "").strip().lower()
        budget_stage = str((evidence or {}).get("budget_stage") or "").strip().lower()
        evidence_role = str((evidence or {}).get("evidence_role") or "").strip().lower()
        if run_level == "static_check":
            return "static_checked"
        if evidence_role == "historical_duplicate_reference":
            return "proxy_equivalent" if (evidence or {}).get("metric_snapshot") else "history_reference_missing_metrics"
        if run_level != "static_check" and self._evidence_has_failure(evidence or {}):
            if self._evidence_has_scientific_failure(evidence or {}):
                return self._search_status_from_value_decision(value_decision)
            failure_status = self._search_status_from_value_decision(value_decision)
            return "failed" if failure_status == "evaluated" else failure_status
        if run_level == "proxy_run" and budget_stage == EXTENDED_PROXY_STAGE:
            return "extended_proxy_evaluated"
        if search_node.get("node_type") == "architecture_hypothesis" and run_level == "proxy_run":
            return "proxy_evaluated"
        if run_level == "proxy_run":
            return "proxy_evaluated"
        if run_level == "full_run":
            return "full_evaluated"
        return self._search_status_from_value_decision(value_decision)

    def _proxy_evidence_allows_future_prediction(self, evidence: Dict[str, Any]) -> bool:
        if str((evidence or {}).get("run_level") or "").strip().lower() != "proxy_run":
            return False
        if self._evidence_has_failure(evidence or {}):
            return False
        role = str((evidence or {}).get("evidence_role") or "").strip().lower()
        if role.startswith("failed") or role.endswith("missing_metrics"):
            return False
        metrics = (evidence or {}).get("metric_snapshot") if isinstance((evidence or {}).get("metric_snapshot"), dict) else {}
        if _is_real_number(metrics.get("NSE")) or _is_real_number(metrics.get("nse")):
            return True
        val_nse = (((evidence or {}).get("curve_series") or {}).get("val_nse") or [])
        return any(_is_real_number(value) for value in val_nse)

    def _evidence_has_scientific_failure(self, evidence: Dict[str, Any]) -> bool:
        failure = (evidence or {}).get("failure")
        if isinstance(failure, dict):
            failure_category = str(failure.get("failure_category") or "").strip().lower()
            failure_type = str(failure.get("failure_type") or "").strip().lower()
            if failure.get("is_scientific_failure") is True:
                return True
            if failure_category == "scientific_failure" or failure_type == "scientific_failure":
                return True
        return str((evidence or {}).get("evidence_role") or "").strip().lower() == "failed_scientific_hypothesis"

    def _evidence_has_failure(self, evidence: Dict[str, Any]) -> bool:
        failure = (evidence or {}).get("failure")
        if isinstance(failure, dict) and failure:
            return True
        return str((evidence or {}).get("evidence_role") or "").strip().lower() in {
            "failed_execution",
            "failed_static_check",
            "failed_scientific_hypothesis",
        }

    def _value_guided_stop_reason(self, value_output: Dict[str, Any]) -> str:
        diagnosis = value_output.get("diagnosis") if isinstance(value_output.get("diagnosis"), dict) else {}
        if diagnosis.get("search_budget_exhausted"):
            return "search_budget_exhausted"
        return str(value_output.get("main_reason") or "value_guided_stop")

    def _apply_value_guided_planner_route(self, task: Task, value_output: Dict[str, Any]) -> None:
        decision = str((value_output or {}).get("decision") or "").strip()
        if decision not in {"add_physics_constraint", "local_redesign", "global_redesign"}:
            return
        constraints = task.config.constraints or {}
        replan_context = dict(constraints.get("planner_replan_context") or {})
        replan_context["value_guided_decision"] = decision
        replan_context["value_guided_path_value"] = value_output.get("path_value")
        replan_context["value_guided_value_confidence"] = value_output.get("value_confidence")
        replan_context["evaluator_signals"] = dict((value_output or {}).get("navigator_gain_signals") or {})
        replan_context["evaluator_diagnosis"] = dict((value_output or {}).get("diagnosis") or {})
        failure_attribution = replan_context["evaluator_diagnosis"].get("failure_attribution")
        if isinstance(failure_attribution, dict) and failure_attribution:
            replan_context["failure_attribution"] = dict(failure_attribution)
        replan_context["retry_instruction"] = (
            "Use the Evaluator value signals as diagnostic evidence only. "
            "Do not treat them as a concrete architecture target; Planner must choose legal candidates from the search space."
        )
        constraints["latest_evaluator_decision"] = "redesign"
        constraints["planner_replan_context"] = replan_context
        constraints["value_guided_planner_route_requested"] = True
        task.config.constraints = constraints

    @staticmethod
    def _replan_context_has_evaluator_route(context: Dict[str, Any]) -> bool:
        """Return whether a replan context carries Evaluator/Navigator routing facts."""

        if not isinstance(context, dict):
            return False
        return any(
            key in context
            for key in (
                "value_guided_decision",
                "value_guided_action_id",
                "navigator_redesign_request",
                "evaluator_signals",
                "evaluator_diagnosis",
                "failure_attribution",
            )
        )

    def _maybe_save_training_checkpoint_heartbeat(self, iteration: int) -> None:
        """Persist active runtime during long NH training without changing workflow phase."""
        latest_task = getattr(self, "_latest_task", None)
        if self._workflow_state is None or latest_task is None:
            return
        now = datetime.now()
        if (
            getattr(self, "_last_checkpoint_heartbeat_at", None) is not None
            and (now - self._last_checkpoint_heartbeat_at).total_seconds() < 60
        ):
            return
        try:
            self._save_workflow_checkpoint(
                task=latest_task,
                phase=getattr(self, "_current_checkpoint_phase", "experiment_started"),
                iteration=iteration,
                max_iterations=getattr(self, "_current_checkpoint_max_iterations", None),
                architecture=getattr(self, "_current_checkpoint_architecture", None),
                workflow_history=getattr(self, "_latest_workflow_history", []),
                eval_result=getattr(self, "_latest_eval_result", None),
                current_path_info=getattr(self, "_current_checkpoint_path_info", None),
                pending_path_decision_type=getattr(self, "_current_checkpoint_pending_decision", "initial_design"),
                status="running",
                incomplete_experiment_id=getattr(self, "_current_checkpoint_incomplete_experiment_id", None),
            )
        except OSError as exc:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"checkpoint heartbeat save failed: {exc}",
            )
            self._last_checkpoint_heartbeat_at = datetime.now()

    async def resume_workflow(
        self,
        task_name_or_path: str = "latest",
        progress_callback: Optional[Callable[[WorkflowState], None]] = None,
    ) -> Tuple[Task, Dict[str, Any]]:
        """Resume a previously interrupted workflow from a persisted checkpoint."""
        checkpoint = self._resolve_resume_checkpoint(task_name_or_path)
        if checkpoint.status in {"completed", "failed"}:
            task = self._load_task_from_workspace(
                checkpoint.workspace_path,
                fallback_task_id=str((checkpoint.task or {}).get("id") or ""),
            )
            return task, {
                "status": checkpoint.status,
                "error": f"Task is already {checkpoint.status}; resume is not allowed by default.",
                "total_iterations": checkpoint.iteration,
                "experiments_count": len(task.experiments),
                "history": checkpoint.workflow_history,
            }
        task = self._load_task_from_workspace(
            checkpoint.workspace_path,
            fallback_task_id=str((checkpoint.task or {}).get("id") or ""),
        )
        return await self.run_workflow(
            task_config=task.config,
            task_name=task.name,
            progress_callback=progress_callback,
            resume_checkpoint=checkpoint,
        )

    def get_resume_checkpoint(self, task_name_or_path: str = "latest") -> WorkflowCheckpoint:
        """Return the checkpoint that would be used for a resume command."""
        return self._resolve_resume_checkpoint(task_name_or_path)

    def _resolve_resume_checkpoint(self, task_name_or_path: str) -> WorkflowCheckpoint:
        """Resolve 'latest', a task name, or a task path to a checkpoint."""
        target = str(task_name_or_path or "latest")
        if target == "latest":
            checkpoint = self._checkpoint_store.find_latest_resumable()
            if checkpoint is not None:
                return checkpoint
            artifact = self._find_latest_artifact_resume_checkpoint()
            if artifact is not None:
                return artifact
            raise FileNotFoundError("No resumable task checkpoint found")

        task_workspace = Path(target)
        if not task_workspace.is_absolute():
            task_workspace = self.settings.tasks_path / target
        checkpoint = self._checkpoint_store.try_load(task_workspace)
        if checkpoint is not None:
            return checkpoint
        artifact = self._build_artifact_resume_checkpoint(task_workspace)
        if artifact is not None:
            return artifact
        raise FileNotFoundError(f"No resumable checkpoint found for {target}")

    def _find_latest_artifact_resume_checkpoint(self) -> Optional[WorkflowCheckpoint]:
        """Best-effort recovery for task folders created before checkpoints existed."""
        if not self.settings.tasks_path.exists():
            return None
        candidates = []
        for item in self.settings.tasks_path.iterdir():
            if not item.is_dir() or not (item / "task_config.yaml").exists():
                continue
            artifact_paths = ArtifactPaths.for_task(item, workspace_root=self._workspace_root_for_task(item))
            if artifact_paths.final_summary_path().exists() or (item / "final_summary.md").exists():
                continue
            checkpoint = self._build_artifact_resume_checkpoint(item)
            if checkpoint is not None:
                candidates.append(checkpoint)
        if not candidates:
            return None
        return max(candidates, key=lambda checkpoint: checkpoint.updated_at)

    def _build_artifact_resume_checkpoint(self, task_workspace: Path) -> Optional[WorkflowCheckpoint]:
        """Construct a minimal resume checkpoint from existing task artifacts."""
        config_path = task_workspace / "task_config.yaml"
        if not config_path.exists():
            return None
        task = self._load_task_from_workspace(task_workspace)
        state = WorkflowState(task_name=task.name, task_id=task.id)
        state.start_workflow()
        state.add_log(
            AgentName.NAVIGATOR,
            "Artifact-only resume checkpoint reconstructed; historical live UI details are unavailable.",
            level="WARN",
        )
        artifact_paths = ArtifactPaths.for_task(task_workspace, workspace_root=self._workspace_root_for_task(task_workspace))
        architecture = None
        architecture_path = artifact_paths.architecture_design_path()
        if not architecture_path.exists():
            architecture_path = task_workspace / "architecture_design.yaml"
        if architecture_path.exists():
            try:
                from ruamel.yaml import YAML

                yaml = YAML()
                with architecture_path.open(encoding="utf-8") as f:
                    architecture = yaml.load(f) or None
            except Exception:
                architecture = None
        experiments = self._merge_experiment_ids(task_workspace, [])
        iteration = max(1, len(experiments))
        state.start_iteration(iteration)
        phase = "planner_completed" if architecture else "created"
        search_tree_path = None
        active_search_node_id = None
        best_search_node_id = None
        candidate_tree_path = artifact_paths.existing_search_tree_path()
        if candidate_tree_path.exists():
            search_tree_path = str(candidate_tree_path)
            try:
                tree_data = json.loads(candidate_tree_path.read_text(encoding="utf-8"))
                active_search_node_id = tree_data.get("active_node_id")
                best_search_node_id = tree_data.get("best_node_id")
            except (OSError, json.JSONDecodeError):
                pass
        updated_at = datetime.fromtimestamp(config_path.stat().st_mtime)
        for path in task_workspace.rglob("*"):
            try:
                updated_at = max(updated_at, datetime.fromtimestamp(path.stat().st_mtime))
            except OSError:
                continue
        state.started_at = updated_at
        state.active_elapsed_seconds = 0.0
        state.active_segment_started_at = None
        state.status = "interrupted"
        return WorkflowCheckpoint(
            task_name=task.name,
            task_workspace=str(task_workspace),
            task=task.model_dump(mode="json"),
            status="interrupted",
            phase=phase,
            iteration=iteration,
            max_iterations=self._get_max_training_runs(task.config),
            search_round_count=self._infer_artifact_search_round_count(
                candidate_tree_path
            ),
            max_search_rounds=self._get_max_search_rounds(task.config),
            training_run_count=iteration,
            max_training_runs=self._get_max_training_runs(task.config),
            search_candidate_keys=self._infer_artifact_search_candidate_keys(
                candidate_tree_path
            ),
            architecture=architecture,
            workflow_history=[],
            eval_result=None,
            current_path_info=None,
            pending_path_decision_type="fine_tune" if architecture else "initial_design",
            search_tree_path=search_tree_path,
            active_search_node_id=active_search_node_id,
            best_search_node_id=best_search_node_id,
            workflow_state=state,
            task_experiments=experiments,
            updated_at=updated_at,
        )

    async def monitor_progress(self) -> List[Dict[str, Any]]:
        """
        Monitor progress of all active tasks.

        Returns
        -------
        List[Dict[str, Any]]
            Status of all background tasks.
        """
        return await self.task_manager.list_all()

    async def summarize_results(self, task: Task) -> str:
        """
        Summarize results for a completed task.

        Parameters
        ----------
        task : Task
            Task to summarize.

        Returns
        -------
        str
            Summary string.
        """
        summary_parts = [f"Task '{task.name}' Summary:"]

        for exp_id in task.experiments:
            exp = self.session.active_experiments.get(exp_id) if self.session else None
            if exp and exp.metrics:
                summary_parts.append(
                    f"  {exp_id}: NSE={exp.get_nse():.4f}, KGE={exp.get_kge():.4f}"
                )
            else:
                summary_parts.append(f"  {exp_id}: No results")

        return "\n".join(summary_parts)

    async def shutdown(self) -> None:
        """Shutdown navigator and cleanup."""
        self._save_session()
        await self.task_manager.shutdown()
        # Only close LLM client if it was initialized
        if self._llm_client is not None:
            await self.llm_client.close()

    def set_progress_callback(self, callback: Callable[[WorkflowState], None]) -> None:
        """
        Set callback for progress updates.

        Parameters
        ----------
        callback : Callable[[WorkflowState], None]
            Function to call on each progress update.
        """
        self._progress_callback = callback

    def _create_experimenter_progress_callback(
        self,
        iteration: int,
        loop: asyncio.AbstractEventLoop,
        ) -> Callable[[str], None]:
        """Create a thread-safe callback for training progress from Experimenter."""

        def emit(message: str) -> None:
            if message.startswith("__TRAINING_SETUP__::"):
                raw_summary = message.split("::", 1)[1]
                try:
                    summary = json.loads(raw_summary)
                except json.JSONDecodeError:
                    summary = None
                if self._workflow_state is not None:
                    self._workflow_state.set_training_setup(summary)
                    self._workflow_state.update_iteration_result(
                        iteration,
                        parameters=self._compact_live_text(
                            " ".join(
                                part
                                for part in [
                                    f"ep={summary.get('epochs')}" if summary and summary.get("epochs") else "",
                                    f"bs={summary.get('batch_size')}" if summary and summary.get("batch_size") else "",
                                    f"seq={summary.get('seq_length')}" if summary and summary.get("seq_length") else "",
                                    f"lr={summary.get('learning_rate')}" if summary and summary.get("learning_rate") else "",
                                ]
                                if part
                            )
                            or "-",
                            36,
                        ),
                        status="training",
                    )
                if self._progress_callback and self._workflow_state is not None:
                    self._progress_callback(self._workflow_state)
                self._maybe_save_training_checkpoint_heartbeat(iteration)
                return
            if message.startswith("__NH_STATUS__::"):
                status_text = message.split("::", 1)[1].strip()
                if self._workflow_state is not None:
                    self._workflow_state.set_nh_status(status_text or None)
                    metric_status = self._parse_nh_metric_status(status_text)
                    if metric_status:
                        self._workflow_state.set_training_metrics(metric_status)
                        if metric_status.get("val_nse") is not None:
                            self._workflow_state.update_iteration_result(
                                iteration,
                                nse=self._format_live_nse({"val_nse": metric_status.get("val_nse")}),
                                status=f"epoch {metric_status.get('epoch')}",
                            )
                if self._progress_callback and self._workflow_state is not None:
                    self._progress_callback(self._workflow_state)
                self._maybe_save_training_checkpoint_heartbeat(iteration)
                return
            if message == "__NH_OUTPUT_START__":
                if self._workflow_state is not None:
                    self._workflow_state.set_external_output_active(True)
                if self._progress_callback and self._workflow_state is not None:
                    self._progress_callback(self._workflow_state)
                self._maybe_save_training_checkpoint_heartbeat(iteration)
                return
            if message == "__NH_OUTPUT_END__":
                if self._workflow_state is not None:
                    self._workflow_state.set_external_output_active(False)
                if self._progress_callback and self._workflow_state is not None:
                    self._progress_callback(self._workflow_state)
                self._maybe_save_training_checkpoint_heartbeat(iteration)
                return
            self._emit_progress(
                AgentName.EXPERIMENTER,
                AgentStateStatus.RUNNING,
                message,
                iteration=iteration,
            )
            self._maybe_save_training_checkpoint_heartbeat(iteration)

        def callback(message: str) -> None:
            if threading.current_thread() is threading.main_thread():
                emit(message)
            else:
                loop.call_soon_threadsafe(emit, message)

        return callback

    async def analyze_and_assign(
        self,
        task: Task,
    ) -> TaskAssignment:
        """
        Analyze task configuration and assign work to other agents.

        This is the Navigator's core function - understanding the task
        and deciding how to distribute work across the agent pipeline.

        Parameters
        ----------
        task : Task
            The task to analyze.

        Returns
        -------
        TaskAssignment
            Assignment details for each agent.
        """
        config = task.config
        dataset_summary = self._ensure_dataset_capability_summary(task)

        # Use skill's task prompt template
        try:
            analysis_prompt = self._skill.get_prompt(
                "analyze_task",
                task_name=task.name,
                task_type=config.task_type,
                research_notes=config.research_notes or "none",
                objective=config.display_goal(),
                time_scale=config.time_scale,
                dataset=config.data_config.dataset,
                train_start=config.data_config.train_start_date or "N/A",
                train_end=config.data_config.train_end_date or "N/A",
                test_start=config.data_config.test_start_date or "N/A",
                test_end=config.data_config.test_end_date or "N/A",
                dataset_summary=self._summarize_dataset_conditions(task, dataset_summary=dataset_summary),
            )
        except Exception:
            # Fallback to simple prompt if template fails
            analysis_prompt = f"Analyze task: {task.name}, Goal: {config.display_goal()}"

        # Use LLM to generate assignment
        try:
            if self._llm_client is None:
                self._llm_client = OpenAICompatibleClient(
                    provider=self.settings.get_llm_provider_for_agent("navigator"),
                    model=self.settings.get_llm_model_for_agent("navigator"),
                    timeout=self.settings.get_llm_timeout_for_agent("navigator"),
                )

            response = await self.llm_client.chat(
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": analysis_prompt},
                ],
                temperature=0.3,
            )

            # Parse LLM response into structured assignment
            assignment = self._parse_assignment_response(response, config)

        except Exception:
            # Fallback to rule-based assignment if LLM fails
            assignment = self._rule_based_assignment(config)

        return assignment

    def _parse_assignment_response(
        self,
        response: str,
        config: TaskConfig
    ) -> TaskAssignment:
        """Parse LLM response into TaskAssignment."""
        assignment = TaskAssignment()
        assignment.planner_task = {
            "task_type": config.task_type,
            "planning_mode": "llm_first",
            "reason": "Planner will choose the architecture from data conditions, reusable modules, and workflow history.",
        }

        assignment.experimenter_task = {
            "steps": ["generate_config", "train", "validate"],
            "strategy": "data_conditioned_architecture_search",
        }

        assignment.evaluator_task = {
            "metrics": ["NSE", "KGE", "Bias"],
            "strategy": "relative_iteration_assessment",
        }

        assignment.workflow_plan = response

        return assignment

    def _rule_based_assignment(self, config: TaskConfig) -> TaskAssignment:
        """Fallback rule-based task assignment."""
        fallback_marker = "FALLBACK:NAVIGATOR_RULE_ASSIGNMENT"
        assignment = TaskAssignment()
        assignment.task_data = {"fallback_marker": fallback_marker}
        assignment.planner_task = {
            "task_type": config.task_type,
            "planning_mode": "llm_first",
            "reason": "Fallback assignment still delegates architecture choice to the Planner from data conditions.",
            "fallback_marker": fallback_marker,
        }

        assignment.experimenter_task = {
            "steps": ["generate_config", "train", "validate"],
            "strategy": "data_conditioned_architecture_search",
            "fallback_marker": fallback_marker,
        }

        assignment.evaluator_task = {
            "metrics": ["NSE", "KGE", "Bias"],
            "strategy": "relative_iteration_assessment",
            "fallback_marker": fallback_marker,
        }

        assignment.workflow_plan = (
            f"[{fallback_marker}] Navigator LLM assignment failed; using constrained rule-based routing.\n"
            "Execute the default AI Scientist loop for this task.\n"
            "1. Planner: design an architecture from data conditions, reusable modules, and workflow history.\n"
            "2. Experimenter: generate config, build the model, and run training.\n"
            "3. Evaluator: assess metrics, explain the result, and recommend the next action."
        )

        return assignment

    def _ensure_dataset_capability_summary(self, task: Task) -> Dict[str, Any]:
        if not hasattr(self, "_dataset_capability_store"):
            self._dataset_capability_store = DatasetCapabilityStore(settings=getattr(self, "settings", get_settings()))
        refresh = str((task.config.constraints or {}).get("refresh_dataset_summary") or "").strip().lower() in {"1", "true", "yes", "on"}
        summary = self._dataset_capability_store.get_or_analyze_for_task(task, refresh=refresh)
        task.config.constraints["dataset_capability_summary_id"] = str(summary.get("dataset_id") or "")
        task.config.constraints["dataset_capability_summary"] = self._dataset_capability_store.compact_text(summary)
        return summary

    def _generate_architecture_search_space_artifacts(self, task: Task) -> Dict[str, Any]:
        """Create the task-level architecture search space before Planner runs."""
        if not hasattr(self, "_module_registry"):
            self._module_registry = get_module_registry()
        dataset_summary = self._ensure_dataset_capability_summary(task)
        constraints = task.config.constraints or {}
        if graph_search_enabled(constraints):
            search_space = constraints.get("architecture_search_space") or {}
            if search_space.get("representation") != "hydrograph":
                search_space = build_graph_search_space(
                    module_registry=self._module_registry, dataset_summary=dataset_summary,
                    options=constraints["graph_search"],
                )
            self._annotate_architecture_search_space_history(task, search_space)
            constraints["architecture_search_space"] = search_space
            task.config.constraints = constraints
            if task.workspace_path and self._current_retention_policy().architecture_space_cache:
                self._cache_architecture_search_space(task, search_space, dataset_summary)
            return search_space
        explicit_search_space = constraints.get("architecture_search_space")
        if isinstance(explicit_search_space, dict) and not bool(
            explicit_search_space.get("_generated_by_planner")
        ):
            search_space = json.loads(
                json.dumps(explicit_search_space, ensure_ascii=False, default=str)
            )
            self._annotate_architecture_search_space_history(task, search_space)
            constraints["architecture_search_space"] = search_space
            task.config.constraints = constraints
            if self._workflow_state is not None:
                self._workflow_state.add_log(
                    AgentName.NAVIGATOR,
                    "Explicit architecture search space preserved: "
                    f"{len(search_space.get('available_candidates') or [])} available, "
                    f"{len(search_space.get('excluded_candidates') or [])} excluded",
                )
            return search_space
        static_search_space = self._module_registry.build_architecture_search_space(dataset_summary)
        if task.workspace_path and self._current_retention_policy().architecture_space_cache:
            self._cache_architecture_search_space(task, static_search_space, dataset_summary)
        search_space = json.loads(json.dumps(static_search_space, ensure_ascii=False, default=str))
        self._annotate_architecture_search_space_history(task, search_space)
        task.config.constraints["architecture_search_space"] = search_space
        if self._workflow_state is not None:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                "Architecture search space generated: "
                f"{len(search_space.get('available_candidates') or [])} available, "
                f"{len(search_space.get('excluded_candidates') or [])} excluded"
            )
        return search_space

    def _cache_architecture_search_space(
        self,
        task: Task,
        search_space: Dict[str, Any],
        dataset_summary: Dict[str, Any],
    ) -> None:
        if not task.workspace_path:
            return
        paths = ArtifactPaths.for_task(task.workspace_path, workspace_root=self._workspace_root_for_task(task.workspace_path))
        cache = ArchitectureSearchSpaceCache(paths.architecture_search_space_cache_dir())
        markdown_renderer = getattr(self._module_registry, "render_architecture_search_space_markdown", None)
        markdown = markdown_renderer(search_space) if callable(markdown_renderer) else None
        entry = cache.write(
            search_space,
            module_catalog_payload=self._architecture_search_space_module_payload(),
            dataset_summary=dataset_summary,
            data_requirement_signature=self._architecture_search_data_signature(task),
            markdown=markdown,
        )
        task.config.constraints["architecture_search_space_cache_key"] = entry.cache_key
        task.config.constraints["architecture_search_space_path"] = str(entry.json_path)
        task.config.constraints["architecture_search_space_report_path"] = str(entry.markdown_path)

    def _architecture_search_space_module_payload(self) -> Any:
        registry = getattr(self, "_module_registry", None)
        catalog_path = getattr(registry, "_module_catalog_path", None) or getattr(registry, "module_catalog_path", None)
        if catalog_path:
            catalog_path = Path(catalog_path)
            if catalog_path.exists():
                return {
                    "path": str(catalog_path),
                    "content": catalog_path.read_text(encoding="utf-8"),
                }
        modules = getattr(registry, "_modules", None)
        if isinstance(modules, dict):
            return {
                key: value.to_dict() if hasattr(value, "to_dict") else value
                for key, value in sorted(modules.items(), key=lambda item: str(item[0]))
            }
        return {"registry_type": type(registry).__name__}

    def _architecture_search_data_signature(self, task: Task) -> Dict[str, Any]:
        data_config = task.config.data_config
        return {
            "task_type": task.config.task_type,
            "time_scale": task.config.time_scale,
            "dataset": data_config.dataset,
            "target_variables": list(getattr(data_config, "target_variables", None) or []),
            "dynamic_inputs": list(getattr(data_config, "dynamic_inputs", None) or []),
            "static_attributes": list(getattr(data_config, "static_attributes", None) or []),
            "constraints": {
                key: value
                for key, value in sorted((task.config.constraints or {}).items())
                if key
                not in {
                    "architecture_search_space",
                    "architecture_search_space_cache_key",
                    "architecture_search_space_path",
                    "architecture_search_space_report_path",
                    "experiment_protocol_audit",
                    "blocked_architecture_signatures",
                    "blocked_fingerprints",
                    "dataset_capability_summary",
                    "dataset_capability_summary_id",
                    "last_duplicate_fingerprint",
                    "repeated_exact_duplicate_blocks",
                    "consecutive_duplicate_blocks",
                }
            },
        }

    def _annotate_architecture_search_space_history(self, task: Task, search_space: Dict[str, Any]) -> None:
        blocked = list((task.config.constraints or {}).get("blocked_architecture_signatures") or [])
        memory_store = getattr(self, "_memory_store", None)
        memory_disabled = self._historical_memory_mode(task) == "disabled"
        entries_loader = getattr(memory_store, "load_entries", None)
        history_entries = (
            []
            if memory_disabled
            else list(entries_loader(task) or []) if callable(entries_loader) else []
        )
        best_getter = getattr(memory_store, "get_best_entry", None)
        best_entry = (
            None
            if memory_disabled
            else best_getter(task) if callable(best_getter) else None
        )
        best_signature = self._architecture_duplicate_signature((best_entry or {}).get("architecture") or {})
        if best_entry and best_entry not in history_entries:
            history_entries.append(best_entry)

        historical_by_signature: Dict[tuple[str, ...], Dict[str, Any]] = {}
        for entry in history_entries:
            signature = self._architecture_duplicate_signature((entry or {}).get("architecture") or {})
            key = self._duplicate_signature_key(signature)
            if not any(key):
                continue
            previous = historical_by_signature.get(key)
            entry_score = self._score_metrics(entry.get("evaluation") or {})
            previous_score = self._score_metrics((previous or {}).get("evaluation") or {})
            if previous is None or entry_score > previous_score:
                historical_by_signature[key] = entry
        failed_records = self._task_failed_architecture_records(task)

        for candidate in search_space.get("available_candidates") or []:
            candidate_signature = self._candidate_to_duplicate_signature(candidate)
            candidate_key = self._duplicate_signature_key(candidate_signature)
            failed_record = self._failed_record_for_candidate(candidate, failed_records)
            history_status = "untried"
            if failed_record is not None:
                history_status = "failed_in_task"
            elif any(self._same_duplicate_signature(candidate_signature, item) for item in blocked):
                history_status = "duplicate_blocked"
            elif best_entry and self._same_duplicate_signature(candidate_signature, best_signature):
                history_status = "historical_best_seed"
            elif candidate_key in historical_by_signature:
                history_status = "historical_trained"
            candidate["history_status"] = history_status
            if candidate_key in historical_by_signature:
                self._attach_historical_candidate_summary(candidate, historical_by_signature[candidate_key])
            if failed_record is not None:
                self._attach_failed_candidate_guidance(candidate, failed_record)

        for candidate in search_space.get("excluded_candidates") or []:
            candidate_signature = self._candidate_to_duplicate_signature(candidate)
            candidate_key = self._duplicate_signature_key(candidate_signature)
            failed_record = self._failed_record_for_candidate(candidate, failed_records)
            if failed_record is not None:
                candidate["history_status"] = "data_excluded_failed_in_task"
            elif best_entry and self._same_duplicate_signature(candidate_signature, best_signature):
                candidate["history_status"] = "data_excluded_historical_best"
            elif candidate_key in historical_by_signature:
                candidate["history_status"] = "data_excluded_historical_trained"
            if candidate_key in historical_by_signature:
                self._attach_historical_candidate_summary(candidate, historical_by_signature[candidate_key])
            if failed_record is not None:
                self._attach_failed_candidate_guidance(candidate, failed_record)

    def _duplicate_signature_key(self, signature: Dict[str, Any]) -> tuple[str, ...]:
        graph_hash = architecture_graph_hash(signature)
        if graph_hash:
            return ("hydrograph", graph_hash)
        keys = [
            "architecture_family",
            "data_driven_backbone",
            "conceptual_module",
            "physics_module",
            "physics_formula",
            "coupling_strategy",
            "coupling_level",
            "coupling_object",
            "coupling_constraint_type",
        ]
        return tuple(str((signature or {}).get(key) or "").strip().lower() for key in keys)

    def _attach_historical_candidate_summary(self, candidate: Dict[str, Any], entry: Dict[str, Any]) -> None:
        path_info = entry.get("path_info") or {}
        evaluation = entry.get("evaluation") or {}
        candidate["historical_path_id"] = path_info.get("path_id")
        candidate["historical_fingerprint"] = (entry.get("experiment_signature") or {}).get("fingerprint")
        candidate["historical_metrics"] = evaluation.get("metrics") or {}

    def _candidate_to_duplicate_signature(self, candidate: Dict[str, Any]) -> Dict[str, str]:
        graph_hash = architecture_graph_hash(candidate)
        physics_module = component_identity(candidate.get("physics_module"), "module_type", "model_type")
        coupling_object = component_identity(candidate.get("coupling_object"), "object")
        coupling_constraint = component_identity(candidate.get("coupling_constraint_type"), "constraint_type")
        return {
            **({"canonical_graph_hash": graph_hash} if graph_hash else {}),
            "architecture_family": str(candidate.get("architecture_family") or "").strip().lower(),
            "data_driven_backbone": component_identity(candidate.get("data_driven_backbone"), "model_type"),
            "conceptual_module": component_identity(candidate.get("conceptual_module"), "model_type"),
            "physics_module": physics_module,
            "physics_formula": physics_formula_token(physics_module, coupling_object, coupling_constraint),
            "coupling_strategy": component_identity(candidate.get("coupling_strategy"), "strategy"),
            "coupling_level": component_identity(candidate.get("coupling_level"), "level"),
            "coupling_object": coupling_object,
            "coupling_constraint_type": coupling_constraint,
        }

    def _same_duplicate_signature(self, left: Dict[str, Any], right: Dict[str, Any]) -> bool:
        left_hash, right_hash = architecture_graph_hash(left), architecture_graph_hash(right)
        if left_hash or right_hash:
            return bool(left_hash and right_hash and left_hash == right_hash)
        base_keys = [
            "architecture_family",
            "data_driven_backbone",
            "conceptual_module",
            "physics_module",
            "coupling_strategy",
            "coupling_constraint_type",
        ]
        optional_keys = ["physics_formula", "coupling_level", "coupling_object"]
        for key in base_keys:
            if str((left or {}).get(key) or "").strip().lower() != str((right or {}).get(key) or "").strip().lower():
                return False
        for key in optional_keys:
            left_value = str((left or {}).get(key) or "").strip().lower()
            right_value = str((right or {}).get(key) or "").strip().lower()
            if right_value and left_value != right_value:
                return False
            if left_value and right_value and left_value != right_value:
                return False
        return True

    def _canonical_architecture_candidate_id(self, candidate_id: Any) -> str:
        text = str(candidate_id or "").strip().lower()
        if not text:
            return ""
        if ":" not in text:
            return canonical_component_token(text)
        return ":".join(canonical_component_token(part) or "none" for part in text.split(":"))

    def _task_failed_architecture_records(self, task: Task) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        for raw in list((task.config.constraints or {}).get("failed_architecture_candidates") or []):
            if not isinstance(raw, dict):
                continue
            signature = self._normalize_failed_architecture_signature(raw.get("architecture_signature") or {})
            records.append(
                {
                    **raw,
                    "candidate_id": self._canonical_architecture_candidate_id(raw.get("candidate_id")),
                    "architecture_signature": signature,
                }
            )
        return records

    def _normalize_failed_architecture_signature(self, signature: Dict[str, Any]) -> Dict[str, str]:
        graph_hash = architecture_graph_hash(signature)
        physics_module = component_identity(signature.get("physics_module"), "module_type", "model_type")
        coupling_object = component_identity(signature.get("coupling_object"), "object")
        coupling_constraint = component_identity(signature.get("coupling_constraint_type"), "constraint_type")
        return {
            **({"canonical_graph_hash": graph_hash} if graph_hash else {}),
            "architecture_family": str(signature.get("architecture_family") or "").strip().lower(),
            "data_driven_backbone": component_identity(signature.get("data_driven_backbone"), "model_type"),
            "conceptual_module": component_identity(signature.get("conceptual_module"), "model_type"),
            "physics_module": physics_module,
            "physics_formula": component_identity(signature.get("physics_formula")) or physics_formula_token(
                physics_module,
                coupling_object,
                coupling_constraint,
            ),
            "coupling_strategy": component_identity(signature.get("coupling_strategy"), "strategy"),
            "coupling_level": component_identity(signature.get("coupling_level"), "level"),
            "coupling_object": coupling_object,
            "coupling_constraint_type": coupling_constraint,
        }

    def _failed_record_for_candidate(
        self,
        candidate: Dict[str, Any],
        failed_records: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        candidate_id = self._canonical_architecture_candidate_id(candidate.get("candidate_id"))
        candidate_signature = self._candidate_to_duplicate_signature(candidate)
        for record in failed_records:
            record_id = self._canonical_architecture_candidate_id(record.get("candidate_id"))
            if candidate_id and record_id and candidate_id == record_id:
                return record
            record_signature = record.get("architecture_signature") if isinstance(record.get("architecture_signature"), dict) else {}
            if record_signature and self._same_duplicate_signature(candidate_signature, record_signature):
                return record
        return None

    def _attach_failed_candidate_guidance(self, candidate: Dict[str, Any], record: Dict[str, Any]) -> None:
        reason = str(record.get("failure_reason") or record.get("error") or record.get("failure_type") or "task-local architecture failure").strip()
        candidate["history_status"] = "failed_in_task"
        candidate["task_failure_reason"] = reason
        candidate["memory_guidance"] = {
            "memory_status": "blocked",
            "requires_memory_override": True,
            "selection_guidance": f"Task-local candidate failed previously: {reason}",
            "candidate_signature": candidate.get("memory_guidance", {}).get("candidate_signature")
            if isinstance(candidate.get("memory_guidance"), dict)
            else self._candidate_to_duplicate_signature(candidate),
            "negative_evidence": [record],
            "positive_evidence": [],
            "applicability_evidence": candidate.get("applicability") if isinstance(candidate.get("applicability"), dict) else {},
            "data_support_evidence": candidate.get("data_support") if isinstance(candidate.get("data_support"), dict) else {},
        }

    def _summarize_dataset_conditions(self, task: Task, dataset_summary: Optional[Dict[str, Any]] = None) -> str:
        if dataset_summary is None:
            dataset_summary = self._ensure_dataset_capability_summary(task)
        return self._dataset_capability_store.compact_text(dataset_summary)

    def _dataset_dynamic_inputs(self, task: Task) -> List[str]:
        return list(self._ensure_dataset_capability_summary(task).get("dynamic_inputs") or [])

    def _dataset_static_attributes(self, task: Task) -> List[str]:
        return list(self._ensure_dataset_capability_summary(task).get("static_attributes") or [])

    def _record_planner_protocol_event(
        self,
        task: Task,
        *,
        event: str,
        iteration: int,
        architecture: Optional[Dict[str, Any]] = None,
        fallback_reason: Optional[str] = None,
        retry: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Persist denominator-safe Planner and novelty audit counters."""

        constraints = task.config.constraints or {}
        protocol = experiment_protocol_from_constraints(constraints)
        audit = constraints.get("experiment_protocol_audit")
        if not isinstance(audit, dict):
            audit = {
                "schema_version": 1,
                "protocol": protocol.to_dict(),
                "planner": {
                    "logical_calls": 0,
                    "planner_execute_calls": 0,
                    "semantic_retries": 0,
                    "native_successes": 0,
                    "failures_without_fallback": 0,
                    "fallbacks": 0,
                    "fallback_reasons": {},
                },
                "architecture_events": [],
                "events": [],
            }
        planner_audit = audit.setdefault("planner", {})
        counter_key = {
            "logical_call": "logical_calls",
            "planner_execute": "planner_execute_calls",
            "native_success": "native_successes",
            "failure": "failures_without_fallback",
            "fallback": "fallbacks",
        }.get(event)
        if counter_key:
            planner_audit[counter_key] = int(planner_audit.get(counter_key) or 0) + 1
        if event == "planner_execute" and retry:
            planner_audit["semantic_retries"] = int(
                planner_audit.get("semantic_retries") or 0
            ) + 1
        if event == "fallback":
            reasons = planner_audit.setdefault("fallback_reasons", {})
            reason = str(fallback_reason or "unknown")
            reasons[reason] = int(reasons.get(reason) or 0) + 1

        logical_calls = int(planner_audit.get("logical_calls") or 0)
        execute_calls = int(planner_audit.get("planner_execute_calls") or 0)
        fallbacks = int(planner_audit.get("fallbacks") or 0)
        planner_audit["fallback_rate_per_logical_call"] = (
            round(fallbacks / logical_calls, 6) if logical_calls else 0.0
        )
        planner_audit["fallback_rate_per_execute_call"] = (
            round(fallbacks / execute_calls, 6) if execute_calls else 0.0
        )

        novelty: Optional[Dict[str, Any]] = None
        if isinstance(architecture, dict) and architecture:
            search_space = constraints.get("architecture_search_space")
            candidates = (
                list(search_space.get("available_candidates") or [])
                if isinstance(search_space, dict)
                else []
            )
            known_search = [
                self._architecture_from_search_candidate(candidate)
                for candidate in candidates
                if isinstance(candidate, dict)
            ]
            packet = constraints.get("memory_evidence_packet")
            meta_prior = (
                packet.get("meta_prior")
                if isinstance(packet, dict) and isinstance(packet.get("meta_prior"), dict)
                else {}
            )
            known_history = [
                item.get("architecture") or {}
                for item in list(meta_prior.get("architecture_prior") or [])
                if isinstance(item, dict)
            ]
            known_components = []
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                known_components.extend(
                    [
                        candidate.get("data_driven_backbone"),
                        candidate.get("conceptual_module"),
                        candidate.get("physics_module"),
                    ]
                )
            source = "search_space_fallback" if event == "fallback" else "planner_native"
            novelty = classify_architecture_novelty(
                architecture,
                source=source,
                known_search_architectures=known_search,
                known_history_architectures=known_history,
                known_component_ids=[
                    str(item) for item in known_components if item not in (None, "")
                ],
            )
            novelty["iteration"] = int(iteration)
            novelty["pair_id"] = protocol.pair_id
            audit.setdefault("architecture_events", []).append(novelty)
            if event == "native_success" and not audit.get("first_native_graph_signature"):
                audit["first_native_graph_signature"] = novelty.get("graph_signature")

        audit.setdefault("events", []).append(
            {
                "event": event,
                "iteration": int(iteration),
                "retry": bool(retry),
                "fallback_reason": fallback_reason,
                "recorded_at": datetime.utcnow().isoformat() + "Z",
            }
        )
        audit["updated_at"] = datetime.utcnow().isoformat() + "Z"
        constraints["experiment_protocol_audit"] = audit
        task.config.constraints = constraints
        if task.workspace_path is not None:
            path = ArtifactPaths.for_task(
                task.workspace_path,
                workspace_root=self._workspace_root_for_task(task.workspace_path),
            ).debug_latest_path("experiment_protocol_audit")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(audit, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return novelty

    async def _execute_planner_with_replan(
        self,
        task: Task,
        iteration: int,
    ) -> AgentResult:
        """Run Planner, validate semantics, and keep replanning with full context when needed."""
        self._record_planner_protocol_event(
            task,
            event="logical_call",
            iteration=iteration,
        )
        max_replan_attempts = self._get_max_invalid_architecture_replans(task.config)
        initial_replan_context = (task.config.constraints or {}).get("planner_replan_context")
        planner_route_context = dict(initial_replan_context) if isinstance(initial_replan_context, dict) else {}

        self._emit_progress(
            AgentName.PLANNER,
            AgentStateStatus.RUNNING,
            "Requesting LLM architecture design...",
            f"Planner: Requesting LLM architecture design for iteration {iteration}",
            iteration=iteration,
        )
        self._record_planner_protocol_event(
            task,
            event="planner_execute",
            iteration=iteration,
        )
        current_result = await self.planner.execute(task)
        if not current_result.success:
            current_data = dict(current_result.data or {})
            if planner_route_context:
                current_data["planner_replan_context_used"] = dict(planner_route_context)
            combined_trace = list(current_data.get("planner_trace") or [])
            current_data["planner_trace"] = combined_trace
            fallback_result = self._planner_failed_result_search_space_fallback(
                task=task,
                iteration=iteration,
                planner_result=current_result,
                current_data=current_data,
                current_architecture=dict(current_data.get("architecture") or {}),
                combined_trace=combined_trace,
                replan_attempts_used=0,
            )
            if fallback_result is not None:
                return fallback_result
            self._record_planner_protocol_event(
                task,
                event="failure",
                iteration=iteration,
            )
            current_result.data = current_data
            return current_result

        combined_trace: List[Dict[str, Any]] = list((current_result.data or {}).get("planner_trace") or [])
        replan_attempts_used = 0

        while True:
            current_data = dict(current_result.data or {})
            current_architecture = dict(current_data.get("architecture") or {})
            semantic_issues = self._collect_architecture_semantic_issues(current_architecture, task=task)
            if not semantic_issues:
                active_replan_context = (task.config.constraints or {}).get("planner_replan_context")
                if not isinstance(active_replan_context, dict):
                    active_replan_context = planner_route_context
                if active_replan_context:
                    current_data["planner_replan_context_used"] = dict(active_replan_context)
                current_data["planner_trace"] = combined_trace
                if replan_attempts_used > 0:
                    current_data["planner_retry_context_included"] = True
                    if self._workflow_state is not None:
                        self._workflow_state.add_log(
                            AgentName.NAVIGATOR,
                            f"Iteration {iteration} replanned_after_invalid_semantics: "
                            f"{self._summarize_architecture_for_log(current_architecture)}"
                        )
                novelty = self._record_planner_protocol_event(
                    task,
                    event="native_success",
                    iteration=iteration,
                    architecture=current_architecture,
                )
                if novelty is not None:
                    current_data["architecture_novelty"] = novelty
                current_result.data = current_data
                return current_result

            self._emit_progress(
                AgentName.PLANNER,
                AgentStateStatus.RUNNING,
                "LLM design failed semantic checks; preparing retry...",
                f"Planner: Invalid architecture semantics detected: {'; '.join(semantic_issues[:2])}",
                iteration=iteration,
            )
            invalid_summary = "; ".join(semantic_issues)
            trace_label = "invalid_semantics" if replan_attempts_used == 0 else f"replanned_invalid_semantics_{replan_attempts_used}"
            combined_trace.append(
                {
                    "attempt": trace_label,
                    "error": invalid_summary,
                    "response_excerpt": json.dumps(current_architecture, ensure_ascii=False)[:800],
                }
            )

            if self._workflow_state is not None:
                log_label = "initial_planner_output" if replan_attempts_used == 0 else "replanned_after_invalid_semantics"
                self._workflow_state.add_log(
                    AgentName.NAVIGATOR,
                    f"Iteration {iteration} {log_label} invalid: {invalid_summary}"
                )

            if replan_attempts_used >= max_replan_attempts:
                active_replan_context = (task.config.constraints or {}).get("planner_replan_context")
                if not isinstance(active_replan_context, dict):
                    active_replan_context = planner_route_context
                if active_replan_context:
                    current_data["planner_replan_context_used"] = dict(active_replan_context)
                current_data["planner_trace"] = combined_trace
                current_data["planner_retry_context_included"] = replan_attempts_used > 0
                fallback_result = self._planner_search_space_fallback_result(
                    task=task,
                    iteration=iteration,
                    current_data=current_data,
                    current_architecture=current_architecture,
                    combined_trace=combined_trace,
                    invalid_summary=invalid_summary,
                    replan_attempts_used=replan_attempts_used,
                )
                if fallback_result is not None:
                    return fallback_result
                self._record_planner_protocol_event(
                    task,
                    event="failure",
                    iteration=iteration,
                )
                current_result.data = current_data
                current_result.success = False
                current_result.message = (
                    "Architecture design failed after invalid-architecture replans: "
                    + invalid_summary
                )
                return current_result

            replan_context = self._prepare_planner_replan_context(
                task=task,
                architecture=current_architecture,
                planner_trace=combined_trace,
                invalid_reason=invalid_summary,
            )
            if planner_route_context:
                route_retry_instruction = str(planner_route_context.get("retry_instruction") or "").strip()
                semantic_retry_instruction = str(replan_context.get("retry_instruction") or "").strip()
                merged_replan_context = dict(planner_route_context)
                merged_replan_context.update(replan_context)
                for route_key in (
                    "search_tree_parent_node_id",
                    "search_tree_route_reason",
                    "force_child_hypothesis_scope",
                    "search_tree_layer_locks",
                    "value_guided_action_id",
                    "value_guided_decision",
                    "navigator_redesign_request",
                    "value_guided_search_priority",
                    "evaluator_signals",
                    "navigator_gain_reason",
                ):
                    if route_key in planner_route_context:
                        merged_replan_context[route_key] = planner_route_context[route_key]
                if route_retry_instruction and route_retry_instruction not in semantic_retry_instruction:
                    merged_replan_context["retry_instruction"] = (
                        semantic_retry_instruction + " " + route_retry_instruction
                    ).strip()
                replan_context = merged_replan_context
            task.config.constraints["planner_replan_context"] = replan_context

            replan_attempts_used += 1
            if self._workflow_state is not None:
                self._workflow_state.add_log(
                    AgentName.NAVIGATOR,
                    f"Iteration {iteration} planner_retry: invalid_architecture_replan | "
                    f"retry_context_included: true | attempt={replan_attempts_used}/{max_replan_attempts}"
                )

            self._emit_progress(
                AgentName.PLANNER,
                AgentStateStatus.RUNNING,
                f"Requesting LLM redesign {replan_attempts_used}/{max_replan_attempts}...",
                "Planner: Sending invalid architecture context back to LLM",
                iteration=iteration,
            )
            self._record_planner_protocol_event(
                task,
                event="planner_execute",
                iteration=iteration,
                retry=True,
            )
            retry_result = await self.planner.execute(task)

            retry_data = dict(retry_result.data or {})
            combined_trace.extend(list(retry_data.get("planner_trace") or []))

            if not retry_result.success:
                active_replan_context = (task.config.constraints or {}).get("planner_replan_context")
                if isinstance(active_replan_context, dict) and active_replan_context:
                    retry_data["planner_replan_context_used"] = dict(active_replan_context)
                retry_data["planner_trace"] = combined_trace
                retry_data["planner_retry_context_included"] = True
                fallback_result = self._planner_failed_result_search_space_fallback(
                    task=task,
                    iteration=iteration,
                    planner_result=retry_result,
                    current_data=retry_data,
                    current_architecture=dict(retry_data.get("architecture") or current_architecture or {}),
                    combined_trace=combined_trace,
                    replan_attempts_used=replan_attempts_used,
                )
                if fallback_result is not None:
                    return fallback_result
                self._record_planner_protocol_event(
                    task,
                    event="failure",
                    iteration=iteration,
                )
                retry_result.data = retry_data
                return retry_result

            retry_data["planner_trace"] = combined_trace
            retry_data["planner_retry_context_included"] = True
            retry_result.data = retry_data
            current_result = retry_result

    def _planner_failed_result_search_space_fallback(
        self,
        *,
        task: Task,
        iteration: int,
        planner_result: AgentResult,
        current_data: Dict[str, Any],
        current_architecture: Dict[str, Any],
        combined_trace: List[Dict[str, Any]],
        replan_attempts_used: int,
    ) -> Optional[AgentResult]:
        """Recover a failed Planner call from an allowed search-space candidate."""
        failure_message = str(planner_result.message or "Architecture design failed")

        trace_errors = [
            str(item.get("error") or "").strip()
            for item in list(combined_trace)[-3:]
            if isinstance(item, dict) and str(item.get("error") or "").strip()
        ]
        invalid_summary = failure_message
        for error in trace_errors:
            if error not in invalid_summary:
                invalid_summary = f"{invalid_summary} | {error}"

        fallback_result = self._planner_search_space_fallback_result(
            task=task,
            iteration=iteration,
            current_data=current_data,
            current_architecture=current_architecture,
            combined_trace=combined_trace,
            invalid_summary=invalid_summary,
            replan_attempts_used=replan_attempts_used,
            fallback_reason="planner_generation_failed",
        )
        if fallback_result is None:
            return None
        fallback_data = dict(fallback_result.data or {})
        fallback_data["planner_original_failure_message"] = failure_message
        fallback_result.data = fallback_data
        return fallback_result

    def _planner_search_space_fallback_result(
        self,
        *,
        task: Task,
        iteration: int,
        current_data: Dict[str, Any],
        current_architecture: Dict[str, Any],
        combined_trace: List[Dict[str, Any]],
        invalid_summary: str,
        replan_attempts_used: int,
        fallback_reason: str = "invalid_architecture_replans_exhausted",
    ) -> Optional[AgentResult]:
        constraints = task.config.constraints or {}
        if constraints.get('require_native_planner'):
            return None
        search_space = constraints.get("architecture_search_space")
        if not isinstance(search_space, dict) or not search_space.get("available_candidates"):
            return None
        active_replan_context = constraints.get("planner_replan_context")
        if not isinstance(active_replan_context, dict):
            active_replan_context = {}
        candidate = self._select_planner_fallback_candidate(task, active_replan_context)
        if not isinstance(candidate, dict):
            return None

        override_reason = self._planner_memory_override_reason(
            candidate,
            scope="search-space fallback",
        )
        if override_reason:
            candidate["memory_override_reason"] = override_reason
        architecture = self._architecture_from_search_candidate(candidate)
        candidate_id = str(candidate.get("candidate_id") or "").strip()
        trace = list(combined_trace)
        trace.append(
            {
                "attempt": "search_space_fallback",
                "candidate_id": candidate_id,
                "reason": fallback_reason,
                "invalid_summary": invalid_summary,
                "previous_response_excerpt": json.dumps(current_architecture, ensure_ascii=False)[:800],
            }
        )
        data = dict(current_data or {})
        data["architecture"] = architecture
        data["architecture_hypotheses"] = [
            {
                "hypothesis_id": self._fallback_hypothesis_id(candidate),
                "candidate_id": candidate_id,
                "architecture": architecture,
                "policy_prior": candidate.get("policy_prior") or 0.0,
                "description": (
                    "Search-space fallback selected after Planner failed to produce a valid architecture."
                    if fallback_reason == "planner_generation_failed"
                    else "Search-space fallback selected after Planner semantic retries were exhausted."
                ),
                "memory_override_reason": override_reason or None,
                "search_space_fallback": True,
            }
        ]
        data["planner_trace"] = trace
        data["planner_retry_context_included"] = replan_attempts_used > 0 or bool(active_replan_context)
        if active_replan_context:
            data["planner_replan_context_used"] = dict(active_replan_context)
        data["planner_fallback_from_search_space"] = True
        data["planner_fallback_reason"] = fallback_reason
        data["planner_fallback_candidate_id"] = candidate_id
        novelty = self._record_planner_protocol_event(
            task,
            event="fallback",
            iteration=iteration,
            architecture=architecture,
            fallback_reason=fallback_reason,
        )
        if novelty is not None:
            data["architecture_novelty"] = novelty
        if self._workflow_state is not None:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} planner_search_space_fallback: {candidate_id or 'candidate'}",
            )
        return AgentResult(
            success=True,
            data=data,
            message=(
                "Planner failed to produce a valid architecture; selected an available search-space candidate fallback."
                if fallback_reason == "planner_generation_failed"
                else "Planner semantic retries exhausted; selected an available search-space candidate fallback."
            ),
        )

    def _select_planner_fallback_candidate(
        self,
        task: Task,
        replan_context: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        constraints = task.config.constraints or {}
        search_space = constraints.get("architecture_search_space") if isinstance(constraints.get("architecture_search_space"), dict) else {}
        blocked = list(constraints.get("blocked_architecture_signatures") or [])
        frontier_ids = {
            str(candidate_id).strip()
            for candidate_id in list(constraints.get("planner_layer_candidate_ids") or [])
            if str(candidate_id or "").strip()
        }
        failed_records = self._task_failed_architecture_records(task)
        candidates = [
            dict(candidate)
            for candidate in list((search_space or {}).get("available_candidates") or [])
            if isinstance(candidate, dict) and candidate.get("candidate_id")
            and (
                not frontier_ids
                or str(candidate.get("candidate_id") or "").strip() in frontier_ids
            )
        ]
        manager = self._get_search_tree_manager(task)
        existing_signatures = [
            self._architecture_duplicate_signature(node.get("architecture") or {})
            for node in list(((manager.tree.get("nodes") or {}).values()) if manager is not None else [])
            if isinstance(node, dict)
            and isinstance(node.get("architecture"), dict)
            and node.get("architecture")
        ]

        def allowed(candidate: Dict[str, Any]) -> bool:
            status = str(candidate.get("history_status") or "").strip().lower()
            if status in {"duplicate_blocked", "failed_in_task", "data_excluded_failed_in_task"}:
                return False
            guidance = candidate.get("memory_guidance") if isinstance(candidate.get("memory_guidance"), dict) else {}
            if str(guidance.get("memory_status") or "").strip().lower() == "blocked":
                return False
            if (
                candidate_requires_memory_override(candidate)
                and str(candidate.get("candidate_id") or "").strip() not in frontier_ids
            ):
                return False
            signature = self._candidate_to_duplicate_signature(candidate)
            if self._failed_record_for_candidate(candidate, failed_records) is not None:
                return False
            if any(self._same_duplicate_signature(signature, item) for item in blocked if isinstance(item, dict)):
                return False
            return not any(
                self._same_duplicate_signature(signature, existing)
                for existing in existing_signatures
            )

        allowed_candidates = [candidate for candidate in candidates if allowed(candidate)]
        if not allowed_candidates:
            return None

        locked_values = self._fallback_locked_values(replan_context)
        locked_candidates = [
            candidate
            for candidate in allowed_candidates
            if self._candidate_satisfies_fallback_locks(candidate, locked_values)
        ]
        if locked_values and not locked_candidates:
            return None
        pool = locked_candidates or allowed_candidates

        def rank(candidate: Dict[str, Any]) -> tuple[int, float, float, float, str]:
            status = str(candidate.get("history_status") or "").strip().lower()
            memory_guidance = candidate.get("memory_guidance") if isinstance(candidate.get("memory_guidance"), dict) else {}
            memory_status = str(memory_guidance.get("memory_status") or candidate.get("memory_status") or "neutral").strip().lower()
            status_rank = {
                "recommended": 6,
                "novel_applicable": 5,
                "untried": 4,
                "neutral": 3,
                "unknown": 2,
                "historical_best_seed": 1,
                "historical_trained": 1,
            }.get(memory_status, {"untried": 4, "historical_best_seed": 1, "historical_trained": 1}.get(status, 2))
            try:
                policy_prior = float(candidate.get("policy_prior") or 0.0)
            except (TypeError, ValueError):
                policy_prior = 0.0
            try:
                search_priority = float(candidate.get("search_priority") or 0.0)
            except (TypeError, ValueError):
                search_priority = 0.0
            return (
                status_rank,
                candidate_bounded_memory_prior(candidate),
                policy_prior,
                search_priority,
                str(candidate.get("candidate_id") or ""),
            )

        return max(pool, key=rank)

    def _fallback_locked_values(self, replan_context: Dict[str, Any]) -> Dict[str, str]:
        locks = replan_context.get("search_tree_layer_locks") if isinstance(replan_context, dict) else {}
        values = locks.get("locked_values") if isinstance(locks, dict) else {}
        return {str(key): str(value) for key, value in (values or {}).items() if str(value or "").strip()}

    def _candidate_satisfies_fallback_locks(
        self,
        candidate: Dict[str, Any],
        locked_values: Dict[str, str],
    ) -> bool:
        if not locked_values:
            return True
        field_map = {
            "data_driven_model": "data_driven_backbone",
            "conceptual_model": "conceptual_module",
            "physics_module": "physics_module",
        }
        for lock_field, expected in locked_values.items():
            candidate_field = field_map.get(lock_field, lock_field)
            candidate_value = canonical_component_token(candidate.get(candidate_field))
            expected_value = canonical_component_token(expected)
            if expected_value and candidate_value != expected_value:
                return False
        return True

    def _architecture_from_search_candidate(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        if candidate.get("canonical_graph_hash"):
            return candidate_architecture(candidate)

        def component(value: Any) -> str:
            token = canonical_component_token(value)
            return "" if token in {"", "none", "null"} else token

        family = component(candidate.get("architecture_family")) or "pure_data_driven"
        data_driven = component(candidate.get("data_driven_backbone"))
        conceptual = component(candidate.get("conceptual_module"))
        physics = component(candidate.get("physics_module"))
        coupling_strategy = component(candidate.get("coupling_strategy"))
        coupling_level = component(candidate.get("coupling_level"))
        coupling_object = component(candidate.get("coupling_object"))
        coupling_constraint = component(candidate.get("coupling_constraint_type"))
        architecture: Dict[str, Any] = {
            "architecture_type": family,
            "conceptual_model": {"enabled": False},
            "physics_module": {"enabled": False},
            "requires_custom_model": family == "physics_guided",
        }
        if data_driven:
            architecture["data_driven_model"] = {"model_type": data_driven}
        if conceptual:
            architecture["conceptual_model"] = {"enabled": True, "model_type": conceptual}
        if physics:
            architecture["physics_module"] = {"enabled": True, "module_type": physics}
        if family in {"hybrid", "physics_guided"} and coupling_strategy:
            coupling: Dict[str, Any] = {"strategy": coupling_strategy}
            if coupling_level:
                coupling["level"] = coupling_level
            if coupling_object:
                coupling["object"] = coupling_object
            if coupling_constraint:
                coupling["constraint_type"] = coupling_constraint
            architecture["coupling"] = coupling
        else:
            architecture["coupling"] = None
        module_plan = {
            "candidate_id": candidate.get("candidate_id"),
            "canonical_candidate_key": candidate.get("canonical_candidate_key"),
            "generation_mode": "module_library_assembled",
            "candidate_signature": self._candidate_to_duplicate_signature(candidate),
            "memory_override_reason": candidate.get("memory_override_reason"),
        }
        if candidate.get("selected_module_ids"):
            module_plan["selected_module_ids"] = list(candidate.get("selected_module_ids") or [])
        architecture["module_plan"] = {key: value for key, value in module_plan.items() if value not in (None, "", [], {})}
        return architecture

    def _fallback_hypothesis_id(self, candidate: Dict[str, Any]) -> str:
        architecture = self._architecture_from_search_candidate(candidate)
        slug = self._architecture_tree_id(architecture) or self._slug_text(
            candidate.get("candidate_id"),
            fallback="search_space_candidate",
        )
        return f"fallback_{slug}"[:120]

    def _record_duplicate_block(
        self,
        task: Task,
        architecture: Optional[Dict[str, Any]],
        exp_result: Dict[str, Any],
    ) -> int:
        constraints = task.config.constraints or {}
        fingerprint = (
            (exp_result.get("experiment_signature") or {}).get("fingerprint")
            or (exp_result.get("duplicate_experiment") or {}).get("fingerprint")
        )
        if fingerprint:
            blocked_fingerprints = list(constraints.get("blocked_fingerprints") or [])
            if str(fingerprint) not in {str(item) for item in blocked_fingerprints}:
                blocked_fingerprints.append(str(fingerprint))
            constraints["blocked_fingerprints"] = blocked_fingerprints
            previous_fingerprint = str(constraints.get("last_duplicate_fingerprint") or "")
            constraints["repeated_exact_duplicate_blocks"] = (
                int(constraints.get("repeated_exact_duplicate_blocks") or 0) + 1
                if previous_fingerprint == str(fingerprint)
                else 1
            )
            constraints["last_duplicate_fingerprint"] = str(fingerprint)

        signature = self._architecture_duplicate_signature(architecture or {})
        if any(signature.values()):
            blocked_signatures = list(constraints.get("blocked_architecture_signatures") or [])
            if signature not in blocked_signatures:
                blocked_signatures.append(signature)
            constraints["blocked_architecture_signatures"] = blocked_signatures

        streak = int(constraints.get("consecutive_duplicate_blocks") or 0) + 1
        constraints["consecutive_duplicate_blocks"] = streak
        task.config.constraints = constraints
        search_space = constraints.get("architecture_search_space")
        if isinstance(search_space, dict):
            self._annotate_architecture_search_space_history(task, search_space)
            constraints["architecture_search_space_overlay_updated_at"] = datetime.utcnow().isoformat()
            task.config.constraints = constraints
        return streak

    def _reset_duplicate_block_streak(self, task: Task) -> None:
        constraints = task.config.constraints or {}
        constraints["consecutive_duplicate_blocks"] = 0
        constraints["repeated_exact_duplicate_blocks"] = 0
        constraints["last_duplicate_fingerprint"] = ""
        task.config.constraints = constraints

    def _build_duplicate_streak_redesign_eval_result(
        self,
        *,
        exp_result: Dict[str, Any],
        duplicate_streak: int,
    ) -> Dict[str, Any]:
        """Create a deterministic redesign decision after repeated duplicate blocks."""
        duplicate_experiment = exp_result.get("duplicate_experiment") or {}
        metrics = exp_result.get("metrics") or duplicate_experiment.get("metrics") or {}
        skip_reason = exp_result.get("repeat_skip_reason") or "Duplicate experiment configuration blocked before training."
        return {
            "decision": "redesign",
            "effective_decision": "redesign",
            "planner_allowed": True,
            "allowed_change_scope": "architecture",
            "reason_code": "duplicate_streak_triggered_redesign",
            "metrics": metrics,
            "metrics_source": exp_result.get("metrics_source") or "historical_duplicate",
            "experiment_status": "skipped_duplicate",
            "duplicate_class": exp_result.get("duplicate_class"),
            "source_fingerprint": exp_result.get("source_fingerprint") or duplicate_experiment.get("fingerprint"),
            "source_path_id": exp_result.get("source_path_id") or duplicate_experiment.get("path_id"),
            "source_metrics": exp_result.get("source_metrics") or duplicate_experiment.get("metrics") or metrics,
            "fine_tune_space_exhausted": True,
            "suggestions": [
                "Repeated duplicate configurations exhausted local fine-tuning; request a non-equivalent architecture branch."
            ],
            "reasoning": (
                f"{duplicate_streak} consecutive duplicate experiment blocks were observed. "
                f"Last skip reason: {skip_reason}"
            ),
        }

    def _duplicate_search_exhausted(self, task: Task) -> bool:
        constraints = task.config.constraints or {}
        if constraints.get("duplicate_search_exhausted"):
            return True
        return bool(
            constraints.get("all_candidate_space_exhausted")
            and int(constraints.get("repeated_exact_duplicate_blocks") or 0) >= 3
        )

    def _architecture_duplicate_signature(self, architecture: Dict[str, Any]) -> Dict[str, str]:
        graph_hash = architecture_graph_hash(architecture)
        body = architecture.get("architecture", architecture) if isinstance(architecture, dict) else {}
        body = body if isinstance(body, dict) else {}
        coupling = body.get("coupling") if isinstance(body.get("coupling"), dict) else {}
        physics_module = component_identity(
            body.get("physics_module") or body.get("physics_module_type"),
            "module_type",
            "model_type",
        )
        coupling_object = component_identity(
            coupling.get("object") or body.get("coupling_object"),
            "object",
        )
        coupling_constraint = component_identity(
            coupling.get("constraint_type") or body.get("coupling_constraint_type"),
            "constraint_type",
        )
        return {
            **({"canonical_graph_hash": graph_hash} if graph_hash else {}),
            "architecture_family": str(
                body.get("architecture_family")
                or body.get("architecture_type")
                or body.get("type")
                or ""
            ).strip().lower(),
            "data_driven_backbone": component_identity(
                body.get("data_driven_model") or body.get("data_driven_backbone"),
                "model_type",
            ),
            "conceptual_module": component_identity(
                body.get("conceptual_model") or body.get("conceptual_module"),
                "model_type",
            ),
            "physics_module": physics_module,
            "physics_formula": component_identity(body.get("physics_formula")) or physics_formula_token(
                physics_module,
                coupling_object,
                coupling_constraint,
            ),
            "coupling_strategy": component_identity(
                coupling.get("strategy") or body.get("coupling_strategy"),
                "strategy",
            ),
            "coupling_level": component_identity(
                coupling.get("level") or body.get("coupling_level"),
                "level",
            ),
            "coupling_object": coupling_object,
            "coupling_constraint_type": coupling_constraint,
        }

    def _collect_architecture_semantic_issues(self, architecture: Dict[str, Any], task: Optional[Task] = None) -> List[str]:
        """Check high-level architecture semantics before Experimenter starts."""
        if task is not None and graph_search_enabled(task.config.constraints):
            try:
                validate_graph_identity(architecture)
                return []
            except ValueError as exc:
                return [str(exc)]
        body = architecture.get("architecture", architecture)
        architecture_type = str(
            body.get("architecture_family")
            or body.get("architecture_type")
            or body.get("type")
            or ""
        ).strip().lower()
        coupling = body.get("coupling") or {}

        data_driven_backbone = component_identity(
            body.get("data_driven_model") or body.get("data_driven_backbone"),
            "model_type",
        )
        conceptual_module = component_identity(
            body.get("conceptual_model") or body.get("conceptual_module"),
            "model_type",
        )
        physics_module_type = component_identity(
            body.get("physics_module") or body.get("physics_module_type"),
            "module_type",
            "model_type",
        )
        coupling_strategy = component_identity(
            coupling.get("strategy") or body.get("coupling_strategy"),
            "strategy",
        )
        coupling_constraint_type = component_identity(
            coupling.get("constraint_type") or body.get("coupling_constraint_type"),
            "constraint_type",
        )
        coupling_object = component_identity(
            coupling.get("object") or body.get("coupling_object"),
            "object",
        )
        coupling_level = component_identity(
            coupling.get("level") or body.get("coupling_level"),
            "level",
        )

        issues: List[str] = []
        hybrid_couplings = set(HYBRID_COUPLING_STRATEGIES)
        internal_couplings = set(INTERNAL_COUPLING_STRATEGIES)

        if architecture_type == "hybrid":
            if not data_driven_backbone:
                issues.append("hybrid architecture requires an explicit data-driven backbone")
            if not conceptual_module or conceptual_module in {"none", "null"}:
                issues.append("hybrid architecture requires an explicit conceptual module")
            if not coupling_strategy:
                issues.append("hybrid architecture requires an explicit external coupling strategy")
            elif coupling_strategy not in hybrid_couplings:
                issues.append(f"{coupling_strategy} is not a valid hybrid coupling strategy")

        if architecture_type == "physics_guided":
            if not data_driven_backbone:
                issues.append("physics_guided architecture requires an explicit data-driven backbone")
            if not coupling_strategy:
                issues.append("physics_guided architecture requires an explicit internal coupling strategy")
            elif coupling_strategy in hybrid_couplings:
                issues.append(f"{coupling_strategy} is a hybrid coupling and is invalid for physics_guided")
            elif coupling_strategy not in internal_couplings:
                issues.append(f"{coupling_strategy} is not a valid physics-guided coupling strategy")

            if coupling_strategy == "physics_constraint_loss" and not physics_module_type:
                issues.append("physics_constraint_loss requires an explicit physics module")
            if (
                coupling_strategy == "physics_constraint_loss"
                and (coupling_constraint_type == "pde_residual" or coupling_object == "pde_residual")
                and physics_module_type == "pde_residual"
            ):
                issues.append(
                    "pde_residual is a constraint type, not a concrete physics module; use a concrete residual module such as water_balance_residual"
                )

        issues.extend(
            validate_coupling_constraints(
                architecture_type=architecture_type,
                strategy=coupling_strategy,
                data_driven_type=data_driven_backbone,
                conceptual_type=conceptual_module,
                physics_type=physics_module_type,
                level=coupling_level,
                obj=coupling_object,
            )
        )

        if architecture_type == "pure_data_driven" and coupling_strategy:
            issues.append("pure_data_driven architecture must not define a coupling strategy")
        if architecture_type == "pure_conceptual" and coupling_strategy:
            issues.append("pure_conceptual architecture must not define a coupling strategy")

        if task is not None:
            gr4j_issue = gr4j_input_support_issue(
                conceptual_module,
                self._dataset_dynamic_inputs(task),
            )
            if gr4j_issue:
                issues.append(gr4j_issue)

        module_plan = self._module_registry.build_module_plan(
            architecture,
            dynamic_inputs=self._dataset_dynamic_inputs(task) if task is not None else None,
            static_attributes=self._dataset_static_attributes(task) if task is not None else None,
        )
        selected_coupling_template = str(module_plan.get("selected_coupling_template") or "").strip()
        if selected_coupling_template:
            coupling_spec = self._module_registry.get_module(selected_coupling_template)
            allowed_architectures = list((coupling_spec.compatible_with or {}).get("architecture_family") or []) if coupling_spec else []
            if allowed_architectures and architecture_type not in [str(item).strip().lower() for item in allowed_architectures]:
                issues.append(
                    f"selected coupling module {selected_coupling_template} is not compatible with architecture_family={architecture_type}"
                )

        return list(dict.fromkeys(issues))

    def _prepare_planner_replan_context(
        self,
        task: Task,
        architecture: Dict[str, Any],
        planner_trace: List[Dict[str, Any]],
        invalid_reason: str,
        blueprint_summary: Optional[str] = None,
        validation_summary: Optional[str] = None,
    ) -> Dict[str, Any]:
        body = architecture.get("architecture", architecture)
        policy = semantic_issue_to_replan_policy(invalid_reason, architecture or {})
        return {
            "invalid_reason": invalid_reason,
            "previous_architecture": architecture,
            "previous_module_plan": (body.get("module_plan") or architecture.get("module_plan") or {}),
            "planner_trace": planner_trace,
            "path_history_summary": self._memory_store.summarize_path_history(task, limit=5),
            "dataset_summary": self._summarize_dataset_conditions(task),
            "stable_fields": [
                f"task_type={task.config.task_type}",
                f"time_scale={task.config.time_scale}",
                f"dataset={task.config.data_config.dataset}",
                *list(policy.get("stable_fields") or []),
            ],
            "fields_to_change": list(policy.get("fields_to_change") or ["module selections"]),
            "retry_instruction": policy.get("retry_instruction", ""),
            "blueprint_summary": blueprint_summary or "",
            "validation_summary": validation_summary or "",
        }

    def _should_replan_after_experiment_failure(
        self,
        failed_result: Dict[str, Any],
        failure_message: str,
        *,
        task: Optional[Task] = None,
    ) -> bool:
        """Return True when an Experimenter failure is semantic and recoverable via replanning."""
        if task is not None and self._failure_belongs_to_pending_search_leaf(task):
            return False
        generation_source = str(failed_result.get("generation_source") or "").strip().lower()
        generation_mode = str(failed_result.get("generation_mode") or "").strip().lower()
        error_text = " ".join(
            [
                failure_message or "",
                str(failed_result.get("error") or ""),
                str((failed_result.get("validation_report") or {}).get("status") or ""),
            ]
        ).strip().lower()
        return (
            generation_source == "invalid_blueprint"
            or generation_mode == "invalid_blueprint"
            or "invalid model blueprint" in error_text
        )

    def _failure_belongs_to_pending_search_leaf(self, task: Task) -> bool:
        manager = self._get_search_tree_manager(task)
        if manager is None:
            return False
        constraints = task.config.constraints or {}
        active_node_id = str(
            constraints.get("latest_search_node_id")
            or manager.tree.get("active_node_id")
            or ""
        )
        if not active_node_id or active_node_id == str(manager.tree.get("root_id") or "root"):
            return False
        active_node = (manager.tree.get("nodes") or {}).get(active_node_id)
        if not isinstance(active_node, dict):
            return False
        if str(active_node.get("status") or "") in {"proxy_evaluated", "history_evaluated", "proxy_equivalent", "extended_proxy_evaluated", "full_evaluated", "fine_tuned", "pruned", "hard_pruned", "failed", "stopped", "terminal"}:
            return False
        pending_node = manager.select_next_incomplete_proxy_sweep_node()
        if not isinstance(pending_node, dict) or str(pending_node.get("node_id") or "") != active_node_id:
            return False
        parent_id = str(active_node.get("parent_id") or manager.tree.get("root_id") or "root")
        for sibling in manager._children_of(parent_id):
            if str(sibling.get("node_id") or "") == active_node_id:
                continue
            if str(sibling.get("status") or "") in {"proxy_evaluated", "history_evaluated", "proxy_equivalent", "extended_proxy_evaluated", "full_evaluated", "fine_tuned", "pruned", "hard_pruned", "failed", "stopped", "terminal"}:
                continue
            if manager._node_is_active_candidate(sibling):
                return True
        return False

    def _get_latest_planner_trace(self, workflow_history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract the most recent planner trace from workflow history."""
        for item in reversed(workflow_history):
            if item.get("agent") == "planner":
                return list((item.get("result") or {}).get("planner_trace") or [])
        return []

    def _get_max_invalid_architecture_replans(self, task_config: Optional[TaskConfig] = None) -> int:
        """Get how many semantic replans Planner may attempt before aborting."""
        raw_value = None
        if task_config is not None:
            raw_value = (task_config.constraints or {}).get("max_invalid_architecture_replans")
        if raw_value in (None, ""):
            raw_value = self.settings.get_project_config(
                "agents", "navigator", "max_invalid_architecture_replans", default=1
            )
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            value = 1
        return max(1, value)

    def _emit_progress(
        self,
        agent: AgentName,
        status: AgentStateStatus,
        action: str,
        log_message: Optional[str] = None,
        error: Optional[str] = None,
        iteration: Optional[int] = None,
    ) -> None:
        """
        Emit a progress update.

        Parameters
        ----------
        agent : AgentName
            Agent performing the action.
        status : AgentStateStatus
            New status.
        action : str
            Action description.
        log_message : Optional[str]
            Optional log message.
        error : Optional[str]
            Optional structured error message stored in workflow state.
        """
        if self._workflow_state is None:
            return

        # Update workflow state
        self._workflow_state.update_agent(agent, status, action, error=error, iteration=iteration)
        self._workflow_state.current_step = action

        if log_message:
            self._workflow_state.add_log(agent, log_message)

        if status in {AgentStateStatus.COMPLETED, AgentStateStatus.FAILED, AgentStateStatus.SKIPPED}:
            result_summary = self._summarize_agent_result(status, action, log_message, error)
            self._workflow_state.add_agent_result(
                agent,
                result_summary,
                iteration=iteration if iteration is not None else self._workflow_state.current_iteration or None,
                level="ERROR" if status == AgentStateStatus.FAILED else "INFO",
            )

        # Call callback if set
        progress_callback = getattr(self, "_progress_callback", None)
        if progress_callback:
            progress_callback(self._workflow_state)

    def _summarize_agent_result(
        self,
        status: AgentStateStatus,
        action: str,
        log_message: Optional[str],
        error: Optional[str],
    ) -> str:
        """Create a compact completion summary for the live display."""
        if status == AgentStateStatus.FAILED:
            return f"failed: {error or log_message or action}"
        if status == AgentStateStatus.SKIPPED:
            return f"skipped: {action}"
        return action or log_message or status.value

    def _parse_nh_metric_status(self, status_text: str) -> Optional[Dict[str, Any]]:
        """Parse epoch metrics from one-line NH status output."""
        val_match = re.search(
            r"Epoch\s+(?P<epoch>\d+)\s+average validation loss:\s+"
            r"(?P<val_loss>-?\d+(?:\.\d+)?)\s+--\s+Median validation metrics:.*?"
            r"NSE:\s+(?P<val_nse>-?\d+(?:\.\d+)?)",
            status_text,
            re.IGNORECASE,
        )
        if val_match:
            return {
                "epoch": int(val_match.group("epoch")),
                "val_loss": float(val_match.group("val_loss")),
                "val_nse": float(val_match.group("val_nse")),
            }

        train_match = re.search(
            r"Epoch\s+(?P<epoch>\d+)\s+average loss:\s+avg_loss:\s+"
            r"(?P<train_loss>-?\d+(?:\.\d+)?)",
            status_text,
            re.IGNORECASE,
        )
        if train_match:
            return {
                "epoch": int(train_match.group("epoch")),
                "train_loss": float(train_match.group("train_loss")),
            }
        return None

    async def run_workflow(
        self,
        task_config: TaskConfig,
        task_name: str,
        progress_callback: Optional[Callable[[WorkflowState], None]] = None,
        resume_checkpoint: Optional[WorkflowCheckpoint] = None,
    ) -> Tuple[Task, Dict[str, Any]]:
        """
        Run the complete workflow with Navigator as central coordinator.

        Navigator is the leader that:
        1. Receives user input -> assigns the task to Planner
        2. Receives Planner architecture -> assigns execution to Experimenter
        3. Receives Experimenter results -> assigns evaluation to Evaluator
        4. Receives Evaluator suggestion -> decides the next action:
           - Redesign architecture -> back to Planner
           - Tune parameters -> back to Experimenter
           - Success/Abort -> complete the workflow

        Parameters
        ----------
        task_config : TaskConfig
            Task configuration from form input.
        task_name : str
            Task name.
        progress_callback : Optional[Callable[[WorkflowState], None]]
            Callback for progress updates.

        Returns
        -------
        Tuple[Task, Dict[str, Any]]
            Created task and final results.
        """
        is_resume = resume_checkpoint is not None
        if is_resume:
            task_id = str((resume_checkpoint.task or {}).get("id") or f"task_{uuid.uuid4().hex[:8]}")
            self._workflow_state = resume_checkpoint.workflow_state
            self._workflow_state.status = "running"
            self._workflow_state.completed_at = None
            self._workflow_state.repair_active_elapsed_from_log_gaps()
            self._workflow_state.restart_active_segment_for_resume()
            self._resume_append_llm_logs = True
        else:
            task_id = f"task_{uuid.uuid4().hex[:8]}"
            self._workflow_state = WorkflowState(
                task_name=task_name,
                task_id=task_id,
            )
            self._workflow_state.start_workflow()
            self._resume_append_llm_logs = False
            clear_llm_logs()  # Clear previous LLM logs for new workflow

        if progress_callback:
            self.set_progress_callback(progress_callback)
            if is_resume and self._workflow_state is not None:
                progress_callback(self._workflow_state)
        loop = asyncio.get_running_loop()

        # Start session if needed
        if self.session is None:
            await self.start_session()

        # Training runs retain the historical iteration/artifact numbering.
        # New experiment profiles may cap architecture candidates separately so
        # proxy promotions do not consume search opportunities.
        configured_max_search_rounds = self._get_max_search_rounds(task_config)
        MAX_SEARCH_ROUNDS = (
            resume_checkpoint.max_search_rounds
            if is_resume and resume_checkpoint.max_search_rounds is not None
            else (
                resume_checkpoint.max_search_steps
                if is_resume and resume_checkpoint.max_search_steps is not None
                else configured_max_search_rounds
            )
        )
        MAX_TRAINING_RUNS = (
            resume_checkpoint.max_training_runs
            if is_resume and resume_checkpoint.max_training_runs is not None
            else (
                resume_checkpoint.max_iterations
                if is_resume and resume_checkpoint.max_iterations is not None
                else self._get_max_training_runs(task_config)
            )
        )
        # Compatibility alias used by existing checkpoint and artifact APIs.
        MAX_ITERATIONS = MAX_TRAINING_RUNS
        from hydroautoscientist.experimentation.study_budget import enabled as configuration_budget_enabled
        if configuration_budget_enabled(task_config.constraints):
            # Stage operations and configuration opportunities are distinct.
            MAX_ITERATIONS = int(task_config.constraints['configuration_budget'].get('max_stage_operations', 108))
        iteration = 0
        stopped_reason = "in_progress"

        # Current state tracking
        architecture = None
        experiment = None
        eval_result = None
        workflow_history = []
        self._latest_task = None
        self._latest_workflow_history = workflow_history
        self._latest_eval_result = None
        self._latest_iteration = 0
        current_path_info = None
        planner_policy_output = None
        pending_path_decision_type = "initial_design"
        resume_phase = resume_checkpoint.phase if is_resume else None
        resume_iteration = resume_checkpoint.iteration if is_resume else 0
        resume_exp_result = self._latest_experiment_history_result(
            resume_checkpoint.workflow_history
        ) if is_resume else None

        # ============================================================
        # STEP 1: Navigator creates task and makes initial assignment
        # ============================================================
        if is_resume:
            task = self._load_task_from_workspace(
                Path(resume_checkpoint.task_workspace),
                fallback_config=task_config,
                fallback_task_id=task_id,
            )
            task.experiments = self._merge_experiment_ids(
                task.workspace_path,
                resume_checkpoint.task_experiments,
            )
            self._initialize_workflow_budget(
                max_search_rounds=MAX_SEARCH_ROUNDS,
                max_training_runs=MAX_TRAINING_RUNS,
                search_round_count=resume_checkpoint.search_round_count,
                training_run_count=(
                    resume_checkpoint.training_run_count or resume_iteration
                ),
                search_candidate_keys=resume_checkpoint.search_candidate_keys,
            )
            self._synchronize_workflow_task_identity(task)
            self._restore_value_guided_search_tree_from_checkpoint(task, resume_checkpoint)
            if self.session is not None:
                self.session.set_current_task(task)
            architecture = resume_checkpoint.architecture
            eval_result = resume_checkpoint.eval_result
            workflow_history = list(resume_checkpoint.workflow_history or [])
            current_path_info = resume_checkpoint.current_path_info
            pending_path_decision_type = resume_checkpoint.pending_path_decision_type
            iteration = max(0, resume_iteration - 1)
            if resume_phase == "navigation_decided":
                iteration = resume_iteration
            self._latest_task = task
            self._latest_workflow_history = workflow_history
            self._latest_eval_result = eval_result
            self._latest_iteration = resume_iteration
            self._current_checkpoint_phase = resume_phase or "created"
            self._current_checkpoint_architecture = architecture
            self._current_checkpoint_path_info = current_path_info
            self._current_checkpoint_pending_decision = pending_path_decision_type
            self._current_checkpoint_max_iterations = MAX_ITERATIONS
            self._current_checkpoint_incomplete_experiment_id = resume_checkpoint.incomplete_experiment_id
            if resume_phase == "experiment_started" and resume_checkpoint.incomplete_experiment_id:
                task.config.constraints["resume_reuse_experiment_id"] = resume_checkpoint.incomplete_experiment_id
                workflow_history.append({
                    "iteration": resume_iteration,
                    "agent": "experimenter",
                    "action": "interrupted_incomplete",
                    "result": {
                        "experiment_id": resume_checkpoint.incomplete_experiment_id,
                        "status": "interrupted_incomplete",
                    },
                })
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Resuming workflow from phase={resume_phase}, iteration={resume_iteration}"
            )
            self._save_workflow_checkpoint(
                task=task,
                phase=resume_phase or "created",
                iteration=resume_iteration,
                max_iterations=MAX_ITERATIONS,
                architecture=architecture,
                workflow_history=workflow_history,
                eval_result=eval_result,
                current_path_info=current_path_info,
                pending_path_decision_type=pending_path_decision_type,
                status="running",
                incomplete_experiment_id=resume_checkpoint.incomplete_experiment_id,
            )
            if not task.config.constraints.get("architecture_search_space"):
                self._generate_architecture_search_space_artifacts(task)
            if resume_phase in {"created", "architecture_search_space_generated"}:
                # A startup failure can occur before the initial Navigator
                # assignment. Resume that unfinished step rather than silently
                # omitting one of the method's decision stages.
                assignment = await self.analyze_and_assign(task)
                self._workflow_state.add_log(
                    AgentName.NAVIGATOR,
                    f"LLM workflow analysis summary:\n{assignment.workflow_plan}",
                )
                self._save_workflow_checkpoint(
                    task=task,
                    phase="assigned",
                    iteration=0,
                    max_iterations=MAX_ITERATIONS,
                    architecture=None,
                    workflow_history=workflow_history,
                    eval_result=None,
                    current_path_info=None,
                    pending_path_decision_type=pending_path_decision_type,
                    status="running",
                )
        else:
            self._emit_progress(
                AgentName.NAVIGATOR,
                AgentStateStatus.RUNNING,
                "Creating task...",
                "Navigator: Creating task workspace"
            )

            task = await self.create_task(task_name, task_config)
            # Seed the initial budget with the adaptive ladder's full-run
            # contract so the first candidate trains to the difficulty-aware
            # target (with global-best early stopping) instead of the
            # config-generator default.  Without this the controlled-research
            # parent eligibility rejects the node as training-incomplete.
            ladder = self._adaptive_budget_ladder(task)
            full_entry = dict(ladder.get("full_run") or {})
            if full_entry.get("target_full_epochs") is not None:
                initial_budget = dict(
                    (task.config.constraints or {}).get("experiment_budget") or {}
                )
                for key in (
                    "target_full_epochs",
                    "min_epochs",
                    "max_epochs",
                    "early_stopping",
                    "patience_early_stopping",
                    "early_stopping_mode",
                    "early_stopping_floor_epochs",
                    "budget_source",
                    "budget_rationale",
                    "adaptive_scale_band",
                    "estimated_train_windows",
                ):
                    if full_entry.get(key) is not None:
                        initial_budget.setdefault(key, full_entry[key])
                task.config.constraints["experiment_budget"] = (
                    self._apply_sealed_evaluation_budget(task, initial_budget)
                )
            self._initialize_workflow_budget(
                max_search_rounds=MAX_SEARCH_ROUNDS,
                max_training_runs=MAX_TRAINING_RUNS,
            )
            self._synchronize_workflow_task_identity(task)
            self._latest_task = task
            if (task.config.constraints.get("graph_search") or {}).get("local_reference"):
                from hydroautoscientist.search.graph_trial_challenge import load_local_reference, reference_history_event

                reference = load_local_reference(task)
                workflow_history.append(reference_history_event(reference))
                self._latest_workflow_history = workflow_history
            self._save_workflow_checkpoint(
                task=task,
                phase="created",
                iteration=0,
                max_iterations=MAX_ITERATIONS,
                architecture=None,
                workflow_history=workflow_history,
                eval_result=None,
                current_path_info=None,
                pending_path_decision_type=pending_path_decision_type,
                status="running",
            )

            self._generate_architecture_search_space_artifacts(task)
            self._save_workflow_checkpoint(
                task=task,
                phase="architecture_search_space_generated",
                iteration=0,
                max_iterations=MAX_ITERATIONS,
                architecture=None,
                workflow_history=workflow_history,
                eval_result=None,
                current_path_info=None,
                pending_path_decision_type=pending_path_decision_type,
                status="running",
            )

            self._emit_progress(
                AgentName.NAVIGATOR,
                AgentStateStatus.RUNNING,
                "Requesting LLM workflow analysis...",
                "Navigator: Requesting LLM workflow analysis and assignment"
            )

            # Navigator uses LLM to analyze task and make assignment
            assignment = await self.analyze_and_assign(task)

            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"LLM workflow analysis summary:\n{assignment.workflow_plan}"
            )

            self._emit_progress(
                AgentName.NAVIGATOR,
                AgentStateStatus.COMPLETED,
                "Task analyzed and assigned",
                f"Navigator: Task assigned to Planner (task_type: {task.config.task_type})"
            )
            self._save_workflow_checkpoint(
                task=task,
                phase="assigned",
                iteration=0,
                max_iterations=MAX_ITERATIONS,
                architecture=None,
                workflow_history=workflow_history,
                eval_result=None,
                current_path_info=None,
                pending_path_decision_type=pending_path_decision_type,
                status="running",
            )

        from hydroautoscientist.search.local_trial_portfolio import import_portfolio
        if (task.config.constraints.get('graph_search') or {}).get('import_local_portfolio'):
            manager = self._get_search_tree_manager(task)
            imported = import_portfolio(task, manager)
            self._workflow_search_candidate_keys.update('graph:' + key for key in imported)
            self._refresh_workflow_search_tree_snapshot(manager)

        separate_search_budget = MAX_SEARCH_ROUNDS is not None
        CLOSEOUT_ITERATIONS = (
            0
            if separate_search_budget
            else self._get_closeout_iterations(task.config, MAX_ITERATIONS)
        )

        # ============================================================
        # MAIN WORKFLOW LOOP: Navigator coordinates agent execution
        # ============================================================
        while MAX_ITERATIONS is None or iteration < self._effective_workflow_iteration_limit(task, MAX_ITERATIONS):
            iteration += 1
            self._latest_iteration = iteration
            self._workflow_state.start_iteration(iteration)

            # Fast-forward flag: when a root-level architecture hypothesis
            # returns a historical duplicate, we skip the LLM Evaluator
            # and use the cached metrics directly.
            fast_forwarded_root_duplicate: Dict[str, Any] = {}
            forced_duplicate_redesign_eval_result: Dict[str, Any] = {}
            iteration_consumed = True
            workflow_budget_run: Dict[str, Any] = {}

            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"=== Iteration {iteration} ==="
            )

            # --------------------------------------------------------
            # PHASE A: Run Planner (if needed)
            # --------------------------------------------------------
            resume_current_phase = (
                resume_phase
                if is_resume and iteration == resume_iteration
                else None
            )
            need_planner = architecture is None
            if resume_current_phase in {
                "planner_completed",
                "experiment_started",
                "experiment_completed",
                "evaluator_completed",
            }:
                need_planner = False
            if need_planner:
                self._build_memory_support(
                    task,
                    {},
                    {"evidence_stage": "task_context"},
                    iteration=iteration,
                    write_artifact=True,
                    artifact_context="planner_prompt",
                )
                frontier_result = self._prepare_planner_layer_frontier(task)
                frontier_status = str(frontier_result.get("status") or "")
                if frontier_status == "execute_existing_node":
                    manager = self._get_search_tree_manager(task)
                    node_id = frontier_result.get("node_id")
                    node = (
                        (manager.tree.get("nodes") or {}).get(node_id)
                        if manager is not None
                        else None
                    )
                    node_architecture = (
                        node.get("architecture")
                        if isinstance(node, dict)
                        and isinstance(node.get("architecture"), dict)
                        else {}
                    )
                    if node_architecture:
                        architecture = dict(node_architecture)
                        architecture["iteration"] = iteration
                        planner_policy_output = None
                        self._apply_selected_search_action_budget(task)
                        current_path_info = self._path_info_from_selected_search_node(
                            task=task,
                            fallback_path_info=current_path_info,
                            architecture=architecture,
                            iteration=iteration,
                            decision_type=pending_path_decision_type,
                        )
                        self._save_architecture_design_for_task(task, architecture)
                        need_planner = False
                elif frontier_status == "subtree_exhausted":
                    workflow_history.append(
                        {
                            "iteration": iteration,
                            "agent": "navigator",
                            "action": "search_tree_subtree_exhausted",
                            "result": {
                                **frontier_result,
                                "iteration_budget_consumed": False,
                            },
                        }
                    )
                    architecture = None
                    pending_path_decision_type = "redesign"
                    iteration = self._mark_planner_failure_step_not_counted(
                        iteration=iteration,
                        max_iterations=MAX_ITERATIONS,
                        reason=(
                            "search-tree branch has no legal new architecture; "
                            "backtracked before Planner execution"
                        ),
                    )
                    self._save_workflow_checkpoint(
                        task=task,
                        phase="search_tree_subtree_exhausted",
                        iteration=iteration,
                        max_iterations=MAX_ITERATIONS,
                        architecture=None,
                        workflow_history=workflow_history,
                        eval_result=eval_result,
                        current_path_info=current_path_info,
                        pending_path_decision_type=pending_path_decision_type,
                        status="running",
                    )
                    continue
                elif frontier_status == "tree_exhausted":
                    constraints = task.config.constraints or {}
                    constraints["value_guided_stop_requested"] = True
                    constraints["value_guided_stop_reason"] = (
                        frontier_result.get("reason")
                        or "search_tree_exhausted_no_legal_architecture"
                    )
                    task.config.constraints = constraints
                    stopped_reason = str(constraints["value_guided_stop_reason"])
                    iteration = self._mark_planner_failure_step_not_counted(
                        iteration=iteration,
                        max_iterations=MAX_ITERATIONS,
                        reason="search tree exhausted before experiment execution",
                    )
                    self._save_workflow_checkpoint(
                        task=task,
                        phase="search_tree_exhausted",
                        iteration=iteration,
                        max_iterations=MAX_ITERATIONS,
                        architecture=None,
                        workflow_history=workflow_history,
                        eval_result=eval_result,
                        current_path_info=current_path_info,
                        pending_path_decision_type="stop",
                        status="running",
                    )
                    break
            if need_planner:
                # Set Planner as RUNNING before calling execute
                self._emit_progress(
                    AgentName.PLANNER,
                    AgentStateStatus.RUNNING,
                    "Preparing architecture prompt...",
                    "Planner: Preparing architecture design request"
                )

                self._emit_progress(
                    AgentName.NAVIGATOR,
                    AgentStateStatus.RUNNING,
                    f"Iteration {iteration}: Planner is requesting LLM design...",
                    "Navigator: Assigned task to Planner; awaiting architecture design"
                )

                try:
                    planner_result = await self._execute_planner_with_replan(
                        task=task,
                        iteration=iteration,
                    )

                    if not planner_result.success:
                        self._log_planner_failure_details(planner_result.data or {})
                        failure_message = str(planner_result.message or "Architecture design failed")
                        if self._handle_planner_design_failure(
                            task=task,
                            planner_result=planner_result.data or {},
                            failure_message=failure_message,
                        ):
                            workflow_history.append({
                                "iteration": iteration,
                                "agent": "planner",
                                "action": "architecture_design_failed",
                                "result": {
                                    "status": "failed",
                                    "error": failure_message,
                                    "planner_trace": (planner_result.data or {}).get("planner_trace") or [],
                                    "iteration_budget_consumed": False,
                                    "recovery": "search_tree_backtrack",
                                },
                            })
                            self._latest_workflow_history = workflow_history
                            self._emit_progress(
                                AgentName.NAVIGATOR,
                                AgentStateStatus.RUNNING,
                                "Planner redesign was outside the search space; backtracking...",
                                "Navigator: Marked infeasible redesign action and selected the next search-tree route",
                            )
                            architecture, pending_path_decision_type = self._apply_active_search_node_route(
                                task=task,
                                architecture=architecture,
                                pending_path_decision_type=pending_path_decision_type,
                            )
                            architecture = self._architecture_from_active_search_node(task, fallback=architecture)
                            iteration = self._mark_planner_failure_step_not_counted(
                                iteration=iteration,
                                max_iterations=MAX_ITERATIONS,
                                reason="planner redesign failed and was recovered by search-tree backtracking",
                            )
                            if architecture is None:
                                self._save_workflow_checkpoint(
                                    task=task,
                                    phase="planner_redesign_failed_backtracked",
                                    iteration=iteration,
                                    max_iterations=MAX_ITERATIONS,
                                    architecture=architecture,
                                    workflow_history=workflow_history,
                                    eval_result=eval_result,
                                    current_path_info=current_path_info,
                                    pending_path_decision_type=pending_path_decision_type,
                                    status="running",
                                )
                                continue
                            current_path_info = self._path_info_from_selected_search_node(
                                task=task,
                                fallback_path_info=current_path_info,
                                architecture=architecture,
                                iteration=iteration,
                                decision_type=pending_path_decision_type,
                            )
                            planner_policy_output = None
                            self._save_workflow_checkpoint(
                                task=task,
                                phase="planner_redesign_failed_backtracked",
                                iteration=iteration,
                                max_iterations=MAX_ITERATIONS,
                                architecture=architecture,
                                workflow_history=workflow_history,
                                eval_result=eval_result,
                                current_path_info=current_path_info,
                                pending_path_decision_type=pending_path_decision_type,
                                status="running",
                            )
                            continue
                        else:
                            raise Exception(planner_result.message)

                    self._emit_progress(
                        AgentName.PLANNER,
                        AgentStateStatus.RUNNING,
                        "Validating architecture and module plan...",
                        "Planner: Validating LLM design against module library",
                    )
                    architecture = planner_result.data.get("architecture", {})
                    architecture["iteration"] = iteration
                    current_path_info = self._create_path_info(
                        architecture=architecture,
                        iteration=iteration,
                        decision_type=pending_path_decision_type,
                        previous_path_info=current_path_info,
                    )
                    planner_policy_output = self._write_planner_policy_prior_artifact(
                        task=task,
                        architecture=architecture,
                        iteration=iteration,
                        path_info=current_path_info,
                        eval_result=eval_result,
                        planner_candidate_actions=(planner_result.data or {}).get("candidate_actions"),
                        planner_architecture_hypotheses=(planner_result.data or {}).get("architecture_hypotheses"),
                        planner_replan_context=(
                            (planner_result.data or {}).get("planner_replan_context_used")
                            or (planner_result.data or {}).get("planner_replan_context")
                            or (task.config.constraints or {}).get("planner_replan_context")
                        ),
                    )
                    constraints = task.config.constraints or {}
                    constraints.pop("value_guided_planner_route_requested", None)
                    constraints.pop("force_planner_redesign", None)
                    constraints.pop("planner_replan_context", None)
                    constraints.pop("planner_layer_candidate_ids", None)
                    constraints.pop("planner_layer_parent_node_id", None)
                    task.config.constraints = constraints
                    if planner_policy_output.get("search_tree_replan_required"):
                        workflow_history.append(
                            {
                                "iteration": iteration,
                                "agent": "navigator",
                                "action": "planner_hypotheses_saturated_branch",
                                "result": {
                                    "parent_node_id": planner_policy_output.get(
                                        "search_tree_saturated_parent_id"
                                    ),
                                    "iteration_budget_consumed": False,
                                },
                            }
                        )
                        architecture = None
                        pending_path_decision_type = "redesign"
                        iteration = self._mark_planner_failure_step_not_counted(
                            iteration=iteration,
                            max_iterations=MAX_ITERATIONS,
                            reason=(
                                "Planner hypotheses produced no new architecture; "
                                "backtracked to the next legal branch"
                            ),
                        )
                        self._save_workflow_checkpoint(
                            task=task,
                            phase="planner_hypotheses_saturated_branch",
                            iteration=iteration,
                            max_iterations=MAX_ITERATIONS,
                            architecture=None,
                            workflow_history=workflow_history,
                            eval_result=eval_result,
                            current_path_info=current_path_info,
                            pending_path_decision_type=pending_path_decision_type,
                            status="running",
                        )
                        continue
                    if planner_policy_output.get("search_tree_exhausted"):
                        constraints["value_guided_stop_requested"] = True
                        constraints["value_guided_stop_reason"] = (
                            "search_tree_exhausted_no_new_architecture"
                        )
                        task.config.constraints = constraints
                        iteration = self._mark_planner_failure_step_not_counted(
                            iteration=iteration,
                            max_iterations=MAX_ITERATIONS,
                            reason="search tree exhausted before experiment execution",
                        )
                        stopped_reason = str(constraints["value_guided_stop_reason"])
                        self._save_workflow_checkpoint(
                            task=task,
                            phase="search_tree_exhausted",
                            iteration=iteration,
                            max_iterations=MAX_ITERATIONS,
                            architecture=None,
                            workflow_history=workflow_history,
                            eval_result=eval_result,
                            current_path_info=current_path_info,
                            pending_path_decision_type="stop",
                            status="running",
                        )
                        break
                    self._apply_selected_search_action_budget(task)
                    architecture = self._architecture_from_active_search_node(task, fallback=architecture)
                    current_path_info = self._path_info_from_selected_search_node(
                        task=task,
                        fallback_path_info=current_path_info,
                        architecture=architecture,
                        iteration=iteration,
                        decision_type=pending_path_decision_type,
                    )
                    self._save_architecture_design_for_task(task, architecture)

                    # Planner submits result to Navigator
                    self._emit_progress(
                        AgentName.PLANNER,
                        AgentStateStatus.COMPLETED,
                        f"Architecture: {self._summarize_architecture_for_log(architecture)}",
                        "Planner: Architecture design submitted to Navigator"
                    )

                    workflow_history.append({
                        "iteration": iteration,
                        "agent": "planner",
                        "action": "architecture_design",
                        "result": {
                            **architecture,
                            "path_info": current_path_info,
                            "planner_trace": (planner_result.data or {}).get("planner_trace") or [],
                            "planner_policy_prior_path": planner_policy_output.get("artifact_path"),
                            "candidate_actions": planner_policy_output.get("candidate_actions") or [],
                        },
                    })
                    self._latest_workflow_history = workflow_history
                    self._log_planner_iteration_details(
                        iteration,
                        architecture,
                        current_path_info,
                        (planner_result.data or {}).get("planner_trace") or [],
                    )
                    self._save_workflow_checkpoint(
                        task=task,
                        phase="planner_completed",
                        iteration=iteration,
                        max_iterations=MAX_ITERATIONS,
                        architecture=architecture,
                        workflow_history=workflow_history,
                        eval_result=eval_result,
                        current_path_info=current_path_info,
                        pending_path_decision_type=pending_path_decision_type,
                        status="running",
                    )

                except Exception as e:
                    self._emit_progress(
                        AgentName.PLANNER,
                        AgentStateStatus.FAILED,
                        "Planning failed",
                        f"Planner error: {str(e)}",
                        error=str(e),
                    )
                    self._workflow_state.complete_workflow(success=False)
                    # Save logs even on failure
                    log_path = None
                    if task.workspace_path:
                        log_path = self._save_workflow_logs_for_task(task)
                        self._save_llm_logs_for_task(task)
                    self._save_workflow_checkpoint(
                        task=task,
                        phase="failed",
                        iteration=self._latest_iteration,
                        max_iterations=MAX_ITERATIONS,
                        architecture=architecture,
                        workflow_history=workflow_history,
                        eval_result=eval_result,
                        current_path_info=current_path_info,
                        pending_path_decision_type=pending_path_decision_type,
                        status="failed",
                    )
                    self._write_task_manifest(task)
                    return task, {
                        "status": "failed",
                        "error": str(e),
                        "total_iterations": self._latest_iteration,
                        "experiments_count": len(task.experiments),
                        "stopped_reason": "non_recoverable_failure",
                        "iteration_result_entries": self._iteration_result_entries_for_results(),
                        "history": workflow_history,
                        "log_path": str(log_path) if task.workspace_path else None,
                    }

            # --------------------------------------------------------
            # PHASE B: Run Experimenter
            # --------------------------------------------------------
            # Set Experimenter as RUNNING before calling
            self._emit_progress(
                AgentName.EXPERIMENTER,
                AgentStateStatus.RUNNING,
                "Preparing experiment workspace...",
                "Experimenter: Preparing model/config/training pipeline"
            )

            self._emit_progress(
                AgentName.NAVIGATOR,
                AgentStateStatus.RUNNING,
                f"Iteration {iteration}: Waiting for Experimenter...",
                "Navigator: Assigned task to Experimenter, waiting for result"
            )

            try:
                exp_result_agent = None
                if architecture and current_path_info is None:
                    current_path_info = self._create_path_info(
                        architecture=architecture,
                        iteration=iteration,
                        decision_type=pending_path_decision_type,
                        previous_path_info=None,
                    )
                elif current_path_info:
                    current_path_info = {
                        **current_path_info,
                        "iteration": iteration,
                        "decision_type": pending_path_decision_type,
                    }
                current_path_info = self._path_info_from_selected_search_node(
                    task=task,
                    fallback_path_info=current_path_info,
                    architecture=architecture,
                    iteration=iteration,
                    decision_type=pending_path_decision_type,
                )
                current_path_info = self._mark_path_trial_started(
                    current_path_info,
                    iteration=iteration,
                )

                restored_experiment_for_resume = bool(
                    resume_current_phase in {"experiment_completed", "evaluator_completed"}
                    and resume_exp_result
                )
                if restored_experiment_for_resume:
                    exp_result_agent = AgentResult(
                        success=True,
                        data=dict(resume_exp_result or {}),
                        message="Restored experiment result from checkpoint",
                    )
                else:
                    # Resolve the executable graph before charging its budget
                    # or saving an experiment-start checkpoint. A repaired
                    # architecture must never debit the stale proposal's graph.
                    self._validate_selected_node_experiment_contract(
                        task=task,
                        architecture=architecture,
                        path_info=current_path_info,
                    )
                    workflow_budget_run = self._record_workflow_budget_run(
                        task=task,
                        iteration=iteration,
                        path_info=current_path_info,
                        architecture=architecture,
                    )
                    if not workflow_budget_run.get("allowed"):
                        # Controlled-research training is authorized and
                        # accounted separately (training_authorized,
                        # max_children, its own state budget); the search-round
                        # budget must not block it.
                        controlled_training = str(
                            pending_path_decision_type or ""
                        ) == "controlled_research_v1"
                        if not controlled_training:
                            stopped_reason = str(
                                workflow_budget_run.get("reason")
                                or "max_search_rounds_reached"
                            )
                            if self._workflow_state is not None:
                                self._workflow_state.add_log(
                                    AgentName.NAVIGATOR,
                                    "Search budget blocked an unvisited candidate before "
                                    f"training: search_round={workflow_budget_run.get('search_round')} "
                                    f"candidate={workflow_budget_run.get('candidate_key')}",
                                    level="WARN",
                                )
                            break
                        if self._workflow_state is not None:
                            self._workflow_state.add_log(
                                AgentName.NAVIGATOR,
                                "Controlled-research training bypasses the search-round "
                                "budget (authorized and counted separately)",
                            )
                    if hasattr(self.experimenter, "set_progress_callback"):
                        self.experimenter.set_progress_callback(
                            self._create_experimenter_progress_callback(iteration, loop)
                        )
                    predicted_experiment_id = self._predict_next_experiment_id(task)
                    self._save_workflow_checkpoint(
                        task=task,
                        phase="experiment_started",
                        iteration=iteration,
                        max_iterations=MAX_ITERATIONS,
                        architecture=architecture,
                        workflow_history=workflow_history,
                        eval_result=eval_result,
                        current_path_info=current_path_info,
                        pending_path_decision_type=pending_path_decision_type,
                        status="running",
                        incomplete_experiment_id=predicted_experiment_id,
                    )
                    exp_result_agent = await self.experimenter.execute(task, architecture)
                    from hydroautoscientist.experimentation.study_budget import sync_counts
                    configuration_count = sync_counts(task)
                    if configuration_count is not None:
                        self._workflow_training_run_count = configuration_count
                        workflow_budget_run['training_run'] = configuration_count
                if not exp_result_agent.success:
                    failed_result = exp_result_agent.data or {}
                    failure_message = str(
                        exp_result_agent.message
                        or failed_result.get("error")
                        or "Experiment failed"
                    )
                    self._log_experiment_failure_details(iteration, failed_result)
                    workflow_history.append({
                        "iteration": iteration,
                        "agent": "experimenter",
                        "action": "experiment_failed",
                        "result": {
                            **failed_result,
                            "failure_message": failure_message,
                            "architecture_type": architecture.get("architecture_type") if isinstance(architecture, dict) else None,
                            "path_info": current_path_info,
                        },
                    })
                    self._latest_workflow_history = workflow_history
                    self._log_experiment_iteration_details(
                        iteration=iteration,
                        architecture=architecture,
                        exp_result=failed_result,
                        path_info=current_path_info,
                    )
                    controlled_failure_status = (
                        self._record_controlled_research_v1_result(
                            task=task,
                            architecture=architecture,
                            exp_result={
                                **failed_result,
                                "error": failure_message,
                            },
                            eval_result=None,
                            succeeded=False,
                            iteration=iteration,
                        )
                    )
                    if controlled_failure_status.get("status") != "not_controlled_route":
                        next_controlled_route = (
                            self._prepare_controlled_research_v1_route(task)
                        )
                        if next_controlled_route is None:
                            stopped_reason = (
                                "controlled_research_v1_exhausted_after_failure"
                            )
                            break
                        architecture = dict(
                            next_controlled_route["architecture"]
                        )
                        current_path_info = None
                        planner_policy_output = None
                        pending_path_decision_type = "controlled_research_v1"
                        self._save_workflow_checkpoint(
                            task=task,
                            phase="navigation_decided",
                            iteration=iteration,
                            max_iterations=MAX_ITERATIONS,
                            architecture=architecture,
                            workflow_history=workflow_history,
                            eval_result=eval_result,
                            current_path_info=current_path_info,
                            pending_path_decision_type=pending_path_decision_type,
                            status="running",
                        )
                        continue
                    next_root_node = self._hard_prune_static_failed_root_child(
                        task=task,
                        failed_result=failed_result,
                        failure_message=failure_message,
                    )
                    if next_root_node is not None:
                        if self._workflow_state is not None:
                            self._workflow_state.add_log(
                                AgentName.NAVIGATOR,
                                "Iteration "
                                f"{iteration} static_check_failed_hard_prune: "
                                f"{next_root_node.get('node_id')}"
                            )
                        architecture = dict(next_root_node.get("architecture") or {}) or None
                        current_path_info = None
                        planner_policy_output = None
                        pending_path_decision_type = "fine_tune"
                        self._emit_progress(
                            AgentName.NAVIGATOR,
                            AgentStateStatus.RUNNING,
                            "Static check pruned one root candidate; continuing proxy sweep",
                            "Navigator: Hard-pruned failed architecture hypothesis and selected the next root child",
                        )
                        self._save_workflow_checkpoint(
                            task=task,
                            phase="navigation_decided",
                            iteration=iteration,
                            max_iterations=MAX_ITERATIONS,
                            architecture=architecture,
                            workflow_history=workflow_history,
                            eval_result=eval_result,
                            current_path_info=current_path_info,
                            pending_path_decision_type=pending_path_decision_type,
                            status="running",
                        )
                        continue
                    self._record_failed_architecture_candidate(
                        task=task,
                        architecture=architecture or {},
                        failed_result={
                            **failed_result,
                            "failure_type": failed_result.get("failure_type") or "runtime_error",
                            "failure_category": failed_result.get("failure_category") or "engineering_failure",
                        },
                        failure_message=failure_message,
                        iteration=iteration,
                    )
                    if self._should_replan_after_experiment_failure(failed_result, failure_message, task=task):
                        self._hard_prune_failed_search_node_for_replan(
                            task=task,
                            failure_message=failure_message,
                        )
                        selected_modules = failed_result.get("selected_modules") or []
                        missing_modules = failed_result.get("missing_modules") or []
                        planner_trace = self._get_latest_planner_trace(workflow_history)
                        blueprint_summary = (
                            f"generation_source={failed_result.get('generation_source') or '-'}; "
                            f"generation_mode={failed_result.get('generation_mode') or '-'}; "
                            f"selected_modules={selected_modules}; "
                            f"missing_modules={missing_modules}"
                        )
                        validation_issues = list((failed_result.get("validation_report") or {}).get("issues") or [])[:3]
                        validation_summary = "; ".join(str(issue) for issue in validation_issues)
                        task.config.constraints["planner_replan_context"] = self._prepare_planner_replan_context(
                            task=task,
                            architecture=architecture or {},
                            planner_trace=planner_trace,
                            invalid_reason=failure_message,
                            blueprint_summary=blueprint_summary,
                            validation_summary=validation_summary,
                        )
                        if self._workflow_state is not None:
                            self._workflow_state.add_log(
                                AgentName.NAVIGATOR,
                                f"Iteration {iteration} experiment_invalid_blueprint: {failure_message}"
                            )
                            self._workflow_state.add_log(
                                AgentName.NAVIGATOR,
                                "Iteration "
                                f"{iteration} planner_retry: experiment_invalid_blueprint_replan | "
                                "retry_context_included: true"
                            )
                        self._emit_progress(
                            AgentName.EXPERIMENTER,
                            AgentStateStatus.FAILED,
                            "Experiment blueprint invalid; redesigning",
                            f"Experimenter: {failure_message}",
                            error=failure_message,
                        )
                        self._emit_progress(
                            AgentName.NAVIGATOR,
                            AgentStateStatus.RUNNING,
                            "Recovering from invalid blueprint...",
                            "Navigator: Feeding Experimenter failure back to Planner for redesign",
                        )
                        pending_path_decision_type = "redesign"
                        architecture = None
                        continue
                    failure_route_eval_result = self._prepare_value_guided_failed_experiment_route(
                        task=task,
                        iteration=iteration,
                        architecture=architecture or {},
                        failed_result=failed_result,
                        failure_message=failure_message,
                        path_info=current_path_info,
                        planner_policy_output=planner_policy_output,
                    )
                    if failure_route_eval_result is not None:
                        eval_result = failure_route_eval_result
                        current_path_info = self._finalize_path_info(current_path_info, eval_result)
                        planner_route_requested = bool(
                            (task.config.constraints or {}).get("value_guided_planner_route_requested")
                        )
                        pending_path_decision_type = "redesign" if planner_route_requested else "fine_tune"
                        if planner_route_requested:
                            architecture = None
                        self._latest_eval_result = eval_result
                        self._save_workflow_checkpoint(
                            task=task,
                            phase="navigation_decided",
                            iteration=iteration,
                            max_iterations=MAX_ITERATIONS,
                            architecture=architecture,
                            workflow_history=workflow_history,
                            eval_result=eval_result,
                            current_path_info=current_path_info,
                            pending_path_decision_type=pending_path_decision_type,
                            status="running",
                        )
                        continue
                    raise Exception(failure_message)
                exp_result = dict(exp_result_agent.data or {})
                if workflow_budget_run:
                    exp_result.setdefault(
                        "search_round", workflow_budget_run.get("search_round")
                    )
                    exp_result.setdefault(
                        "training_run", workflow_budget_run.get("training_run")
                    )
                    exp_result.setdefault(
                        "new_search_candidate",
                        workflow_budget_run.get("new_search_candidate"),
                    )
                exp_id = exp_result.get("experiment_id", "unknown")

                if exp_result.get("repeat_config_blocked"):
                    # Legacy comparisons count submissions. Configuration-based
                    # studies charge only distinct configurations in the ledger.
                    from hydroautoscientist.experimentation.study_budget import enabled as configuration_budget_enabled
                    charge_blocked_opportunity = bool(
                        task.config.constraints.get("comparison_limits", {}).get("enabled")
                        and not configuration_budget_enabled(task.config.constraints)
                    )
                    iteration_consumed = charge_blocked_opportunity
                    if workflow_budget_run and not charge_blocked_opportunity:
                        self._rollback_workflow_budget_run(workflow_budget_run)
                    skip_reason = exp_result.get("repeat_skip_reason", "repeat run skipped")
                    tuning_metadata = exp_result.get("tuning_metadata") or {}
                    fine_tune_space_exhausted = bool(
                        exp_result.get("fine_tune_space_exhausted")
                        or tuning_metadata.get("fine_tune_space_exhausted")
                    )
                    duplicate_metrics = exp_result.get("metrics") or (
                        exp_result.get("duplicate_experiment") or {}
                    ).get("metrics") or {}
                    exp_result = {
                        **exp_result,
                        "metrics": duplicate_metrics,
                        "metrics_source": "historical_duplicate" if duplicate_metrics else exp_result.get("metrics_source"),
                        "fine_tune_space_exhausted": fine_tune_space_exhausted,
                        "duplicate_candidate_skipped": tuning_metadata.get("duplicate_candidate_skipped") or [],
                        "iteration_budget_consumed": False,
                    }
                    self._emit_progress(
                        AgentName.EXPERIMENTER,
                        AgentStateStatus.COMPLETED,
                        f"Experiment {exp_id} skipped",
                        f"Experimenter: {skip_reason}"
                    )
                    workflow_history.append({
                        "iteration": iteration,
                        "agent": "experimenter",
                        "action": "skip_repeat_run",
                        "result": self._build_experiment_history_result(
                            architecture=architecture or {},
                            exp_result=exp_result,
                            path_info=current_path_info,
                        ),
                    })
                    self._latest_workflow_history = workflow_history
                    self._log_experiment_iteration_details(
                        iteration=iteration,
                        architecture=architecture,
                        exp_result=exp_result,
                        path_info=current_path_info,
                    )
                    duplicate_streak = self._record_duplicate_block(task, architecture, exp_result)
                    if self._workflow_state is not None:
                        self._workflow_state.add_log(
                            AgentName.NAVIGATOR,
                            f"Iteration {iteration} duplicate_block_streak: {duplicate_streak}"
                        )
                    self._save_workflow_checkpoint(
                        task=task,
                        phase="experiment_completed",
                        iteration=iteration,
                        max_iterations=MAX_ITERATIONS,
                        architecture=architecture,
                        workflow_history=workflow_history,
                        eval_result=eval_result,
                        current_path_info=current_path_info,
                        pending_path_decision_type=pending_path_decision_type,
                        status="running",
                    )
                    self._emit_progress(
                        AgentName.NAVIGATOR,
                        AgentStateStatus.RUNNING,
                        "Repeated experiment blocked; sending to Evaluator...",
                        "Navigator: Duplicate metrics will be evaluated before choosing fine-tune or redesign"
                    )
                    # Fast-forward: root-level architecture hypotheses with
                    # historical duplicate metrics do not need a full LLM
                    # Evaluator call.  We capture the duplicate metrics here
                    # and route them directly through the value-guided decision
                    # logic, bypassing the costly Evaluator LLM round-trip.
                    # Track fine-tune attempts on the search node so that
                    # the diminishing-returns check in PathValueEstimator
                    # can trigger even when duplicates are fast-forwarded.
                    tree_mgr = self._get_search_tree_manager(task)
                    active_node_id = (task.config.constraints or {}).get("latest_search_node_id")
                    if active_node_id and tree_mgr is not None:
                        active_node = (tree_mgr.tree.get("nodes") or {}).get(active_node_id)
                        if isinstance(active_node, dict):
                            ft_count = int(active_node.get("fine_tune_attempt_count") or 0) + 1
                            active_node["fine_tune_attempt_count"] = ft_count
                            active_node["updated_at"] = datetime.utcnow().replace(microsecond=0).isoformat() + "Z"
                            tree_mgr.tree["updated_at"] = active_node["updated_at"]

                    if (
                        duplicate_metrics
                        and not fine_tune_space_exhausted
                    ):
                        fast_forwarded_root_duplicate = {
                            "metrics": duplicate_metrics,
                            "metrics_source": "historical_duplicate",
                            "duplicate_skip_reason": skip_reason,
                        }
                    # When fine-tuning has produced 3+ consecutive duplicates
                    # without improvement, redirect to architecture redesign
                    # instead of wasting further iterations on the same path.
                    if duplicate_streak >= 3:
                        if self._workflow_state is not None:
                            self._workflow_state.add_log(
                                AgentName.NAVIGATOR,
                                f"Iteration {iteration} duplicate_streak_triggered_redesign: "
                                f"streak={duplicate_streak}"
                            )
                        constraints = task.config.constraints or {}
                        constraints["latest_evaluator_decision"] = "redesign"
                        constraints["planner_replan_context"] = {
                            "navigator_redesign_request": {
                                "component_to_change": "coupling_strategy",
                                "reason": (
                                    f"fine_tune_exhausted: {duplicate_streak} "
                                    "consecutive duplicate experiments without improvement"
                                ),
                            },
                            "value_guided_decision": "local_redesign",
                        }
                        constraints["force_planner_redesign"] = True
                        task.config.constraints = constraints
                        forced_duplicate_redesign_eval_result = self._build_duplicate_streak_redesign_eval_result(
                            exp_result=exp_result,
                            duplicate_streak=duplicate_streak,
                        )
                        pending_path_decision_type = "redesign"
                else:
                    # Experimenter submits a newly trained result to Navigator.
                    self._reset_duplicate_block_streak(task)
                    exp_result = {**exp_result, "iteration_budget_consumed": True}
                    metric_summary = self._summarize_metrics_for_log(exp_result.get("metrics") or {})
                    experiment_action = f"Experiment {exp_id} complete"
                    if restored_experiment_for_resume:
                        experiment_action = f"Experiment {exp_id} restored from checkpoint"
                    if metric_summary:
                        experiment_action = f"{experiment_action} | {metric_summary}"
                    self._emit_progress(
                        AgentName.EXPERIMENTER,
                        AgentStateStatus.COMPLETED,
                        experiment_action,
                        "Experimenter: Results submitted to Navigator"
                    )

                    if not restored_experiment_for_resume:
                        workflow_history.append({
                            "iteration": iteration,
                            "agent": "experimenter",
                            "action": "run_experiment",
                            "result": self._build_experiment_history_result(
                                architecture=architecture or {},
                                exp_result=exp_result,
                                path_info=current_path_info,
                            ),
                        })
                        self._latest_workflow_history = workflow_history
                    self._log_experiment_iteration_details(
                        iteration=iteration,
                        architecture=architecture,
                        exp_result=exp_result,
                        path_info=current_path_info,
                    )
                    self._save_workflow_checkpoint(
                        task=task,
                        phase="experiment_completed",
                        iteration=iteration,
                        max_iterations=MAX_ITERATIONS,
                        architecture=architecture,
                        workflow_history=workflow_history,
                        eval_result=eval_result,
                        current_path_info=current_path_info,
                        pending_path_decision_type=pending_path_decision_type,
                        status="running",
                    )

            except Exception as e:
                self._emit_progress(
                    AgentName.EXPERIMENTER,
                    AgentStateStatus.FAILED,
                    "Experiment failed",
                    f"Experimenter error: {str(e)}",
                    error=str(e),
                )
                self._workflow_state.complete_workflow(success=False)
                # Save logs even on failure
                if task.workspace_path:
                    log_path = self._save_workflow_logs_for_task(task)
                    llm_log_path = self._save_llm_logs_for_task(task)
                else:
                    log_path = None
                    llm_log_path = None
                self._save_workflow_checkpoint(
                    task=task,
                    phase="failed",
                    iteration=self._latest_iteration,
                    max_iterations=MAX_ITERATIONS,
                    architecture=architecture,
                    workflow_history=workflow_history,
                    eval_result=eval_result,
                    current_path_info=current_path_info,
                    pending_path_decision_type=pending_path_decision_type,
                    status="failed",
                    incomplete_experiment_id=self._current_checkpoint_incomplete_experiment_id,
                )
                self._write_task_manifest(task)
                return task, {
                    "status": "failed",
                    "error": str(e),
                    "total_iterations": self._latest_iteration,
                    "experiments_count": len(task.experiments),
                    "stopped_reason": "non_recoverable_failure",
                    "iteration_result_entries": self._iteration_result_entries_for_results(),
                    "history": workflow_history,
                    "log_path": str(log_path) if task.workspace_path else None,
                    "llm_log_path": str(llm_log_path) if llm_log_path else None,
                }
            finally:
                if hasattr(self.experimenter, "set_progress_callback"):
                    self.experimenter.set_progress_callback(None)

            # --------------------------------------------------------
            # PHASE C: Run Evaluator
            # --------------------------------------------------------
            # Set Evaluator as RUNNING before calling
            self._emit_progress(
                AgentName.EVALUATOR,
                AgentStateStatus.RUNNING,
                "Preparing metric evaluation...",
                "Evaluator: Preparing metrics, history, and suggestions"
            )

            self._emit_progress(
                AgentName.NAVIGATOR,
                AgentStateStatus.RUNNING,
                f"Iteration {iteration}: Evaluator is checking metrics...",
                "Navigator: Assigned task to Evaluator; awaiting decision"
            )

            controlled_research_route = (
                self._controlled_research_v1_route_from_architecture(
                    architecture
                )
            )
            try:
                restored_evaluator_for_resume = bool(
                    resume_current_phase == "evaluator_completed" and eval_result
                )
                if restored_evaluator_for_resume:
                    eval_result = dict(eval_result or {})
                    eval_metric_summary = self._summarize_metrics_for_log(eval_result.get("metrics") or {})
                    eval_action = f"Evaluation restored: {eval_result.get('decision')}"
                    if eval_metric_summary:
                        eval_action = f"{eval_action} | {eval_metric_summary}"
                    self._emit_progress(
                        AgentName.EVALUATOR,
                        AgentStateStatus.COMPLETED,
                        eval_action,
                        "Evaluator: Restored checkpoint result submitted to Navigator",
                    )
                else:
                    previous_best = self._get_best_reference(task, workflow_history)
                    transition_iteration = iteration if iteration_consumed else max(0, iteration - 1)
                    if forced_duplicate_redesign_eval_result:
                        eval_result = dict(forced_duplicate_redesign_eval_result)
                        transition = WorkflowTransitionPolicy.from_evaluation(
                            eval_result,
                            current_iteration=transition_iteration,
                            max_iterations=MAX_ITERATIONS,
                        )
                        eval_result["original_decision"] = transition.original_decision
                        eval_result["effective_decision"] = transition.effective_decision
                        eval_result["transition_reason_code"] = transition.reason_code
                        eval_result["transition_log_markers"] = list(transition.log_markers)
                    elif fast_forwarded_root_duplicate:
                        # Root-level architecture hypothesis with a historical
                        # duplicate: use cached metrics directly without an LLM
                        # Evaluator round-trip.  The value-guided path_value
                        # estimator and progressive promotion logic handle the
                        # decision consistently with fresh proxy runs.
                        dup_metrics = fast_forwarded_root_duplicate.get("metrics") or {}
                        eval_result = {
                            "decision": "fine_tune",
                            "effective_decision": "fine_tune",
                            "reason_code": "historical_duplicate_root_proxy_equivalent",
                            "metrics": dup_metrics,
                            "suggestions": [
                                "Historical duplicate metrics are available; "
                                "the path_value estimator and promotion policy "
                                "will determine whether to promote, hold, or redesign."
                            ],
                            "reasoning": (
                                "Root-level architecture hypothesis matched a "
                                "previously trained experiment.  Cached metrics "
                                "are used as proxy-equivalent evidence."
                            ),
                            "experiment_status": "duplicate_reference",
                            "metrics_source": fast_forwarded_root_duplicate.get(
                                "metrics_source", "historical_duplicate"
                            ),
                        }
                        transition = WorkflowTransitionPolicy.from_evaluation(
                            eval_result,
                            current_iteration=transition_iteration,
                            max_iterations=MAX_ITERATIONS,
                        )
                        eval_result["original_decision"] = transition.original_decision
                        eval_result["effective_decision"] = transition.effective_decision
                        eval_result["transition_reason_code"] = transition.reason_code
                        eval_result["transition_log_markers"] = list(transition.log_markers)
                    elif controlled_research_route.get("stage") == "g6":
                        eval_result = self._controlled_research_v1_g6_evaluation(
                            exp_result
                        )
                    elif self._infer_run_level(exp_result) == "static_check" and not exp_result.get("metrics"):
                        eval_result = {
                            "decision": "fine_tune",
                            "effective_decision": "fine_tune",
                            "reason_code": "static_check_passed_request_proxy",
                            "metrics": {},
                            "suggestions": ["Run a low-cost proxy experiment before full training."],
                            "reasoning": "Static checks passed, but no runtime metrics exist yet.",
                            "experiment_status": "static_check",
                            "metrics_source": "static_check",
                        }
                        transition = WorkflowTransitionPolicy.from_evaluation(
                            eval_result,
                            current_iteration=transition_iteration,
                            max_iterations=MAX_ITERATIONS,
                        )
                        eval_result["original_decision"] = transition.original_decision
                        eval_result["effective_decision"] = transition.effective_decision
                        eval_result["transition_reason_code"] = transition.reason_code
                        eval_result["transition_log_markers"] = list(transition.log_markers)
                    else:
                        node_memory_evidence = self._build_memory_evidence_from_experiment_output(
                            task=task,
                            iteration=iteration,
                            architecture=architecture,
                            exp_result=exp_result,
                            path_info=current_path_info,
                            planner_policy_output=planner_policy_output,
                        )
                        self._build_memory_support(
                            task,
                            architecture,
                            node_memory_evidence,
                            iteration=iteration,
                            write_artifact=True,
                            artifact_context="evaluator_prompt",
                        )
                        result_obj = self._build_result_from_experiment_output(task, exp_result)
                        self._emit_progress(
                            AgentName.EVALUATOR,
                            AgentStateStatus.RUNNING,
                            "Requesting LLM evaluation and next-step advice...",
                            "Evaluator: Requesting LLM assessment using metrics and path history",
                        )
                        eval_result = await self.evaluator.evaluate_iteration(
                            task=task,
                            architecture=architecture,
                            result=result_obj,
                            current_iteration=iteration,
                            previous_best=previous_best,
                            path_info=current_path_info,
                            training_curve_summary=exp_result.get("training_curve_summary"),
                            experiment_context={
                                **self._build_experiment_context_from_output(exp_result),
                                "failure_observations": node_memory_evidence.get("failure_observations") or {},
                            },
                        )
                        transition = WorkflowTransitionPolicy.from_evaluation(
                            eval_result,
                            current_iteration=transition_iteration,
                            max_iterations=MAX_ITERATIONS,
                        )
                        eval_result["original_decision"] = transition.original_decision
                        eval_result["effective_decision"] = transition.effective_decision
                        eval_result["transition_reason_code"] = transition.reason_code
                        eval_result["transition_log_markers"] = list(transition.log_markers)

                    finalized_path_info = self._finalize_path_info(current_path_info, eval_result)
                    tuning_metadata = self._enrich_tuning_metadata(
                        exp_result.get("tuning_metadata"),
                        workflow_history,
                        eval_result,
                        iteration,
                    )
                    eval_result["path_info"] = finalized_path_info
                    task.config.constraints["latest_path_id"] = finalized_path_info.get("path_id", "")
                    if controlled_research_route:
                        memory_path = None
                        eval_result["formal_memory_written"] = False
                        eval_result["memory_boundary"] = (
                            "controlled_research_v1_task_local_candidate_only"
                        )
                    else:
                        memory_path = self._append_workflow_memory_entry_best_effort(
                            task=task,
                            architecture=architecture,
                            experiment_settings=self._load_experiment_settings(exp_result),
                            evaluation=eval_result,
                            tuning_metadata=tuning_metadata,
                            path_info=finalized_path_info,
                        )
                        if memory_path is not None:
                            eval_result["memory_path"] = str(memory_path)
                            task.config.constraints["latest_memory_path"] = str(memory_path)
                        self._write_value_guided_iteration_artifacts(
                            task=task,
                            iteration=iteration,
                            architecture=architecture,
                            exp_result=exp_result,
                            eval_result=eval_result,
                            path_info=finalized_path_info,
                            planner_policy_output=planner_policy_output,
                            memory_path=memory_path,
                            previous_best=previous_best,
                        )
                        self._apply_value_guided_budget_route(
                            task,
                            eval_result=eval_result,
                            exp_result=exp_result,
                        )

                    eval_metric_summary = self._summarize_metrics_for_log(eval_result.get("metrics") or {})
                    eval_action = f"Evaluation: {eval_result.get('decision')}"
                    if eval_metric_summary:
                        eval_action = f"{eval_action} | {eval_metric_summary}"
                    self._emit_progress(
                        AgentName.EVALUATOR,
                        AgentStateStatus.COMPLETED,
                        eval_action,
                        "Evaluator: Results submitted to Navigator"
                    )

                    workflow_history.append({
                        "iteration": iteration,
                        "agent": "evaluator",
                        "action": "evaluate",
                        "result": eval_result,
                    })
                    self._latest_workflow_history = workflow_history

                self._latest_eval_result = eval_result
                task.config.constraints["latest_evaluator_recommendation"] = str(
                    eval_result.get("evaluator_recommendation")
                    or eval_result.get("raw_recommendation")
                    or eval_result.get("decision")
                    or ""
                )
                task.config.constraints["latest_evaluator_decision"] = str(
                    eval_result.get("effective_decision") or eval_result.get("decision") or ""
                )
                task.config.constraints["latest_transition_reason"] = str(
                    eval_result.get("transition_reason_code") or eval_result.get("reason_code") or ""
                )
                task.config.constraints["latest_evaluator_feedback"] = " | ".join(eval_result.get("suggestions") or [])
                task.config.constraints["latest_evaluator_reasoning"] = str(eval_result.get("reasoning", "") or "")
                self._log_evaluator_iteration_details(iteration, eval_result)
                if controlled_research_route.get("stage") == "g6":
                    conditional_shadow_status = {
                        "status": "not_run",
                        "reason_code": "g6_is_engineering_only_not_a_parent",
                    }
                else:
                    conditional_shadow_status = self._write_functional_action_shadow_artifacts(
                        task=task,
                        architecture=architecture or {},
                        eval_result=eval_result,
                        planner_policy_output=planner_policy_output,
                        iteration=iteration,
                        exp_result=exp_result,
                    )
                if conditional_shadow_status.get("status") == "completed":
                    # The packet remains non-authoritative and never changes
                    # legacy Planner ranking.  An explicitly enabled V1 store
                    # may separately route its audited children in Phase D.
                    eval_result["conditional_action_shadow"] = (
                        conditional_shadow_status
                    )
                controlled_result_status = (
                    self._record_controlled_research_v1_result(
                        task=task,
                        architecture=architecture,
                        exp_result=exp_result,
                        eval_result=eval_result,
                        succeeded=True,
                        iteration=iteration,
                    )
                )
                if controlled_result_status.get("status") != "not_controlled_route":
                    eval_result["controlled_research_v1"] = (
                        controlled_result_status
                    )
                self._save_workflow_checkpoint(
                    task=task,
                    phase="evaluator_completed",
                    iteration=iteration,
                    max_iterations=MAX_ITERATIONS,
                    architecture=architecture,
                    workflow_history=workflow_history,
                    eval_result=eval_result,
                    current_path_info=current_path_info,
                    pending_path_decision_type=pending_path_decision_type,
                    status="running",
                )

            except Exception as e:
                self._emit_progress(
                    AgentName.EVALUATOR,
                    AgentStateStatus.FAILED,
                    "Evaluation failed",
                    f"Evaluator error: {str(e)}",
                    error=str(e),
                )
                eval_result = {"decision": "error", "error": str(e)}
                self._latest_eval_result = eval_result

            # --------------------------------------------------------
            # PHASE D: Navigator makes decision based on Evaluator's result
            # --------------------------------------------------------
            self._emit_progress(
                AgentName.NAVIGATOR,
                AgentStateStatus.RUNNING,
                "Making decision...",
                "Navigator: Analyzing Evaluator's suggestion"
            )

            transition = WorkflowTransitionPolicy.from_evaluation(
                eval_result,
                current_iteration=(
                    int(getattr(self, "_workflow_search_round_count", 0) or 0)
                    if separate_search_budget
                    else iteration if iteration_consumed else max(0, iteration - 1)
                ),
                max_iterations=(None if separate_search_budget else MAX_ITERATIONS),
                value_guided_output=eval_result.get("value_guided_output"),
            )
            eval_result["recommended_next_action"] = transition.recommended_next_action
            eval_result["effective_decision"] = transition.effective_decision
            eval_result["transition_reason_code"] = transition.reason_code
            eval_result["transition_log_markers"] = list(transition.log_markers)
            navigator_decision = WorkflowDecision(transition.next_action)
            task.config.constraints["latest_evaluator_recommendation"] = str(
                eval_result.get("evaluator_recommendation")
                or eval_result.get("raw_recommendation")
                or eval_result.get("decision")
                or ""
            )
            task.config.constraints["latest_evaluator_decision"] = str(transition.effective_decision or eval_result.get("decision") or "")
            task.config.constraints["latest_transition_reason"] = transition.reason_code
            if self._workflow_state is not None:
                for marker in transition.log_markers:
                    self._workflow_state.add_log(
                        AgentName.NAVIGATOR,
                        f"Iteration {iteration} transition_marker: {marker}"
                    )
                if transition.original_decision and transition.original_decision != transition.effective_decision:
                    self._workflow_state.add_log(
                        AgentName.NAVIGATOR,
                        "Iteration "
                        f"{iteration} evaluator recommendation deferred: "
                        f"{transition.original_decision}->{transition.effective_decision} | "
                        f"reason={transition.reason_code}"
                    )

            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Navigator decision: {navigator_decision} "
                f"(evaluator recommendation: {eval_result.get('decision')}, "
                f"effective decision: {transition.effective_decision}, reason: {transition.reason_code})"
            )
            next_pending_decision_type = pending_path_decision_type
            next_architecture = architecture
            if navigator_decision == WorkflowDecision.CONTINUE_TO_PLANNER:
                next_pending_decision_type = "redesign"
                next_architecture = None
                priority_pending = bool((task.config.constraints or {}).get("value_guided_priority_decision"))
                if not priority_pending:
                    self._attach_evaluator_redesign_context(task, eval_result)
                if exp_result.get("repeat_config_blocked") and not priority_pending:
                    self._attach_duplicate_replan_context(
                        task=task,
                        architecture=architecture or {},
                        exp_result=exp_result,
                        eval_result=eval_result,
                        workflow_history=workflow_history,
                        iteration=iteration,
                    )
            elif navigator_decision == WorkflowDecision.CONTINUE_TO_EXPERIMENTER:
                next_pending_decision_type = "fine_tune"
            value_guided_planner_route_requested = bool(
                (task.config.constraints or {}).get("value_guided_planner_route_requested")
            )
            priority_decision_available = bool(
                (task.config.constraints or {}).get("value_guided_priority_decision")
            )
            budget_promotion_pending = self._value_guided_budget_promotion_pending(task)
            root_proxy_sweep_pending = self._value_guided_root_proxy_sweep_pending(task)
            if root_proxy_sweep_pending:
                budget_promotion_pending = False

            routing_iteration = iteration if iteration_consumed else max(0, iteration - 1)
            next_iteration = routing_iteration + 1
            search_budget_exhausted = (
                separate_search_budget
                and self._workflow_search_budget_exhausted()
            )
            closeout_only = (
                navigator_decision
                in {
                    WorkflowDecision.CONTINUE_TO_PLANNER,
                    WorkflowDecision.CONTINUE_TO_EXPERIMENTER,
                }
                and (
                    search_budget_exhausted
                    or self._is_search_closeout_iteration(
                        iteration=next_iteration,
                        max_iterations=MAX_ITERATIONS,
                        closeout_iterations=CLOSEOUT_ITERATIONS,
                    )
                )
            )
            if closeout_only:
                constraints = task.config.constraints or {}
                already_active = bool(constraints.get("search_closeout_active"))
                constraints["search_closeout_active"] = True
                constraints.setdefault("search_closeout_started_at_iteration", next_iteration)
                constraints.setdefault(
                    "search_closeout_started_at_search_round",
                    int(getattr(self, "_workflow_search_round_count", 0) or 0),
                )
                constraints["search_closeout_exploration_limit"] = (
                    int(MAX_SEARCH_ROUNDS)
                    if separate_search_budget
                    else int(MAX_ITERATIONS) - CLOSEOUT_ITERATIONS
                )
                task.config.constraints = constraints
                if not already_active and self._workflow_state is not None:
                    self._workflow_state.add_log(
                        AgentName.NAVIGATOR,
                        f"Search close-out starts at iteration {next_iteration}, "
                        f"search_round={getattr(self, '_workflow_search_round_count', 0)}: "
                        + ("only existing graphs may receive further tuning. "
                         if (constraints.get("comparison_limits") or {}).get("enabled")
                         else "only queued promotion obligations may run."),
                    )

            minimum_retry_route = self._comparison_minimum_retry_route(
                task, architecture or {}, exp_result
            )
            if minimum_retry_route is not None:
                eval_result["comparison_minimum_opportunity_override"] = {
                    "original_next_action": str(navigator_decision),
                    "minimum": task.config.constraints["comparison_limits"]["minimum_configurations"],
                    "reason": "successful_graph_requires_second_configuration_opportunity",
                    "node_id": minimum_retry_route["node_id"],
                    "graph_hash": architecture_graph_hash(architecture or {}),
                }
            search_tree_route_override = self._resolve_search_tree_route_override(
                task=task,
                navigator_decision=navigator_decision,
                architecture=next_architecture,
                pending_path_decision_type=next_pending_decision_type,
                closeout_only=closeout_only,
                forced_route=minimum_retry_route,
            )
            if search_tree_route_override.get("applied"):
                navigator_decision = search_tree_route_override["navigator_decision"]
                next_architecture = search_tree_route_override["architecture"]
                next_pending_decision_type = search_tree_route_override["pending_path_decision_type"]
                route = search_tree_route_override.get("route") or {}
                if self._workflow_state is not None:
                    self._workflow_state.add_log(
                        AgentName.NAVIGATOR,
                        "Search-tree route selected: "
                        f"route={route.get('route')} phase={route.get('phase')} "
                        f"reason={route.get('reason')} node={route.get('node_id')}",
                    )
            else:
                planner_route_has_priority = not self._budget_promotion_can_override_transition(
                    transition,
                    planner_route_requested=value_guided_planner_route_requested,
                )
                if budget_promotion_pending and not planner_route_has_priority and navigator_decision in {
                    WorkflowDecision.CONTINUE_TO_PLANNER,
                    WorkflowDecision.CONTINUE_TO_EXPERIMENTER,
                }:
                    navigator_decision = WorkflowDecision.CONTINUE_TO_EXPERIMENTER
                    next_pending_decision_type = "fine_tune"
                    next_architecture = architecture
                elif priority_decision_available and not planner_route_has_priority and navigator_decision in {
                    WorkflowDecision.CONTINUE_TO_PLANNER,
                    WorkflowDecision.CONTINUE_TO_EXPERIMENTER,
                }:
                    priority_decision = (task.config.constraints or {}).get("value_guided_priority_decision") or {}
                    route_architecture = next_architecture
                    if (
                        isinstance(priority_decision, dict)
                        and priority_decision.get("gain_route") == "experimenter"
                        and route_architecture is None
                    ):
                        route_architecture = architecture
                    next_architecture, next_pending_decision_type = self._apply_active_search_node_route(
                        task=task,
                        architecture=route_architecture,
                        pending_path_decision_type=next_pending_decision_type,
                    )
                    if (task.config.constraints or {}).get("value_guided_stop_requested"):
                        navigator_decision = WorkflowDecision.COMPLETE_SUCCESS
                    elif next_pending_decision_type == "redesign":
                        navigator_decision = WorkflowDecision.CONTINUE_TO_PLANNER
                    else:
                        navigator_decision = WorkflowDecision.CONTINUE_TO_EXPERIMENTER
                elif value_guided_planner_route_requested and navigator_decision in {
                    WorkflowDecision.CONTINUE_TO_PLANNER,
                    WorkflowDecision.CONTINUE_TO_EXPERIMENTER,
                }:
                    navigator_decision = WorkflowDecision.CONTINUE_TO_PLANNER
                    next_pending_decision_type = "redesign"
                elif planner_route_has_priority and navigator_decision == WorkflowDecision.CONTINUE_TO_PLANNER:
                    if priority_decision_available:
                        constraints = task.config.constraints or {}
                        constraints.pop("value_guided_priority_decision", None)
                        constraints.pop("value_guided_selected_action", None)
                        task.config.constraints = constraints
                        self._apply_value_guided_planner_route(
                            task,
                            eval_result.get("value_guided_output") or {},
                        )
                        self._attach_evaluator_redesign_context(task, eval_result)
                    next_pending_decision_type = "redesign"
                    next_architecture = None
                elif navigator_decision in {
                    WorkflowDecision.CONTINUE_TO_PLANNER,
                    WorkflowDecision.CONTINUE_TO_EXPERIMENTER,
                }:
                    if transition.effective_decision in {"fine_tune", "continue_fine_tune"}:
                        navigator_decision = WorkflowDecision.CONTINUE_TO_EXPERIMENTER
                        next_pending_decision_type = "fine_tune"
                        next_architecture = architecture
                    else:
                        next_architecture, next_pending_decision_type = self._apply_active_search_node_route(
                            task=task,
                            architecture=next_architecture,
                            pending_path_decision_type=next_pending_decision_type,
                        )
                        if (task.config.constraints or {}).get("value_guided_stop_requested"):
                            navigator_decision = WorkflowDecision.COMPLETE_SUCCESS
            if (task.config.constraints or {}).get("value_guided_stop_requested"):
                navigator_decision = WorkflowDecision.COMPLETE_SUCCESS
            controlled_route_override = self._prepare_controlled_research_v1_route(
                task
            )
            if controlled_route_override is not None:
                navigator_decision = WorkflowDecision.CONTINUE_TO_EXPERIMENTER
                next_architecture = dict(
                    controlled_route_override["architecture"]
                )
                next_pending_decision_type = "controlled_research_v1"
                if self._workflow_state is not None:
                    self._workflow_state.add_log(
                        AgentName.NAVIGATOR,
                        "Controlled research route selected: "
                        f"stage={controlled_route_override.get('stage')} "
                        f"child={controlled_route_override.get('child_id')} "
                        "split=validation fresh_training=true",
                    )
            if not iteration_consumed:
                duplicate_iteration = iteration
                iteration = max(0, iteration - 1)
                from hydroautoscientist.experimentation.study_budget import sync_counts
                configuration_count = sync_counts(task)
                self._workflow_training_run_count = iteration if configuration_count is None else configuration_count
                self._latest_iteration = iteration
                if self._workflow_state is not None:
                    limit_text = str(MAX_ITERATIONS) if MAX_ITERATIONS is not None else "unlimited"
                    self._workflow_state.add_log(
                        AgentName.NAVIGATOR,
                        "Iteration "
                        f"{duplicate_iteration} duplicate_step_not_counted: "
                        f"step budget remains {iteration}/{limit_text}",
                    )
            self._save_workflow_checkpoint(
                task=task,
                phase="navigation_decided",
                iteration=iteration,
                max_iterations=MAX_ITERATIONS,
                architecture=next_architecture,
                workflow_history=workflow_history,
                eval_result=eval_result,
                current_path_info=current_path_info,
                pending_path_decision_type=next_pending_decision_type,
                status="running",
            )

            if navigator_decision == WorkflowDecision.COMPLETE_SUCCESS:
                stop_reason = (task.config.constraints or {}).get("value_guided_stop_reason")
                self._emit_progress(
                    AgentName.NAVIGATOR,
                    AgentStateStatus.COMPLETED,
                    "Value-guided search completed" if stop_reason else "Iteration budget completed",
                    (
                        f"Navigator: Value-guided search requested final report ({stop_reason})"
                        if stop_reason
                        else "Navigator: Iteration budget completed; returning best available result"
                    ),
                )
                stopped_reason = str(stop_reason or "iteration_budget_completed")
                break

            elif navigator_decision == WorkflowDecision.COMPLETE_FAILED:
                self._emit_progress(
                    AgentName.NAVIGATOR,
                    AgentStateStatus.COMPLETED,
                    "FAILED: Cannot proceed",
                    "Navigator: Workflow terminated due to failure"
                )
                stopped_reason = (
                    "duplicate_search_exhausted"
                    if transition.reason_code == "duplicate_search_exhausted"
                    else "non_recoverable_failure"
                )
                break

            elif navigator_decision == WorkflowDecision.MAX_ITERATIONS:
                self._emit_progress(
                    AgentName.NAVIGATOR,
                    AgentStateStatus.COMPLETED,
                    "MAX ITERATIONS: Stopping",
                    "Navigator: Maximum iterations reached"
                )
                stopped_reason = "max_iterations_reached"
                break

            elif navigator_decision in {
                WorkflowDecision.CONTINUE_TO_PLANNER,
                WorkflowDecision.CONTINUE_TO_EXPERIMENTER,
            }:
                pending_path_decision_type = next_pending_decision_type
                architecture = next_architecture
                if pending_path_decision_type == "redesign":
                    self._prepare_constraints_for_next_agent(task, next_agent="planner")
                    self._emit_progress(
                        AgentName.NAVIGATOR,
                        AgentStateStatus.RUNNING,
                        "Redesigning architecture...",
                        "Navigator: Assigning to Planner for architecture redesign"
                    )
                else:
                    self._prepare_constraints_for_next_agent(task, next_agent="experimenter")
                    self._emit_progress(
                        AgentName.NAVIGATOR,
                        AgentStateStatus.RUNNING,
                        "Tuning parameters...",
                        "Navigator: Assigning to Experimenter for parameter tuning"
                    )
                continue

        # ============================================================
        # FINAL: Navigator generates summary and saves logs
        # ============================================================
        self._workflow_state.complete_workflow(success=True)

        # Save workflow logs and LLM logs to task folder
        log_path = None
        llm_log_path = None
        if task.workspace_path:
            log_path = self._save_workflow_logs_for_task(task)

            # Save LLM interaction logs
            llm_log_path = self._save_llm_logs_for_task(task)

            if log_path:
                self._workflow_state.add_log(
                    AgentName.NAVIGATOR,
                    f"Workflow log saved to: {log_path}"
                )
            if llm_log_path:
                self._workflow_state.add_log(
                    AgentName.NAVIGATOR,
                    f"LLM interactions saved to: {llm_log_path}"
                )

        if stopped_reason == "in_progress" and MAX_ITERATIONS is not None and iteration >= MAX_ITERATIONS:
            stopped_reason = (
                "max_training_runs_reached"
                if separate_search_budget
                else "max_iterations_reached"
            )

        best_summary = self._summarize_best_experiment_results(workflow_history)
        best_metrics = best_summary.get("best_metrics")
        best_iteration = best_summary.get("best_iteration")
        if (
            best_summary.get("historical_best_retained")
            and stopped_reason in {"max_iterations_reached", "iteration_budget_completed"}
        ):
            stopped_reason = "historical_best_retained_no_improvement"

        budget_finalization_required = bool(separate_search_budget)
        budget_finalization_complete = bool(best_summary.get("best_trained_metrics"))
        budget_finalization_status = (
            "full_run_completed"
            if budget_finalization_complete
            else "incomplete_no_current_task_full_run"
            if budget_finalization_required
            else "not_required_legacy_budget"
        )
        if budget_finalization_required and not budget_finalization_complete:
            stopped_reason = "budget_finalization_incomplete"
        constraints = task.config.constraints or {}
        constraints["budget_finalization_status"] = budget_finalization_status
        task.config.constraints = constraints

        task_best_entry = self._finalize_workflow_memory_best_effort(task)
        summary = self._generate_workflow_summary(task, workflow_history, eval_result)
        search_tree_path = None
        search_tree_snapshot = None
        if task.workspace_path is not None:
            artifact_paths = ArtifactPaths.for_task(task.workspace_path, workspace_root=self._workspace_root_for_task(task.workspace_path))
            candidate_tree_path = artifact_paths.existing_search_tree_path()
            if candidate_tree_path.exists():
                search_tree_path = str(candidate_tree_path)
        if self._workflow_state is not None and self._workflow_state.search_tree_snapshot:
            search_tree_snapshot = dict(self._workflow_state.search_tree_snapshot)
        self._save_workflow_checkpoint(
            task=task,
            phase=(
                "completed"
                if budget_finalization_complete or not budget_finalization_required
                else "budget_finalization_incomplete"
            ),
            iteration=iteration,
            max_iterations=MAX_ITERATIONS,
            architecture=architecture,
            workflow_history=workflow_history,
            eval_result=eval_result,
            current_path_info=current_path_info,
            pending_path_decision_type=pending_path_decision_type,
            status=(
                "completed"
                if budget_finalization_complete or not budget_finalization_required
                else "interrupted"
            ),
        )
        self._write_task_manifest(task)

        results = {
            "iteration_budget": {
                "budget_semantics": (
                    "separate_search_and_training"
                    if separate_search_budget
                    else "legacy_workflow_iterations"
                ),
                "max_iterations": MAX_ITERATIONS,
                "max_search_rounds": MAX_SEARCH_ROUNDS,
                "max_training_runs": MAX_TRAINING_RUNS,
                "closeout_iterations": CLOSEOUT_ITERATIONS,
                "exploration_limit": (
                    MAX_SEARCH_ROUNDS
                    if separate_search_budget
                    else None if MAX_ITERATIONS is None
                    else MAX_ITERATIONS - CLOSEOUT_ITERATIONS
                ),
            },
            "status": (
                "completed"
                if budget_finalization_complete or not budget_finalization_required
                else "incomplete"
            ),
            "budget_finalization": {
                "required": budget_finalization_required,
                "completed": budget_finalization_complete,
                "status": budget_finalization_status,
                "selected_full_run_source": best_summary.get("best_result_source"),
            },
            "total_iterations": iteration,
            "search_round_count": int(
                getattr(self, "_workflow_search_round_count", 0) or 0
            ),
            "training_run_count": int(
                getattr(self, "_workflow_training_run_count", iteration) or 0
            ),
            "experiments_count": len(task.experiments),
            "final_metrics": eval_result.get("metrics") if eval_result else None,
            "best_metrics": best_metrics,
            "best_iteration": best_iteration,
            "best_result_source": best_summary.get("best_result_source"),
            "best_trained_metrics": best_summary.get("best_trained_metrics"),
            "best_trained_iteration": best_summary.get("best_trained_iteration"),
            "historical_best_retained": best_summary.get("historical_best_retained"),
            "historical_best_source": best_summary.get("historical_best_source"),
            "task_best": task_best_entry,
            "stopped_reason": stopped_reason,
            "decision": eval_result.get("decision") if eval_result else None,
            "effective_decision": eval_result.get("effective_decision") if eval_result else None,
            "recommended_next_action": eval_result.get("recommended_next_action") if eval_result else None,
            "evaluator_recommendation": (
                eval_result.get("evaluator_recommendation")
                or eval_result.get("raw_recommendation")
                or eval_result.get("decision")
            ) if eval_result else None,
            "transition_reason": (eval_result.get("transition_reason_code") or eval_result.get("reason_code")) if eval_result else None,
            "reasoning": eval_result.get("reasoning") if eval_result else None,
            "suggestions": eval_result.get("suggestions") if eval_result else None,
            "memory_path": eval_result.get("memory_path") if eval_result else None,
            "value_guided_search_report_path": eval_result.get("value_guided_report_path") if eval_result else None,
            "search_tree_path": search_tree_path,
            "search_tree": search_tree_snapshot,
            "value_guided_output": eval_result.get("value_guided_output") if eval_result else None,
            "failure_observations": (
                eval_result.get("failure_observations")
                or ((eval_result.get("value_guided_output") or {}).get("failure_observations"))
            ) if eval_result else None,
            "failure_attribution": (
                eval_result.get("failure_attribution")
                or (((eval_result.get("value_guided_output") or {}).get("diagnosis") or {}).get("failure_attribution"))
            ) if eval_result else None,
            "temporal_split_audit": self._temporal_split_audit(task),
            "iteration_result_entries": self._iteration_result_entries_for_results(),
            "history": workflow_history,
            "summary": summary,
            "log_path": str(log_path) if log_path else None,
            "llm_log_path": str(llm_log_path) if llm_log_path else None,
        }

        return task, results

    def _iteration_result_entries_for_results(self) -> List[Dict[str, Any]]:
        if self._workflow_state is None:
            return []
        return [dict(entry) for entry in self._workflow_state.iteration_result_entries]

    def _compact_live_text(self, text: Any, width: int = 44) -> str:
        """Compact text for stable live iteration rows."""
        value = str(text or "-").replace("\r", " ").replace("\n", " ").strip() or "-"
        return value if len(value) <= width else value[: width - 3] + "..."

    def _format_live_nse(self, metrics: Dict[str, Any]) -> str:
        """Extract a compact NSE value from metrics."""
        for key in ("NSE", "nse", "val_nse", "best_val_nse"):
            value = metrics.get(key) if isinstance(metrics, dict) else None
            if value is None:
                continue
            try:
                return f"{float(value):.4f}"
            except (TypeError, ValueError):
                return str(value)
        return "-"

    def _summarize_live_parameters(self, exp_result: Dict[str, Any]) -> str:
        """Create a complete parameter summary for iteration results."""
        setup = exp_result.get("training_setup") or {}
        if not setup:
            return "-"
        parts = []
        for label, key in [
            ("model", "model"),
            ("epochs", "epochs"),
            ("batch", "batch_size"),
            ("seq", "seq_length"),
            ("hidden", "hidden_size"),
            ("lr", "learning_rate"),
            ("dropout", "output_dropout"),
        ]:
            value = setup.get(key)
            if value not in (None, ""):
                parts.append(f"{label}={value}")
        return ", ".join(parts) or "-"

    def _summarize_live_suggestion(self, eval_result: Dict[str, Any]) -> str:
        """Create a complete evaluator suggestion for iteration results."""
        decision = str(eval_result.get("decision") or "-")
        suggestions = [str(item).strip() for item in (eval_result.get("suggestions") or []) if str(item).strip()]
        if suggestions:
            return f"{decision}: {suggestions[0]}"
        reasoning = str(eval_result.get("reasoning") or "").strip()
        return f"{decision}: {reasoning}" if reasoning else decision

    def _log_planner_iteration_details(
        self,
        iteration: int,
        architecture: Dict[str, Any],
        path_info: Optional[Dict[str, Any]],
        planner_trace: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Write a compact architecture summary to the workflow log."""
        if self._workflow_state is None:
            return

        self._workflow_state.update_iteration_result(
            iteration,
            architecture=self._summarize_architecture_for_log(architecture),
            status="planned",
        )

        self._workflow_state.add_log(
            AgentName.NAVIGATOR,
            f"Iteration {iteration} planner architecture: {self._summarize_architecture_for_log(architecture)}"
        )
        if path_info:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} planner path: {self._summarize_path_for_log(path_info)}"
            )

        if planner_trace:
            retry_summaries = []
            for item in list(planner_trace)[-2:]:
                attempt = item.get("attempt", "?")
                error = str(item.get("error") or "unknown error")
                retry_summaries.append(f"attempt={attempt}: {error}")
            if retry_summaries:
                self._workflow_state.add_log(
                    AgentName.NAVIGATOR,
                    f"Iteration {iteration} planner retry summary: {' | '.join(retry_summaries)}"
                )

    def _build_experiment_history_result(
        self,
        *,
        architecture: Dict[str, Any],
        exp_result: Dict[str, Any],
        path_info: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Preserve the experiment result facts needed by summaries and memory."""
        metrics = exp_result.get("metrics") or {}
        duplicate_experiment = exp_result.get("duplicate_experiment") or {}
        if not metrics and exp_result.get("repeat_config_blocked"):
            metrics = duplicate_experiment.get("metrics") or {}

        metrics_source = exp_result.get("metrics_source")
        if not metrics_source and metrics and exp_result.get("repeat_config_blocked"):
            metrics_source = "historical_duplicate"

        architecture_type = None
        if isinstance(architecture, dict):
            body = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
            architecture_type = body.get("architecture_type") or body.get("architecture_family") or body.get("type")

        return {
            "exp_id": exp_result.get("exp_id") or exp_result.get("experiment_id") or "unknown",
            "experiment_id": exp_result.get("experiment_id") or exp_result.get("exp_id"),
            "model_name": exp_result.get("model_name"),
            "custom_model": exp_result.get("custom_model"),
            "custom_model_path": exp_result.get("custom_model_path"),
            "model_blueprint_path": exp_result.get("model_blueprint_path"),
            "validation_report_path": exp_result.get("validation_report_path"),
            "model_generation_trace_path": exp_result.get("model_generation_trace_path"),
            "validation_report": exp_result.get("validation_report"),
            "model_generation_metadata": exp_result.get("model_generation_metadata"),
            "config_generation_metadata": exp_result.get("config_generation_metadata"),
            "module_plan": exp_result.get("module_plan"),
            "selected_modules": exp_result.get("selected_modules"),
            "missing_module_ids": list(exp_result.get("missing_module_ids") or []),
            "generation_mode": exp_result.get("generation_mode"),
            "metrics": metrics,
            "metrics_source": metrics_source,
            "tuning_updates": exp_result.get("tuning_updates") or {},
            "tuning_metadata": exp_result.get("tuning_metadata") or {},
            "training_setup": exp_result.get("training_setup") or {},
            "training_curve_summary": exp_result.get("training_curve_summary") or {},
            "run_level": exp_result.get("run_level"),
            "budget_stage": exp_result.get("budget_stage"),
            "target_full_epochs": exp_result.get("target_full_epochs"),
            "max_epochs": exp_result.get("max_epochs"),
            "selected_checkpoint_epoch": exp_result.get("selected_checkpoint_epoch"),
            "run_dir": exp_result.get("run_dir"),
            "model_path": exp_result.get("model_path"),
            "selected_checkpoint_source": exp_result.get("selected_checkpoint_source"),
            "experiment_signature": exp_result.get("experiment_signature") or {},
            "duplicate_experiment": duplicate_experiment,
            "duplicate_candidate_skipped": exp_result.get("duplicate_candidate_skipped") or [],
            "duplicate_class": exp_result.get("duplicate_class"),
            "seeded_from_historical_best": bool(exp_result.get("seeded_from_historical_best")),
            "source_fingerprint": exp_result.get("source_fingerprint"),
            "source_path_id": exp_result.get("source_path_id"),
            "source_metrics": exp_result.get("source_metrics") or {},
            "repeat_config_blocked": bool(exp_result.get("repeat_config_blocked")),
            "repeat_skip_reason": exp_result.get("repeat_skip_reason"),
            "iteration_budget_consumed": bool(
                exp_result.get("iteration_budget_consumed", not exp_result.get("repeat_config_blocked"))
            ),
            "fine_tune_space_exhausted": bool(exp_result.get("fine_tune_space_exhausted")),
            "fine_tuned": exp_result.get("fine_tuned", False),
            "config_path": exp_result.get("config_path"),
            "architecture_type": architecture_type,
            "architecture_summary": self._summarize_architecture_for_log(architecture or {}),
            "path_info": path_info,
        }

    def _log_experiment_iteration_details(
        self,
        iteration: int,
        architecture: Dict[str, Any],
        exp_result: Dict[str, Any],
        path_info: Optional[Dict[str, Any]],
    ) -> None:
        """Write compact model/config/tuning details to the workflow log."""
        self._log_experiment_iteration_details_v2(
            iteration=iteration,
            architecture=architecture,
            exp_result=exp_result,
            path_info=path_info,
        )

    def _log_experiment_iteration_details_v2(
        self,
        iteration: int,
        architecture: Dict[str, Any],
        exp_result: Dict[str, Any],
        path_info: Optional[Dict[str, Any]],
    ) -> None:
        """Phase-2 aware experiment-detail logging."""
        if self._workflow_state is None:
            return

        exp_id = exp_result.get("experiment_id") or exp_result.get("exp_id") or "unknown"
        model_name = exp_result.get("model_name") or architecture.get("model_name") or "-"
        metrics = exp_result.get("metrics") or {}
        curve_summary = exp_result.get("training_curve_summary") or {}
        metric_source = metrics if metrics else curve_summary
        if exp_result.get("error") or exp_result.get("failure"):
            status = "failed"
        elif exp_result.get("repeat_config_blocked"):
            status = "skipped"
        else:
            status = "trained" if metrics else "experiment"
        selected_modules_for_live = exp_result.get("selected_modules") or {}
        module_parts = []
        if isinstance(selected_modules_for_live, Mapping):
            selected_values = list(selected_modules_for_live.values())
        elif isinstance(selected_modules_for_live, (list, tuple, set)):
            # Mechanism-graph paths carry an ordered list of module ids.
            selected_values = list(selected_modules_for_live)
        else:
            selected_values = []
        for value in selected_values:
            if isinstance(value, dict):
                module_id = value.get("module_id")
            else:
                module_id = value
            if module_id:
                module_parts.append(str(module_id))
        self._workflow_state.update_iteration_result(
            iteration,
            path=(path_info or {}).get("path_id") or "-",
            architecture=self._summarize_architecture_for_log(architecture),
            modules=", ".join(module_parts) or "-",
            parameters=self._summarize_live_parameters(exp_result),
            parameter_changes=self._summarize_tuning_updates_for_log(exp_result.get("tuning_updates") or {}),
            nse=self._format_live_nse(metric_source),
            run_level=self._infer_run_level(exp_result),
            budget_stage=exp_result.get("budget_stage") or self._infer_run_level(exp_result),
            target_full_epochs=exp_result.get("target_full_epochs"),
            failure_summary=self._short_failure_reason(exp_result),
            status=status,
        )
        self._workflow_state.add_log(
            AgentName.NAVIGATOR,
            f"Iteration {iteration} experiment setup: exp={exp_id} | model={model_name} | "
            f"architecture={self._summarize_architecture_for_log(architecture)}"
        )

        custom_model_path = exp_result.get("custom_model_path")
        blueprint_path = exp_result.get("model_blueprint_path")
        validation_report_path = exp_result.get("validation_report_path")
        generation_trace_path = exp_result.get("model_generation_trace_path")
        validation_status = str((exp_result.get("validation_report") or {}).get("status") or "").strip()
        generation_metadata = exp_result.get("model_generation_metadata") or {}
        generation_source = str(
            generation_metadata.get("source_label")
            or generation_metadata.get("generation_source")
            or ""
        ).strip()
        generation_mode = str(
            generation_metadata.get("generation_mode")
            or exp_result.get("generation_mode")
            or ""
        ).strip()
        config_generation_metadata = exp_result.get("config_generation_metadata") or {}
        selected_modules = exp_result.get("selected_modules") or {}
        missing_module_ids = list(exp_result.get("missing_module_ids") or [])

        if custom_model_path:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} model update: created custom model at {custom_model_path}"
            )
        elif exp_result.get("custom_model"):
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} model update: reused custom model {model_name}"
            )
        else:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} model update: reused existing model {model_name}"
            )

        if blueprint_path:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} model blueprint: {blueprint_path}"
            )
        if validation_report_path:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} validation report: {validation_report_path}"
            )
        if generation_trace_path:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} generation trace: {generation_trace_path}"
            )
        if validation_status:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} validation: {validation_status}"
            )
        if generation_source:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} model source: {generation_source}"
            )
        if generation_mode:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} generation mode: {generation_mode}"
            )
        if selected_modules:
            if isinstance(selected_modules, Mapping):
                compact_items = [
                    f"{key}={value.get('module_id', '-') if isinstance(value, dict) else value}"
                    for key, value in list(selected_modules.items())[:4]
                ]
            else:
                compact_items = list(selected_modules)[:4]
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} selected modules: {', '.join(compact_items)}"
            )
        if missing_module_ids:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} missing modules for LLM completion: "
                f"{', '.join(str(value) for value in missing_module_ids)}"
            )
        config_requirements_applied = [
            str(value).strip()
            for value in (config_generation_metadata.get("config_requirements_applied") or [])
            if str(value).strip()
        ]
        if config_requirements_applied:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} NH config requirements applied: "
                f"{', '.join(config_requirements_applied)}"
            )
        config_override_keys = [
            str(value).strip()
            for value in (config_generation_metadata.get("config_override_keys") or [])
            if str(value).strip()
        ]
        if config_override_keys:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} NH config overrides: "
                f"{', '.join(config_override_keys)}"
            )
        template_sections_used = [
            str(value).strip()
            for value in (config_generation_metadata.get("template_sections_used") or [])
            if str(value).strip()
        ]
        if template_sections_used:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} NH template sections: "
                f"{', '.join(template_sections_used)}"
            )

        preflight = (exp_result.get("validation_report") or {}).get("preflight") or {}
        if preflight:
            preflight_status = str(preflight.get("status") or "-")
            input_summary = preflight.get("input_summary") or {}
            output_summary = preflight.get("output_summary") or {}
            y_hat_shape = output_summary.get("y_hat")
            y_hat_text = "x".join(str(v) for v in y_hat_shape) if isinstance(y_hat_shape, list) else "-"
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} preflight: {preflight_status} | "
                f"in(batch={input_summary.get('batch_size', '-')}, seq={input_summary.get('seq_length', '-')}) | "
                f"y_hat={y_hat_text}"
            )

        validation_issues = list((exp_result.get("validation_report") or {}).get("issues") or [])[:2]
        if validation_issues:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} validation summary: {'; '.join(str(issue) for issue in validation_issues)}"
            )

        config_summary = self._summarize_training_setup_for_log(exp_result)
        if config_summary:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} training setup: {config_summary}"
            )

        training_curve_summary = exp_result.get("training_curve_summary") or {}
        if training_curve_summary:
            diagnosis = str(training_curve_summary.get("diagnosis") or training_curve_summary.get("status") or "-")
            best_epoch = training_curve_summary.get("best_nse_epoch", "-")
            final_epoch = training_curve_summary.get("final_epoch", "-")
            best_nse = training_curve_summary.get("best_val_nse")
            final_nse = training_curve_summary.get("final_val_nse")
            nse_part = ""
            if best_nse is not None and final_nse is not None:
                nse_part = f" | nse {float(best_nse):.4f}->{float(final_nse):.4f}"
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} curve diagnosis: {diagnosis} | best_epoch={best_epoch}/{final_epoch}{nse_part}"
            )

        tuning_updates = exp_result.get("tuning_updates") or {}
        tuning_summary = self._summarize_tuning_updates_for_log(tuning_updates)
        self._workflow_state.add_log(
            AgentName.NAVIGATOR,
            f"Iteration {iteration} parameter updates: {tuning_summary}"
        )

        if path_info:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} path status: {self._summarize_path_for_log(path_info)}"
            )

    def _log_evaluator_iteration_details(
        self,
        iteration: int,
        eval_result: Dict[str, Any],
    ) -> None:
        """Write evaluator reasoning and key suggestions to workflow log."""
        if self._workflow_state is None:
            return

        reasoning = str(eval_result.get("reasoning") or "").strip()
        if reasoning:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} evaluator reasoning: {reasoning}"
            )

        suggestions = list(eval_result.get("suggestions") or [])
        if suggestions:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} evaluator suggestions: {'; '.join(str(suggestion) for suggestion in suggestions[:2])}"
            )

        metrics = eval_result.get("metrics") or {}
        self._workflow_state.update_iteration_result(
            iteration,
            nse=self._format_live_nse(metrics),
            suggestion=self._summarize_live_suggestion(eval_result),
            decision=str(eval_result.get("decision") or "evaluated"),
            recommendation=str(
                eval_result.get("evaluator_recommendation")
                or eval_result.get("raw_recommendation")
                or eval_result.get("decision")
                or "-"
            ),
            reason_code=str(eval_result.get("reason_code") or eval_result.get("transition_reason_code") or "-"),
            reasoning=reasoning,
            status=str(eval_result.get("decision") or "evaluated"),
        )

    def _log_planner_failure_details(self, planner_result: Dict[str, Any]) -> None:
        """Write planner retry/error trace to workflow log on failure."""
        if self._workflow_state is None:
            return

        planner_trace = list(planner_result.get("planner_trace") or [])
        for item in planner_trace[-2:]:
            attempt = item.get("attempt", "?")
            error = item.get("error", "unknown error")
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Planner failure trace: attempt={attempt}: {error}"
            )
            response_excerpt = str(item.get("response_excerpt") or "").strip()
            if response_excerpt:
                compact_excerpt = response_excerpt.replace("\r", " ").replace("\n", " ")[:220]
                self._workflow_state.add_log(
                    AgentName.NAVIGATOR,
                    f"Planner response excerpt: attempt={attempt}: {compact_excerpt}"
                )

    def _log_experiment_failure_details(self, iteration: int, exp_result: Dict[str, Any]) -> None:
        """Write experiment failure artifacts and issue summaries to workflow log."""
        if self._workflow_state is None:
            return

        for label, key in [
            ("model blueprint", "model_blueprint_path"),
            ("validation report", "validation_report_path"),
            ("generation trace", "model_generation_trace_path"),
            ("config", "config_path"),
        ]:
            value = exp_result.get(key)
            if value:
                self._workflow_state.add_log(
                    AgentName.NAVIGATOR,
                    f"Iteration {iteration} failure artifact - {label}: {value}"
                )

        validation_issues = list((exp_result.get("validation_report") or {}).get("issues") or [])[:3]
        if validation_issues:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} validation issues: {'; '.join(str(issue) for issue in validation_issues)}"
            )

        repeat_skip_reason = exp_result.get("repeat_skip_reason")
        if repeat_skip_reason:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} repeat-run skip reason: {repeat_skip_reason}"
            )

        short_reason = self._short_failure_reason(exp_result)
        if short_reason and short_reason != "-":
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} failure summary: {short_reason}",
                level="ERROR",
            )

    def _short_failure_reason(self, exp_result: Dict[str, Any]) -> str:
        """Return a compact, user-facing failure cause for progress and reports."""
        failure = exp_result.get("failure")
        failure_message = failure.get("message") if isinstance(failure, dict) else failure
        message = str(exp_result.get("error") or failure_message or "")
        if not message:
            return "-"
        compact = message.replace("\r", " ").replace("\n", " ")
        if "model_epoch*.pt" in compact or "list index out of range" in compact:
            setup = exp_result.get("training_setup") or {}
            epochs = setup.get("epochs") or exp_result.get("observed_epochs") or exp_result.get("target_full_epochs") or "-"
            save_every = setup.get("save_weights_every") or "-"
            stage = exp_result.get("budget_stage") or self._infer_run_level(exp_result)
            return (
                f"{stage} failed: epochs={epochs}, save_weights_every={save_every}; "
                "no model checkpoint was available for evaluation"
            )
        if "NH subprocess exited" in compact:
            stage = exp_result.get("budget_stage") or self._infer_run_level(exp_result)
            return f"{stage} failed during NeuralHydrology execution"
        return compact[:220]

    def _summarize_architecture_for_log(self, architecture: Dict[str, Any]) -> str:
        """Create a one-line architecture summary for logs."""
        body = architecture.get("architecture", architecture)
        arch_type = (
            body.get("architecture_type")
            or body.get("type")
            or architecture.get("architecture_type")
            or "unknown"
        )
        conceptual = (body.get("conceptual_model") or {}).get("model_type")
        data_driven = (body.get("data_driven_model") or {}).get("model_type")
        coupling = (body.get("coupling") or {}).get("strategy") or (body.get("coupling") or {}).get("type")
        physics = (
            (body.get("module_plan") or {}).get("physics_module_type")
            or (body.get("physics_module") or {}).get("module_type")
            or (body.get("physics_module") or {}).get("model_type")
            or body.get("physics_module")
        )

        conceptual = canonical_component_token(conceptual) if conceptual else conceptual
        data_driven = canonical_component_token(data_driven) if data_driven else data_driven
        coupling = canonical_component_token(coupling) if coupling else coupling
        physics = canonical_component_token(physics) if physics else physics

        parts = [str(arch_type)]
        model_parts = [part for part in [conceptual, data_driven] if part]
        if str(arch_type).strip().lower() == "physics_guided" and physics and data_driven:
            model_parts = [f"{data_driven} + {physics}"]
        if model_parts:
            parts.append(" + ".join(str(part) for part in model_parts))
        if coupling:
            parts.append(str(coupling))
        return " / ".join(parts)

    def _summarize_metrics_for_log(self, metrics: Dict[str, Any]) -> str:
        """Create a compact metric summary for agent completion results."""
        if not metrics:
            return ""

        labels = [("NSE", "NSE"), ("KGE", "KGE"), ("Bias", "Bias")]
        parts = []
        for key, label in labels:
            value = metrics.get(key)
            if value is None:
                value = metrics.get(key.lower())
            if value is None:
                continue
            try:
                parts.append(f"{label}={float(value):.4f}")
            except (TypeError, ValueError):
                parts.append(f"{label}={value}")
        return ", ".join(parts)

    def _summarize_path_for_log(self, path_info: Dict[str, Any]) -> str:
        """Summarize current path evolution for logs."""
        path_id = path_info.get("path_id", "-")
        parent_path_id = path_info.get("parent_path_id")
        decision_type = path_info.get("decision_type", "-")
        branch_tags = ", ".join(path_info.get("branch_tags") or [])
        coupling_info = path_info.get("coupling_info") or {}
        coupling_desc = " / ".join(
            [
                value
                for value in [
                    coupling_info.get("level"),
                    coupling_info.get("object"),
                    coupling_info.get("constraint_type"),
                ]
                if value
            ]
        )

        if decision_type == "redesign" and parent_path_id:
            evolution = f"branch<-{parent_path_id}"
        elif decision_type == "fine_tune":
            evolution = "fine_tune"
        else:
            evolution = "initial"

        if branch_tags and coupling_desc:
            return f"{path_id} | {evolution} | tags={branch_tags} | coupling={coupling_desc}"
        if branch_tags:
            return f"{path_id} | {evolution} | tags={branch_tags}"
        return f"{path_id} | {evolution}"

    def _summarize_training_setup_for_log(self, exp_result: Dict[str, Any]) -> str:
        """Summarize compact training setup from experiment result/config."""
        summary = dict(exp_result.get("training_setup") or {})
        if not summary:
            summary = self._extract_training_setup_from_settings(self._load_experiment_settings(exp_result))
        if not summary:
            return ""

        return ", ".join(
            [
                f"model={summary.get('model', '-')}",
                f"epochs={summary.get('epochs', '-')}",
                f"batch={summary.get('batch_size', '-')}",
                f"seq={summary.get('seq_length', '-')}",
                f"hidden={summary.get('hidden_size', '-')}",
                f"lr={summary.get('learning_rate', '-')}",
            ]
        )

    def _extract_training_setup_from_settings(self, config: Dict[str, Any]) -> Dict[str, str]:
        """Extract compact training setup fields from loaded experiment config."""
        if not config:
            return {}
        return {
            "model": str(config.get("model", "-")),
            "epochs": str(config.get("epochs", "-")),
            "batch_size": str(config.get("batch_size", "-")),
            "seq_length": str(config.get("seq_length", "-")),
            "hidden_size": str(config.get("hidden_size", "-")),
            "learning_rate": str(self._extract_base_learning_rate_for_log(config.get("learning_rate", "-"))),
        }

    def _extract_base_learning_rate_for_log(self, value: Any) -> Any:
        """Normalize NH learning-rate config for logging."""
        if isinstance(value, dict) and value:
            try:
                normalized = {int(k): float(v) for k, v in value.items()}
                return normalized[min(normalized.keys())]
            except (TypeError, ValueError):
                return value
        return value

    def _summarize_tuning_updates_for_log(self, updates: Dict[str, Any]) -> str:
        """Format tuning updates in a workflow-log-friendly way."""
        if not updates:
            return "no_parameter_changes"

        normalized_parts = []
        for key, value in updates.items():
            if key == "learning_rate" and isinstance(value, dict):
                normalized_value = self._extract_base_learning_rate_for_log(value)
            else:
                normalized_value = value
            normalized_parts.append(f"{key}={normalized_value}")
        return ", ".join(normalized_parts)

    def _build_result_from_experiment_output(self, task: Task, exp_result: Dict[str, Any]) -> Result:
        metrics_dict = dict(exp_result.get("metrics") or {})
        bias_value = metrics_dict.get("Bias")
        if bias_value is None:
            bias_value = metrics_dict.get("Beta-NSE", 0.0)

        model_path_str = exp_result.get("model_path")
        if not model_path_str and not exp_result.get("repeat_config_blocked"):
            raise RuntimeError("Experiment result missing model_path")
        if model_path_str:
            model_path = Path(model_path_str)
        else:
            model_path = (task.workspace_path or Path(".")) / "experiments" / str(exp_result.get("experiment_id", "unknown")) / "duplicate_placeholder.pt"

        run_dir_str = exp_result.get("run_dir")
        if not run_dir_str and not exp_result.get("repeat_config_blocked"):
            raise RuntimeError("Experiment result missing run_dir")
        run_dir = Path(run_dir_str) if run_dir_str else model_path.parent

        best_epoch = 0
        epoch_match = model_path.stem.replace("model_epoch", "")
        if epoch_match.isdigit():
            best_epoch = int(epoch_match)

        return Result(
            experiment_id=exp_result.get("experiment_id", "unknown"),
            task_id=task.id,
            metrics=Metrics(
                nse=float(metrics_dict.get("NSE", 0.0) or 0.0),
                kge=float(metrics_dict.get("KGE", 0.0) or 0.0),
                bias=float(bias_value or 0.0),
                alpha_nse=self._optional_float(metrics_dict.get("Alpha-NSE")),
                beta_nse=self._optional_float(metrics_dict.get("Beta-NSE")),
                nse_log=self._optional_float(metrics_dict.get("NSE_log")),
            ),
            model_path=model_path,
            training_log_path=run_dir / "output.log",
            analysis_notes=f"Best epoch inferred from checkpoint name: {best_epoch}" if best_epoch else None,
        )

    def _build_experiment_context_from_output(self, exp_result: Dict[str, Any]) -> Dict[str, Any]:
        """Expose duplicate-skip facts to Evaluator without treating them as new training."""
        tuning_metadata = exp_result.get("tuning_metadata") or {}
        duplicate_experiment = exp_result.get("duplicate_experiment") or {}
        is_duplicate = bool(exp_result.get("repeat_config_blocked"))
        context = {
            "experiment_status": "skipped_duplicate" if is_duplicate else "trained",
            "metrics_source": exp_result.get("metrics_source") or ("historical_duplicate" if is_duplicate else "trained_current_task"),
            "duplicate_class": exp_result.get("duplicate_class") or tuning_metadata.get("duplicate_class"),
            "source_fingerprint": exp_result.get("source_fingerprint")
            or tuning_metadata.get("source_fingerprint")
            or (exp_result.get("experiment_signature") or {}).get("fingerprint")
            or duplicate_experiment.get("fingerprint"),
            "source_path_id": exp_result.get("source_path_id")
            or tuning_metadata.get("source_path_id")
            or duplicate_experiment.get("path_id"),
            "source_metrics": exp_result.get("source_metrics")
            or tuning_metadata.get("source_metrics")
            or duplicate_experiment.get("metrics")
            or {},
            "fine_tune_space_exhausted": bool(
                exp_result.get("fine_tune_space_exhausted")
                or tuning_metadata.get("fine_tune_space_exhausted")
            ),
            "duplicate_candidate_skipped": exp_result.get("duplicate_candidate_skipped")
            or tuning_metadata.get("duplicate_candidate_skipped")
            or [],
        }
        if exp_result.get("physics_diagnostics"):
            context["physics_diagnostics"] = exp_result.get("physics_diagnostics")
        if exp_result.get("flow_diagnostics"):
            context["flow_diagnostics"] = exp_result.get("flow_diagnostics")
        if exp_result.get("dryland_diagnostics"):
            context["dryland_diagnostics"] = exp_result.get("dryland_diagnostics")
        if exp_result.get("direct_mechanism_endpoints"):
            context["direct_mechanism_endpoints"] = exp_result.get(
                "direct_mechanism_endpoints"
            )
        if exp_result.get("mechanism_participation"):
            context["mechanism_participation"] = exp_result.get(
                "mechanism_participation"
            )
        if exp_result.get("basin_regime_profile"):
            context["basin_regime_profile"] = exp_result.get("basin_regime_profile")
        available = (
            exp_result.get("available_fine_tune_candidates_count")
            or tuning_metadata.get("available_fine_tune_candidates_count")
            or tuning_metadata.get("untried_candidate_count")
        )
        if available is not None:
            context["available_fine_tune_candidates_count"] = available
        return context

    def _attach_evaluator_redesign_context(self, task: Task, eval_result: Dict[str, Any]) -> None:
        if str((eval_result or {}).get("decision") or "").strip().lower() != "redesign":
            return
        replan_context = dict((task.config.constraints or {}).get("planner_replan_context") or {})
        replan_context.setdefault("target_unavailable_reason", "")
        replan_context["evaluator_reason_code"] = (
            (eval_result or {}).get("transition_reason_code")
            or (eval_result or {}).get("reason_code")
            or ""
        )
        replan_context["evaluator_reasoning"] = str((eval_result or {}).get("reasoning") or "")
        replan_context["evaluator_signals"] = dict((eval_result or {}).get("navigator_gain_signals") or {})
        replan_context["evaluator_diagnosis"] = dict((eval_result or {}).get("diagnosis") or {})
        if isinstance((eval_result or {}).get("failure_attribution"), dict):
            replan_context["failure_attribution"] = dict((eval_result or {}).get("failure_attribution") or {})
        replan_context["retry_instruction"] = (
            "Use the Evaluator signals as diagnostic evidence only. "
            "Do not treat Evaluator output as a concrete architecture target; choose legal candidates from the search space."
        )
        task.config.constraints["planner_replan_context"] = replan_context

    def _attach_duplicate_replan_context(
        self,
        *,
        task: Task,
        architecture: Dict[str, Any],
        exp_result: Dict[str, Any],
        eval_result: Dict[str, Any],
        workflow_history: List[Dict[str, Any]],
        iteration: int,
    ) -> None:
        """Carry duplicate facts into Planner only after Evaluator authorizes redesign."""
        duplicate_experiment = exp_result.get("duplicate_experiment") or {}
        duplicate_fingerprint = (
            (exp_result.get("experiment_signature") or {}).get("fingerprint")
            or duplicate_experiment.get("fingerprint")
            or "-"
        )
        skip_reason = exp_result.get("repeat_skip_reason") or "Duplicate experiment configuration blocked before training."
        evaluator_reason = (
            eval_result.get("transition_reason_code")
            or eval_result.get("reason_code")
            or eval_result.get("reasoning")
            or skip_reason
        )
        replan_context = self._prepare_planner_replan_context(
            task=task,
            architecture=architecture,
            planner_trace=self._get_latest_planner_trace(workflow_history),
            invalid_reason=str(evaluator_reason),
            blueprint_summary=(
                "duplicate_experiment="
                f"{duplicate_experiment}; "
                f"fingerprint={duplicate_fingerprint}"
            ),
            validation_summary="Evaluator authorized redesign after evaluating duplicate historical metrics.",
        )
        existing_context = (task.config.constraints or {}).get("planner_replan_context") or {}
        if isinstance(existing_context.get("evaluator_signals"), dict):
            replan_context["evaluator_signals"] = dict(existing_context["evaluator_signals"])
        if isinstance(existing_context.get("evaluator_diagnosis"), dict):
            replan_context["evaluator_diagnosis"] = dict(existing_context["evaluator_diagnosis"])
        if isinstance(existing_context.get("failure_attribution"), dict):
            replan_context["failure_attribution"] = dict(existing_context["failure_attribution"])
        replan_context["fields_to_change"] = ["experiment_configuration_or_architecture"]
        replan_context["retry_instruction"] = (
            "Select a non-equivalent architecture or training configuration that avoids the duplicate "
            "experiment fingerprint. This redesign is authorized by Evaluator, not by a pre-evaluation skip."
        )
        replan_context["duplicate_fingerprint"] = duplicate_fingerprint
        replan_context["duplicate_path_id"] = duplicate_experiment.get("path_id")
        replan_context["evaluator_reason_code"] = eval_result.get("transition_reason_code") or eval_result.get("reason_code")
        task.config.constraints["planner_replan_context"] = replan_context
        if self._workflow_state is not None:
            self._workflow_state.add_log(
                AgentName.NAVIGATOR,
                f"Iteration {iteration} duplicate_experiment_blocked: {skip_reason}"
            )

    def _load_experiment_settings(self, exp_result: Dict[str, Any]) -> Dict[str, Any]:
        config_path_str = exp_result.get("config_path")
        if not config_path_str:
            return {}

        config_path = Path(config_path_str)
        if not config_path.exists():
            return {"config_path": config_path_str}

        from ruamel.yaml import YAML

        yaml = YAML(typ="safe")
        with config_path.open(encoding="utf-8") as f:
            config = yaml.load(f) or {}
        config["config_path"] = str(config_path)
        return config

    def _enrich_tuning_metadata(
        self,
        tuning_metadata: Optional[Dict[str, Any]],
        workflow_history: List[Dict[str, Any]],
        eval_result: Dict[str, Any],
        iteration: int,
    ) -> Optional[Dict[str, Any]]:
        if not tuning_metadata:
            return tuning_metadata

        enriched = dict(tuning_metadata)
        updates = enriched.get("sanitized_parameter_updates") or {}
        if not updates:
            return enriched

        previous_metrics = self._get_previous_iteration_metrics(workflow_history, iteration)
        current_metrics = eval_result.get("metrics") or {}
        current_nse = self._optional_float(current_metrics.get("NSE"))
        previous_nse = self._optional_float((previous_metrics or {}).get("NSE")) if previous_metrics else None
        delta_nse = None if current_nse is None or previous_nse is None else round(current_nse - previous_nse, 4)

        if delta_nse is None:
            verdict = "unknown"
        elif delta_nse > 0.005:
            verdict = "beneficial"
        elif delta_nse < -0.005:
            verdict = "harmful"
        else:
            verdict = "neutral"

        primary_parameter = enriched.get("primary_parameter")
        if primary_parameter is None and updates:
            primary_parameter = next(iter(updates.keys()))

        enriched["tuning_outcome"] = {
            "comparison_target": "previous_iteration",
            "previous_nse": previous_nse,
            "current_nse": current_nse,
            "delta_nse": delta_nse,
            "verdict": verdict,
            "primary_parameter": primary_parameter,
            "changed_parameters": list(updates.keys()),
        }
        return enriched

    def _get_previous_iteration_metrics(
        self,
        workflow_history: List[Dict[str, Any]],
        iteration: int,
    ) -> Optional[Dict[str, Any]]:
        for item in reversed(workflow_history):
            if item.get("agent") != "experimenter":
                continue
            if int(item.get("iteration", 0) or 0) >= iteration:
                continue
            metrics = (item.get("result") or {}).get("metrics")
            if metrics:
                return metrics
        return None

    def _create_path_info(
        self,
        architecture: Dict[str, Any],
        iteration: int,
        decision_type: str,
        previous_path_info: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Create or evolve path identity for the current iteration."""
        coupling_info = self._extract_coupling_info(architecture)
        branch_tags = self._extract_branch_tags(architecture)

        if decision_type == "fine_tune" and previous_path_info:
            return {
                **previous_path_info,
                "iteration": iteration,
                "decision_type": "fine_tune",
                "branch_tags": branch_tags,
                "coupling_info": coupling_info,
                "architecture_signature": self._architecture_signature_text(architecture),
            }

        path_type = self._infer_path_type(architecture)

        return {
            "path_id": f"path_{uuid.uuid4().hex[:8]}",
            "parent_path_id": previous_path_info.get("path_id") if previous_path_info and decision_type == "redesign" else (previous_path_info.get("parent_path_id") if previous_path_info and decision_type == "fine_tune" else None),
            "path_type": path_type,
            "branch_tags": branch_tags,
            "coupling_info": coupling_info,
            "decision_type": decision_type,
            "num_trials": 0,
            "num_failed_trials": 0,
            "tried_actions": [],
            "last_trial_iteration": None,
            "last_recorded_evidence_key": None,
            "architecture_signature": self._architecture_signature_text(architecture),
            "was_successful": None,
            "failure_reason": None,
            "iteration": iteration,
        }

    def _finalize_path_info(
        self,
        path_info: Optional[Dict[str, Any]],
        eval_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Attach outcome labels to the current path info."""
        if not path_info:
            return {}

        effective_decision = str(eval_result.get("effective_decision") or "").lower()
        if effective_decision and effective_decision != "max_iterations":
            decision = effective_decision
        else:
            decision = str(eval_result.get("decision", "") or "").lower()
        suggestions = eval_result.get("suggestions") or []
        reasoning = eval_result.get("reasoning") or ""

        if eval_result.get("experiment_status") == "skipped_duplicate":
            path_outcome = "skipped_duplicate"
            failure_reason = eval_result.get("reasoning") or "duplicate_experiment_evaluated"
        elif decision == "fine_tune":
            path_outcome = "promising"
            failure_reason = None
        elif decision == "redesign":
            path_outcome = "redirected"
            failure_reason = reasoning or " | ".join(suggestions[:2]) or "redirected_by_evaluator"
        elif decision == "abort":
            path_outcome = "aborted"
            failure_reason = reasoning or " | ".join(suggestions[:2]) or "aborted_by_evaluator"
        elif decision == "error":
            path_outcome = "engineering_failed"
            failure_reason = reasoning or str(eval_result.get("error") or "") or "engineering_failure"
        else:
            path_outcome = "evaluated"
            failure_reason = None

        return {
            **path_info,
            "path_outcome": path_outcome,
            "selection_status": path_info.get("selection_status") or "candidate",
            "failure_category": eval_result.get("failure_category"),
            "failure_reason": failure_reason,
        }

    def _infer_path_type(self, architecture: Dict[str, Any]) -> str:
        """Infer stable top-level path type from architecture."""
        if isinstance(architecture.get("architecture"), dict):
            architecture = architecture["architecture"]
        return (
            architecture.get("architecture_type")
            or architecture.get("type")
            or architecture.get("model_type")
            or "pure_data_driven"
        )

    def _extract_branch_tags(self, architecture: Dict[str, Any]) -> List[str]:
        """Extract open-ended branch tags from architecture details."""
        if isinstance(architecture.get("architecture"), dict):
            architecture = architecture["architecture"]

        tags: List[str] = []
        conceptual = (architecture.get("conceptual_model") or {}).get("model_type")
        data_driven = (architecture.get("data_driven_model") or {}).get("model_type")
        coupling_config = architecture.get("coupling") or {}
        coupling = coupling_config.get("strategy") or coupling_config.get("type")
        coupling_level = coupling_config.get("level")
        coupling_object = coupling_config.get("object")
        constraint_type = coupling_config.get("constraint_type")
        for value in [conceptual, data_driven, coupling, coupling_level, coupling_object, constraint_type]:
            if value:
                normalized = canonical_component_token(value)
                if normalized and normalized not in tags:
                    tags.append(normalized)

        return tags

    def _extract_coupling_info(self, architecture: Dict[str, Any]) -> Dict[str, Optional[str]]:
        """Extract structured coupling semantics for path memory."""
        if isinstance(architecture.get("architecture"), dict):
            architecture = architecture["architecture"]

        coupling_config = architecture.get("coupling") or {}
        strategy = canonical_component_token(coupling_config.get("strategy")) if coupling_config.get("strategy") else None
        level = canonical_component_token(coupling_config.get("level")) if coupling_config.get("level") else None
        obj = canonical_component_token(coupling_config.get("object")) if coupling_config.get("object") else None
        constraint_type = canonical_component_token(coupling_config.get("constraint_type")) if coupling_config.get("constraint_type") else None

        normalized = normalize_coupling_config(
            {
                key: value
                for key, value in {
                    "strategy": strategy,
                    "level": level,
                    "object": obj,
                    "constraint_type": constraint_type,
                }.items()
                if value
            },
            str(architecture.get("architecture_type") or architecture.get("type") or ""),
        )
        if normalized:
            strategy = normalized.get("strategy")
            level = normalized.get("level")
            obj = normalized.get("object")
            constraint_type = normalized.get("constraint_type")

        return {
            "strategy": strategy,
            "level": level,
            "object": obj,
            "constraint_type": constraint_type,
        }

    def _get_best_experiment_result(self, workflow_history: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        experiment_results = [
            item.get("result", {})
            for item in workflow_history
            if item.get("agent") == "experimenter"
        ]
        experiment_results = [result for result in experiment_results if result.get("metrics")]
        if not experiment_results:
            return None

        return max(experiment_results, key=self._score_metrics)

    def _summarize_best_experiment_results(self, workflow_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        overall_candidates: List[tuple[Optional[int], Dict[str, Any]]] = []
        trained_candidates: List[tuple[Optional[int], Dict[str, Any]]] = []
        saw_any_metrics = False
        for item in workflow_history:
            if item.get("agent") != "experimenter":
                continue
            result = item.get("result") or {}
            if not result.get("metrics"):
                continue
            saw_any_metrics = True
            if not self._result_is_full_equivalent(result):
                continue
            candidate = (item.get("iteration"), result)
            overall_candidates.append(candidate)
            execution_mode = str(result.get("execution_mode") or "").strip().lower()
            if (
                not result.get("repeat_config_blocked")
                and execution_mode not in {"reused_evidence", "historical_duplicate"}
                and result.get("independent_sample") is not False
            ):
                trained_candidates.append(candidate)

        if not overall_candidates:
            return {
                "best_result": None,
                "best_metrics": None,
                "best_iteration": None,
                "best_result_source": "no_full_run_result" if saw_any_metrics else None,
                "best_trained_metrics": None,
                "best_trained_iteration": None,
                "historical_best_retained": False,
                "historical_best_source": None,
            }

        best_iteration, best_result = max(overall_candidates, key=lambda item: self._best_nse(item[1]))
        trained_best = max(trained_candidates, key=lambda item: self._best_nse(item[1])) if trained_candidates else None
        best_execution_mode = str(best_result.get("execution_mode") or "").strip().lower()
        if best_result.get("repeat_config_blocked") or best_result.get("metrics_source") == "historical_duplicate":
            best_source = "historical_duplicate"
        elif best_execution_mode == "reused_evidence" or best_result.get("independent_sample") is False:
            best_source = "reused_evidence"
        else:
            best_source = "trained_current_task"
        trained_iteration = trained_best[0] if trained_best else None
        trained_metrics = (trained_best[1].get("metrics") if trained_best else None)
        historical_retained = best_source == "historical_duplicate"
        duplicate_source = best_result.get("duplicate_experiment") or {}
        historical_source = None
        if historical_retained:
            historical_source = {
                "path_id": duplicate_source.get("path_id") or best_result.get("source_path_id"),
                "fingerprint": duplicate_source.get("fingerprint") or best_result.get("source_fingerprint"),
                "experiment_id": duplicate_source.get("experiment_id") or duplicate_source.get("exp_id"),
            }
        return {
            "best_result": best_result,
            "best_metrics": best_result.get("metrics") or None,
            "best_iteration": best_iteration,
            "best_result_source": best_source,
            "best_trained_metrics": trained_metrics,
            "best_trained_iteration": trained_iteration,
            "historical_best_retained": historical_retained,
            "historical_best_source": historical_source,
        }

    def _synchronize_workflow_task_identity(self, task: Task) -> None:
        """Keep workflow/checkpoint identity aligned with the persisted task."""
        if self._workflow_state is None:
            return
        self._workflow_state.task_id = task.id
        self._workflow_state.task_name = task.name

    def _result_is_full_equivalent(self, result: Dict[str, Any]) -> bool:
        stage = str(
            result.get("budget_stage")
            or result.get("run_level")
            or ((result.get("training_setup") or {}).get("budget_stage"))
            or ""
        ).strip().lower()
        if stage in {"full_run", "full", "complete_run"}:
            return True
        evidence_role = str(result.get("evidence_role") or "").strip().lower()
        if evidence_role in {"historical_duplicate_reference", "full_equivalent"}:
            duplicate = result.get("duplicate_experiment") or {}
            duplicate_stage = str(
                duplicate.get("budget_stage")
                or duplicate.get("run_level")
                or result.get("source_budget_stage")
                or ""
            ).strip().lower()
            return duplicate_stage in {"", "full_run", "full", "complete_run"}
        return False

    def _get_best_reference(self, task: Task, workflow_history: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        local_best = self._get_best_experiment_result(workflow_history)
        memory_best = self._memory_store.get_best_entry(task)

        candidates = []
        if local_best:
            candidates.append(local_best)
        if memory_best:
            candidates.append({"metrics": (memory_best.get("evaluation") or {}).get("metrics", {})})
        if not candidates:
            return None
        return max(candidates, key=self._score_metrics)

    @staticmethod
    def _best_nse(result: Dict[str, Any]) -> float:
        """Return NSE for final summary best-node ranking.

        The search tree ranks by composite value_score during search;
        at task completion, we use raw NSE to pick the genuinely best
        architecture for the final report.
        """
        metrics = result.get("metrics") if isinstance(result.get("metrics"), dict) else {}
        return float(metrics.get("NSE") or 0.0)

    def _score_metrics(self, result: Dict[str, Any]) -> float:
        metrics = result.get("metrics", {})
        nse = float(metrics.get("NSE", 0.0) or 0.0)
        kge = float(metrics.get("KGE", 0.0) or 0.0)
        bias = metrics.get("Bias")
        if bias is None:
            bias = metrics.get("Beta-NSE", 0.0)
        bias = abs(float(bias or 0.0))
        return nse * 0.5 + kge * 0.3 + max(0.0, 1.0 - bias) * 0.2

    def _optional_float(self, value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _get_max_search_rounds(
        self,
        task_config: Optional[TaskConfig] = None,
    ) -> Optional[int]:
        """Return the explicit architecture-candidate budget, if enabled."""
        if task_config is None:
            return None
        raw_value = (task_config.constraints or {}).get("max_search_rounds")
        if raw_value in (None, ""):
            raw_value = (task_config.constraints or {}).get("max_search_steps")
        if raw_value in (None, ""):
            return None
        try:
            parsed = int(raw_value)
        except (TypeError, ValueError):
            return None
        return parsed if parsed > 0 else None

    def _get_max_training_runs(
        self,
        task_config: Optional[TaskConfig] = None,
    ) -> Optional[int]:
        """Return the hard Experimenter-run cap for legacy or split budgets."""
        constraints = (task_config.constraints or {}) if task_config is not None else {}
        raw_value = constraints.get("max_training_runs")
        if raw_value not in (None, ""):
            try:
                parsed = int(raw_value)
            except (TypeError, ValueError):
                parsed = 0
            return parsed if parsed > 0 else None

        max_search_rounds = self._get_max_search_rounds(task_config)
        if max_search_rounds is None:
            return self._get_max_iterations(task_config)
        protocol = experiment_protocol_from_constraints(constraints)
        budget_mode = protocol.budget_mode if protocol.enabled else "progressive"
        # One static-check invocation precedes training for a new candidate.
        # The cap is deliberately conservative; actual GPU cost is reported
        # from executed epochs/runtime rather than inferred from this limit.
        stages_per_candidate = 2 if budget_mode == "full_run" else 4
        return max_search_rounds * stages_per_candidate

    def _initialize_workflow_budget(
        self,
        *,
        max_search_rounds: Optional[int],
        max_training_runs: Optional[int],
        search_round_count: int = 0,
        training_run_count: int = 0,
        search_candidate_keys: Optional[List[str]] = None,
    ) -> None:
        self._workflow_max_search_rounds = max_search_rounds
        self._workflow_max_training_runs = max_training_runs
        self._workflow_search_round_count = max(0, int(search_round_count or 0))
        self._workflow_training_run_count = max(0, int(training_run_count or 0))
        self._workflow_search_candidate_keys = {
            str(item)
            for item in (search_candidate_keys or [])
            if str(item or "").strip()
        }

    def _workflow_budget_candidate_key(
        self,
        *,
        task: Task,
        path_info: Optional[Dict[str, Any]],
        architecture: Optional[Dict[str, Any]],
    ) -> str:
        constraints = task.config.constraints or {}
        if constraints.get("comparison_limits", {}).get("enabled"):
            graph_hash = architecture_graph_hash(architecture or {})
            if graph_hash:
                return "graph:" + graph_hash
        node_id = str(constraints.get("latest_search_node_id") or "").strip()
        if node_id:
            return f"node:{node_id}"
        path_id = str((path_info or {}).get("path_id") or "").strip()
        if path_id:
            return f"path:{path_id}"
        normalized_architecture = {
            key: value
            for key, value in dict(architecture or {}).items()
            if key not in {"iteration", "created_at", "updated_at"}
        }
        payload = json.dumps(
            normalized_architecture,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        return f"architecture:{digest}"

    def _record_workflow_budget_run(
        self,
        *,
        task: Task,
        iteration: int,
        path_info: Optional[Dict[str, Any]],
        architecture: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        constraints = task.config.constraints or {}
        comparison_budget = constraints.get("comparison_resource_unit_limit")
        comparison_mode = comparison_budget not in (None, "")
        from hydroautoscientist.experimentation.study_budget import enabled, sync_counts
        configuration_mode = enabled(constraints)
        if configuration_mode:
            self._workflow_training_run_count = sync_counts(task)
            settings = constraints['configuration_budget']
            operations = int(settings.get('stage_operations', 0))
            if operations >= int(settings.get('max_stage_operations', 108)):
                return {'allowed': False, 'reason': 'stage_operation_safety_limit',
                        'training_run': self._workflow_training_run_count}
            settings['stage_operations'] = operations + 1
        candidate_key = self._workflow_budget_candidate_key(
            task=task,
            path_info=path_info,
            architecture=architecture,
        )
        keys = getattr(self, "_workflow_search_candidate_keys", set())
        is_new_candidate = candidate_key not in keys
        max_search_rounds = getattr(self, "_workflow_max_search_rounds", None)
        current_search_rounds = int(
            getattr(self, "_workflow_search_round_count", 0) or 0
        )
        current_training_runs = int(
            getattr(self, "_workflow_training_run_count", 0) or 0
        )
        max_training_runs = getattr(self, "_workflow_max_training_runs", None)
        # In the frozen comparison arm, one Experimenter reservation is one
        # full-fidelity candidate.  Production workflows historically used
        # the outer iteration as this counter, but fine-tuning can execute
        # several training reservations inside one iteration.  Count those
        # reservations explicitly so the 120 epoch-unit cap cannot be
        # exceeded by native HAS.
        if (
            comparison_mode
            and max_training_runs is not None
            and current_training_runs >= int(max_training_runs)
            and not (configuration_mode and (constraints.get('experiment_budget') or {}).get('resume_run_dir'))
        ):
            return {
                "allowed": False,
                "candidate_key": candidate_key,
                "new_search_candidate": candidate_key not in keys,
                "search_round": current_search_rounds,
                "training_run": current_training_runs,
                "reason": "max_training_runs_reached",
            }
        if (
            is_new_candidate
            and max_search_rounds is not None
            and current_search_rounds >= int(max_search_rounds)
        ):
            return {
                "allowed": False,
                "candidate_key": candidate_key,
                "new_search_candidate": True,
                "search_round": current_search_rounds,
                "training_run": int(iteration),
                "reason": "max_search_rounds_reached",
            }
        if is_new_candidate:
            keys.add(candidate_key)
            current_search_rounds += 1
            self._workflow_search_candidate_keys = keys
            self._workflow_search_round_count = current_search_rounds
        if constraints.get("comparison_limits", {}).get("enabled") and not configuration_mode:
            counts = constraints.setdefault("comparison_graph_opportunities", {})
            graph_hash = architecture_graph_hash(architecture or {})
            counts[graph_hash] = counts.get(graph_hash, 0) + 1
        if configuration_mode:
            self._workflow_training_run_count = current_training_runs
        elif comparison_mode:
            self._workflow_training_run_count = current_training_runs + 1
        else:
            self._workflow_training_run_count = max(
                current_training_runs,
                int(iteration),
            )
        return {
            "allowed": True,
            "candidate_key": candidate_key,
            "new_search_candidate": is_new_candidate,
            "search_round": current_search_rounds,
            "training_run": int(self._workflow_training_run_count),
            "configuration_accounting": configuration_mode,
        }

    def _rollback_workflow_budget_run(self, reservation: Dict[str, Any]) -> None:
        if reservation.get('configuration_accounting'):
            return  # The persistent ledger charges only actual training.
        if reservation.get("new_search_candidate"):
            candidate_key = str(reservation.get("candidate_key") or "")
            keys = getattr(self, "_workflow_search_candidate_keys", set())
            keys.discard(candidate_key)
            self._workflow_search_candidate_keys = keys
            self._workflow_search_round_count = max(
                0,
                int(getattr(self, "_workflow_search_round_count", 0) or 0) - 1,
            )
        self._workflow_training_run_count = max(
            0,
            int(reservation.get("training_run") or 0) - 1,
        )

    def _workflow_search_budget_exhausted(self) -> bool:
        max_search_rounds = getattr(self, "_workflow_max_search_rounds", None)
        return bool(
            max_search_rounds is not None
            and int(getattr(self, "_workflow_search_round_count", 0) or 0)
            >= int(max_search_rounds)
        )

    @staticmethod
    def _infer_artifact_search_candidate_keys(tree_path: Path) -> List[str]:
        if not tree_path.exists():
            return []
        try:
            tree = json.loads(tree_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        root_id = str(tree.get("root_id") or "")
        return sorted(
            f"node:{node_id}"
            for node_id, node in (tree.get("nodes") or {}).items()
            if str(node_id) != root_id
            and isinstance(node, dict)
            and (
                int(node.get("visit_count") or 0) > 0
                or bool(node.get("metric_snapshot"))
                or bool(node.get("best_metric_snapshot"))
            )
        )

    @classmethod
    def _infer_artifact_search_round_count(cls, tree_path: Path) -> int:
        return len(cls._infer_artifact_search_candidate_keys(tree_path))

    def _get_max_iterations(self, task_config: Optional[TaskConfig] = None) -> Optional[int]:
        """Get max iterations from task constraints first, then navigator skill config."""
        raw_value = None
        if task_config is not None:
            raw_value = (task_config.constraints or {}).get("max_iterations")
        if raw_value in (None, ""):
            raw_value = self._skill.config.get("max_iterations", 5)
        try:
            parsed = int(raw_value)
        except (TypeError, ValueError):
            return 5
        if parsed <= 0:
            return None
        return parsed

    def _get_closeout_iterations(
        self,
        task_config: Optional[TaskConfig],
        max_iterations: Optional[int],
    ) -> int:
        """Get the promotion-only reserve while preserving the total hard cap."""
        if max_iterations is None or int(max_iterations) <= 1:
            return 0
        raw_value = None
        if task_config is not None:
            raw_value = (task_config.constraints or {}).get("closeout_iterations")
        if raw_value in (None, ""):
            raw_value = self._skill.config.get("closeout_iterations", 0)
        try:
            parsed = int(raw_value)
        except (TypeError, ValueError):
            return 0
        if parsed <= 0:
            return 0
        return min(parsed, int(max_iterations) - 1)

    @staticmethod
    def _is_search_closeout_iteration(
        *,
        iteration: int,
        max_iterations: Optional[int],
        closeout_iterations: int,
    ) -> bool:
        if max_iterations is None or closeout_iterations <= 0:
            return False
        reserved = min(max(0, int(closeout_iterations)), max(0, int(max_iterations) - 1))
        return reserved > 0 and int(iteration) > int(max_iterations) - reserved

    @staticmethod
    def _effective_workflow_iteration_limit(task: Task, max_iterations: Optional[int]) -> Optional[int]:
        if max_iterations is None:
            return None
        return max_iterations

    @staticmethod
    def _can_start_new_architecture(*, iteration: int, max_iterations: Optional[int]) -> bool:
        return max_iterations is None or int(iteration) <= int(max_iterations)

    def _make_navigation_decision(
        self,
        eval_result: Dict[str, Any],
        task: Task,
        current_iteration: int,
        max_iterations: Optional[int],
    ) -> WorkflowDecision:
        """
        Navigator makes decision based on Evaluator's suggestion.

        Parameters
        ----------
        eval_result : Dict[str, Any]
            Evaluation result from Evaluator.
        task : Task
            Current task.
        current_iteration : int
            Current iteration number.
        max_iterations : int
            Maximum allowed iterations.

        Returns
        -------
        WorkflowDecision
            Navigator's decision on what to do next.
        """
        transition = WorkflowTransitionPolicy.from_evaluation(
            eval_result,
            current_iteration=current_iteration,
            max_iterations=max_iterations,
            value_guided_output=(eval_result or {}).get("value_guided_output"),
        )
        return WorkflowDecision(transition.next_action)

    def _generate_workflow_summary(
        self,
        task: Task,
        history: List[Dict[str, Any]],
        eval_result: Optional[Dict[str, Any]],
    ) -> str:
        """Generate a compact workflow summary for placeholder and debug flows."""
        planner_count = len([h for h in history if h["agent"] == "planner"])
        experimenter_count = len([h for h in history if h["agent"] == "experimenter"])

        lines = [
            f"Workflow summary for task '{task.name}'",
            "=" * 50,
            "",
            f"Planner calls: {planner_count}",
            f"Experimenter calls: {experimenter_count}",
            "",
            "Navigator log excerpts:",
        ]

        for h in history:
            if h["agent"] == "navigator":
                lines.append(f"  - iter {h['iteration']}: {h.get('description', 'N/A')}")

        lines.extend([
            "",
            "Evaluation summary:",
        ])

        if eval_result:
            metrics = eval_result.get("metrics") or {}
            lines.append(f"  - decision: {eval_result.get('decision', 'N/A')}")
            if metrics:
                lines.append(f"  - NSE: {metrics.get('NSE', 'N/A')}")
                lines.append(f"  - KGE: {metrics.get('KGE', 'N/A')}")
            suggestions = eval_result.get("suggestions") or []
            if suggestions:
                lines.append("  - suggestions:")
                for suggestion in suggestions:
                    lines.append(f"    * {suggestion}")
            if eval_result.get("memory_path"):
                lines.append(f"  - memory path: {eval_result['memory_path']}")
        else:
            lines.append("  - no evaluation result available")

        return "\n".join(lines)
    async def summarize_workflow_results(
        self,
        task: Task,
        assignment: TaskAssignment,
        architecture: Dict[str, Any],
        experiment: Experiment,
        eval_result: Any,
    ) -> str:
        """Summarize a completed workflow run in a compact, readable form."""
        summary_parts = [
            f"Workflow results for task '{task.name}'",
            "=" * 40,
            "",
            "Execution summary:",
            f"- Planner architecture: {architecture.get('architecture', 'N/A')}",
            f"- Experiment id: {experiment.id}",
            f"- Experiment status: {experiment.status.value}",
        ]

        if eval_result and getattr(eval_result, 'metrics', None):
            summary_parts.extend([
                "",
                "Evaluation results:",
                f"- NSE: {eval_result.metrics.get('NSE', 'N/A')}",
                f"- KGE: {eval_result.metrics.get('KGE', 'N/A')}",
                f"- Decision: {eval_result.decision}",
            ])
        else:
            summary_parts.extend([
                "",
                "Evaluation results:",
                "- No evaluator metrics available",
            ])

        return "\n".join(summary_parts)
    def build_partial_results(
        self,
        status: str = "interrupted",
        error: Optional[str] = None,
    ) -> Optional[Tuple[Task, Dict[str, Any]]]:
        """Build best-effort results for interrupted or externally aborted workflows."""
        task = self._latest_task or (self.session.current_task if self.session else None)
        if task is None:
            return None

        history = list(self._latest_workflow_history or [])
        eval_result = self._latest_eval_result or {}

        log_path = None
        llm_log_path = None
        if self._workflow_state is not None and status in {"interrupted", "failed", "completed"}:
            self._workflow_state.finish_active_segment()
        if task.workspace_path:
            if self._workflow_state is not None:
                log_path = self._save_workflow_logs_for_task(task)
            llm_log_path = self._save_llm_logs_for_task(task)
            self._save_workflow_checkpoint(
                task=task,
                phase=self._current_checkpoint_phase,
                iteration=self._latest_iteration,
                max_iterations=self._current_checkpoint_max_iterations,
                architecture=self._current_checkpoint_architecture,
                workflow_history=history,
                eval_result=eval_result if eval_result else None,
                current_path_info=self._current_checkpoint_path_info,
                pending_path_decision_type=self._current_checkpoint_pending_decision,
                status=status,
                incomplete_experiment_id=self._current_checkpoint_incomplete_experiment_id,
            )
            self._write_task_manifest(task)

        summary = self._generate_workflow_summary(task, history, eval_result if eval_result else None)
        results = {
            "status": status,
            "error": error,
            "total_iterations": self._latest_iteration,
            "experiments_count": len(task.experiments),
            "final_metrics": (eval_result or {}).get("metrics"),
            "decision": (eval_result or {}).get("decision"),
            "evaluator_recommendation": (
                (eval_result or {}).get("evaluator_recommendation")
                or (eval_result or {}).get("raw_recommendation")
                or (eval_result or {}).get("decision")
            ),
            "transition_reason": (eval_result or {}).get("transition_reason_code") or (eval_result or {}).get("reason_code"),
            "reasoning": (eval_result or {}).get("reasoning"),
            "suggestions": (eval_result or {}).get("suggestions"),
            "memory_path": (eval_result or {}).get("memory_path"),
            "history": history,
            "summary": summary,
            "log_path": str(log_path) if log_path else None,
            "llm_log_path": str(llm_log_path) if llm_log_path else None,
        }
        return task, results
