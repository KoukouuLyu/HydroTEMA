"""
Planner Agent implementation.

Responsible for architecture design and searching optimal model structures
in the hybrid space of mechanistic and data-driven models.

Output: Architecture Design YAML (following the Schema defined in 01-架构设计 Schema.md)
"""

import asyncio
from copy import deepcopy
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from ruamel.yaml import YAML

from hydroautoscientist.artifacts import ArtifactPaths
from hydroautoscientist.domain.architecture_semantics import (
    ARCHITECTURE_FAMILIES as MODEL_TYPES,
    HYBRID_COUPLING_STRATEGIES,
    INTERNAL_COUPLING_STRATEGIES,
    canonical_component_token,
    component_identity,
    normalize_coupling_config,
    physics_formula_token,
    semantic_issue_to_replan_policy,
    validate_coupling_constraints,
)
from hydroautoscientist.agents.base import AgentCapability, AgentResult, BaseAgent
from hydroautoscientist.config.model_registry import get_model_registry, ModelRegistry
from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.data.dataset_capabilities import DatasetCapabilityStore
from hydroautoscientist.experimentation.module_library import ModuleRegistry
from hydroautoscientist.experimentation.module_library import get_module_registry
from hydroautoscientist.experimentation.protocol import experiment_protocol_from_constraints
from hydroautoscientist.model_clients.base import LLMClient
from hydroautoscientist.model_clients.openai_compatible import OpenAICompatibleClient
from hydroautoscientist.memory.experience_memory import (
    ExperienceMemory,
    SUCCESS_LABELS,
    load_deduplicated_experiences,
)
from hydroautoscientist.memory.file_store import interprocess_file_lock
from hydroautoscientist.memory.prompting import summarize_memory_evidence_for_planner
from hydroautoscientist.memory.applicability import effective_historical_memory_mode
from hydroautoscientist.memory.graph_experience import (
    build_graph_experience_context, build_graph_relation_experience, freeze_graph_replan_reference,
)
from hydroautoscientist.memory.graph_case_context import build_graph_case_context, graph_case_prompt
from hydroautoscientist.domain.task import Task
from hydroautoscientist.domain.mechanism_graph import architecture_graph_hash
from hydroautoscientist.experimentation.mechanism_graph.search_space import (
    build_graph_search_space, candidate_architecture, graph_search_enabled,
)
from hydroautoscientist.memory.workflow_store import GlobalMemoryStore
from hydroautoscientist.search.memory_policy import (
    annotate_search_space_with_memory_policy,
    candidate_bounded_memory_prior,
    candidate_memory_status,
    candidate_requires_memory_override,
    normalize_historical_memory_mode,
)
from hydroautoscientist.search.policy import build_default_candidate_actions, filter_candidate_actions_for_search_space
from hydroautoscientist.skills.loader import get_skill_loader


TIME_SCALES = ["hourly", "daily", "monthly", "yearly"]
DEFAULT_PLANNER_MAX_RETRIES = 3
MAX_PLANNER_MAX_RETRIES = 10

class ArchitectureDesign:
    """
    Architecture design output from Planner Agent.

    Follows the Schema defined in 01-架构设计 Schema.md
    """

    def __init__(self):
        self.experiment_name: str = ""
        self.experiment_description: str = ""
        self.time_scale: str = "daily"
        self.primary_goal: str = ""
        self.architecture_type: str = "pure_data_driven"
        self.conceptual_model: Optional[Dict[str, Any]] = None
        self.physics_module: Optional[Dict[str, Any]] = None
        self.data_driven_model: Optional[Dict[str, Any]] = None
        self.coupling: Optional[Dict[str, Any]] = None
        self.module_plan: Optional[Dict[str, Any]] = None
        self.requires_custom_model: bool = False  # True for physics_guided models
        self.design_rationale: str = ""
        self.architecture_hypotheses: List[Dict[str, Any]] = []
        self.canonical_graph_hash: str = ""
        self.canonical_graph_ir: Optional[Dict[str, Any]] = None
        self.hydrograph_execution: Optional[Dict[str, Any]] = None
        self.model_name: str = ""

    def _graph_fields(self) -> Dict[str, Any]:
        payload = {
            "canonical_graph_hash": self.canonical_graph_hash,
            "canonical_graph_ir": self.canonical_graph_ir,
            "hydrograph_execution": self.hydrograph_execution,
        }
        graph_hash = architecture_graph_hash(payload)
        if not graph_hash:
            return {}
        payload["canonical_graph_hash"] = graph_hash
        if self.model_name:
            payload["model_name"] = self.model_name
        return {key: deepcopy(value) for key, value in payload.items() if value is not None}

    def to_yaml(self) -> str:
        """Convert architecture design to YAML string."""
        yaml = YAML()
        yaml.preserve_quotes = True
        yaml.indent(mapping=2, sequence=4, offset=2)

        design = {
            "experiment": {
                "name": self.experiment_name,
                "description": self.experiment_description,
            },
            "time_scale": {
                "scale": self.time_scale,
                "resample": None,
            },
            "objective": {
                "primary_goal": self.primary_goal,
            },
            "architecture": {
                "type": self.architecture_type,
            },
        }

        # Add conceptual model if enabled
        if self.conceptual_model and self.conceptual_model.get("enabled"):
            design["architecture"]["conceptual_model"] = self.conceptual_model
        else:
            design["architecture"]["conceptual_model"] = {"enabled": False}

        if self.physics_module and self.physics_module.get("enabled"):
            design["architecture"]["physics_module"] = self.physics_module

        # Add data driven model
        if self.data_driven_model:
            design["architecture"]["data_driven_model"] = self.data_driven_model

        # Add coupling for hybrid or physics_guided
        if self.architecture_type in ["hybrid", "physics_guided"] and self.coupling:
            design["architecture"]["coupling"] = self.coupling
        else:
            design["architecture"]["coupling"] = None

        # Add requires_custom_model flag
        design["requires_custom_model"] = self.requires_custom_model
        if self.module_plan:
            design["module_plan"] = self.module_plan
        design["architecture"].update(self._graph_fields())

        from io import StringIO
        stream = StringIO()
        yaml.dump(design, stream)
        return stream.getvalue()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "experiment_name": self.experiment_name,
            "experiment_description": self.experiment_description,
            "time_scale": self.time_scale,
            "primary_goal": self.primary_goal,
            "architecture_type": self.architecture_type,
            "conceptual_model": self.conceptual_model,
            "physics_module": self.physics_module,
            "data_driven_model": self.data_driven_model,
            "coupling": self.coupling,
            "module_plan": self.module_plan,
            "requires_custom_model": self.requires_custom_model,
            "design_rationale": self.design_rationale,
            **self._graph_fields(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ArchitectureDesign":
        """Create from dictionary."""
        design = cls()
        design.experiment_name = data.get("experiment_name", "")
        design.experiment_description = data.get("experiment_description", "")
        design.time_scale = data.get("time_scale", "daily")
        design.primary_goal = data.get("primary_goal", "")
        design.architecture_type = data.get("architecture_type", "pure_data_driven")
        design.conceptual_model = data.get("conceptual_model")
        design.physics_module = data.get("physics_module")
        design.data_driven_model = data.get("data_driven_model")
        design.coupling = data.get("coupling")
        design.module_plan = data.get("module_plan")
        design.requires_custom_model = data.get("requires_custom_model", False)
        design.design_rationale = data.get("design_rationale", "")
        design.architecture_hypotheses = list(data.get("architecture_hypotheses") or [])
        body = data.get("architecture") if isinstance(data.get("architecture"), dict) else data
        design.canonical_graph_hash = architecture_graph_hash(data)
        design.canonical_graph_ir = deepcopy(body.get("canonical_graph_ir") or data.get("canonical_graph_ir"))
        design.hydrograph_execution = deepcopy(body.get("hydrograph_execution") or data.get("hydrograph_execution"))
        design.model_name = str(body.get("model_name") or data.get("model_name") or "")
        return design


class PlannerAgent(BaseAgent):
    """
    Planner Agent for architecture design.

    Responsibilities:
    - Analyze task requirements from Navigator
    - Design model architecture (pure data-driven / pure conceptual / hybrid)
    - Select coupling strategy for hybrid models
    - Output architecture design YAML following the Schema

    The output YAML will be parsed by Experimenter Agent to generate
    neuralhydrology config.yml
    """

    name = "planner"
    description = "Architecture search and design agent"
    capabilities = [
        AgentCapability.ARCHITECTURE_SEARCH,
        AgentCapability.CONFIG_GENERATION,
    ]

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        model_registry: Optional[ModelRegistry] = None,
        memory_store: Optional[GlobalMemoryStore] = None,
    ):
        """
        Initialize Planner Agent.

        Parameters
        ----------
        llm_client : Optional[LLMClient]
            LLM client for architecture design. Defaults to OpenAICompatibleClient.
        model_registry : Optional[ModelRegistry]
            Model registry for available models. Defaults to global registry.
        """
        self._llm_client = llm_client
        self._llm_initialized = llm_client is not None
        self._model_registry = model_registry
        self._module_registry: ModuleRegistry = get_module_registry()
        self._memory_store = memory_store or GlobalMemoryStore(get_settings().workspace_path / "memory")
        self._dataset_capability_store = DatasetCapabilityStore()
        self._last_design_trace: List[Dict[str, Any]] = []

        # Load skill configuration
        self._skill = get_skill_loader().load_skill("planner")

    @property
    def llm_client(self) -> LLMClient:
        """Get LLM client, initializing if needed."""
        if self._llm_client is None:
            settings = get_settings()
            self._llm_client = OpenAICompatibleClient(
                provider=settings.get_llm_provider_for_agent("planner"),
                model=settings.get_llm_model_for_agent("planner"),
                timeout=settings.get_llm_timeout_for_agent("planner"),
            )
        return self._llm_client

    @property
    def model_registry(self) -> ModelRegistry:
        """Get model registry, initializing if needed."""
        if self._model_registry is None:
            self._model_registry = get_model_registry()
        return self._model_registry

    @property
    def system_prompt(self) -> str:
        """Get system prompt from skill configuration."""
        return self._skill.system_prompt

    def get_available_models_info(self) -> Dict[str, List[str]]:
        """Get information about available models."""
        return self.model_registry.get_summary()

    def _resolve_max_retries(self, task: Task, explicit_max_retries: Optional[int]) -> int:
        if explicit_max_retries is not None:
            return self._coerce_retry_count(explicit_max_retries)

        constraints = task.config.constraints if isinstance(task.config.constraints, dict) else {}
        candidates = [
            constraints.get("planner_max_retries"),
            (constraints.get("planner") or {}).get("max_retries") if isinstance(constraints.get("planner"), dict) else None,
        ]
        try:
            settings = get_settings()
            candidates.extend(
                [
                    settings.get_project_config("agents", "planner", "max_retries", default=None),
                    settings.get_project_config("planner", "max_retries", default=None),
                ]
            )
        except Exception:
            pass

        for value in candidates:
            if value is None or value == "":
                continue
            return self._coerce_retry_count(value)
        return DEFAULT_PLANNER_MAX_RETRIES

    def _coerce_retry_count(self, value: Any) -> int:
        try:
            count = int(value)
        except (TypeError, ValueError):
            return DEFAULT_PLANNER_MAX_RETRIES
        return max(1, min(MAX_PLANNER_MAX_RETRIES, count))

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
                configured = get_settings().get_project_config(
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

    async def design_architecture(
        self,
        task: Task,
        max_retries: Optional[int] = None,
    ) -> ArchitectureDesign:
        """Design an architecture, optionally freezing a paired common start."""

        cache_path = self._shared_common_start_cache_path(task)
        self._record_common_start_event(task, "design_entered", cache_path)
        if cache_path is None:
            return await self._design_architecture_uncached(task, max_retries=max_retries)

        resolved_retries = self._resolve_max_retries(task, max_retries)
        try:
            llm_timeout = get_settings().get_llm_timeout_for_agent("planner")
        except Exception:
            llm_timeout = 60.0
        lock_timeout = max(120.0, float(llm_timeout) * resolved_retries + 30.0)
        lock = interprocess_file_lock(cache_path, timeout_seconds=lock_timeout)
        self._record_common_start_event(task, "waiting_for_lock", cache_path)
        await asyncio.to_thread(lock.__enter__)
        self._record_common_start_event(task, "lock_acquired", cache_path)
        try:
            cached = self._read_shared_common_start(cache_path, task)
            if cached is not None:
                self._record_common_start_event(task, "reused", cache_path)
                self._last_design_trace = [
                    {
                        "source": "shared_common_start_cache",
                        "action": "reused",
                        "cache_path": str(cache_path),
                    }
                ]
                return cached

            design = await self._design_architecture_uncached(
                task,
                max_retries=resolved_retries,
            )
            self._write_shared_common_start(cache_path, task, design)
            self._record_common_start_event(task, "published", cache_path)
            self._last_design_trace = [
                *self._last_design_trace,
                {
                    "source": "shared_common_start_cache",
                    "action": "published",
                    "cache_path": str(cache_path),
                },
            ]
            return design
        finally:
            await asyncio.to_thread(lock.__exit__, None, None, None)

    def _shared_common_start_cache_path(self, task: Task) -> Optional[Path]:
        protocol = experiment_protocol_from_constraints(task.config.constraints)
        if (
            not protocol.enabled
            or protocol.common_start_strategy != "shared_frozen_planner_design"
            or not protocol.common_start_id
            or not protocol.common_start_signature
        ):
            return None
        constraints = (
            task.config.constraints if isinstance(task.config.constraints, dict) else {}
        )
        # Navigator prepares a root-layer frontier in planner_replan_context
        # before the first Planner call. That context is still part of the
        # initial design, so the durable boundary is whether training has
        # already produced an experiment rather than whether context exists.
        if task.experiments:
            return None
        try:
            current_iteration = int(constraints.get("current_iteration") or 0)
        except (TypeError, ValueError):
            current_iteration = 0
        if current_iteration > 1:
            return None

        workspace_root: Optional[Path] = None
        if task.workspace_path:
            task_path = Path(task.workspace_path).resolve()
            for candidate in (task_path, *task_path.parents):
                if candidate.name == "tasks":
                    workspace_root = candidate.parent
                    break
        if workspace_root is None:
            workspace_root = Path(get_settings().workspace_path).resolve()
        cache_key = hashlib.sha256(
            json.dumps(
                {
                    "common_start_id": protocol.common_start_id,
                    "common_start_signature": protocol.common_start_signature,
                },
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return workspace_root / "protocol_common_starts" / f"{cache_key}.json"

    def _read_shared_common_start(
        self,
        path: Path,
        task: Task,
    ) -> Optional[ArchitectureDesign]:
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError):
            return None
        protocol = experiment_protocol_from_constraints(task.config.constraints)
        if (
            payload.get("common_start_id") != protocol.common_start_id
            or payload.get("common_start_signature") != protocol.common_start_signature
            or not isinstance(payload.get("design"), dict)
        ):
            return None
        return ArchitectureDesign.from_dict(payload["design"])

    def _write_shared_common_start(
        self,
        path: Path,
        task: Task,
        design: ArchitectureDesign,
    ) -> None:
        protocol = experiment_protocol_from_constraints(task.config.constraints)
        payload = {
            "schema_version": 1,
            "common_start_id": protocol.common_start_id,
            "common_start_signature": protocol.common_start_signature,
            "created_at": datetime.now().isoformat(),
            "producer_task_id": task.id,
            "producer_task_name": task.name,
            "design": {
                **design.to_dict(),
                "architecture_hypotheses": design.architecture_hypotheses,
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)

    def _record_common_start_event(
        self,
        task: Task,
        event: str,
        cache_path: Optional[Path],
    ) -> None:
        """Persist a lightweight trace for paired common-start preflight audits."""

        if task.workspace_path is None:
            return
        try:
            protocol = experiment_protocol_from_constraints(task.config.constraints)
            constraints = (
                task.config.constraints
                if isinstance(task.config.constraints, dict)
                else {}
            )
            trace_path = (
                Path(task.workspace_path)
                / "debug"
                / "latest"
                / "planner_common_start.json"
            )
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            payload: Dict[str, Any] = {"schema_version": 1, "events": []}
            if trace_path.exists():
                loaded = json.loads(trace_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    payload = loaded
            events = payload.get("events")
            if not isinstance(events, list):
                events = []
            events.append(
                {
                    "recorded_at": datetime.now().isoformat(),
                    "pid": os.getpid(),
                    "event": event,
                    "cache_eligible": cache_path is not None,
                    "cache_path": str(cache_path) if cache_path is not None else None,
                    "protocol_enabled": protocol.enabled,
                    "common_start_strategy": protocol.common_start_strategy,
                    "common_start_id": protocol.common_start_id,
                    "common_start_signature": protocol.common_start_signature,
                    "task_experiment_count": len(task.experiments),
                    "current_iteration_constraint": constraints.get("current_iteration"),
                    "has_replan_context": bool(constraints.get("planner_replan_context")),
                    "replan_context_keys": sorted(
                        (constraints.get("planner_replan_context") or {}).keys()
                    )
                    if isinstance(constraints.get("planner_replan_context"), dict)
                    else [],
                }
            )
            payload["events"] = events[-50:]
            temp_path = trace_path.with_name(
                f"{trace_path.name}.{os.getpid()}.tmp"
            )
            temp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(temp_path, trace_path)
        except Exception:
            return

    async def _design_architecture_uncached(
        self,
        task: Task,
        max_retries: Optional[int] = None,
    ) -> ArchitectureDesign:
        """
        Design model architecture based on task requirements.

        Parameters
        ----------
        task : Task
            The task with scientific objectives and data configuration.
        max_retries : int
            Maximum number of LLM retry attempts. Defaults to 3.

        Returns
        -------
        ArchitectureDesign
            The designed architecture following the Schema.

        Raises
        ------
        RuntimeError
            If LLM fails to produce valid architecture after max_retries attempts.
        """
        if graph_search_enabled(task.config.constraints):
            return await self._design_graph_architecture(task, max_retries=max_retries)
        max_retries = self._resolve_max_retries(task, max_retries)
        config = task.config
        last_error = None
        current_prompt: Optional[str] = None
        attempt_trace: List[Dict[str, Any]] = []
        strict_architecture_search_space = self._task_has_explicit_architecture_search_space(task)
        dataset_summary = self._get_dataset_capability_summary(task)
        architecture_search_space = self._get_architecture_search_space(task, dataset_summary=dataset_summary)
        self._annotate_replan_context_target_feasibility(task, architecture_search_space)
        dynamic_inputs = list(dataset_summary.get("dynamic_inputs") or [])
        static_attributes = list(dataset_summary.get("static_attributes") or [])
        available_data_driven_backbones = sorted(
            {
                str(candidate.get("data_driven_backbone") or "").strip().lower()
                for candidate in architecture_search_space.get("available_candidates", [])
                if candidate.get("data_driven_backbone")
            }
        ) or self._module_registry.collect_data_compatible_values(
            "data_driven_model_type",
            module_type="data_driven",
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )
        available_data_driven_backbones = [
            model_name
            for model_name in available_data_driven_backbones
            if not self.model_registry.model_runtime_issues(model_name)
        ]
        available_conceptual_modules = sorted(
            {
                str(candidate.get("conceptual_module") or "").strip().lower()
                for candidate in architecture_search_space.get("available_candidates", [])
                if candidate.get("conceptual_module")
            }
        ) or self._module_registry.collect_data_compatible_values(
            "conceptual_model_type",
            module_type="conceptual",
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )
        available_coupling_strategies = sorted(
            {
                str(candidate.get("coupling_strategy") or "").strip().lower()
                for candidate in architecture_search_space.get("available_candidates", [])
                if candidate.get("coupling_strategy")
            }
        ) or self._module_registry.collect_data_compatible_values(
            "coupling_strategy",
            module_type="coupling_template",
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )

        # Use skill's task prompt template
        try:
            prompt = self._skill.get_prompt(
                "design_architecture",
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
                available_data_driven_backbones=", ".join(available_data_driven_backbones) or "none",
                available_conceptual_modules=", ".join(available_conceptual_modules) or "none",
                available_coupling_strategies=", ".join(available_coupling_strategies) or "none",
                explored_architectures=self._build_explored_architectures_text(task) or "none",
            )
            prompt = self._augment_prompt_with_context(task, prompt)
        except Exception:
            # Fallback to simple prompt if template fails
            prompt = (
                f"Design architecture for task_type={config.task_type}. Notes: {config.research_notes or 'none'}.\n"
                "Return compact JSON with explicit fields for architecture_family, data_driven_backbone, "
                "conceptual_module, physics_module, coupling_strategy, coupling.level, coupling.object, "
                "coupling.constraint_type, generation_mode, selected_module_ids, selection_rationale, and novel_components."
            )
            prompt = self._augment_prompt_with_context(task, prompt)
        current_prompt = prompt

        last_invalid_design: Optional[ArchitectureDesign] = None
        last_semantic_issues: List[str] = []
        rejected_candidate_ids: List[str] = []

        # Retry loop for LLM calls
        for attempt in range(1, max_retries + 1):
            try:
                # Call LLM for architecture design
                protocol = experiment_protocol_from_constraints(config.constraints)
                planner_temperature = (
                    protocol.planner_temperature
                    if protocol.enabled and protocol.planner_temperature is not None
                    else 0.3
                )
                response = await self.llm_client.chat(
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": current_prompt},
                    ],
                    temperature=planner_temperature,
                )

                # Parse LLM response
                design = self._parse_llm_response(response, config)
                if self._design_candidate_id(design):
                    design = self._bind_design_to_search_candidate(design, architecture_search_space)
                preservation_issues = self._collect_retry_preservation_issues(
                    design,
                    last_invalid_design,
                    last_semantic_issues,
                    architecture_search_space,
                )
                if preservation_issues:
                    # Refresh the reference and CLEAR the issue set so the next
                    # retry's preserve-set is empty instead of re-freezing a
                    # stale older failure. Without this, a frozen preserve-set
                    # (e.g. conceptual_module=shm from a blocked-duplicate
                    # rejection that the LLM has already correctly abandoned)
                    # persists across all remaining retries and can never be
                    # satisfied, exhausting max_retries and failing the task.
                    last_invalid_design = design
                    last_semantic_issues = []
                    raise ValueError(
                        "Invalid architecture replan: " + "; ".join(preservation_issues)
                    )
                semantic_issues = self._collect_design_semantic_issues(design)
                if semantic_issues:
                    last_invalid_design = design
                    last_semantic_issues = list(semantic_issues)
                    raise ValueError(
                        "Invalid architecture semantics: " + "; ".join(semantic_issues)
                    )

                # Check if models need custom implementation
                design = self._check_custom_model_requirement(design)
                design = self._apply_redesign_guardrails(design, task)
                if strict_architecture_search_space:
                    design = self._project_design_to_search_candidate(design, architecture_search_space)
                design = self._attach_module_plan(design, task=task)
                design = self._bind_design_to_search_candidate(design, architecture_search_space)
                self._bind_hypotheses_to_search_candidates(
                    design,
                    architecture_search_space,
                    project_out_of_space=strict_architecture_search_space,
                )
                semantic_issues = self._collect_design_semantic_issues(design)
                if strict_architecture_search_space:
                    semantic_issues.extend(
                        self._collect_search_space_issues(design, architecture_search_space)
                    )
                    semantic_issues.extend(
                        self._collect_hypothesis_search_space_issues(design, architecture_search_space)
                    )
                semantic_issues.extend(
                    self._collect_blocked_candidate_issues(design, task)
                )
                semantic_issues.extend(
                    self._collect_redesign_target_issues(design, task, architecture_search_space)
                )
                if semantic_issues:
                    last_invalid_design = design
                    last_semantic_issues = list(semantic_issues)
                    raise ValueError(
                        "Invalid architecture semantics after guardrails: " + "; ".join(semantic_issues)
                    )

                # Success - return the design
                self._last_design_trace = attempt_trace
                return design

            except Exception as e:
                last_error = e
                for candidate_id in self._rejected_candidate_ids_from_context(
                    previous_response=response if "response" in locals() else "",
                    error_message=str(e),
                    invalid_design=last_invalid_design,
                ):
                    if candidate_id not in rejected_candidate_ids:
                        rejected_candidate_ids.append(candidate_id)
                attempt_trace.append(
                    {
                        "attempt": attempt,
                        "error": str(e),
                        "response_excerpt": (response[:800] if "response" in locals() and response else ""),
                    }
                )
                if attempt < max_retries:
                    architecture_search_space = self._retry_search_space_without_rejected_candidates(
                        architecture_search_space,
                        rejected_candidate_ids,
                    )
                    current_prompt = self._build_retry_prompt(
                        base_prompt=prompt,
                        previous_response=response if "response" in locals() else "",
                        error_message=str(e),
                        search_space=architecture_search_space,
                        memory_packet=(
                            task.config.constraints.get("memory_evidence_packet")
                            if isinstance(task.config.constraints, dict)
                            and isinstance(task.config.constraints.get("memory_evidence_packet"), dict)
                            else {}
                        ),
                        rejected_candidate_ids=rejected_candidate_ids,
                    )
                # Log the failure (could be JSON parse error, API error, etc.)
                # On the last attempt, raise the error
                if attempt == max_retries:
                    self._last_design_trace = attempt_trace
                    raise RuntimeError(
                        f"Failed to design architecture after {max_retries} LLM attempts. "
                        f"Last error: {str(last_error)}"
                    )
                # Otherwise, continue to retry

        # This should never be reached (either return or raise above)
        raise RuntimeError("Unexpected state in design_architecture")

    def _build_retry_prompt(
        self,
        base_prompt: str,
        previous_response: str,
        error_message: str,
        search_space: Optional[Dict[str, Any]] = None,
        memory_packet: Optional[Dict[str, Any]] = None,
        rejected_candidate_ids: Optional[List[str]] = None,
    ) -> str:
        # TEMPORARY_LLM_GUARDRAIL: preserve semantic choices during retry by
        # prompt instruction until architecture repair is handled by a
        # structured validator/repair policy.
        retry_candidate_lines = self._retry_candidate_constraint_lines(
            search_space=search_space or {},
            memory_packet=memory_packet or {},
            rejected_candidate_ids=rejected_candidate_ids or [],
        )
        # Surface the invisible preservation constraint: when the previous
        # attempt was rejected for changing a field that had to be preserved,
        # tell the LLM which exact field=value to keep. Without this the LLM
        # only sees a generic "Invalid architecture replan" error and has no
        # way to satisfy the (server-side) preserve clause.
        preservation_hint = ""
        if str(error_message or "").startswith("Invalid architecture replan:"):
            preservation_hint = (
                "- The previous attempt was rejected for changing a field that had to be preserved. "
                "The exact fields you must keep unchanged are listed in the error above "
                "(retry must preserve field=value). Keep those exact values and only change "
                "the fields the semantic error names.\n"
            )
        return (
            base_prompt.rstrip()
            + "\n\n## Previous Attempt Failed\n"
            + f"- Error: {error_message}\n"
            + preservation_hint
            + "- Do not reuse the same invalid architecture.\n"
            + ("\n".join(retry_candidate_lines) + "\n" if retry_candidate_lines else "")
            + "- Regenerate a fully valid JSON design that fixes the issue without changing unrelated stable architecture facts.\n"
            + "- If the error mentions architecture_search_space or candidate_id, choose one available candidate_id from the Architecture Search Space for the top-level design and every architecture_hypothesis; do not invent candidate_id values.\n"
            + "- If the previous design violated a coupling strategy / level / object semantic rule, "
            + "choose a self-consistent combination from the valid coupling strategies below.\n"
            + "- coupling_strategy, coupling_level, and coupling_object form a logical tuple: "
            + "valid combinations are:\n"
            + "  * residual_correction → level=prediction, object=prediction_residual\n"
            + "  * parallel_fusion → level=prediction, object=prediction\n"
            + "  * serial_cascade → level=state, object=conceptual_state\n"
            + "  * differentiable_embedding → level=structure, object=differentiable_conceptual_module\n"
            + "  * dynamic_parameterization → level=parameter, object=conceptual_parameters\n"
            + "  * physics_constraint_loss → level=constraint, object=water_balance, baseflow_separation, momentum_conservation, peak_flow_weighted (or pde_residual)\n"
            + "- The coupling_strategy field MUST be exactly one of: `residual_correction`, `parallel_fusion`, "
            + "`serial_cascade`, `differentiable_embedding`, `dynamic_parameterization`, `physics_constraint_loss`.\n"
            + "- Do NOT invent new coupling strategy names (e.g. 'state_regularization' is not valid).\n"
            + "- If using `hybrid`, provide an explicit conceptual model with a concrete model_type.\n"
            + "- If using `serial_cascade`, ensure the conceptual model exists and produces conceptual states/outputs.\n"
            + "- If using a hybrid coupling (`residual_correction`, `parallel_fusion`, `serial_cascade`, `differentiable_embedding`, `dynamic_parameterization`), keep data-driven + conceptual branches and do not define a physics module.\n"
            + "- SHM is a project-owned differentiable branch and may use any hybrid coupling exposed by the task search space.\n"
            + "- `dynamic_parameterization` is project-owned: pair any reusable data-driven branch with a conceptual branch that declares the local dynamic-parameter protocol.\n"
            + "- If using `physics_guided` + `physics_constraint_loss`, provide an explicit physics module and do not define a conceptual module.\n"
            + "- For PDE/ODE residual constraints, use `physics_constraint_loss` with `coupling.constraint_type=pde_residual`, and provide a concrete physics module such as `water_balance_residual`; do not use `pde_residual` as the physics module name.\n"
            + "- Use only supported executable coupling strategies from the task search space: `residual_correction`, `parallel_fusion`, `serial_cascade`, `differentiable_embedding`, `dynamic_parameterization`, or `physics_constraint_loss`.\n\n"
            + "Previous invalid response:\n"
            + self._trim_prompt_block(previous_response, max_lines=80, max_chars=4000)
        )

    def _retry_candidate_constraint_lines(
        self,
        *,
        search_space: Dict[str, Any],
        memory_packet: Dict[str, Any],
        rejected_candidate_ids: List[str],
    ) -> List[str]:
        lines: List[str] = []
        rejected = list(dict.fromkeys(str(item).strip() for item in rejected_candidate_ids if str(item).strip()))
        if rejected:
            lines.append("- Do not choose these rejected candidate_id values in this retry unless you provide memory_override_reason:")
            for candidate_id in rejected[:8]:
                lines.append(f"  * `{candidate_id}`")

        examples = self._memory_safe_candidate_examples(
            search_space=search_space,
            memory_packet=memory_packet,
            rejected_candidate_ids=rejected,
            limit=8,
        )
        if examples:
            lines.append("- Memory-safe candidate_id examples to consider before retrying any blocked/downweighted path:")
            for item in examples:
                reason = self._compact_prompt_text(item.get("reason") or "-", max_chars=120)
                lines.append(
                    f"  * `{item.get('candidate_id')}` source={item.get('source') or '-'} "
                    f"memory={item.get('memory_status') or 'neutral'} reason={reason}"
                )
        if rejected or examples:
            lines.append(
                "- If you still select a blocked/downweighted candidate, include memory_override_reason with a concrete data or module-applicability change."
            )
        return lines

    def _retry_search_space_without_rejected_candidates(
        self,
        search_space: Dict[str, Any],
        rejected_candidate_ids: List[str],
    ) -> Dict[str, Any]:
        """Return a retry-local search space that cannot select rejected candidates."""
        rejected = {
            self._canonical_candidate_id(item)
            for item in list(rejected_candidate_ids or [])
            if self._canonical_candidate_id(item)
        }
        if not rejected:
            return search_space
        filtered = dict(search_space or {})
        retry_excluded = set(rejected)
        retry_excluded.update(
            self._retry_memory_override_candidate_ids(
                search_space=search_space or {},
                rejected_candidate_ids=rejected,
            )
        )
        available: List[Dict[str, Any]] = []
        excluded = list(filtered.get("excluded_candidates") or [])
        for candidate in list(filtered.get("available_candidates") or []):
            if not isinstance(candidate, dict):
                continue
            candidate_id = str(candidate.get("candidate_id") or "").strip()
            canonical = self._canonical_candidate_id(candidate_id)
            if canonical in retry_excluded:
                rejected_candidate = dict(candidate)
                rejected_candidate["exclusion_reason"] = (
                    "planner_retry_rejected_candidate"
                    if canonical in rejected
                    else "planner_retry_memory_override_candidate"
                )
                excluded.append(rejected_candidate)
                continue
            available.append(candidate)
        filtered["available_candidates"] = available
        filtered["excluded_candidates"] = excluded
        guidance = filtered.get("candidate_memory_guidance")
        if isinstance(guidance, dict):
            filtered_guidance: Dict[str, List[Dict[str, Any]]] = {}
            for status, items in guidance.items():
                filtered_guidance[status] = [
                    item
                    for item in list(items or [])
                    if not (
                        isinstance(item, dict)
                        and self._canonical_candidate_id(str(item.get("candidate_id") or "")) in retry_excluded
                    )
                ]
            filtered["candidate_memory_guidance"] = filtered_guidance
        return filtered

    def _retry_memory_override_candidate_ids(
        self,
        *,
        search_space: Dict[str, Any],
        rejected_candidate_ids: set[str],
    ) -> List[str]:
        guidance = search_space.get("candidate_memory_guidance")
        if not isinstance(guidance, dict):
            guidance = {}
        guided_memory_ids: set[str] = set()
        rejected_memory_ids: set[str] = set()
        for status in ("blocked", "downweighted"):
            for item in list(guidance.get(status) or []):
                if not isinstance(item, dict):
                    continue
                canonical = self._canonical_candidate_id(str(item.get("candidate_id") or ""))
                if not canonical:
                    continue
                guided_memory_ids.add(canonical)
                if canonical in rejected_candidate_ids:
                    rejected_memory_ids.add(canonical)

        candidate_override_ids: set[str] = set()
        rejected_requires_override = False
        for candidate in list((search_space or {}).get("available_candidates") or []):
            if not isinstance(candidate, dict):
                continue
            canonical = self._canonical_candidate_id(str(candidate.get("candidate_id") or ""))
            if not canonical:
                continue
            status = candidate_memory_status(candidate)
            requires_override = candidate_requires_memory_override(candidate) or status in {"blocked", "downweighted"}
            if requires_override:
                candidate_override_ids.add(canonical)
                if canonical in rejected_candidate_ids:
                    rejected_requires_override = True

        if not rejected_memory_ids and not rejected_requires_override:
            return []
        return sorted(guided_memory_ids.union(candidate_override_ids))

    def _memory_safe_candidate_examples(
        self,
        *,
        search_space: Dict[str, Any],
        memory_packet: Dict[str, Any],
        rejected_candidate_ids: List[str],
        limit: int = 8,
    ) -> List[Dict[str, str]]:
        rejected = {self._canonical_candidate_id(item) for item in rejected_candidate_ids}
        candidates_by_id = {
            self._canonical_candidate_id(str(candidate.get("candidate_id") or "")): candidate
            for candidate in list((search_space or {}).get("available_candidates") or [])
            if isinstance(candidate, dict)
            and candidate.get("candidate_id")
            and self._search_candidate_is_semantically_valid(candidate)
        }
        examples: List[Dict[str, str]] = []

        def add(candidate: Optional[Dict[str, Any]], source: str, reason: str = "") -> None:
            if not isinstance(candidate, dict):
                return
            candidate_id = str(candidate.get("candidate_id") or "").strip()
            canonical = self._canonical_candidate_id(candidate_id)
            if not candidate_id or canonical in rejected:
                return
            guidance = candidate.get("memory_guidance") if isinstance(candidate.get("memory_guidance"), dict) else {}
            status = str(guidance.get("memory_status") or candidate.get("memory_status") or "neutral")
            requires_override = bool(
                guidance.get("requires_memory_override")
                if guidance
                else candidate.get("requires_memory_override")
            )
            if requires_override or status in {"blocked", "downweighted"}:
                return
            if any(self._canonical_candidate_id(item.get("candidate_id") or "") == canonical for item in examples):
                return
            examples.append(
                {
                    "candidate_id": candidate_id,
                    "source": source,
                    "memory_status": status,
                    "reason": reason or str(guidance.get("selection_guidance") or ""),
                }
            )

        meta_prior = memory_packet.get("meta_prior") if isinstance(memory_packet.get("meta_prior"), dict) else {}
        for prior in list(meta_prior.get("architecture_prior") or [])[:6]:
            if not isinstance(prior, dict):
                continue
            signature = self._signature_from_prior_architecture(prior.get("architecture") or {})
            candidate = self._find_search_candidate_by_signature(signature, search_space)
            add(candidate, source="meta_prior", reason=f"prior_score={prior.get('prior_score', '-')}")
            if len(examples) >= limit:
                return examples

        guidance = search_space.get("candidate_memory_guidance") if isinstance(search_space.get("candidate_memory_guidance"), dict) else {}
        for status in ("recommended", "novel_applicable", "neutral"):
            for item in list(guidance.get(status) or []):
                if not isinstance(item, dict):
                    continue
                canonical = self._canonical_candidate_id(str(item.get("candidate_id") or ""))
                add(candidates_by_id.get(canonical), source=status, reason=str(item.get("selection_guidance") or ""))
                if len(examples) >= limit:
                    return examples

        for candidate in list((search_space or {}).get("available_candidates") or []):
            add(candidate, source="available_candidate")
            if len(examples) >= limit:
                return examples
        return examples

    def _signature_from_prior_architecture(self, architecture: Dict[str, Any]) -> Dict[str, str]:
        physics = architecture.get("physics_module") or architecture.get("physics_module_type") or ""
        if str(physics).strip().lower() in {"none", "{'enabled': false}", "{'enabled':false}"}:
            physics = ""
        coupling_object = component_identity(architecture.get("coupling_object"), "object")
        coupling_constraint = component_identity(
            architecture.get("constraint_type") or architecture.get("coupling_constraint_type"),
            "constraint_type",
        )
        physics_module = component_identity(physics, "module_type")
        return {
            "architecture_family": str(architecture.get("architecture_family") or "").strip().lower(),
            "data_driven_backbone": component_identity(architecture.get("data_driven_backbone"), "model_type"),
            "conceptual_module": component_identity(architecture.get("conceptual_module"), "model_type"),
            "physics_module": physics_module,
            "physics_formula": component_identity(architecture.get("physics_formula")) or physics_formula_token(
                physics_module,
                coupling_object,
                coupling_constraint,
            ),
            "coupling_strategy": component_identity(architecture.get("coupling_strategy"), "strategy"),
            "coupling_level": component_identity(architecture.get("coupling_level"), "level"),
            "coupling_object": coupling_object,
            "coupling_constraint_type": coupling_constraint,
        }

    def _rejected_candidate_ids_from_context(
        self,
        *,
        previous_response: str,
        error_message: str,
        invalid_design: Optional[ArchitectureDesign],
    ) -> List[str]:
        if not self._error_requires_candidate_rejection(error_message):
            return []
        candidates: List[str] = []
        if invalid_design:
            top_level = self._design_candidate_id(invalid_design)
            if top_level:
                candidates.append(top_level)
            for hypothesis in list(invalid_design.architecture_hypotheses or []):
                if not isinstance(hypothesis, dict):
                    continue
                candidate_id = str(hypothesis.get("candidate_id") or "").strip()
                if candidate_id:
                    candidates.append(candidate_id)
        candidates.extend(self._candidate_ids_from_text(previous_response))
        return list(dict.fromkeys(item for item in candidates if item))

    def _error_requires_candidate_rejection(self, error_message: str) -> bool:
        text = str(error_message or "").lower()
        memory_candidate_markers = (
            "downweighted memory candidate",
            "blocked memory candidate",
            "requires_memory_override",
        )
        return any(marker in text for marker in memory_candidate_markers)

    def _candidate_ids_from_text(self, text: str) -> List[str]:
        if not text:
            return []
        found = re.findall(
            r"(?:candidate_id[\"'\s:=]+|`)([a-zA-Z_]+:[a-zA-Z0-9_]+:[a-zA-Z0-9_]+:[a-zA-Z0-9_]+:[a-zA-Z0-9_]+:[a-zA-Z0-9_]+)",
            str(text),
        )
        return list(dict.fromkeys(found))

    def _trim_prompt_block(self, text: str, *, max_lines: int, max_chars: int) -> str:
        value = str(text or "")
        lines = value.splitlines()
        if len(lines) > max_lines:
            value = "\n".join(lines[:max_lines]) + "\n...[truncated]"
        if len(value) > max_chars:
            value = value[:max_chars].rstrip() + "\n...[truncated]"
        return value

    def _compact_prompt_text(self, text: Any, *, max_chars: int = 160) -> str:
        value = " ".join(str(text or "").split())
        if len(value) <= max_chars:
            return value
        return value[: max_chars - 15].rstrip() + "...[truncated]"

    def _get_dataset_capability_summary(self, task: Task) -> Dict[str, Any]:
        refresh = str((task.config.constraints or {}).get("refresh_dataset_summary") or "").strip().lower() in {"1", "true", "yes", "on"}
        return self._dataset_capability_store.get_or_analyze_for_task(task, refresh=refresh)

    def _task_has_explicit_architecture_search_space(self, task: Task) -> bool:
        constraints = task.config.constraints or {}
        search_space = constraints.get("architecture_search_space")
        if isinstance(search_space, dict):
            return not bool(search_space.get("_generated_by_planner"))
        return bool(constraints.get("architecture_search_space_path"))

    def _get_architecture_search_space(
        self,
        task: Task,
        dataset_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        constraints = task.config.constraints or {}
        if isinstance(constraints.get("architecture_search_space"), dict):
            annotated = self._annotate_architecture_search_space_with_memory(
                task,
                constraints["architecture_search_space"],
            )
            return self._filter_search_space_to_planner_layer_frontier(task, annotated)

        path_value = constraints.get("architecture_search_space_path")
        if path_value:
            try:
                path = Path(str(path_value))
                if path.exists():
                    search_space = json.loads(path.read_text(encoding="utf-8"))
                    search_space = self._annotate_architecture_search_space_with_memory(task, search_space)
                    constraints["architecture_search_space"] = search_space
                    return self._filter_search_space_to_planner_layer_frontier(task, search_space)
            except (OSError, json.JSONDecodeError):
                pass

        search_space = self._module_registry.build_architecture_search_space(
            dataset_summary or self._get_dataset_capability_summary(task)
        )
        search_space = dict(search_space)
        search_space["_generated_by_planner"] = True
        search_space = self._annotate_architecture_search_space_with_memory(task, search_space)
        constraints["architecture_search_space"] = search_space
        return self._filter_search_space_to_planner_layer_frontier(task, search_space)

    def _filter_search_space_to_planner_layer_frontier(
        self,
        task: Task,
        search_space: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Expose only Navigator-approved candidates during layered expansion."""
        constraints = task.config.constraints or {}
        candidate_ids = [
            str(candidate_id).strip()
            for candidate_id in list(constraints.get("planner_layer_candidate_ids") or [])
            if str(candidate_id or "").strip()
        ]
        if not candidate_ids:
            return search_space
        allowed_ids = set(candidate_ids)
        available = [
            dict(candidate)
            for candidate in list((search_space or {}).get("available_candidates") or [])
            if isinstance(candidate, dict)
            and str(candidate.get("candidate_id") or "").strip() in allowed_ids
        ]
        filtered = dict(search_space or {})
        filtered["available_candidates"] = available
        filtered["planner_layer_candidate_ids"] = candidate_ids
        filtered["planner_layer_frontier_applied"] = True
        return filtered

    def _annotate_architecture_search_space_with_memory(
        self,
        task: Task,
        search_space: Dict[str, Any],
    ) -> Dict[str, Any]:
        constraints = task.config.constraints or {}
        memory_packet = (
            constraints.get("memory_evidence_packet")
            if isinstance(constraints.get("memory_evidence_packet"), dict)
            else {}
        )
        search_tree = (
            constraints.get("search_tree_snapshot")
            if isinstance(constraints.get("search_tree_snapshot"), dict)
            else {}
        )
        if not search_tree and isinstance(constraints.get("search_tree"), dict):
            search_tree = constraints.get("search_tree") or {}
        if not search_tree:
            search_tree = self._load_search_tree_from_constraint(task, constraints)
        annotated = annotate_search_space_with_memory_policy(
            search_space,
            memory_packet,
            search_tree,
            historical_memory_mode=self._historical_memory_mode(task),
        )
        if isinstance(memory_packet, dict) and annotated.get("candidate_memory_guidance"):
            memory_packet["candidate_memory_guidance"] = annotated["candidate_memory_guidance"]
            memory_packet["historical_memory_mode"] = annotated.get("historical_memory_mode")
            constraints["memory_evidence_packet"] = memory_packet
        self._persist_planner_search_space_debug_artifact(task, annotated)
        return annotated

    def _persist_planner_search_space_debug_artifact(self, task: Task, search_space: Dict[str, Any]) -> None:
        if not getattr(task, "workspace_path", None):
            return
        try:
            artifact_path = ArtifactPaths.for_task(Path(task.workspace_path)).debug_latest_path("planner_architecture_search_space")
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            artifact_path.write_text(json.dumps(search_space, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        except (OSError, TypeError, ValueError):
            return

    def _load_search_tree_from_constraint(self, task: Task, constraints: Dict[str, Any]) -> Dict[str, Any]:
        path_value = constraints.get("latest_search_tree_path")
        if not path_value:
            return {}
        try:
            path = Path(str(path_value))
            if not path.is_absolute():
                path = Path(task.workspace_path) / path
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            return {}
        return loaded if isinstance(loaded, dict) else {}

    def _summarize_dataset_conditions(self, task: Task, dataset_summary: Optional[Dict[str, Any]] = None) -> str:
        if dataset_summary is None:
            dataset_summary = self._get_dataset_capability_summary(task)
        return self._dataset_capability_store.compact_text(dataset_summary)

    def _summarize_data_conditioned_module_candidates(self, task: Task) -> str:
        dataset_summary = self._get_dataset_capability_summary(task)
        space = (task.config.constraints or {}).get("architecture_search_space") or {}
        graph_ids = ({module_id for row in space.get("available_candidates") or []
                      for module_id in row.get("selected_module_ids") or []}
                     if space.get("representation") == "hydrograph" else None)
        return self._module_registry.summarize_data_compatible_modules(
            dynamic_inputs=list(dataset_summary.get("dynamic_inputs") or []),
            static_attributes=list(dataset_summary.get("static_attributes") or []),
            graph_module_ids=graph_ids,
        )

    def _summarize_architecture_search_space(self, task: Task) -> str:
        search_space = self._get_architecture_search_space(task)
        available = [candidate for candidate in list(search_space.get("available_candidates") or []) if isinstance(candidate, dict)]
        excluded = [candidate for candidate in list(search_space.get("excluded_candidates") or []) if isinstance(candidate, dict)]
        supported_families = sorted(
            {
                str(candidate.get("architecture_family") or "").strip()
                for candidate in available
                if str(candidate.get("architecture_family") or "").strip()
            }
        )
        selected_module_ids = sorted(
            {str(module_id) for candidate in available for module_id in candidate.get("selected_module_ids", [])}
        )
        lines = [
            "Architecture search space (hard constraint):",
            f"- available_candidates={len(available)} excluded_candidates={len(excluded)}",
            f"- Supported architecture families: {', '.join(supported_families) or 'none'}",
            "- Propose a scientifically justified module combination; deterministic code binds its canonical signature to an available candidate.",
        ]

        historical_memory_mode = str(
            search_space.get("historical_memory_mode") or "enforced"
        ).strip().lower()
        advisory_memory = historical_memory_mode == "advisory"
        memory_guidance = search_space.get("candidate_memory_guidance") if isinstance(search_space.get("candidate_memory_guidance"), dict) else {}
        if advisory_memory:
            lines.append(
                "- historical_memory_mode=advisory; legacy history is a soft prior only."
            )
        if memory_guidance:
            status_counts = {
                status: len(list(memory_guidance.get(status) or []))
                for status in ("blocked", "downweighted", "recommended", "novel_applicable", "neutral")
            }
            lines.append(
                "- memory_status_counts: "
                + ", ".join(f"{status}={count}" for status, count in status_counts.items() if count)
            )

        dataset_summary = self._get_dataset_capability_summary(task)
        lines.extend([
            "",
            "Available module evidence:",
            self._module_registry.summarize_data_compatible_modules(
                dynamic_inputs=list(dataset_summary.get("dynamic_inputs") or []),
                static_attributes=list(dataset_summary.get("static_attributes") or []),
                allowed_module_ids=selected_module_ids or None,
                graph_module_ids=selected_module_ids if search_space.get("representation") == "hydrograph" else None,
            ),
            "",
            (
                "Historical architecture evidence (advisory):"
                if advisory_memory
                else "Supported architecture recommendations from memory:"
            ),
        ])

        memory_packet = (
            task.config.constraints.get("memory_evidence_packet")
            if isinstance(task.config.constraints, dict)
            and isinstance(task.config.constraints.get("memory_evidence_packet"), dict)
            else {}
        )
        meta_prior = memory_packet.get("meta_prior") if isinstance(memory_packet.get("meta_prior"), dict) else {}
        recommendations = [
            item for item in list(meta_prior.get("architecture_prior") or [])
            if isinstance(item, dict) and isinstance(item.get("architecture"), dict)
        ]
        rendered_recommendations = 0
        for recommendation in recommendations[:3]:
            candidate = self._find_search_candidate_by_signature(
                self._signature_from_prior_architecture(recommendation.get("architecture") or {}),
                search_space,
            )
            if not candidate:
                continue
            support = recommendation.get("support_count")
            if support is None:
                support = len(list(recommendation.get("supporting_record_ids") or []))
            lines.append(
                f"- `{candidate.get('candidate_id')}` support={support}; "
                f"predicted_full_nse={recommendation.get('predicted_full_nse', '-')}; "
                f"uncertainty={recommendation.get('uncertainty', '-')}; "
                f"applicability={self._candidate_data_support_summary(candidate) or '-'}"
            )
            rendered_recommendations += 1
        if not rendered_recommendations:
            lines.append("- No supported architecture recommendation")
        if memory_guidance:
            lines.append(
                "Candidate memory guidance is deterministic evidence; the LLM should interpret applicability and choose a justified path."
            )
            rendered_guidance = 0
            for status in ("blocked", "downweighted"):
                for item in list(memory_guidance.get(status) or []):
                    if rendered_guidance >= 2:
                        break
                    lines.append(
                        "- "
                        f"candidate_memory_guidance {status}={item.get('candidate_id') or '-'} "
                        f"reason={self._compact_prompt_text(item.get('selection_guidance') or '-', max_chars=120)}"
                    )
                    rendered_guidance += 1
                if rendered_guidance >= 2:
                    break
        if any((candidate.get("history_status") == "historical_best_seed") for candidate in search_space.get("available_candidates") or []):
            lines.append(
                "Historical-best seed candidates may be used as starting points, but their exact prior fingerprint must not be retrained."
            )
        if not (search_space.get("available_candidates") or []):
            lines.append("- none")

        blocked_signatures = list((task.config.constraints or {}).get("blocked_architecture_signatures") or [])
        if blocked_signatures:
            lines.append("Blocked exact duplicate architecture signatures:")
            for signature in blocked_signatures[:10]:
                lines.append(
                    "- "
                    f"family={signature.get('architecture_family') or '-'}, "
                    f"data_driven={signature.get('data_driven_backbone') or '-'}, "
                    f"conceptual={signature.get('conceptual_module') or '-'}, "
                    f"physics={signature.get('physics_module') or '-'}, "
                    f"formula={signature.get('physics_formula') or '-'}, "
                    f"coupling={signature.get('coupling_strategy') or '-'}, "
                    f"level={signature.get('coupling_level') or '-'}, "
                    f"object={signature.get('coupling_object') or '-'}, "
                    f"constraint={signature.get('coupling_constraint_type') or '-'}"
                )

        missing = search_space.get("missing_data_requirements") or []
        if missing and search_space.get("representation") != "hydrograph":
            lines.append("Missing data requirements that exclude candidates:")
            for item in missing[:10]:
                lines.append(
                    f"- {item.get('requirement')}: {', '.join(item.get('affected_modules') or []) or '-'}"
                )
        return "\n".join(lines)

    def _candidate_data_support_summary(self, candidate: Dict[str, Any]) -> str:
        support = candidate.get("data_support") if isinstance(candidate.get("data_support"), dict) else {}
        parts: List[str] = []
        required = support.get("required_static_features") if isinstance(support.get("required_static_features"), dict) else {}
        for feature, capability in sorted(required.items()):
            level = capability.get("support_level") if isinstance(capability, dict) else "-"
            parts.append(f"{feature}:{level or '-'}")
        groups = (
            support.get("alternative_static_feature_groups")
            if isinstance(support.get("alternative_static_feature_groups"), dict)
            else {}
        )
        for group_name, group in sorted(groups.items()):
            selected = group.get("selected_feature") if isinstance(group, dict) else ""
            if selected:
                parts.append(f"{group_name}={selected}")
        return ", ".join(parts)

    def _collect_search_space_issues(
        self,
        design: ArchitectureDesign,
        search_space: Dict[str, Any],
    ) -> List[str]:
        available = list((search_space or {}).get("available_candidates") or [])
        if not available:
            return []
        candidate = self._match_design_candidate(design, search_space)
        if candidate:
            override_reason = self._memory_override_reason_from_design(design)
            return self._candidate_memory_guidance_issues(
                candidate,
                subject="selected architecture",
                override_reason=override_reason,
            )
        return [
            "Selected architecture is outside the task architecture_search_space; "
            "choose one of the available candidate_id values generated from current data conditions. "
            f"Available candidate_id examples: {self._available_candidate_id_examples(search_space, signature=self._design_candidate_signature(design))}."
        ]

    def _collect_hypothesis_search_space_issues(
        self,
        design: ArchitectureDesign,
        search_space: Dict[str, Any],
    ) -> List[str]:
        available = list((search_space or {}).get("available_candidates") or [])
        if not available:
            return []
        issues: List[str] = []
        for index, hypothesis in enumerate(list(design.architecture_hypotheses or []), start=1):
            architecture = hypothesis.get("architecture") if isinstance(hypothesis, dict) else None
            if not isinstance(architecture, dict):
                continue
            hypothesis_design = ArchitectureDesign.from_dict(architecture)
            candidate = self._match_design_candidate(hypothesis_design, search_space)
            hypothesis_id = str(hypothesis.get("hypothesis_id") or f"h{index}")
            if candidate:
                override_reason = str(hypothesis.get("memory_override_reason") or "").strip()
                if not override_reason:
                    override_reason = self._memory_override_reason_from_design(hypothesis_design)
                issues.extend(
                    self._candidate_memory_guidance_issues(
                        candidate,
                        subject=f"architecture_hypotheses[{hypothesis_id}]",
                        override_reason=override_reason,
                    )
                )
                continue
            issues.append(
                f"architecture_hypotheses[{hypothesis_id}] is outside the task architecture_search_space; "
                f"choose an available candidate_id. Available candidate_id examples: "
                f"{self._available_candidate_id_examples(search_space, signature=self._design_candidate_signature(hypothesis_design))}."
            )
        issues.extend(self._collect_hypothesis_diversity_issues(design, search_space))
        return issues

    def _bind_design_to_search_candidate(
        self,
        design: ArchitectureDesign,
        search_space: Dict[str, Any],
    ) -> ArchitectureDesign:
        candidate = self._match_design_candidate(design, search_space)
        if not candidate:
            return design
        design = self._apply_search_candidate_to_design(design, candidate)
        module_plan = dict(design.module_plan or {})
        module_plan["candidate_id"] = candidate.get("candidate_id")
        if candidate.get("selected_module_ids"):
            module_plan["selected_module_ids"] = list(candidate.get("selected_module_ids") or [])
        if candidate.get("canonical_candidate_key"):
            module_plan["canonical_candidate_key"] = candidate.get("canonical_candidate_key")
        module_plan["candidate_signature"] = {
            key: candidate.get(key)
            for key in [
                "architecture_family",
                "data_driven_backbone",
                "conceptual_module",
                "physics_module",
                "coupling_strategy",
                "coupling_level",
                "coupling_object",
                "coupling_constraint_type",
            ]
        }
        module_plan["candidate_signature"]["physics_formula"] = physics_formula_token(
            candidate.get("physics_module"),
            candidate.get("coupling_object"),
            candidate.get("coupling_constraint_type"),
        )
        design.module_plan = module_plan
        return design

    def _apply_search_candidate_to_design(
        self,
        design: ArchitectureDesign,
        candidate: Dict[str, Any],
    ) -> ArchitectureDesign:
        architecture_family = self._candidate_component(candidate.get("architecture_family"))
        data_backbone = self._candidate_component(candidate.get("data_driven_backbone"))
        conceptual_module = self._candidate_component(candidate.get("conceptual_module"))
        physics_module = self._candidate_component(candidate.get("physics_module"))
        coupling_strategy = self._candidate_component(candidate.get("coupling_strategy"))
        coupling_level = self._candidate_component(candidate.get("coupling_level"))
        coupling_object = self._candidate_component(candidate.get("coupling_object"))
        constraint_type = self._candidate_component(candidate.get("coupling_constraint_type"))

        if architecture_family:
            design.architecture_type = architecture_family
        if data_backbone:
            data_driven = dict(design.data_driven_model or {})
            data_driven["model_type"] = data_backbone
            design.data_driven_model = data_driven
        elif architecture_family == "pure_conceptual":
            design.data_driven_model = None
        if conceptual_module:
            conceptual = dict(design.conceptual_model or {})
            conceptual["enabled"] = True
            conceptual["model_type"] = conceptual_module
            design.conceptual_model = conceptual
        elif architecture_family in {"physics_guided", "pure_data_driven"}:
            design.conceptual_model = {"enabled": False}
        if physics_module:
            physics = dict(design.physics_module or {})
            physics["enabled"] = True
            physics["module_type"] = physics_module
            design.physics_module = physics
        elif architecture_family in {"hybrid", "pure_data_driven", "pure_conceptual"}:
            design.physics_module = {"enabled": False}
        if coupling_strategy:
            coupling = dict(design.coupling or {})
            coupling["strategy"] = coupling_strategy
            if coupling_level:
                coupling["level"] = coupling_level
            if coupling_object:
                coupling["object"] = coupling_object
            if constraint_type:
                coupling["constraint_type"] = constraint_type
            design.coupling = self._normalize_coupling_config(coupling, design.architecture_type)
        elif architecture_family in {"pure_data_driven", "pure_conceptual"}:
            design.coupling = None
        if architecture_family == "physics_guided":
            design.requires_custom_model = True
        elif architecture_family in {"pure_data_driven", "pure_conceptual"}:
            design.requires_custom_model = False
        return design

    def _candidate_component(self, value: Any) -> str:
        component = canonical_component_token(value)
        return "" if component in {"", "none"} else component

    def _search_candidate_semantic_issues(self, candidate: Dict[str, Any]) -> List[str]:
        return validate_coupling_constraints(
            architecture_type=str(candidate.get("architecture_family") or ""),
            strategy=str(candidate.get("coupling_strategy") or ""),
            data_driven_type=str(candidate.get("data_driven_backbone") or ""),
            conceptual_type=str(candidate.get("conceptual_module") or ""),
            physics_type=str(candidate.get("physics_module") or ""),
            level=str(candidate.get("coupling_level") or ""),
            obj=str(candidate.get("coupling_object") or ""),
        )

    def _search_candidate_is_semantically_valid(self, candidate: Dict[str, Any]) -> bool:
        return not self._search_candidate_semantic_issues(candidate)

    def _bind_hypotheses_to_search_candidates(
        self,
        design: ArchitectureDesign,
        search_space: Dict[str, Any],
        *,
        project_out_of_space: bool = True,
    ) -> ArchitectureDesign:
        bound_hypotheses: List[Dict[str, Any]] = []
        for hypothesis in list(design.architecture_hypotheses or []):
            if not isinstance(hypothesis, dict):
                continue
            architecture = hypothesis.get("architecture")
            if isinstance(architecture, dict):
                hypothesis_design = ArchitectureDesign.from_dict(architecture)
                if project_out_of_space:
                    hypothesis_design = self._project_design_to_search_candidate(hypothesis_design, search_space)
                else:
                    hypothesis_design = self._bind_design_to_search_candidate(hypothesis_design, search_space)
                architecture = hypothesis_design.to_dict()
                hypothesis = dict(hypothesis)
                hypothesis["architecture"] = architecture
                candidate_id = (hypothesis_design.module_plan or {}).get("candidate_id")
                if candidate_id:
                    hypothesis["candidate_id"] = candidate_id
            bound_hypotheses.append(hypothesis)
        design.architecture_hypotheses = bound_hypotheses
        return design

    def _project_design_to_search_candidate(
        self,
        design: ArchitectureDesign,
        search_space: Dict[str, Any],
    ) -> ArchitectureDesign:
        """Project an out-of-space free-form design onto the nearest executable candidate."""
        if not list((search_space or {}).get("available_candidates") or []):
            return design
        if self._match_design_candidate(design, search_space):
            return self._bind_design_to_search_candidate(design, search_space)
        candidate = self._find_nearest_search_candidate(design, search_space)
        if not candidate:
            return design
        original_signature = self._design_candidate_signature(design)
        design = self._apply_search_candidate_to_design(design, candidate)
        module_plan = dict(design.module_plan or {})
        module_plan["candidate_id"] = candidate.get("candidate_id")
        if candidate.get("selected_module_ids"):
            module_plan["selected_module_ids"] = list(candidate.get("selected_module_ids") or [])
        if candidate.get("canonical_candidate_key"):
            module_plan["canonical_candidate_key"] = candidate.get("canonical_candidate_key")
        module_plan["candidate_projection"] = {
            "projected": True,
            "reason": "planner_selected_architecture_outside_search_space",
            "original_signature": original_signature,
            "projected_signature": {
                key: candidate.get(key)
                for key in [
                    "architecture_family",
                    "data_driven_backbone",
                    "conceptual_module",
                    "physics_module",
                    "coupling_strategy",
                    "coupling_level",
                    "coupling_object",
                    "coupling_constraint_type",
                ]
            },
        }
        design.module_plan = module_plan
        return design

    def _find_nearest_search_candidate(
        self,
        design: ArchitectureDesign,
        search_space: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        signature = self._design_candidate_signature(design)
        candidates = [
            candidate
            for candidate in list((search_space or {}).get("available_candidates") or [])
            if isinstance(candidate, dict)
            and candidate.get("candidate_id")
            and self._search_candidate_is_semantically_valid(candidate)
            and not self._candidate_projection_anchor_mismatches(candidate, signature)
        ]
        if not candidates:
            return None
        safe_candidates = [candidate for candidate in candidates if not candidate_requires_memory_override(candidate)]
        pool = safe_candidates or candidates

        def ranking(candidate: Dict[str, Any]) -> tuple[int, int, str]:
            score = self._candidate_projection_score(candidate, signature)
            memory_rank = self._candidate_projection_memory_rank(candidate)
            return score, memory_rank, str(candidate.get("candidate_id") or "")

        best = max(pool, key=ranking)
        if self._candidate_projection_score(best, signature) <= 0:
            return None
        return dict(best)

    def _candidate_projection_anchor_mismatches(self, candidate: Dict[str, Any], signature: Dict[str, str]) -> bool:
        for key in [
            "architecture_family",
            "data_driven_backbone",
            "conceptual_module",
            "physics_module",
            "coupling_strategy",
            "coupling_constraint_type",
        ]:
            if signature.get(key) and not self._candidate_field_matches(candidate.get(key), signature.get(key)):
                return True
        return False

    def _candidate_projection_score(self, candidate: Dict[str, Any], signature: Dict[str, str]) -> int:
        weights = {
            "architecture_family": 8,
            "data_driven_backbone": 4,
            "conceptual_module": 3,
            "physics_module": 3,
            "coupling_strategy": 4,
            "coupling_constraint_type": 2,
        }
        return sum(
            weight
            for key, weight in weights.items()
            if signature.get(key) and self._candidate_field_matches(candidate.get(key), signature.get(key))
        )

    def _candidate_projection_memory_rank(self, candidate: Dict[str, Any]) -> float:
        status = candidate_memory_status(candidate)
        ranks = {
            "recommended": 5,
            "novel_applicable": 4,
            "neutral": 3,
            "unknown": 2,
            "downweighted": 1,
            "blocked": 0,
        }
        return ranks.get(status or "unknown", 2) + candidate_bounded_memory_prior(candidate)

    def _match_design_candidate(
        self,
        design: ArchitectureDesign,
        search_space: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        requested_candidate_id = self._design_candidate_id(design)
        if requested_candidate_id:
            candidate = self._find_search_candidate_by_id(requested_candidate_id, search_space)
            if candidate:
                return candidate
            for signature in self._design_candidate_signature_variants(design):
                candidate = self._find_search_candidate_by_signature(signature, search_space)
                if candidate:
                    return candidate
            return None
        for signature in self._design_candidate_signature_variants(design):
            candidate = self._find_search_candidate_by_signature(signature, search_space)
            if candidate:
                return candidate
        return None

    def _find_search_candidate_by_signature(
        self,
        signature: Dict[str, str],
        search_space: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        for candidate in list((search_space or {}).get("available_candidates") or []):
            if not isinstance(candidate, dict):
                continue
            if not self._search_candidate_is_semantically_valid(candidate):
                continue
            def candidate_value(key: str) -> Any:
                if key == "physics_formula":
                    return physics_formula_token(
                        candidate.get("physics_module"),
                        candidate.get("coupling_object"),
                        candidate.get("coupling_constraint_type"),
                    )
                return candidate.get(key)

            required_keys = [
                "architecture_family",
                "data_driven_backbone",
                "conceptual_module",
                "physics_module",
                "coupling_strategy",
                "coupling_constraint_type",
            ]
            optional_keys = ["physics_formula", "coupling_level", "coupling_object"]
            if all(
                self._candidate_field_matches(candidate_value(key), signature.get(key))
                for key in required_keys
            ) and all(
                not signature.get(key)
                or not candidate_value(key)
                or self._candidate_field_matches(candidate_value(key), signature.get(key))
                for key in optional_keys
            ):
                return dict(candidate)
        return None

    def _design_candidate_id(self, design: ArchitectureDesign) -> str:
        module_plan = design.module_plan if isinstance(design.module_plan, dict) else {}
        return str(module_plan.get("candidate_id") or "").strip()

    def _find_search_candidate_by_id(
        self,
        candidate_id: str,
        search_space: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        requested = str(candidate_id or "").strip()
        canonical_requested = self._canonical_candidate_id(requested)
        for candidate in list((search_space or {}).get("available_candidates") or []):
            if not isinstance(candidate, dict):
                continue
            if not self._search_candidate_is_semantically_valid(candidate):
                continue
            candidate_ids = [
                str(candidate.get("candidate_id") or "").strip(),
                str(candidate.get("canonical_candidate_key") or "").strip(),
            ]
            candidate_ids.extend(str(alias or "").strip() for alias in candidate.get("aliases") or [])
            canonical_ids = {self._canonical_candidate_id(item) for item in candidate_ids if item}
            if requested in candidate_ids or canonical_requested in canonical_ids:
                return dict(candidate)
        return None

    def _canonical_candidate_id(self, candidate_id: str) -> str:
        text = str(candidate_id or "").strip().lower()
        if not text:
            return ""
        if ":" not in text:
            return canonical_component_token(text)
        return ":".join(canonical_component_token(part) or "none" for part in text.split(":"))

    def _candidate_field_matches(self, candidate_value: Any, signature_value: Any) -> bool:
        def normalize(value: Any) -> str:
            text = str(value or "").strip().lower()
            if text in {"", "none", "null", "-"}:
                return ""
            return canonical_component_token(text)

        return normalize(candidate_value) == normalize(signature_value)

    def _available_candidate_id_examples(
        self,
        search_space: Dict[str, Any],
        limit: int = 8,
        signature: Optional[Dict[str, str]] = None,
    ) -> str:
        candidates = [
            candidate
            for candidate in list((search_space or {}).get("available_candidates") or [])
            if isinstance(candidate, dict)
            and candidate.get("candidate_id")
            and self._search_candidate_is_semantically_valid(candidate)
        ]
        if signature:
            def score(candidate: Dict[str, Any]) -> tuple[int, int, int, int]:
                family = int(self._candidate_field_matches(candidate.get("architecture_family"), signature.get("architecture_family")))
                backbone = int(self._candidate_field_matches(candidate.get("data_driven_backbone"), signature.get("data_driven_backbone")))
                conceptual = int(self._candidate_field_matches(candidate.get("conceptual_module"), signature.get("conceptual_module")))
                physics = int(self._candidate_field_matches(candidate.get("physics_module"), signature.get("physics_module")))
                return (family + backbone + conceptual + physics, family, backbone, physics + conceptual)

            candidates = sorted(candidates, key=score, reverse=True)
        examples = [str(candidate.get("candidate_id")) for candidate in candidates[:limit]]
        return ", ".join(examples) if examples else "none"

    def _collect_redesign_target_issues(
        self,
        design: ArchitectureDesign,
        task: Task,
        search_space: Dict[str, Any],
    ) -> List[str]:
        context = (task.config.constraints or {}).get("planner_replan_context") or {}
        target = context.get("evaluator_redesign_target")
        if not isinstance(target, dict):
            return []

        target_signature = {
            key: value
            for key, value in self._target_signature(target).items()
            if str(value or "").strip()
        }
        if not target_signature:
            return []

        unavailable_reason = self._target_unavailable_reason(target_signature, search_space)
        if unavailable_reason:
            context["target_unavailable_reason"] = unavailable_reason
            return []

        lock_level = str(context.get("redesign_target_lock_level") or "prefer").strip().lower()
        if lock_level != "strict":
            return []

        signature = self._design_candidate_signature(design)
        mismatches = [
            f"{key}={expected}"
            for key, expected in target_signature.items()
            if str(signature.get(key) or "").strip().lower() != str(expected or "").strip().lower()
        ]
        if not mismatches:
            return []
        return [
            "Selected architecture does not satisfy the strict Evaluator redesign target; "
            f"must match {self._format_target_signature(target_signature)}. "
            f"Mismatched target fields: {', '.join(mismatches)}."
        ]

    def _target_signature(self, target: Dict[str, Any]) -> Dict[str, str]:
        def read(*keys: str) -> str:
            for key in keys:
                value = target.get(key)
                if value not in (None, ""):
                    return str(value)
            return ""

        return {
            "architecture_family": canonical_component_token(read("architecture_family", "architecture_type", "family")),
            "data_driven_backbone": canonical_component_token(read("data_driven_backbone", "data_driven_model")),
            "conceptual_module": canonical_component_token(read("conceptual_module", "conceptual_model")),
            "physics_module": canonical_component_token(read("physics_module", "physics_module_type")),
            "coupling_strategy": canonical_component_token(read("coupling_strategy", "coupling")),
            "coupling_constraint_type": canonical_component_token(read("coupling_constraint_type", "constraint_type")),
        }

    def _target_unavailable_reason(
        self,
        target_signature: Dict[str, str],
        search_space: Dict[str, Any],
    ) -> str:
        for candidate in list((search_space or {}).get("excluded_candidates") or []):
            if self._candidate_matches_signature(candidate, target_signature):
                reasons = [str(item) for item in (candidate.get("reasons") or []) if str(item).strip()]
                return "; ".join(reasons) or "target candidate is excluded by the task architecture search space"
        return ""

    def _check_redesign_target_feasibility(
        self,
        target: Dict[str, Any],
        search_space: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Check whether a strict redesign target exists without changing it."""
        target_signature = {
            key: value
            for key, value in self._target_signature(target).items()
            if str(value or "").strip()
        }
        candidates = [
            dict(candidate)
            for candidate in list((search_space or {}).get("available_candidates") or [])
            if isinstance(candidate, dict)
            and self._search_candidate_is_semantically_valid(candidate)
        ]
        if not target_signature:
            return {
                "is_available": True,
                "target": dict(target or {}),
                "relaxed_fields": [],
                "target_unavailable_reason": "",
                "suggested_candidate": {},
                "matched_candidate_id": None,
            }
        if not candidates:
            return {
                "is_available": False,
                "target": dict(target or {}),
                "relaxed_fields": [],
                "target_unavailable_reason": "No available architecture_search_space candidates.",
                "suggested_candidate": {},
                "matched_candidate_id": None,
            }

        for candidate in candidates:
            if self._candidate_matches_signature(candidate, target_signature):
                return {
                    "is_available": True,
                    "target": dict(target or {}),
                    "relaxed_fields": [],
                    "target_unavailable_reason": "",
                    "suggested_candidate": {},
                    "matched_candidate_id": candidate.get("candidate_id"),
                }

        def score(candidate: Dict[str, Any]) -> tuple[int, int]:
            matches = sum(
                1
                for key, expected in target_signature.items()
                if str(candidate.get(key) or "").strip().lower()
                == str(expected or "").strip().lower()
            )
            scientific_core = sum(
                1
                for key in (
                    "data_driven_backbone",
                    "physics_module",
                    "coupling_strategy",
                    "coupling_constraint_type",
                )
                if str(candidate.get(key) or "").strip().lower()
                == str(target_signature.get(key) or "").strip().lower()
            )
            return matches, scientific_core

        suggested = max(candidates, key=score)
        return {
            "is_available": False,
            "target": dict(target or {}),
            "relaxed_fields": [],
            "target_unavailable_reason": (
                "No exact architecture_search_space candidate satisfies the strict Evaluator redesign target."
            ),
            "suggested_candidate": suggested,
            "matched_candidate_id": None,
        }

    def _annotate_replan_context_target_feasibility(
        self,
        task: Task,
        architecture_search_space: Dict[str, Any],
    ) -> None:
        constraints = task.config.constraints or {}
        context = constraints.get("planner_replan_context")
        if not isinstance(context, dict):
            return
        target = context.get("evaluator_redesign_target")
        if not isinstance(target, dict):
            return
        if str(context.get("redesign_target_lock_level") or "prefer").strip().lower() != "strict":
            return

        feasibility = self._check_redesign_target_feasibility(target, architecture_search_space)
        context["target_feasible"] = bool(feasibility.get("is_available"))
        context["target_unavailable_reason"] = feasibility.get("target_unavailable_reason") or ""
        context["suggested_feasible_candidate"] = dict(feasibility.get("suggested_candidate") or {})
        context["redesign_target_relaxed_fields"] = list(feasibility.get("relaxed_fields") or [])
        if feasibility.get("matched_candidate_id"):
            context["matched_candidate_id"] = feasibility.get("matched_candidate_id")
        constraints["planner_replan_context"] = context
        task.config.constraints = constraints

    def _candidate_matches_signature(self, candidate: Dict[str, Any], signature: Dict[str, str]) -> bool:
        if not self._search_candidate_is_semantically_valid(candidate):
            return False
        return all(
            str(candidate.get(key) or "").strip().lower() == str(value or "").strip().lower()
            for key, value in signature.items()
            if str(value or "").strip()
        )

    def _format_target_signature(self, signature: Dict[str, str]) -> str:
        values = [
            f"{key}={value}"
            for key, value in signature.items()
            if str(value or "").strip()
        ]
        return ", ".join(values) or "no concrete target fields"

    def _collect_blocked_candidate_issues(
        self,
        design: ArchitectureDesign,
        task: Task,
    ) -> List[str]:
        blocked = list((task.config.constraints or {}).get("blocked_architecture_signatures") or [])
        if not blocked:
            return []
        signature = self._design_candidate_signature(design)
        base_keys = [
            "architecture_family",
            "data_driven_backbone",
            "conceptual_module",
            "physics_module",
            "coupling_strategy",
            "coupling_constraint_type",
        ]
        optional_keys = ["physics_formula", "coupling_level", "coupling_object"]
        for blocked_signature in blocked:
            base_matches = all(
                str(blocked_signature.get(key) or "").strip().lower()
                == str(signature.get(key) or "").strip().lower()
                for key in base_keys
            )
            optional_matches = all(
                not str(blocked_signature.get(key) or "").strip()
                or str(blocked_signature.get(key) or "").strip().lower()
                == str(signature.get(key) or "").strip().lower()
                for key in optional_keys
            )
            if base_matches and optional_matches:
                return [
                    "Selected architecture matches a blocked duplicate architecture signature; "
                    "choose a different available candidate or derive a non-duplicate training configuration."
                ]
        return []

    def _design_candidate_signature(self, design: ArchitectureDesign) -> Dict[str, str]:
        physics_type = component_identity(design.physics_module, "module_type", "model_type")
        coupling = design.coupling or {}
        coupling_object = component_identity(coupling.get("object"), "object")
        coupling_constraint = component_identity(coupling.get("constraint_type"), "constraint_type")
        coupling_strategy = component_identity(coupling, "strategy")
        if coupling_strategy == "physics_constraint_loss":
            if not coupling_constraint:
                if coupling_object == "pde_residual" or physics_type in {
                    "water_balance_residual",
                    "water_balance_pde_residual",
                    "storage_conservation_residual",
                }:
                    coupling_constraint = "pde_residual"
                else:
                    coupling_constraint = "conservation"
            if not coupling_object:
                if coupling_constraint == "pde_residual":
                    coupling_object = "pde_residual"
                elif physics_type in {
                    "baseflow_separation",
                    "momentum_conservation",
                    "peak_flow_weighted",
                }:
                    coupling_object = physics_type
                else:
                    coupling_object = "water_balance"
            if physics_type in {
                "physics_constraint",
                "physics_constraint_loss",
                "constraint",
                "constraint_loss",
                "regularization",
            }:
                physics_type = coupling_object if coupling_object != "pde_residual" else physics_type
            elif physics_type in {"water_balance_conservation", "water_balance_constraint"}:
                physics_type = "water_balance"
            elif physics_type == "baseflow_separation_conservation":
                physics_type = "baseflow_separation"
        return {
            "architecture_family": str(design.architecture_type or "").strip().lower(),
            "data_driven_backbone": component_identity(design.data_driven_model, "model_type"),
            "conceptual_module": component_identity(design.conceptual_model, "model_type"),
            "physics_module": physics_type,
            "physics_formula": physics_formula_token(physics_type, coupling_object, coupling_constraint),
            "coupling_strategy": coupling_strategy,
            "coupling_level": component_identity(coupling.get("level"), "level"),
            "coupling_object": coupling_object,
            "coupling_constraint_type": coupling_constraint,
        }

    def _design_candidate_signature_variants(self, design: ArchitectureDesign) -> List[Dict[str, str]]:
        base = self._design_candidate_signature(design)
        variants: List[Dict[str, str]] = []

        def add_variant(signature: Dict[str, str]) -> None:
            normalized = {
                key: canonical_component_token(value) if key != "architecture_family" else str(value or "").strip().lower()
                for key, value in signature.items()
            }
            if normalized not in variants:
                variants.append(normalized)

        strategy = canonical_component_token(base.get("coupling_strategy"))
        physics = canonical_component_token(base.get("physics_module"))
        constraint = canonical_component_token(base.get("coupling_constraint_type"))

        if strategy == "physics_constraint_loss":
            if physics == "water_balance_residual" and constraint in {"conservation", "consistency", "water_balance"}:
                residual_signature = dict(base)
                residual_signature["coupling_constraint_type"] = "pde_residual"
                add_variant(residual_signature)
                conservation_signature = dict(base)
                conservation_signature["physics_module"] = "water_balance"
                conservation_signature["coupling_constraint_type"] = "conservation"
                add_variant(conservation_signature)
            elif physics == "water_balance" and constraint == "pde_residual":
                residual_signature = dict(base)
                residual_signature["physics_module"] = "water_balance_residual"
                add_variant(residual_signature)

        add_variant(base)
        return variants

    def _collect_hypothesis_diversity_issues(
        self,
        design: ArchitectureDesign,
        search_space: Dict[str, Any],
    ) -> List[str]:
        hypotheses = [item for item in list(design.architecture_hypotheses or []) if isinstance(item, dict)]
        if len(hypotheses) < 3:
            return []
        matched_candidates: List[Dict[str, Any]] = []
        for hypothesis in hypotheses:
            architecture = hypothesis.get("architecture")
            if not isinstance(architecture, dict):
                continue
            candidate = self._match_design_candidate(ArchitectureDesign.from_dict(architecture), search_space)
            if isinstance(candidate, dict):
                matched_candidates.append(candidate)
        if len(matched_candidates) < 3:
            return []

        selected_families = {self._candidate_model_family_key(candidate) for candidate in matched_candidates}
        selected_families.discard("")
        if len(selected_families) != 1:
            return []

        selected_family = next(iter(selected_families))
        alternatives = [
            candidate
            for candidate in list((search_space or {}).get("available_candidates") or [])
            if isinstance(candidate, dict)
            and self._candidate_model_family_key(candidate)
            and self._candidate_model_family_key(candidate) != selected_family
            and not candidate_requires_memory_override(candidate)
        ]
        if not alternatives:
            return []
        examples = ", ".join(
            str(candidate.get("candidate_id") or "-")
            for candidate in alternatives[:3]
        )
        return [
            "architecture_hypotheses lack family-level diversity: all matched hypotheses use "
            f"`{selected_family}` even though alternative applicable candidates exist "
            f"({examples}). Use memory evidence and module applicability to include at least one "
            "different conceptual/physics/data-driven family or provide a concrete scientific rationale."
        ]

    def _candidate_model_family_key(self, candidate: Dict[str, Any]) -> str:
        for key in ("conceptual_module", "physics_module", "data_driven_backbone", "architecture_family"):
            value = canonical_component_token(candidate.get(key))
            if value and value != "none":
                return value
        return ""

    def _build_explored_architectures_text(self, task: Task) -> str:
        """Build a human-readable list of already-explored architectures."""
        try:
            from hydroautoscientist.search.search_tree import SearchTreeManager
            artifact_paths = ArtifactPaths.for_task(task.workspace_path)
            tree_path = artifact_paths.existing_search_tree_path()
            if not tree_path.exists():
                tree_path = artifact_paths.search_tree_path()
            if not tree_path.exists():
                return "none"
            mgr = SearchTreeManager(tree_path, task.id)
            lines = []
            for node in mgr.tree.get("nodes", {}).values():
                if not isinstance(node, dict):
                    continue
                arch = node.get("architecture") or {}
                if not arch:
                    continue
                dd = arch.get("data_driven_model") or {}
                cm = arch.get("conceptual_model") or {}
                coupling = arch.get("coupling") or {}
                backbone = dd.get("model_type") or arch.get("data_driven_backbone") or "?"
                conceptual = cm.get("model_type") or arch.get("conceptual_module") or "none"
                strategy = coupling.get("strategy") or arch.get("coupling_strategy") or "none"
                status = node.get("status", "unknown")
                lines.append(f"  - {backbone}+{conceptual}+{strategy} [{status}]")
            return "\n".join(dict.fromkeys(lines)) if lines else "none"
        except Exception:
            return "none"

    def _augment_prompt_with_context(self, task: Task, prompt: str) -> str:
        constraints = task.config.constraints or {}
        latest_decision = constraints.get("latest_evaluator_decision")
        latest_feedback = constraints.get("latest_evaluator_feedback")
        replan_context = constraints.get("planner_replan_context") or {}
        memory_summary = self._memory_store.summarize_entries(task, limit=3)
        path_history_summary = self._memory_store.summarize_path_history(task, limit=5)
        path_landscape = self._memory_store.get_path_landscape(task)
        path_landscape_summary = self._memory_store.summarize_path_landscape(task)
        additions = []
        if latest_decision or latest_feedback:
            additions.extend(
                [
                    "",
                    "## Iteration Context",
                    f"- Latest evaluator decision: {latest_decision or 'N/A'}",
                    f"- Latest evaluator feedback: {latest_feedback or 'N/A'}",
                    "- Treat this as concrete guidance for the next architecture search.",
                ]
            )

        if memory_summary:
            additions.extend(
                [
                    "",
                    "## Historical Memory Summary",
                    memory_summary,
                    "Use the historical memory to avoid repeating weak designs and to reuse promising architecture or setting patterns when appropriate.",
                ]
            )

        memory_evidence = summarize_memory_evidence_for_planner(
            constraints.get("memory_evidence_packet")
            if isinstance(constraints.get("memory_evidence_packet"), dict)
            else {}
        )
        if memory_evidence:
            additions.extend(["", memory_evidence])

        failure_attribution = self._summarize_failure_attribution_context(replan_context)
        if failure_attribution:
            additions.extend(
                [
                    "",
                    "## Failure Attribution",
                    failure_attribution,
                    "Planner must choose concrete candidates from the Architecture Search Space and explain how each new hypothesis responds to this attribution. Evaluator attribution is diagnostic evidence, not a concrete architecture target.",
                ]
            )

        if path_history_summary and "No explicit path history available yet." not in path_history_summary:
            additions.extend(
                [
                    "",
                    "## Recent Path History",
                    path_history_summary,
                    "Use the explicit path history to avoid repeating weak branches and to prefer unexplored or more promising branch tags when redesigning.",
                ]
            )

        if path_landscape_summary and "No path landscape statistics available yet." not in path_landscape_summary:
            additions.extend(
                [
                    "",
                    "## Path Landscape Statistics",
                    path_landscape_summary,
                    "Use these branch-level statistics to avoid repeatedly weak branches, reuse historically strong branches when appropriate, and prioritize unexplored candidate branches during redesign.",
                ]
            )

        replan_summary = self._summarize_replan_context(replan_context)
        if replan_summary:
            additions.extend(
                [
                    "",
                    "## Replan Context",
                    replan_summary,
                    "Preserve confirmed facts and only change the invalid parts of the previous design.",
                ]
            )

        module_library_hint = (
            "Prefer compact module ids from the curated module library when they are compatible. "
            "Use only the data-conditioned and runtime-available module candidates listed in this prompt. "
            "If a branch is genuinely new, keep it as a novel component and use full_llm_generation instead of "
            "silently substituting a known backbone."
        )
        if module_library_hint:
            additions.extend(
                [
                    "",
                    "## Architecture Search Space",
                    self._summarize_architecture_search_space(task),
                    "Planner must choose an available candidate from this task-level search space. Excluded candidates are not executable under the current dataset conditions.",
                    "",
                    "## Module Library Hints",
                    module_library_hint,
                    "Data-conditioned module candidates:",
                    self._trim_prompt_block(
                        self._summarize_data_conditioned_module_candidates(task),
                        max_lines=24,
                        max_chars=2500,
                    ),
                    "Prefer explicit module selections from the curated module library instead of inventing unsupported module names.",
                ]
            )

        redesign_guidance = self._build_redesign_guidance(latest_decision, path_landscape)
        if redesign_guidance:
            additions.extend(
                [
                    "",
                    "## Redesign Guidance",
                    redesign_guidance,
                ]
            )

        if not additions:
            return prompt
        return prompt.rstrip() + "\n" + "\n".join(additions)

    def _summarize_failure_attribution_context(self, replan_context: Dict[str, Any]) -> str:
        if not isinstance(replan_context, dict):
            return ""
        attribution = replan_context.get("failure_attribution")
        if not isinstance(attribution, dict):
            diagnosis = replan_context.get("evaluator_diagnosis")
            if isinstance(diagnosis, dict):
                attribution = diagnosis.get("failure_attribution")
        if not isinstance(attribution, dict) or not attribution:
            return ""

        lines = [
            f"- primary_cause={attribution.get('primary_cause') or '-'}",
            f"- confidence={attribution.get('confidence', '-')}",
            f"- locked={attribution.get('locked', False)}",
        ]
        observations = list(attribution.get("supporting_observations") or [])
        if observations:
            lines.append(f"- supporting_observations={', '.join(str(item) for item in observations[:8])}")
        competing = [
            item for item in list(attribution.get("competing_causes") or [])
            if isinstance(item, dict)
        ]
        if competing:
            lines.append(
                "- competing_causes="
                + ", ".join(
                    f"{item.get('cause') or '-'}:{item.get('confidence', '-')}"
                    for item in competing[:5]
                )
            )
        targets = [
            item for item in list(attribution.get("intervention_targets") or [])
            if isinstance(item, dict)
        ]
        if targets:
            lines.append("- intervention_targets:")
            for item in targets[:5]:
                lines.append(
                    f"  - target={item.get('target') or '-'} "
                    f"priority={item.get('priority', '-')} "
                    f"reason={self._compact_prompt_text(item.get('reason') or '-', max_chars=120)}"
                )
        summary = str(attribution.get("reasoning_summary") or "").strip()
        if summary:
            lines.append(f"- reasoning_summary={self._compact_prompt_text(summary, max_chars=220)}")
        return "\n".join(lines)

    def _summarize_replan_context(self, replan_context: Dict[str, Any]) -> str:
        if not replan_context:
            return ""

        lines: List[str] = []
        invalid_reason = str(replan_context.get("invalid_reason") or "").strip()
        if invalid_reason:
            lines.append(f"- Invalid reason: {invalid_reason}")

        stable_fields = list(replan_context.get("stable_fields") or [])
        if stable_fields:
            lines.append(f"- Stable fields to preserve: {', '.join(str(item) for item in stable_fields)}")

        fields_to_change = list(replan_context.get("fields_to_change") or [])
        if fields_to_change:
            lines.append(f"- Fields that must change: {', '.join(str(item) for item in fields_to_change)}")

        redesign_target = replan_context.get("evaluator_redesign_target")
        if isinstance(redesign_target, dict):
            lock_level = str(replan_context.get("redesign_target_lock_level") or "prefer").strip().lower()
            target_summary = self._format_target_signature(self._target_signature(redesign_target))
            lines.append(f"- Evaluator redesign target ({lock_level}): {target_summary}")
            target_unavailable_reason = str(replan_context.get("target_unavailable_reason") or "").strip()
            if target_unavailable_reason:
                lines.append(f"- Target unavailable reason: {target_unavailable_reason}")

        navigator_request = replan_context.get("navigator_redesign_request")
        if isinstance(navigator_request, dict):
            component = navigator_request.get("component_to_change") or navigator_request.get("change_type") or "architecture"
            reason = str(navigator_request.get("reason") or "").strip()
            lines.append(f"- Navigator redesign request: explore legal alternatives around {component}.")
            if reason:
                lines.append(f"- Navigator request reason: {reason}")

        evaluator_signals = replan_context.get("evaluator_signals")
        if isinstance(evaluator_signals, dict) and evaluator_signals:
            compact = ", ".join(
                f"{key}={value}"
                for key, value in sorted(evaluator_signals.items())
                if key in {
                    "future_potential",
                    "curve_potential",
                    "tuning_potential",
                    "structural_bottleneck",
                    "node_promise",
                    "physics_redesign_need",
                    "diversity_gain",
                }
            )
            if compact:
                lines.append(f"- Evaluator value signals: {compact}")

        evaluator_diagnosis = replan_context.get("evaluator_diagnosis")
        if isinstance(evaluator_diagnosis, dict) and evaluator_diagnosis:
            compact = ", ".join(f"{key}={value}" for key, value in sorted(evaluator_diagnosis.items()))
            if compact:
                lines.append(f"- Evaluator diagnosis: {compact}")

        search_parent = str(replan_context.get("search_tree_parent_node_id") or "").strip()
        if search_parent:
            lines.append(f"- Search-tree parent node: {search_parent}")
        if "force_child_hypothesis_scope" in replan_context:
            lines.append(f"- Force child hypotheses under selected parent: {bool(replan_context.get('force_child_hypothesis_scope'))}")
        layer_locks = replan_context.get("search_tree_layer_locks")
        if isinstance(layer_locks, dict) and layer_locks:
            parent_depth = layer_locks.get("parent_depth")
            if parent_depth is not None:
                lines.append(f"- Search-tree parent depth: {parent_depth}")
            allowed_axis = str(layer_locks.get("allowed_change_axis") or "").strip()
            if allowed_axis:
                lines.append(f"- Search-tree allowed change axis: {allowed_axis}")
            selection_policy = str(layer_locks.get("selection_policy") or "").strip()
            if selection_policy:
                lines.append(f"- Search-tree selection policy: {selection_policy}")
            uniqueness_policy = str(layer_locks.get("uniqueness_policy") or "").strip()
            if uniqueness_policy:
                lines.append(f"- Search-tree uniqueness policy: {uniqueness_policy}")
            locked_fields = [str(item) for item in list(layer_locks.get("locked_fields") or [])]
            if locked_fields:
                lines.append(f"- Locked search fields: {', '.join(locked_fields)}")
            locked_values = layer_locks.get("locked_values") if isinstance(layer_locks.get("locked_values"), dict) else {}
            if locked_values:
                compact_values = ", ".join(f"{key}={value}" for key, value in sorted(locked_values.items()))
                lines.append(f"- Locked search values: {compact_values}")
            instruction = str(layer_locks.get("instruction") or "").strip()
            if instruction:
                lines.append(f"- Search-tree layer instruction: {instruction}")

        retry_instruction = str(replan_context.get("retry_instruction") or "").strip()
        if retry_instruction:
            lines.append(f"- Retry instruction: {retry_instruction}")

        previous_architecture = replan_context.get("previous_architecture") or {}
        if previous_architecture:
            lines.append(f"- Previous architecture summary: {self._compact_architecture_summary(previous_architecture)}")

        previous_module_plan = replan_context.get("previous_module_plan") or {}
        if previous_module_plan:
            selected_modules = list(previous_module_plan.get("selected_module_ids") or previous_module_plan.get("selected_modules") or [])
            if selected_modules:
                lines.append(f"- Previous selected modules: {', '.join(str(item) for item in selected_modules)}")

        planner_trace = list(replan_context.get("planner_trace") or [])
        if planner_trace:
            latest_error = str(planner_trace[-1].get("error") or "").strip()
            if latest_error:
                lines.append(f"- Latest planner trace error: {latest_error}")

        path_history_summary = str(replan_context.get("path_history_summary") or "").strip()
        if path_history_summary:
            lines.append("- Path history summary:")
            lines.append(path_history_summary)

        blueprint_summary = str(replan_context.get("blueprint_summary") or "").strip()
        if blueprint_summary:
            lines.append(f"- Blueprint summary: {blueprint_summary}")

        validation_summary = str(replan_context.get("validation_summary") or "").strip()
        if validation_summary:
            lines.append(f"- Validation summary: {validation_summary}")

        return "\n".join(lines)

    def _compact_architecture_summary(self, architecture: Dict[str, Any]) -> str:
        body = architecture.get("architecture", architecture)
        architecture_type = (
            body.get("architecture_family")
            or body.get("architecture_type")
            or body.get("type")
            or "-"
        )
        data_driven_model = body.get("data_driven_model") or {}
        conceptual_model = body.get("conceptual_model") or {}
        physics_module = body.get("physics_module") or {}
        backbone = (
            data_driven_model.get("model_type")
            or body.get("data_driven_backbone")
            or "-"
        )
        conceptual = conceptual_model.get("model_type") or body.get("conceptual_module") or "-"
        physics = physics_module.get("module_type") or body.get("physics_module") or "-"
        coupling = (body.get("coupling") or {}).get("strategy") or body.get("coupling_strategy") or "-"
        return (
            f"architecture_family={architecture_type}, "
            f"data_driven_backbone={backbone}, conceptual_module={conceptual}, "
            f"physics_module={physics}, coupling_strategy={coupling}"
        )

    def _build_redesign_guidance(
        self,
        latest_decision: Optional[str],
        path_landscape: Dict[str, Any],
    ) -> str:
        if str(latest_decision or "").lower() != "redesign":
            return ""

        avoid_branches = path_landscape.get("high_failure_branches") or []
        unexplored_types = path_landscape.get("unexplored_path_types") or []
        unexplored_tags = path_landscape.get("unexplored_branch_tags") or []

        lines = [
            "This iteration is a redesign. Do not repeat the most recently weak branch if unexplored alternatives exist.",
        ]
        if avoid_branches:
            lines.append("Avoid branches:")
            for branch in avoid_branches[:2]:
                lines.append(f"- {branch['branch_key']}")
        if unexplored_types:
            lines.append(f"Prefer unexplored path types when plausible: {', '.join(unexplored_types)}")
        if unexplored_tags:
            lines.append(f"Prefer unexplored branch tags when redesigning: {', '.join(unexplored_tags)}")
        lines.append("If you keep the same path type, change at least one critical branch tag or coupling strategy.")
        return "\n".join(lines)

    def _check_custom_model_requirement(self, design: ArchitectureDesign) -> ArchitectureDesign:
        """
        Check if the designed architecture requires custom model implementation.

        Sets requires_custom_model flag based on:
        1. Architecture type (physics_guided always requires custom model)
        2. Model availability in neuralhydrology modelzoo

        Parameters
        ----------
        design : ArchitectureDesign
            The architecture design to check.

        Returns
        -------
        ArchitectureDesign
            Updated design with requires_custom_model flag set correctly.
        """
        design.requires_custom_model = False

        # Physics-guided always requires custom model
        if design.architecture_type == "physics_guided":
            design.requires_custom_model = True
            return design

        # Check data-driven model availability
        if design.data_driven_model:
            model_type = design.data_driven_model.get("model_type", "").lower()
            if model_type and not self.model_registry.model_exists(model_type):
                # Model not in registry, needs custom implementation
                design.requires_custom_model = True
                # Register as custom model for future reference
                self.model_registry.register_custom_model(
                    type('ModelInfo', (), {
                        'name': model_type,
                        'class_name': model_type.title(),
                        'model_type': 'data_driven',
                        'is_custom': True
                    })()
                )

        # Check conceptual model availability (most conceptual models need custom implementation)
        if design.conceptual_model and design.conceptual_model.get("enabled"):
            model_type = design.conceptual_model.get("model_type", "").lower()
            if model_type and not self.model_registry.model_exists(model_type):
                design.requires_custom_model = True

        # Hybrid with external coupling usually still requires custom assembly unless the
        # built-in NH HybridModel constraints are matched exactly.
        if design.architecture_type == "hybrid":
            if not self.model_registry.model_exists("hybridmodel"):
                design.requires_custom_model = True

        return design

    def _apply_redesign_guardrails(self, design: ArchitectureDesign, task: Task) -> ArchitectureDesign:
        """Add redesign context without silently rewriting the LLM's architecture choice."""
        latest_decision = str((task.config.constraints or {}).get("latest_evaluator_decision", "")).lower()
        if latest_decision != "redesign":
            return design

        landscape = self._memory_store.get_path_landscape(task)
        weak_branches = landscape.get("high_failure_branches") or []
        unexplored_tags = [str(tag).strip().lower() for tag in (landscape.get("unexplored_branch_tags") or []) if str(tag).strip()]
        if not weak_branches or not unexplored_tags:
            return design

        current_tags = set(self._extract_design_branch_tags(design))
        weak_tags = set(weak_branches[0].get("branch_tags") or [])
        if not current_tags or not weak_tags or not (current_tags & weak_tags):
            return design

        replacement_tag = self._pick_replacement_branch_tag(design.architecture_type, unexplored_tags)
        if not replacement_tag:
            return design

        rationale = design.design_rationale or ""
        note = (
            f" Redesign guardrail noted overlap with repeatedly weak branch tags; "
            f"consider unexplored strategy `{replacement_tag}` if it remains scientifically compatible."
        )
        if note.strip() not in rationale:
            design.design_rationale = (rationale + note).strip()
        return design

    def _parse_llm_response(
        self,
        response: str,
        config,
    ) -> ArchitectureDesign:
        """Parse LLM response into ArchitectureDesign."""
        import json
        import re

        # Extract JSON from response
        json_match = re.search(r'```json\s*(.*?)\s*```', response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # Try to find raw JSON
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                raise ValueError("No valid JSON found in LLM response")

        data = json.loads(json_str, strict=False)
        raw_architecture_hypotheses = data.get("architecture_hypotheses")
        architecture_hypotheses = self._parse_llm_architecture_hypotheses(
            raw_architecture_hypotheses,
            config,
        )
        data = self._normalize_llm_design_payload(data)

        # Create ArchitectureDesign
        design = ArchitectureDesign()
        design.experiment_name = data.get("experiment_name", "model_v1")
        design.experiment_description = data.get("experiment_description", "")
        design.time_scale = config.time_scale
        design.primary_goal = config.display_goal()
        design.architecture_type = data.get("architecture_type", "pure_data_driven")
        design.conceptual_model = data.get("conceptual_model")
        design.physics_module = data.get("physics_module")
        design.data_driven_model = data.get("data_driven_model")
        design.coupling = data.get("coupling")
        design.module_plan = data.get("module_plan")
        design.requires_custom_model = data.get("requires_custom_model", False)
        design.design_rationale = data.get("design_rationale", data.get("selection_rationale", ""))
        design.architecture_hypotheses = architecture_hypotheses

        design = self._validate_and_fix_design(design, config, llm_generated=True)

        return design

    def _parse_llm_architecture_hypotheses(
        self,
        raw_hypotheses: Any,
        config,
    ) -> List[Dict[str, Any]]:
        """Parse Planner-generated root architecture hypotheses without rule synthesis."""
        if not isinstance(raw_hypotheses, list):
            return []

        hypotheses: List[Dict[str, Any]] = []
        for index, raw in enumerate(raw_hypotheses, start=1):
            if not isinstance(raw, dict):
                continue
            raw_architecture = raw.get("architecture")
            if isinstance(raw_architecture, dict):
                architecture_payload = dict(raw_architecture)
            else:
                architecture_payload = dict(raw)
            candidate_id = str(raw.get("candidate_id") or architecture_payload.get("candidate_id") or "").strip()
            if candidate_id and not architecture_payload.get("candidate_id"):
                architecture_payload["candidate_id"] = candidate_id
            architecture_payload.pop("hypothesis_id", None)
            architecture_payload.pop("policy_prior", None)
            architecture_payload.pop("description", None)
            architecture_payload.pop("rationale", None)
            architecture_payload = self._normalize_llm_design_payload(architecture_payload)
            hypothesis_design = ArchitectureDesign.from_dict(architecture_payload)
            hypothesis_design.time_scale = config.time_scale
            hypothesis_design.primary_goal = config.display_goal()
            hypothesis_design = self._validate_and_fix_design(hypothesis_design, config, llm_generated=True)
            hypotheses.append(
                {
                    "hypothesis_id": str(raw.get("hypothesis_id") or f"h{index}").strip() or f"h{index}",
                    "architecture": hypothesis_design.to_dict(),
                    "policy_prior": self._clamp01(raw.get("policy_prior", 0.5)),
                    "description": str(raw.get("description") or raw.get("rationale") or "planner architecture hypothesis"),
                    "rationale": raw.get("rationale"),
                }
            )
            if candidate_id:
                hypotheses[-1]["candidate_id"] = candidate_id
            if raw.get("selection_evidence") is not None:
                hypotheses[-1]["selection_evidence"] = raw.get("selection_evidence")
            if raw.get("memory_override_reason") is not None:
                hypotheses[-1]["memory_override_reason"] = raw.get("memory_override_reason")
        return hypotheses

    def _normalize_llm_design_payload(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Accept compact semantic planner output and convert it to the internal design shape."""
        if "architecture_family" not in data and "data_driven_backbone" not in data:
            return data

        architecture_type = str(
            data.get("architecture_family")
            or data.get("architecture_type")
            or "pure_data_driven"
        ).strip()
        data_driven_backbone = self._component_identifier(data.get("data_driven_backbone"))
        conceptual_module = self._component_identifier(data.get("conceptual_module"))
        physics_module = self._component_identifier(data.get("physics_module"))
        coupling_strategy = canonical_component_token(data.get("coupling_strategy"))

        conceptual_model_payload = {"enabled": False}
        if conceptual_module:
            conceptual_model_payload = {"enabled": True, "model_type": conceptual_module}

        physics_module_payload = {"enabled": False}
        if physics_module:
            physics_module_payload = {"enabled": True, "module_type": physics_module}

        data_driven_payload = None
        if data_driven_backbone:
            data_driven_payload = {
                "model_type": data_driven_backbone,
                "description": "LLM-selected data-driven backbone",
                "inputs": [
                    {
                        "source": "meteorological_forcings",
                        "variables": ["prcp(mm/day)", "tmax(C)", "tmin(C)", "srad(W/m2)", "vp(Pa)"],
                    },
                    {
                        "source": "static_attributes",
                        "variables": ["elev_mean", "slope_mean", "area_gages2", "aridity"],
                    },
                ],
            }

        coupling_payload = None
        if coupling_strategy:
            coupling_payload = {"strategy": coupling_strategy}
            if data.get("coupling_level") is not None:
                coupling_payload["level"] = data.get("coupling_level")
            if data.get("coupling_object") is not None:
                coupling_payload["object"] = data.get("coupling_object")
            if data.get("coupling_constraint_type") is not None:
                coupling_payload["constraint_type"] = data.get("coupling_constraint_type")

        module_plan = {
            "selected_module_ids": list(data.get("selected_module_ids") or []),
            "generation_mode": data.get("generation_mode"),
            "selection_rationale": data.get("selection_rationale"),
            "selection_evidence": data.get("selection_evidence"),
            "memory_override_reason": data.get("memory_override_reason"),
            "novel_components": list(data.get("novel_components") or []),
        }
        candidate_id = str(data.get("candidate_id") or "").strip()
        if candidate_id:
            module_plan["candidate_id"] = candidate_id

        return {
            "experiment_name": data.get("experiment_name") or "model_v1",
            "experiment_description": data.get("experiment_description") or data.get("selection_rationale") or "",
            "architecture_type": architecture_type,
            "conceptual_model": conceptual_model_payload,
            "physics_module": physics_module_payload,
            "data_driven_model": data_driven_payload,
            "coupling": coupling_payload,
            "module_plan": module_plan,
            "requires_custom_model": data.get("requires_custom_model", architecture_type.strip().lower() == "physics_guided"),
            "design_rationale": data.get("design_rationale") or data.get("selection_rationale") or "",
        }

    def _component_identifier(self, value: Any) -> str:
        """Extract the executable component id/name from noisy planner fields."""
        if not component_identity(
            value,
            "model_type",
            "module_type",
            "strategy",
            "id",
            "model_id",
            "module_id",
            "type",
            "name",
        ):
            return ""
        if isinstance(value, dict):
            for key in ("model_type", "module_type", "strategy", "id", "model_id", "module_id", "type", "name"):
                if key not in value:
                    continue
                candidate = self._component_identifier(value.get(key))
                if candidate:
                    return candidate
            return component_identity(value)
        if isinstance(value, (list, tuple, set)):
            for item in value:
                candidate = self._component_identifier(item)
                if candidate:
                    return candidate
            return ""
        text = str(value).strip()
        if text.lower().replace("-", "_").startswith(("dd.", "cm.", "cpl.", "phy.")):
            return canonical_component_token(text)
        return text

    def _clamp01(self, value: Any) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, numeric))

    def _normalize_model_component(
        self,
        component: Optional[Dict[str, Any]],
        type_key: str,
    ) -> Dict[str, Any]:
        """Keep only executable model/module identity."""
        if not isinstance(component, dict):
            identifier = self._component_identifier(component)
            return {"enabled": bool(identifier), type_key: identifier} if identifier else {"enabled": False}

        identifier = self._component_identifier(component)
        enabled = bool(identifier) and component.get("enabled") is not False
        normalized: Dict[str, Any] = {"enabled": enabled}
        if identifier:
            normalized[type_key] = identifier
        description = component.get("description")
        if isinstance(description, str) and description.strip():
            normalized["description"] = description.strip()
        if "inputs" in component:
            normalized["inputs"] = component["inputs"]
        return normalized

    def _attach_module_plan(self, design: ArchitectureDesign, task: Optional[Task] = None) -> ArchitectureDesign:
        """Attach reusable module selections to the design."""
        architecture_stub = {
            "architecture": {
                "type": design.architecture_type,
                "conceptual_model": design.conceptual_model,
                "physics_module": design.physics_module,
                "data_driven_model": design.data_driven_model,
                "coupling": design.coupling,
                "module_plan": design.module_plan or {},
            }
        }
        dataset_summary = self._get_dataset_capability_summary(task) if task is not None else {}
        dynamic_inputs = list(dataset_summary.get("dynamic_inputs") or []) if task is not None else None
        static_attributes = list(dataset_summary.get("static_attributes") or []) if task is not None else None
        module_plan = self._module_registry.build_module_plan(
            architecture_stub,
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )
        if module_plan:
            previous_plan = dict(design.module_plan or {})
            selected_module_ids = list(module_plan.get("selected_modules") or [])
            previous_selected = list(
                previous_plan.get("selected_module_ids")
                or previous_plan.get("selected_modules")
                or []
            )
            if previous_selected:
                merged_selected: List[str] = []
                for module_id in [*previous_selected, *selected_module_ids]:
                    module_id = str(module_id).strip()
                    if module_id and module_id not in merged_selected:
                        merged_selected.append(module_id)
                selected_module_ids = merged_selected
            design.module_plan = {
                "selected_module_ids": selected_module_ids,
                "generation_mode": module_plan.get("generation_mode"),
                "selection_rationale": module_plan.get("selection_rationale"),
                "novel_components": list(module_plan.get("missing_module_ids") or []),
            }
            for key in ("candidate_id", "canonical_candidate_key", "candidate_projection", "memory_override_reason"):
                if key in previous_plan:
                    design.module_plan[key] = previous_plan[key]
            for key in ("physics_module_type", "coupling_constraint_type"):
                value = component_identity(module_plan.get(key), key)
                if value:
                    design.module_plan[key] = value
        return design

    def _collect_design_semantic_issues(self, design: ArchitectureDesign) -> List[str]:
        issues: List[str] = []
        architecture_type = str(design.architecture_type or "").strip().lower()
        conceptual_type = component_identity(design.conceptual_model, "model_type")
        physics_type = component_identity(design.physics_module, "module_type", "model_type")
        data_driven_type = component_identity(design.data_driven_model, "model_type")
        coupling_strategy = component_identity(design.coupling, "strategy")
        coupling_level = component_identity((design.coupling or {}).get("level"), "level")
        coupling_object = component_identity((design.coupling or {}).get("object"), "object")

        if architecture_type == "pure_conceptual":
            if not conceptual_type:
                issues.append("pure_conceptual architecture requires an explicit conceptual model")

        if architecture_type == "pure_data_driven":
            if not data_driven_type:
                issues.append("pure_data_driven architecture requires an explicit data-driven model")
            for runtime_issue in self.model_registry.model_runtime_issues(data_driven_type):
                issues.append(runtime_issue)

        if architecture_type == "hybrid":
            if not data_driven_type:
                issues.append("hybrid architecture requires an explicit data-driven model")
            if not conceptual_type:
                issues.append("hybrid architecture requires an explicit conceptual model")
            if not coupling_strategy:
                issues.append("hybrid architecture requires an explicit coupling strategy")
            elif coupling_strategy in INTERNAL_COUPLING_STRATEGIES:
                issues.append(f"{coupling_strategy} is only valid for physics_guided architectures")
            elif coupling_strategy not in HYBRID_COUPLING_STRATEGIES:
                issues.append(f"{coupling_strategy} is not a valid hybrid coupling strategy")
            if coupling_strategy == "serial_cascade" and not conceptual_type:
                issues.append("serial_cascade requires a conceptual model that provides conceptual outputs/states")

        if architecture_type == "physics_guided":
            if not data_driven_type:
                issues.append("physics_guided architecture requires an explicit data-driven model")
            if not coupling_strategy:
                issues.append("physics_guided architecture requires an explicit coupling strategy")
            elif coupling_strategy in HYBRID_COUPLING_STRATEGIES:
                issues.append(f"{coupling_strategy} is only valid for hybrid architectures")
            elif coupling_strategy not in INTERNAL_COUPLING_STRATEGIES:
                issues.append(f"{coupling_strategy} is not a valid physics-guided coupling strategy")

        issues.extend(
            validate_coupling_constraints(
                architecture_type=architecture_type,
                strategy=coupling_strategy,
                data_driven_type=data_driven_type,
                conceptual_type=conceptual_type,
                physics_type=physics_type,
                level=coupling_level,
                obj=coupling_object,
            )
        )

        return list(dict.fromkeys(issues))

    def _collect_retry_preservation_issues(
        self,
        design: ArchitectureDesign,
        previous_invalid_design: Optional[ArchitectureDesign],
        previous_issues: List[str],
        search_space: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        if previous_invalid_design is None or not previous_issues:
            return []

        previous_architecture = previous_invalid_design.to_dict()
        policies = [
            semantic_issue_to_replan_policy(issue, previous_architecture)
            for issue in previous_issues
        ]
        stable_labels: Dict[str, str] = {}
        for policy in policies:
            for item in policy.get("stable_fields") or []:
                if "=" not in item:
                    continue
                label, value = item.split("=", 1)
                stable_labels[label] = value
        if not stable_labels:
            return []

        current_values = {
            "architecture_family": str(design.architecture_type or "").strip().lower(),
            "data_driven_backbone": component_identity(design.data_driven_model, "model_type"),
            "conceptual_module": component_identity(design.conceptual_model, "model_type"),
            "physics_module": component_identity(design.physics_module, "module_type", "model_type"),
            "coupling_strategy": component_identity(design.coupling, "strategy"),
            "coupling_level": component_identity((design.coupling or {}).get("level"), "level"),
            "coupling_object": component_identity((design.coupling or {}).get("object"), "object"),
            "coupling_constraint_type": component_identity((design.coupling or {}).get("constraint_type"), "constraint_type"),
        }
        issues: List[str] = []
        # coupling_strategy, coupling_level, coupling_object are a logical tuple.
        # If the coupling_strategy changed between attempts, allow level/object
        # to change too — even when coupling_strategy was in fields_to_change
        # (and therefore absent from stable_labels).  The previous-design values
        # are the authoritative reference for "what changed."
        previous_coupling_strategy = component_identity(
            (previous_invalid_design.to_dict().get("coupling") or {}).get("strategy"),
            "strategy",
        )
        current_coupling_strategy = current_values.get("coupling_strategy", "")
        coupling_strategy_changed = (
            bool(previous_coupling_strategy)
            and bool(current_coupling_strategy)
            and previous_coupling_strategy != current_coupling_strategy
        )
        coupling_relaxed_labels = {"coupling_level", "coupling_object"} if coupling_strategy_changed else set()
        if self._design_has_valid_search_candidate_id(design, search_space):
            coupling_relaxed_labels.update(current_values.keys())
        for label, previous_value in stable_labels.items():
            current_value = current_values.get(label, "")
            if previous_value and current_value != previous_value:
                if label in coupling_relaxed_labels:
                    continue
                issues.append(
                    f"retry must preserve {label}={previous_value}; change only fields named by the semantic error"
                )

        return issues

    def _candidate_memory_guidance_issues(
        self,
        candidate: Dict[str, Any],
        *,
        subject: str,
        override_reason: str = "",
    ) -> List[str]:
        if not candidate_requires_memory_override(candidate):
            return []
        if str(override_reason or "").strip():
            return []
        status = candidate_memory_status(candidate)
        guidance = candidate.get("memory_guidance") if isinstance(candidate.get("memory_guidance"), dict) else {}
        return [
            f"{subject} selects a {status} memory candidate `{candidate.get('candidate_id') or '-'}`; "
            "choose a novel_applicable/neutral candidate or provide memory_override_reason that explains "
            f"what changed scientifically. Memory guidance: {guidance.get('selection_guidance') or '-'}"
        ]

    def _memory_override_reason_from_design(self, design: ArchitectureDesign) -> str:
        module_plan = design.module_plan if isinstance(design.module_plan, dict) else {}
        for key in ("memory_override_reason", "selection_evidence", "selection_rationale"):
            value = module_plan.get(key)
            if isinstance(value, str) and value.strip():
                if key == "selection_rationale" and "override" not in value.lower():
                    continue
                return value.strip()
        if isinstance(design.design_rationale, str) and "override" in design.design_rationale.lower():
            return design.design_rationale.strip()
        return ""

    def _design_has_valid_search_candidate_id(
        self,
        design: ArchitectureDesign,
        search_space: Optional[Dict[str, Any]],
    ) -> bool:
        candidate_id = self._design_candidate_id(design)
        if not candidate_id:
            return False
        return self._find_search_candidate_by_id(candidate_id, search_space or {}) is not None

    def _extract_design_branch_tags(self, design: ArchitectureDesign) -> List[str]:
        tags: List[str] = []
        for value in [
            (design.conceptual_model or {}).get("model_type"),
            (design.physics_module or {}).get("module_type"),
            (design.data_driven_model or {}).get("model_type"),
            (design.coupling or {}).get("strategy"),
            (design.coupling or {}).get("level"),
            (design.coupling or {}).get("object"),
            (design.coupling or {}).get("constraint_type"),
        ]:
            if value:
                normalized = str(value).strip().lower()
                if normalized and normalized not in tags:
                    tags.append(normalized)
        return tags

    def _pick_replacement_branch_tag(
        self,
        architecture_type: str,
        unexplored_tags: List[str],
    ) -> Optional[str]:
        preferred_pool: List[str]
        if architecture_type == "physics_guided":
            preferred_pool = INTERNAL_COUPLING_STRATEGIES
        else:
            preferred_pool = HYBRID_COUPLING_STRATEGIES

        for tag in unexplored_tags:
            if tag in preferred_pool:
                return tag
        return None

    def _default_fusion_method(self, strategy: str) -> str:
        mapping = {
            "residual_correction": "add",
            "parallel_fusion": "weighted_sum",
            "serial_cascade": "concat",
            "physics_constraint_loss": "loss_regularization",
            "differentiable_embedding": "concat",
            "dynamic_parameterization": "parameter_projection",
        }
        return mapping.get(strategy, "add")

    def _normalize_coupling_config(
        self,
        coupling: Optional[Dict[str, Any]],
        architecture_type: str,
    ) -> Optional[Dict[str, Any]]:
        """Normalize coupling schema and infer new fields from strategy."""
        return normalize_coupling_config(coupling, architecture_type)

    def _validate_and_fix_design(
        self,
        design: ArchitectureDesign,
        config,
        llm_generated: bool = False,
    ) -> ArchitectureDesign:
        """Normalize fields and apply only minimal semantic guardrails."""
        architecture_type = str(design.architecture_type or "").strip().lower()
        if architecture_type not in MODEL_TYPES:
            architecture_type = "pure_data_driven"
        design.architecture_type = architecture_type

        design.coupling = self._normalize_coupling_config(design.coupling, design.architecture_type)
        design.conceptual_model = self._normalize_model_component(design.conceptual_model, "model_type")
        design.physics_module = self._normalize_model_component(design.physics_module, "module_type")
        if design.data_driven_model:
            design.data_driven_model = self._normalize_model_component(design.data_driven_model, "model_type")

        if design.architecture_type == "pure_data_driven":
            design.conceptual_model = {"enabled": False}
            design.physics_module = {"enabled": False}
            design.coupling = None
        else:
            if design.data_driven_model and (design.data_driven_model.get("model_type") or ""):
                design.data_driven_model["model_type"] = str(design.data_driven_model.get("model_type")).strip()
            if design.conceptual_model and (design.conceptual_model.get("model_type") or ""):
                design.conceptual_model["enabled"] = True
            if design.physics_module and (design.physics_module.get("module_type") or ""):
                design.physics_module["enabled"] = True
            if design.architecture_type == "physics_guided":
                design.requires_custom_model = True

        design.coupling = self._normalize_coupling_config(design.coupling, design.architecture_type)

        return design

    async def _design_graph_architecture(
        self, task: Task, *, max_retries: Optional[int] = None,
    ) -> ArchitectureDesign:
        constraints = task.config.constraints
        # Check source scope before any auxiliary graph-history file is read.
        experiment_protocol_from_constraints(constraints)
        space = constraints.get("architecture_search_space") or {}
        if space.get("representation") != "hydrograph":
            space = build_graph_search_space(
                module_registry=self._module_registry,
                dataset_summary=self._get_dataset_capability_summary(task),
                options=constraints["graph_search"],
            )
            constraints["architecture_search_space"] = space
        search_tree = self._load_search_tree_from_constraint(task, constraints)
        relation_enabled = (constraints["graph_search"].get("proposal_relations") or {}).get("enabled")
        relation_frontier = None
        if relation_enabled:
            from hydroautoscientist.experimentation.mechanism_graph.proposal_relations import (
                prepare_graph_relations, restrict_graph_relations,
            )

            relation_frontier = prepare_graph_relations(
                search_space=space, module_registry=self._module_registry,
                dataset_summary=self._get_dataset_capability_summary(task), options=constraints["graph_search"],
                excluded_hashes={architecture_graph_hash(node.get("architecture") or {})
                                 for node in (search_tree.get("nodes") or {}).values()},
            )
            constraints["graph_proposal_relations"] = relation_frontier
        frontier = constraints.get("planner_graph_candidate_ids")
        if frontier is None and relation_frontier is not None:
            frontier = relation_frontier["candidate_ids"]
        candidates = [item for item in space["available_candidates"]
                      if frontier is None or item["candidate_id"] in frontier]
        if not candidates:
            raise ValueError("Graph search frontier is exhausted")
        replan_reference = freeze_graph_replan_reference(search_tree, constraints.get("planner_replan_context") or {})
        policy = constraints["graph_search"].get("selection_policy", "llm")
        from hydroautoscientist.search.graph_trial_challenge import (
            build_trial_packet, challenge_prompt, load_local_reference,
            shared_trial_prompt, validate_challenge,
        )

        reference = load_local_reference(task)
        trial_packet = build_trial_packet(reference, search_tree) if reference else None
        condition_options = constraints["graph_search"].get("condition_profiles") or {}
        condition_profiles = None
        if condition_options:
            from hydroautoscientist.search.condition_trial import load_condition_profiles

            if trial_packet is None or condition_options.get("mode") not in {"ordinary", "conditional"}:
                raise ValueError("Condition profiles require a measured local trial packet and a declared mode")
            condition_profiles = load_condition_profiles(condition_options, trial_packet)
            trial_packet["condition_profiles"] = condition_profiles
        challenge_enabled = constraints["graph_search"].get("trial_comparison") == "incumbent_challenge"
        if challenge_enabled and (trial_packet is None or policy != "llm"):
            raise ValueError("Incumbent trial comparison requires local reference evidence and LLM selection")
        batch_size = constraints["graph_search"].get("hypothesis_batch_size", 1)
        if type(batch_size) is not int or batch_size not in {1, 3}:
            raise ValueError("Graph hypothesis batch size must be 1 or 3")
        if batch_size > 1 and (not challenge_enabled or condition_profiles is not None):
            raise ValueError("Graph hypothesis batches require the existing challenge without condition claims")
        trial_challenge = None
        if trial_packet is not None:
            constraints["graph_local_trial_packet"] = trial_packet
        experience_options = constraints["graph_search"].get("graph_experience") or {}
        source_packet = {}
        if (relation_enabled or (policy == "llm" and experience_options.get("mode"))) and experience_options.get("source_path"):
            source_path = get_settings().resolve_project_path(experience_options["source_path"])
            source_bytes = source_path.read_bytes()
            if hashlib.sha256(source_bytes).hexdigest() != experience_options.get("source_sha256"):
                raise ValueError("Graph experience source must match its pinned checksum")
            source_packet = json.loads(source_bytes)
        relation_packet = None
        if relation_frontier is not None:
            relation_frontier = restrict_graph_relations(relation_frontier, [row["candidate_id"] for row in candidates])
            constraints["graph_proposal_relations"] = relation_frontier
            relation_packet = build_graph_relation_experience(
                tree=search_tree, candidates=candidates, relations=relation_frontier["relations"],
                basin_profile=constraints.get("basin_regime_profile") or {},
                data=task.config.data_config.model_dump(mode="json"), task_id=task.id, source_packet=source_packet,
            )
            constraints["graph_relation_experience"] = relation_packet
        self._last_design_trace = []
        if policy == "catalog_order":
            selected = candidates[0]
            rationale = "Ordinary catalog-order baseline; no experience-based ranking."
        elif policy in {"uniform", "prototype_sampling", "relation_neutral", "relation_frozen", "relation_updated"}:
            from hydroautoscientist.search.graph_baselines import sample_graph_candidate

            options = constraints["graph_search"]
            profile = constraints.get("basin_regime_profile") or {}
            basin_id = (profile.get("continuous_basin_representation") or {}).get("basin_id") or profile.get("basin_id") or task.id
            observed_iteration = max(
                [int(constraints.get("current_iteration") or 0)]
                + [int(attempt.get("iteration") or 0)
                   for node in (search_tree.get("nodes") or {}).values()
                   for attempt in node.get("training_attempts") or []]
            )
            sampling_options = dict(seed=int(options.get("sampling_seed", constraints.get("seed_override") or 0)),
                selection_key=json.dumps([basin_id, observed_iteration], ensure_ascii=False),
                memory_packet=constraints.get("memory_evidence_packet") or {},
                prior_fraction=float(options.get("prior_fraction", 0.5)))
            if policy.startswith("relation_"):
                from hydroautoscientist.search.graph_relation_policy import sample_graph_relation

                if relation_packet is None:
                    raise ValueError("Relation selection requires graph_search.proposal_relations.enabled")
                selected, sampling = sample_graph_relation(candidates=candidates,
                    root_ids=relation_frontier["root_ids"], pairs=relation_packet["pairs"],
                    mode=policy.removeprefix("relation_"), **sampling_options)
                sampling["selection_probability"] = next(row["probability"] for row in sampling["distribution"]
                    if row["candidate_id"] == selected["candidate_id"])
            else:
                selected, sampling = sample_graph_candidate(candidates, policy=policy, **sampling_options)
            constraints["graph_proposal_sampling"] = sampling
            self._last_design_trace.append({"status": "selected", **sampling})
            rationale = (
                f"{policy} proposal from {len(candidates)} currently available graphs; "
                f"selection probability {sampling['selection_probability']:.6g}. "
                "Prototype support is a coarse historical prior, not evidence for this graph's physical mechanism. "
                "Retain the original architecture-specific training and feedback service."
            )
        elif policy == "llm":
            rows = [{**{key: item.get(key) for key in (
                "candidate_id", "data_driven_backbone", "coupling_strategy",
                "selected_module_ids", "process_chains", "graph_edges",
                "historical_memory_status", "memory_policy", "graph_derivations",
            )}, **({"interface_description": item["interface_description"]}
                    if item.get("interface_description") else {})} for item in candidates]
            prompt = self._augment_prompt_with_context(task,
                f"Select the next coupling graph for {task.config.display_goal()}.\n"
                f"Research notes: {task.config.research_notes or ''}\n"
                f"Explored models: {self._build_explored_architectures_text(task)}\n"
            )
            prompt += (
                "\nNative graph search: legacy one-module slots do not define graph identity. "
                "Compare the actual modules and connections below. Every selected architecture "
                "will have its own training and tuning opportunity. Explain which prior evidence "
                "or local feedback affects this choice and its limitations. "
                "Graph derivations identify the exact parent and actual changes. A proposal's "
                "relevance to a diagnosed failure does not prove its physical cause or benefit. "
                "Do not generate code or a graph. Return ONLY JSON with candidate_id and rationale.\n"
                + json.dumps(rows, ensure_ascii=False, default=str)
            )
            if relation_packet is not None:
                shared_support = [
                    {key: pair[key] for key in ("parent_candidate", "child_candidate", "support")}
                    for pair in relation_packet["pairs"]
                    if any(item["status"] == "analogical_support" for item in pair["support"].values())
                ]
                prompt += (
                    "\nShared legal proposal relations (both ends untried; no measured target parent score):\n"
                    + json.dumps(relation_frontier["relations"], ensure_ascii=False, default=str)
                    + "\nSame raw graph-edit observations available to every relation comparison arm:\n"
                    + json.dumps(relation_packet["raw_cases"], ensure_ascii=False, default=str)
                    + "\nThese relations are possible edits, not executed paired target experiments. "
                    "Do not infer the quality of an untrained target parent or an equal effect across architectures.\n"
                    + "\nShared edit-matching and distance-tool outputs (source-only and source-plus-local); "
                    "these are uncertain analogies, not target gain predictions. Unlisted pairs have no comparable support:\n"
                    + json.dumps(shared_support, ensure_ascii=False, default=str)
                )
            if experience_options.get("mode"):
                packet = build_graph_experience_context(
                    tree=search_tree, candidates=candidates,
                    basin_profile=constraints.get("basin_regime_profile") or {},
                    data=task.config.data_config.model_dump(mode="json"), task_id=task.id,
                    source_packet=source_packet, mode=experience_options["mode"],
                    replan_reference=replan_reference,
                )
                constraints["graph_experience_context"] = packet
                prompt += (
                    "\nGraph-edit trial records available to all comparison arms:\n"
                    + ("Same raw records already provided above." if relation_packet is not None else
                       json.dumps(packet["raw_cases"], ensure_ascii=False, default=str))
                    + "\nExplicit current redesign reference (may involve several changes):\n"
                    + json.dumps(packet["replan_reference"], ensure_ascii=False, default=str)
                    + "\nThese are architecture-training comparisons, not unique physical causes. "
                    "Unequal-stage observations do not establish final architecture quality. "
                )
                if any(support.get("status") == "analogical_support"
                       for support in packet["candidate_support"].values()):
                    displayed_support = packet["candidate_support"]
                    if experience_options["mode"] in {"interface", "interface_frozen"}:
                        prompt += (
                            "\nInterface matching treats an additive registered outlet water-balance "
                            "proxy penalty as the same operation only after its existing physical-Q "
                            "conversion. Different prediction heads and other graph connections remain "
                            "context, not equal effects. A single distant source gives no target gain "
                            "guarantee; its observed range is not an uncertainty interval. "
                            "Only supported entries are listed; all other candidates have unknown support.\n"
                        )
                        displayed_support = {key: value for key, value in displayed_support.items()
                                             if value.get("status") == "analogical_support"}
                    prompt += (
                        "\nComputed graph-edit experience: match the actual connection change, "
                        "parent neighborhood, training stage and data contract; weight analogous "
                        "basins by full 14D distance. Negative observations retain their sign. "
                        "Use this as uncertain advice. All candidates remain available, and absent "
                        "support is not evidence of failure.\n"
                        + json.dumps(displayed_support, ensure_ascii=False, default=str)
                    )
            case_options = constraints["graph_search"].get("historical_graph_cases") or {}
            if case_options.get("mode"):
                case_path = get_settings().resolve_project_path(case_options["source_path"])
                case_bytes = case_path.read_bytes()
                if hashlib.sha256(case_bytes).hexdigest() != case_options.get("source_sha256"):
                    raise ValueError("Historical graph cases must match their pinned checksum")
                parent_node = (search_tree.get("nodes") or {}).get(replan_reference.get("parent_node_id")) or {}
                case_packet = build_graph_case_context(
                    source_packet=json.loads(case_bytes), candidates=candidates,
                    query_vector=(constraints.get("basin_representation") or {}).get("continuous_embedding") or {},
                    parent_architecture=parent_node.get("architecture"), mode=case_options["mode"],
                )
                constraints["historical_graph_case_context"] = case_packet
                prompt += graph_case_prompt(case_packet)
            if trial_packet is not None:
                prompt += shared_trial_prompt(trial_packet)
            if challenge_enabled:
                prompt += challenge_prompt(len(candidates))
            if condition_profiles is not None and condition_options["mode"] == "conditional":
                from hydroautoscientist.search.condition_trial import condition_claim_prompt

                if not challenge_enabled:
                    raise ValueError("Conditional claims extend the existing incumbent trial comparison")
                prompt += condition_claim_prompt()
            by_id = {item["candidate_id"]: item for item in candidates}
            protocol = experiment_protocol_from_constraints(constraints)
            temperature = protocol.planner_temperature if protocol.enabled and protocol.planner_temperature is not None else 0.3
            for attempt in range(1, self._resolve_max_retries(task, max_retries) + 1):
                request_options = {}
                if constraints["graph_search"].get("proposal_max_tokens"):
                    request_options["max_tokens"] = int(constraints["graph_search"]["proposal_max_tokens"])
                response = await self.llm_client.chat(
                    messages=[{"role": "system", "content": "Select a registered hydrologic computation graph using the provided scientific evidence."},
                              {"role": "user", "content": prompt}], temperature=temperature,
                    **request_options,
                )
                if constraints["graph_search"].get("record_proposal_response"):
                    self._last_design_trace.append({"attempt": attempt, "status": "raw_graph_proposal",
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "response": str(response)})
                try:
                    raw = str(response).strip()
                    if raw.startswith("```"):
                        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                    choice = json.loads(raw)
                    selected = by_id[choice["candidate_id"]]
                    rationale = str(choice["rationale"]).strip()
                    if not rationale:
                        raise ValueError("rationale is empty")
                    if challenge_enabled:
                        trial_challenge = validate_challenge(choice, candidates, trial_packet)
                        if condition_profiles is not None and condition_options["mode"] == "conditional":
                            from hydroautoscientist.search.condition_trial import validate_condition_claim

                            trial_challenge["condition_claim"] = validate_condition_claim(choice, condition_profiles)
                    self._last_design_trace.append({"attempt": attempt, "status": "selected", "candidate_id": selected["candidate_id"]})
                    break
                except (ValueError, KeyError, TypeError) as exc:
                    self._last_design_trace.append({"attempt": attempt, "status": "invalid_graph_selection", "error": str(exc)})
                    prompt += f"\nPrevious response was invalid: {exc}. Select one listed candidate_id."
            else:
                raise ValueError("Planner did not select a valid graph candidate")
        else:
            raise ValueError(f"Unsupported graph selection policy: {policy}")
        design = ArchitectureDesign.from_dict(candidate_architecture(selected))
        if trial_challenge is not None:
            design.hydrograph_execution["trial_challenge"] = trial_challenge
        if replan_reference and replan_reference["parent_graph_hash"] != selected["canonical_graph_hash"]:
            design.hydrograph_execution["graph_replan_transition"] = deepcopy(replan_reference)
        design.experiment_name = selected["candidate_id"][:30]
        design.design_rationale = rationale
        design.time_scale = task.config.time_scale
        design.primary_goal = task.config.display_goal()
        design.architecture_hypotheses = [{
            "hypothesis_id": selected["candidate_id"], "candidate_id": selected["candidate_id"],
            "architecture": design.to_dict(), "policy_prior": 1.0,
            "description": rationale, "rationale": rationale,
        }]
        if batch_size > 1:
            # The old search tree already sweeps sibling hypotheses. Preserve
            # the preferred graph, then register its validated alternatives;
            # no new graph score or training scheduler is introduced here.
            alternatives = sorted((row for row in trial_challenge["comparisons"]
                if row["candidate_id"] != selected["candidate_id"]), key=lambda row: row["candidate_id"])
            for comparison in alternatives:
                candidate = by_id[comparison["candidate_id"]]
                alternative = ArchitectureDesign.from_dict(candidate_architecture(candidate))
                claim = deepcopy(trial_challenge)
                claim["selected_candidate_id"] = candidate["candidate_id"]
                alternative.hydrograph_execution["trial_challenge"] = claim
                if replan_reference and replan_reference["parent_graph_hash"] != candidate["canonical_graph_hash"]:
                    alternative.hydrograph_execution["graph_replan_transition"] = deepcopy(replan_reference)
                alternative.experiment_name = candidate["candidate_id"][:30]
                alternative.design_rationale = comparison["why_worth_trial"]
                alternative.time_scale = task.config.time_scale
                alternative.primary_goal = task.config.display_goal()
                design.architecture_hypotheses.append({
                    "hypothesis_id": candidate["candidate_id"], "candidate_id": candidate["candidate_id"],
                    "architecture": alternative.to_dict(), "policy_prior": 0.5,
                    "description": alternative.design_rationale, "rationale": alternative.design_rationale,
                })
        return design

    async def execute(self, task: Task) -> AgentResult:
        """
        Execute architecture design for a task.

        Parameters
        ----------
        task : Task
            The task to design architecture for.

        Returns
        -------
        AgentResult
            Architecture design result with YAML and design data.
        """
        if not self.validate_input(task):
            return AgentResult(
                success=False,
                data={},
                message="Task is not valid for Planner agent: missing task_type or time_scale"
            )

        try:
            # Design architecture
            self._record_common_start_event(
                task,
                "execute_entered",
                self._shared_common_start_cache_path(task),
            )
            design = await self.design_architecture(task)

            # Convert to YAML
            yaml_str = design.to_yaml()
            candidate_actions = self._build_candidate_actions(task, design.to_dict())
            architecture_hypotheses = list(getattr(design, "architecture_hypotheses", None) or [])
            if not architecture_hypotheses:
                architecture_hypotheses = self._fallback_architecture_hypotheses_from_design(design)
                design.architecture_hypotheses = architecture_hypotheses
            # Save to task workspace
            if task.workspace_path:
                design_path = ArtifactPaths.for_task(task.workspace_path).architecture_design_path()
                design_path.parent.mkdir(parents=True, exist_ok=True)
                with open(design_path, "w", encoding="utf-8") as f:
                    f.write(yaml_str)
            else:
                design_path = None

            return AgentResult(
                success=True,
                data={
                    "architecture": design.to_dict(),
                    "architecture_yaml": yaml_str,
                    "design_path": str(design_path) if design_path else None,
                    "model_type": design.architecture_type,
                    "planner_trace": self._last_design_trace,
                    "candidate_actions": candidate_actions,
                    "architecture_hypotheses": architecture_hypotheses,
                },
                message=f"Architecture designed: {design.experiment_name} ({design.architecture_type})"
            )

        except Exception as e:
            return AgentResult(
                success=False,
                data={
                    "planner_trace": self._last_design_trace,
                },
                message=f"Architecture design failed: {str(e)}"
            )

    def _fallback_architecture_hypotheses_from_design(self, design: ArchitectureDesign) -> List[Dict[str, Any]]:
        """Wrap a valid single architecture design as root-sweep evidence."""
        raw_id = str(design.experiment_name or design.architecture_type or "planner_single_design").strip()
        hypothesis_id = re.sub(r"[^a-zA-Z0-9_]+", "_", raw_id).strip("_").lower() or "planner_single_design"
        return [
            {
                "hypothesis_id": hypothesis_id,
                "architecture": design.to_dict(),
                "policy_prior": 1.0,
                "description": "single Planner architecture wrapped as a root hypothesis",
                "rationale": design.design_rationale or "Planner returned a valid single architecture design.",
            }
        ]

    def validate_input(self, task: Task) -> bool:
        """Validate task input for planner."""
        return bool(task.config.task_type) and bool(task.config.time_scale)

    def _build_candidate_actions(self, task: Task, architecture: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Build value-guided model actions alongside the architecture design."""
        constraints = task.config.constraints or {}
        replan_context = constraints.get("planner_replan_context") if isinstance(constraints.get("planner_replan_context"), dict) else {}
        evaluator_feedback = {
            "decision": constraints.get("latest_evaluator_decision"),
            "navigator_redesign_request": replan_context.get("navigator_redesign_request"),
            "evaluator_signals": replan_context.get("evaluator_signals"),
        }
        candidate_actions = build_default_candidate_actions(
            architecture=architecture,
            evaluator_feedback=evaluator_feedback,
            historical_success_rates=self._get_value_guided_action_success_rates(task, architecture),
        )
        return filter_candidate_actions_for_search_space(
            candidate_actions,
            architecture=architecture,
            search_space=constraints.get("architecture_search_space"),
        )

    def _get_value_guided_action_success_rates(
        self,
        task: Task,
        architecture: Dict[str, Any],
    ) -> Dict[str, float]:
        """Summarize only the replay scope authorized by the protocol."""
        protocol = experiment_protocol_from_constraints(task.config.constraints)
        historical_memory_mode = (
            protocol.historical_memory_mode
            if protocol.enabled
            else str(
                (task.config.constraints or {}).get("historical_memory_mode")
                or "advisory"
            ).strip().lower()
        )
        memory_scope = protocol.memory_scope if protocol.enabled else "combined"
        if historical_memory_mode == "disabled" or memory_scope == "frozen_vector":
            # Frozen-vector evidence is injected by Navigator from the verified
            # snapshot. Planner must never reopen the unscoped global store.
            return {}

        body = (
            architecture.get("architecture")
            if isinstance(architecture.get("architecture"), dict)
            else architecture
        )
        architecture_family = canonical_component_token(
            body.get("architecture_type")
            or body.get("architecture_family")
            or body.get("type")
        )
        memories: List[ExperienceMemory] = []
        if task.workspace_path is not None:
            memories.append(
                ExperienceMemory(
                    ArtifactPaths.for_task(
                        task.workspace_path
                    ).experiences_path()
                )
            )
        if memory_scope == "combined":
            memory_root = getattr(
                getattr(self, "_memory_store", None),
                "memory_root",
                None,
            )
            if memory_root is not None:
                global_path = Path(memory_root) / "global_experiences.jsonl"
                if not memories or global_path != memories[0].experience_path:
                    memories.append(ExperienceMemory(global_path))

        experiences = load_deduplicated_experiences(memories)
        rates: Dict[str, float] = {}
        for action_type in (
            "fine_tune",
            "local_redesign",
            "add_physics_constraint",
        ):
            matches = []
            for experience in experiences:
                action = str(
                    (experience.get("action") or {}).get("action_type") or ""
                ).strip().lower()
                family = canonical_component_token(
                    (experience.get("architecture") or {}).get(
                        "architecture_family"
                    )
                )
                if action != action_type or (
                    architecture_family and family != architecture_family
                ):
                    continue
                matches.append(experience)
            if matches:
                successes = sum(
                    1
                    for experience in matches
                    if experience.get("outcome_label") in SUCCESS_LABELS
                )
                rates[action_type] = round(successes / len(matches), 4)
        return rates
    async def search_architecture(self, task: Task) -> Dict[str, Any]:
        """Search architecture space (alias for design_architecture)."""
        design = await self.design_architecture(task)
        return design.to_dict()

    async def design_coupling_strategy(self, task: Task) -> str:
        """Design coupling strategy for hybrid models."""
        design = await self.design_architecture(task)
        if design.coupling:
            return design.coupling.get("strategy", "none")
        return "none"

    async def generate_architecture_yaml(self, architecture: Dict[str, Any]) -> str:
        """Generate YAML from architecture dict."""
        design = ArchitectureDesign.from_dict(architecture)
        return design.to_yaml()


class PlaceholderPlannerAgent(PlannerAgent):
    """
    Placeholder implementation that fails fast when a real Planner is unavailable.
    """

    async def design_architecture(self, task: Task) -> ArchitectureDesign:
        """Do not synthesize baseline architectures without Planner reasoning."""
        raise RuntimeError("Architecture design requires a real Planner with LLM access")
