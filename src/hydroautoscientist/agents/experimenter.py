"""
Experimenter Agent implementation.

Responsible for model implementation, configuration generation,
training execution, and result collection.
"""

import copy
import hashlib
import inspect
import math
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ruamel.yaml import YAML

from hydroautoscientist.agents.base import AgentCapability, AgentResult, BaseAgent
from hydroautoscientist.artifacts import ArtifactPaths, RetentionPolicy
from hydroautoscientist.domain.mechanism_graph import architecture_graph_hash
from hydroautoscientist.config.model_registry import get_model_registry
from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.experimentation.config_generator import ConfigGenerator
from hydroautoscientist.experimentation.model_generator import ModelGenerator
from hydroautoscientist.experimentation.model_registrar import ModelRegistrar
from hydroautoscientist.experimentation.module_library import get_module_registry
from hydroautoscientist.experimentation.protocol import experiment_protocol_from_constraints
from hydroautoscientist.experimentation.progressive import (
    apply_full_run_budget_to_config,
    apply_proxy_budget_to_config,
    build_static_check_report,
    normalize_experiment_budget,
)
from hydroautoscientist.experimentation.training_runner import TrainingRunner
from hydroautoscientist.experimentation.study_budget import DuplicateConfigurationError
from hydroautoscientist.experimentation.mechanism_graph.native_training import (
    is_adaptive_graph, prepare_native_graph_training,
)
from hydroautoscientist.experimentation.mechanism_graph.training_parameters import (
    inactive_graph_tuning_parameters,
)
from hydroautoscientist.experimentation.tuning_context import (
    GRAPH_TUNING_INSTRUCTIONS, build_graph_tuning_context,
)
from hydroautoscientist.experimentation.mechanism_graph.runtime_package import (
    hydrograph_publication_report,
    patch_hydrograph_training_config,
    render_hydrograph_model_wrapper,
)
from hydroautoscientist.domain.mechanism_graph import ExecutablePlan
from hydroautoscientist.model_clients.base import LLMClient
from hydroautoscientist.domain.experiment import Experiment, ExperimentStatus
from hydroautoscientist.domain.task import Task
from hydroautoscientist.memory.experience_memory import ExperienceMemory
from hydroautoscientist.memory.workflow_store import GlobalMemoryStore
from hydroautoscientist.skills.loader import get_skill_loader


def _integer_or_none(value):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed


def _learning_rate_sequence(value) -> Dict[int, float]:
    """Normalize either NH sequence ({0: …}) or scalar into {0: …} (clamped)."""

    if isinstance(value, dict):
        first = next(iter(value.values()), None)
        number = float(first) if first is not None else 0.001
    else:
        number = float(value)
    return {0: max(1e-6, min(0.1, number))}


class ExperimenterAgent(BaseAgent):
    """
    Experimenter Agent - Executes model training experiments.

    The Experimenter Agent is responsible for:
    - Checking if models exist in modelzoo
    - Generating custom model code when needed
    - Creating neuralhydrology configuration files
    - Running training and evaluation
    - Collecting and returning results
    """

    name = "experimenter"
    description = "Model implementation and experiment execution agent"
    capabilities = [
        AgentCapability.MODEL_IMPLEMENTATION,
        AgentCapability.CONFIG_GENERATION,
        AgentCapability.TRAINING,
    ]

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
    ):
        self._llm_client = llm_client
        self._settings = get_settings()
        self._skill = get_skill_loader().load_skill("experimenter")
        self._model_generator = ModelGenerator(self._llm_client, self._skill)
        self._config_generator = ConfigGenerator(self._llm_client, self._skill)
        self._training_runner = TrainingRunner()
        self._module_registry = get_module_registry()
        self._memory_store = GlobalMemoryStore(self._settings.workspace_path / "memory")
        self._progress_callback: Optional[Callable[[str], None]] = None

    ALLOWED_FINETUNE_FIELDS = {
        "epochs",
        "learning_rate",
        "hidden_size",
        "batch_size",
        "seq_length",
        "output_dropout",
        "initial_forget_bias",
    }
    DEFAULT_REPEAT_BLOCK_REASON = "Fine-tune suggested no effective configuration change; repeat run skipped."

    @property
    def llm_client(self) -> LLMClient:
        if self._llm_client is None:
            from hydroautoscientist.model_clients.openai_compatible import OpenAICompatibleClient
            self._llm_client = OpenAICompatibleClient(
                provider=self._settings.get_llm_provider_for_agent("experimenter"),
                model=self._settings.get_llm_model_for_agent("experimenter"),
                timeout=self._settings.get_llm_timeout_for_agent("experimenter"),
            )
        return self._llm_client

    @property
    def system_prompt(self) -> str:
        return self._skill.system_prompt

    def set_progress_callback(self, callback: Optional[Callable[[str], None]]) -> None:
        """Set transient progress callback for training/evaluation updates."""
        self._progress_callback = callback

    def _notify_progress(self, message: str) -> None:
        """Emit a compact live-status update when a progress callback is attached."""
        if self._progress_callback:
            self._progress_callback(message)

    def _runtime_cost_since(self, started_at: float) -> Dict[str, float]:
        """Return lightweight wall-clock evidence for value-guided scoring."""
        seconds = max(0.0, time.perf_counter() - started_at)
        return {
            "seconds": round(seconds, 6),
            "minutes": round(seconds / 60.0, 6),
        }

    def _get_architecture_type(self, architecture: Dict[str, Any]) -> str:
        body = architecture.get("architecture", architecture)
        return body.get("architecture_type") or body.get("type") or architecture.get("architecture_type") or "pure_data_driven"

    @staticmethod
    def _hydrograph_execution(architecture: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(architecture, dict):
            return {}
        direct = architecture.get("hydrograph_execution")
        if isinstance(direct, dict) and direct:
            return dict(direct)
        body = architecture.get("architecture")
        nested = body.get("hydrograph_execution") if isinstance(body, dict) else None
        return dict(nested) if isinstance(nested, dict) else {}

    async def check_model_availability(
        self,
        architecture: Dict[str, Any],
    ) -> Dict[str, Any]:
        ModelRegistrar.load_existing_custom_models()
        registry = get_model_registry()
        resolved = registry.resolve_model_for_architecture(architecture)
        model_name = str(resolved.get("model_name") or "")
        if ModelRegistrar.model_exists(model_name):
            resolved.update(
                {
                    "available": True,
                    "needs_custom_model": False,
                    "runtime_available": True,
                    "runtime_issues": [],
                    "reason": f"Validated custom model '{model_name}' is available",
                }
            )
            return resolved

        registry_entry = registry.get_model(model_name)
        architecture_body = (
            architecture.get("architecture")
            if isinstance(architecture.get("architecture"), dict)
            else {}
        )

        module_plan = architecture.get("module_plan") or architecture_body.get("module_plan") or {}
        builtin_plan = (
            str(module_plan.get("generation_mode") or "").strip().lower() == "nh_builtin"
            or str(module_plan.get("assembly_capability") or "").strip().lower() == "nh_builtin"
        )
        rejection_reason = ModelRegistrar.get_rejected_reason(model_name)
        if not builtin_plan and ((registry_entry is not None and registry_entry.is_custom) or rejection_reason):
            resolved.update(
                {
                    "available": False,
                    "needs_custom_model": True,
                    "runtime_available": False,
                    "runtime_issues": [rejection_reason] if rejection_reason else [],
                    "reason": (
                        f"Custom model '{model_name}' is unavailable: "
                        f"{rejection_reason or 'no validated published implementation'}"
                    ),
                }
            )
        return resolved

    async def implement_model(
        self,
        architecture: Dict[str, Any],
        experiment: Optional[Experiment] = None,
    ) -> Dict[str, Any]:
        model_status = await self.check_model_availability(architecture)
        hydrograph_execution = self._hydrograph_execution(architecture)

        if hydrograph_execution and model_status["needs_custom_model"]:
            plan = ExecutablePlan.model_validate(
                hydrograph_execution.get("executable_plan") or {}
            )
            graph_hash = str(
                hydrograph_execution.get("canonical_graph_hash") or ""
            )
            if plan.canonical_graph_hash != graph_hash:
                raise ValueError("HydroGraph execution plan hash mismatch")
            expected_model_name = str(
                hydrograph_execution.get("model_name")
                or model_status.get("model_name")
                or ""
            )
            class_name = str(hydrograph_execution.get("class_name") or "")
            model_code = render_hydrograph_model_wrapper(
                plan=plan,
                class_name=class_name,
            )
            compile(model_code, f"<{expected_model_name}>", "exec")
            validation_report = hydrograph_publication_report(
                hydrograph_execution
            )
            validation_report_path = None
            if experiment and experiment.config_path:
                validation_report_path = (
                    experiment.config_path.parent / "validation_report.json"
                )
                validation_report_path.write_text(
                    json.dumps(validation_report, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            architecture["model_name"] = expected_model_name
            return {
                "model_path": None,
                "blueprint_path": None,
                "validation_report_path": validation_report_path,
                "model_generation_trace_path": None,
                "validation_report": validation_report,
                "model_generation_metadata": {
                    "generation_source": "hydrograph_compiled",
                    "source_label": "hydrograph_compiled",
                    "attempt_count": 1,
                    "used_template": True,
                    "used_module_library": True,
                    "generation_mode": "hydrograph_compiled",
                    "canonical_graph_hash": graph_hash,
                },
                "blueprint": None,
                "class_name": class_name,
                "model_code": model_code,
                "module_plan": architecture.get("module_plan") or {},
                "selected_modules": list(
                    (architecture.get("module_plan") or {}).get(
                        "selected_module_ids",
                        [],
                    )
                ),
                "missing_module_ids": [],
            }

        if not model_status["needs_custom_model"]:
            architecture["model_name"] = model_status["model_name"]
            blueprint = self._model_generator.build_model_blueprint(architecture)
            module_plan = blueprint.module_plan or {}
            generation_source = self._model_generator._module_registry.determine_generation_source(module_plan)
            return {
                "model_path": None,
                "blueprint_path": None,
                "validation_report_path": None,
                "validation_report": None,
                "model_generation_metadata": {
                    "generation_source": generation_source,
                    "source_label": generation_source,
                    "attempt_count": 0,
                    "used_template": False,
                    "used_module_library": generation_source in {"module_library_assembled", "nh_builtin"},
                    "generation_mode": module_plan.get("generation_mode") or "nh_builtin",
                    "selected_module_ids": list(module_plan.get("selected_modules") or []),
                    "missing_module_ids": list(module_plan.get("missing_module_ids") or []),
                },
                "blueprint": None,
                "class_name": None,
                "model_code": None,
                "module_plan": module_plan,
                "selected_modules": blueprint.selected_modules,
            }

        expected_model_name = model_status["model_name"]
        blueprint = self._model_generator.build_model_blueprint(architecture)
        blueprint_path = None
        validation_report_path = None
        generation_trace_path = None
        if experiment and experiment.config_path:
            experiment_dir = experiment.config_path.parent
            blueprint_path = experiment_dir / "model_blueprint.json"
            validation_report_path = experiment_dir / "validation_report.json"
            generation_trace_path = experiment_dir / "model_generation_trace.json"
            blueprint_path.write_text(blueprint.to_json(), encoding="utf-8")

        try:
            _, class_name, model_code = await self._model_generator.generate_model_code(
                architecture,
                max_retries=3,
                trace_path=generation_trace_path,
            )
        except TypeError as exc:
            if "trace_path" not in str(exc):
                raise
            _, class_name, model_code = await self._model_generator.generate_model_code(
                architecture,
                max_retries=3,
            )
        validation_report = self._model_generator.build_validation_report(model_code, blueprint)
        generation_metadata = self._model_generator.last_generation_metadata
        if str(validation_report.get("status") or "").strip().lower() == "failed":
            issues = validation_report.get("issues") or ["unknown static validation error"]
            raise RuntimeError(
                "Generated custom model failed static validation: "
                + "; ".join(str(issue) for issue in issues[:3])
            )

        # Publication is intentionally deferred until the generated code passes
        # the config-aware runtime preflight in execute().
        model_path = None

        architecture["model_name"] = expected_model_name
        if validation_report_path:
            validation_report_path.write_text(json.dumps(validation_report, ensure_ascii=False, indent=2), encoding="utf-8")
        if generation_trace_path and not self._should_keep_model_generation_trace(
            generation_metadata=generation_metadata,
            validation_report=validation_report,
            retention_policy=self._current_retention_policy(),
        ):
            if generation_trace_path.exists():
                generation_trace_path.unlink()
            generation_trace_path = None
        elif generation_trace_path and not generation_trace_path.exists():
            generation_trace_path = None

        return {
            "model_path": model_path,
            "blueprint_path": blueprint_path,
            "validation_report_path": validation_report_path,
            "model_generation_trace_path": generation_trace_path,
            "validation_report": validation_report,
            "model_generation_metadata": generation_metadata,
            "blueprint": blueprint,
            "class_name": class_name,
            "model_code": model_code,
            "module_plan": blueprint.module_plan,
            "selected_modules": blueprint.selected_modules,
            "missing_module_ids": list((blueprint.module_plan or {}).get("missing_module_ids") or []),
        }

    def _current_retention_policy(self) -> RetentionPolicy:
        config = {}
        try:
            config = get_settings().project_config
        except Exception:
            config = {}
        return RetentionPolicy.from_config(config)

    def _should_keep_model_generation_trace(
        self,
        *,
        generation_metadata: Dict[str, Any],
        validation_report: Dict[str, Any],
        retention_policy: RetentionPolicy,
    ) -> bool:
        if retention_policy.retention == "debug":
            return True
        validation_status = str((validation_report or {}).get("status") or "").strip().lower()
        if validation_status and validation_status not in {"passed", "static_passed_runtime_not_run", "skipped"}:
            return True
        if (validation_report or {}).get("issues"):
            return True
        metadata = generation_metadata or {}
        status = str(metadata.get("status") or "").strip().lower()
        source = str(metadata.get("source_label") or metadata.get("generation_source") or "").strip().lower()
        if "fail" in status or "error" in status or "exception" in status:
            return True
        if "repair" in source or "fallback" in source or "repair" in status or "fallback" in status:
            return True
        if int(metadata.get("attempt_count") or 0) > 1:
            return True
        if metadata.get("error") or metadata.get("exception"):
            return True
        return False

    async def _repair_model_after_preflight_failure(
        self,
        architecture: Dict[str, Any],
        implement_result: Dict[str, Any],
        preflight_report: Dict[str, Any],
        generation_trace_path: Optional[Path],
        expected_model_name: str,
    ) -> Optional[Path]:
        issues = preflight_report.get("issues") or ["unknown runtime preflight error"]
        repair_error = "Model preflight failed: " + "; ".join(str(issue) for issue in issues[:5])
        try:
            _, class_name, model_code = await self._model_generator.generate_model_code(
                architecture,
                max_retries=2,
                trace_path=generation_trace_path,
                repair_context={
                    "previous_code": implement_result.get("model_code") or "",
                    "validation_error": repair_error,
                },
            )
        except TypeError as exc:
            if "trace_path" not in str(exc):
                raise
            _, class_name, model_code = await self._model_generator.generate_model_code(
                architecture,
                max_retries=2,
                repair_context={
                    "previous_code": implement_result.get("model_code") or "",
                    "validation_error": repair_error,
                },
            )

        # Keep repaired code as a candidate. It is published only after the
        # next preflight attempt succeeds.
        model_path = None
        architecture["model_name"] = expected_model_name
        blueprint = self._model_generator.build_model_blueprint(architecture)
        implement_result.update(
            {
                "model_path": model_path,
                "blueprint": blueprint,
                "class_name": class_name,
                "model_code": model_code,
                "validation_report": self._model_generator.build_validation_report(model_code, blueprint),
                "model_generation_metadata": {
                    **dict(self._model_generator.last_generation_metadata or {}),
                    "preflight_repaired": True,
                },
                "module_plan": blueprint.module_plan,
                "selected_modules": blueprint.selected_modules,
                "missing_module_ids": list((blueprint.module_plan or {}).get("missing_module_ids") or []),
            }
        )
        return model_path

    async def generate_config(
        self,
        task: Task,
        architecture: Dict[str, Any],
        experiment: Experiment,
    ) -> Path:
        request = (task.config.constraints or {}).get("standalone_training_request") or {}
        if request.get("base_config_path"):
            config = self._sanitized_child_config(self._load_config(Path(request["base_config_path"])))
            for key in ("run_dir", "base_run_dir", "checkpoint_path", "is_continue_training",
                        "continue_training", "train_data_file", "package_version", "git_hash"):
                config.pop(key, None)
            config.update(self._config_generator._extract_task_overrides(task))
            config["experiment_name"] = experiment.name
            config_path = Path(experiment.config_path)
            config_path.parent.mkdir(parents=True, exist_ok=True)
            with config_path.open("w", encoding="utf-8") as stream:
                YAML().dump(config, stream)
            self._config_generator.last_generation_metadata = {
                "generation_source": "standalone_previous_training_config",
                "request_id": request["request_id"],
                "source_config": request["base_config_path"],
            }
            return config_path
        hydrograph_execution = self._hydrograph_execution(architecture)
        parent_config = (
            dict(hydrograph_execution.get("parent_training_config") or {})
            if hydrograph_execution
            else {}
        )
        if parent_config:
            if experiment.config_path is None:
                raise ValueError("HydroGraph comparison requires an experiment config path")
            config_path = Path(experiment.config_path)
            config_path.parent.mkdir(parents=True, exist_ok=True)
            yaml = YAML()
            yaml.default_flow_style = False
            with config_path.open("w", encoding="utf-8") as handle:
                yaml.dump(
                    self._sanitized_child_config(parent_config), handle
                )
            self._config_generator.last_generation_metadata = {
                "generation_source": "controlled_research_v1_parent_config_snapshot",
                "same_parent_training_contract": True,
                "test_access": "forbidden_pending_hydrograph_patch",
            }
            return config_path
        config_path = await self._config_generator.generate_config(
            task, architecture, experiment, use_llm=True
        )
        from hydroautoscientist.search.local_trial_portfolio import best_source_parameters
        source_parameters = best_source_parameters(task, architecture)
        if source_parameters:
            config = self._load_config(config_path)
            config.update({k: v for k, v in source_parameters.items() if k in {
                'learning_rate', 'hidden_size', 'batch_size', 'seq_length', 'output_dropout'}})
            with config_path.open('w', encoding='utf-8') as stream:
                YAML().dump(config, stream)
            self._config_generator.last_generation_metadata['local_source_parameter_start'] = source_parameters
        return config_path

    _CHILD_CONFIG_INTERNAL_KEYS = ("config_path",)

    @staticmethod
    def _sanitized_child_config(parent_config: Dict[str, Any]) -> Dict[str, Any]:
        """Strip HAS-internal keys the parent snapshot may carry.

        The parent's in-memory config can accumulate internal bookkeeping
        (for example ``config_path``) that NeuralHydrology's strict schema
        rejects; the child must start from a clean NH-valid config.
        """

        child = copy.deepcopy(parent_config)
        for key in ExperimenterAgent._CHILD_CONFIG_INTERNAL_KEYS:
            child.pop(key, None)
        # NeuralHydrology expects learning_rate as a sequence; some parent
        # paths carry the scalar form, which NH rejects at optimizer build.
        if "learning_rate" in child:
            child["learning_rate"] = _learning_rate_sequence(
                child["learning_rate"]
            )
        return child

    async def run_training(
        self,
        config_path: Path,
        experiment: Experiment,
        evaluation_period: str = "test",
        evaluation_epoch: Optional[int] = None,
    ) -> Dict[str, Any]:
        ModelRegistrar.load_existing_custom_models()
        gpu_info = self._training_runner.check_gpu_availability()
        gpu = 0 if gpu_info["cuda_available"] else -1
        results = await self._training_runner.run_training(
            config_path,
            experiment,
            gpu,
            progress_callback=self._progress_callback,
            evaluation_period=evaluation_period,
            evaluation_epoch=evaluation_epoch,
        )
        self._stamp_early_stopped_marker(results, config_path)
        return results

    def _stamp_early_stopped_marker(
        self, results: Dict[str, Any], config_path: Optional[Path]
    ) -> None:
        """Mark runs that finished normally through NH-native early stopping.

        The generated config carries ``early_stopping`` with its own patience
        and minimum-epoch floor; a run that completed normally before the
        configured ``epochs`` ceiling under that contract is complete, not
        training-incomplete.  Any training path that goes through this
        wrapper records the flag so downstream gates can honor it.
        """

        if not isinstance(results, dict):
            return
        config = self._load_config(config_path) if config_path else {}
        if not config or not config.get("early_stopping"):
            return
        try:
            configured = int(config.get("epochs") or 0)
            completed = int(
                (results.get("training_curve_summary") or {}).get("final_epoch")
                or results.get("observed_epochs")
                or results.get("selected_checkpoint_epoch")
                or 0
            )
        except (TypeError, ValueError):
            return
        if configured <= 0 or completed <= 0:
            return
        results["early_stopped"] = bool(completed < configured)
        floor = config.get("early_stopping_floor_epochs")
        # Global-best mode keeps its absolute floor in the sidecar because
        # NeuralHydrology rejects the custom config key.  Do not expose NH's
        # internal gate (normally 1) as the research floor.
        settings_path = Path(config_path).parent / "early_stopping_settings.json"
        try:
            sidecar = json.loads(settings_path.read_text(encoding="utf-8"))
            if str(sidecar.get("mode") or "").strip().lower() == "global_best":
                floor = sidecar.get("floor_epochs", floor)
        except (OSError, json.JSONDecodeError, AttributeError):
            pass
        results["early_stopping_floor_epochs"] = int(floor or 0)
        results["configured_training_epochs"] = configured

    async def fine_tune(
        self,
        config_path: Path,
        experiment: Experiment,
        parameter_updates: Dict[str, Any],
    ) -> Dict[str, Any]:
        ModelRegistrar.load_existing_custom_models()
        gpu_info = self._training_runner.check_gpu_availability()
        gpu = 0 if gpu_info["cuda_available"] else -1
        return await self._training_runner.run_fine_tuning(
            config_path, experiment, parameter_updates, gpu, progress_callback=self._progress_callback
        )

    @staticmethod
    def _fine_tune_requested(task: Task) -> bool:
        constraints = task.config.constraints or {}
        request = constraints.get("standalone_training_request") or {}
        return (request.get("source") == "standalone_controller" and request.get("mode") == "tune") or (
            constraints.get("latest_evaluator_decision") == "fine_tune"
        )

    async def execute_standalone(
        self, task: Task, architecture: Dict[str, Any], *, request: Dict[str, Any],
    ) -> AgentResult:
        """Run this agent without Navigator/Evaluator and preserve raw training evidence.

        The caller allocates opportunities; this agent retains its existing
        configuration, parameter proposal and execution services. No evaluation
        recommendation is manufactured to request tuning.
        """
        request = copy.deepcopy(request)
        if request.get("mode") not in {"initial", "tune", "continue"} or not request.get("request_id"):
            raise ValueError("An explicit standalone initial/tune/continue request id is required")
        graph_hash = architecture_graph_hash(architecture)
        if graph_hash != request.get("graph_hash"):
            raise ValueError("Standalone request must name the exact architecture graph")
        if request["mode"] != "initial" and not Path(request.get("base_config_path") or "").is_file():
            raise ValueError("Tuning or continuation requires the previous training configuration")
        request["source"] = "standalone_controller"
        old_constraints = task.config.constraints
        constraints = copy.deepcopy(old_constraints or {})
        for key in list(constraints):
            if key.startswith("latest_evaluator") or key.startswith("planner_replan"):
                constraints.pop(key)
        constraints["standalone_training_request"] = request
        task.config.constraints = constraints
        try:
            result = await self.execute(task, architecture)
            if architecture_graph_hash(architecture) != graph_hash:
                raise ValueError("Standalone execution changed the submitted computation graph")
            result.data["standalone_training_request"] = request
            data = result.data
            if data.get("metrics") and data.get("config_path"):
                metadata = dict(data.get("tuning_metadata") or {})
                metadata["training_curve_summary"] = data.get("training_curve_summary") or {}
                self._memory_store.append_entry(
                    task, architecture, self._load_config(Path(data["config_path"])),
                    evaluation={"experiment_id": data.get("experiment_id"), "metrics": data["metrics"],
                                "record_kind": "raw_experimenter_training_observation",
                                "request_id": request["request_id"]},
                    tuning_metadata=metadata,
                    path_info={"iteration": request.get("iteration"), "source": "standalone_controller"},
                )
            return result
        finally:
            task.config.constraints = old_constraints

    async def execute(
        self,
        task: Task,
        architecture: Dict[str, Any],
    ) -> AgentResult:
        execution_started_at = time.perf_counter()
        model_status: Dict[str, Any] = {"needs_custom_model": False, "model_name": architecture.get("model_name", "model")}
        model_name = architecture.get("model_name", "model")
        implement_result: Dict[str, Any] = {}
        model_path: Optional[Path] = None
        reused_custom_model_path: Optional[Path] = None
        blueprint_path: Optional[Path] = None
        validation_report_path: Optional[Path] = None
        generation_trace_path: Optional[Path] = None
        experiment: Optional[Experiment] = None
        config_path: Optional[Path] = None
        parameter_updates: Dict[str, Any] = {}
        tuning_metadata: Dict[str, Any] = {}
        is_fine_tune = False
        training_setup: Dict[str, str] = {}
        config_generation_metadata: Dict[str, Any] = {}
        experiment_signature: Dict[str, Any] = {}
        generated_candidate_modules: list[str] = []
        experiment_budget: Dict[str, Any] = {"level": "full_run"}
        proxy_metadata: Dict[str, Any] = {}
        progressive_budget_metadata: Dict[str, Any] = {
            "budget_stage": "full_run",
            "target_full_epochs": 1,
        }
        progressive_training_metadata: Dict[str, Any] = {}
        try:
            ModelRegistrar.load_existing_custom_models()

            self._notify_progress("Checking model availability and registry state...")
            model_status = await self.check_model_availability(architecture)
            model_name = model_status["model_name"]
            architecture["model_name"] = model_name
            runtime_issues = list(model_status.get("runtime_issues") or [])
            if not model_status.get("needs_custom_model") and runtime_issues:
                raise RuntimeError(
                    "Built-in model is present in NeuralHydrology but cannot run in this environment: "
                    + "; ".join(str(issue) for issue in runtime_issues)
                )
            if not model_status["needs_custom_model"] and self._should_reuse_existing_custom_model(
                architecture,
                model_status,
            ):
                self._notify_progress(f"Inspecting reusable model: {model_name}")
                reused_custom_model_path = self._get_existing_custom_model_path(model_name)
                if reused_custom_model_path:
                    implement_result = self._inspect_existing_custom_model(architecture, reused_custom_model_path)
                    validation_report = implement_result.get("validation_report") or {}
                    if validation_report.get("status") == "failed":
                        architecture["requires_custom_model"] = True
                        model_status = await self.check_model_availability(architecture)
                        model_name = model_status["model_name"]
                        architecture["model_name"] = model_name
                        reused_custom_model_path = None
                        implement_result = {}

            self._notify_progress("Creating experiment workspace...")
            experiment = await self._create_experiment(task, architecture)
            if (model_status["needs_custom_model"] or reused_custom_model_path) and experiment and experiment.config_path:
                experiment_dir = experiment.config_path.parent
                blueprint_path = experiment_dir / "model_blueprint.json"
                validation_report_path = experiment_dir / "validation_report.json"
                generation_trace_path = experiment_dir / "model_generation_trace.json"

            self._notify_progress("Generating NeuralHydrology config...")
            config_path = await self.generate_config(task, architecture, experiment)
            from hydroautoscientist.experimentation.comparison_limits import apply_config_limits
            apply_config_limits(task, architecture, config_path)
            config_generation_metadata = dict(self._config_generator.last_generation_metadata or {})
            hydrograph_execution = self._hydrograph_execution(architecture)
            if is_adaptive_graph(hydrograph_execution):
                hydrograph_execution = prepare_native_graph_training(
                    architecture=architecture, training_config=self._load_config(config_path),
                    options=(task.config.constraints or {}).get("graph_search") or {},
                    output_dir=Path(config_path).parent / "native_graph",
                )
                if (hydrograph_execution.get("executable_plan") or {}).get("loss_terms"):
                    hydrograph_execution["default_physics_weight"] = self._config_generator._resolve_physics_penalty_config()
                    architecture["hydrograph_execution"] = hydrograph_execution
            if hydrograph_execution:
                if task.workspace_path is None:
                    raise ValueError("HydroGraph execution requires a task workspace")
                forbidden_test_basin_file = (
                    Path(task.workspace_path)
                    / "state"
                    / "FORBIDDEN_CONTROLLED_RESEARCH_TEST_BASINS.txt"
                )
                if forbidden_test_basin_file.exists():
                    raise PermissionError(
                        "Controlled research test sentinel must remain nonexistent"
                    )
                hydrograph_config = patch_hydrograph_training_config(
                    config_path,
                    execution=hydrograph_execution,
                    forbidden_test_basin_file=forbidden_test_basin_file,
                )
                config_generation_metadata["hydrograph_execution"] = (
                    hydrograph_config
                )
            experiment_budget = normalize_experiment_budget(
                (task.config.constraints or {}).get("experiment_budget")
            )
            controlled_period = str(
                (task.config.constraints or {}).get(
                    "comparison_evaluation_period"
                )
                or ""
            ).strip().lower()
            if controlled_period:
                if controlled_period not in {"train", "validation", "test"}:
                    raise ValueError(
                        "comparison_evaluation_period must be train, validation, or test"
                    )
                experiment_budget["evaluation_period"] = controlled_period
            # Single choke point for the sealed-test governance: when the
            # task declares an evaluation_period, EVERY stage (proxy,
            # promotion, fine-tune continuation) evaluates on that split
            # regardless of which budget path built it.
            sealed_period = str(
                (task.config.constraints or {}).get("evaluation_period") or ""
            ).strip().lower()
            if sealed_period in {"train", "validation"}:
                experiment_budget["evaluation_period"] = sealed_period
            # The comparison adapter supplies an explicit per-candidate
            # epoch-unit budget.  Navigator may later derive an adaptive
            # production ladder while processing evaluator feedback; that
            # adaptive ladder must never leak into a frozen comparison arm.
            from hydroautoscientist.experimentation.study_budget import stage_budget
            experiment_budget = stage_budget(task.config.constraints, experiment_budget)
            comparison_epoch_budget = self._comparison_full_run_epoch_budget(task)
            if comparison_epoch_budget is not None:
                experiment_budget = self._pin_comparison_full_run_budget(
                    experiment_budget,
                    comparison_epoch_budget,
                    allow_early_stopping=(
                        (task.config.constraints or {}).get(
                            "comparison_resource_unit_limit"
                        )
                        == "controlled_research_v1"
                    ),
                )
            historical_seed_updates: Dict[str, Any] = {}
            historical_seed_metadata: Dict[str, Any] = {}
            history_duplicate_missing_metrics_retrained = False
            history_duplicate_missing_metrics: Dict[str, Any] = {}
            early_training_setup = self._safe_build_training_setup_summary(config_path)
            progressive_budget_metadata = self._build_progressive_budget_result_metadata(
                experiment_budget=experiment_budget,
                original_training_setup=early_training_setup,
            )
            early_experiment_signature = self._build_execution_signature(
                architecture=architecture,
                experiment_settings=self._load_config(config_path),
                experiment_budget=experiment_budget,
            )
            early_duplicate_entry = self._find_duplicate_experiment(task, early_experiment_signature)
            if experiment_budget["level"] == "proxy_run":
                proxy_metadata = apply_proxy_budget_to_config(config_path, experiment_budget)
                progressive_budget_metadata = self._build_progressive_budget_result_metadata(
                    experiment_budget=experiment_budget,
                    proxy_metadata=proxy_metadata,
                    original_training_setup=early_training_setup,
                )
                config_generation_metadata = {
                    **config_generation_metadata,
                    "experiment_budget": experiment_budget,
                    "proxy_budget": proxy_metadata,
                }
            elif experiment_budget["level"] == "full_run":
                full_metadata = apply_full_run_budget_to_config(
                    config_path, experiment_budget
                )
                progressive_budget_metadata = self._build_progressive_budget_result_metadata(
                    experiment_budget=experiment_budget,
                    proxy_metadata=full_metadata,
                    original_training_setup=early_training_setup,
                )
                config_generation_metadata = {
                    **config_generation_metadata,
                    "experiment_budget": experiment_budget,
                    "full_run_budget": full_metadata,
                }
            if (
                experiment_budget["level"] != "static_check"
                and not self._fine_tune_requested(task)
                and not self._allow_repeat_same_config(task)
            ):
                training_setup = self._build_training_setup_summary(config_path)
                experiment_signature = self._build_execution_signature(
                    architecture=architecture,
                    experiment_settings=self._load_config(config_path),
                    experiment_budget=experiment_budget,
                )
                duplicate_entry = self._find_duplicate_experiment(task, experiment_signature)
                if duplicate_entry:
                    skip_reason = self._build_duplicate_experiment_skip_reason(duplicate_entry, experiment_signature)
                    duplicate_classification = self._classify_duplicate_entry(task, duplicate_entry, experiment_signature)
                    duplicate_summary = {
                        **self._summarize_duplicate_entry(duplicate_entry),
                        **duplicate_classification,
                    }
                    duplicate_metrics = duplicate_summary.get("metrics") or {}
                    if not duplicate_metrics:
                        history_duplicate_missing_metrics_retrained = True
                        history_duplicate_missing_metrics = duplicate_summary
                    if (
                        duplicate_classification.get("duplicate_class") == "historical_best_seed"
                        and not self._historical_best_seed_already_used(
                            task,
                            duplicate_classification.get("source_fingerprint"),
                        )
                    ):
                        historical_seed_updates, historical_seed_metadata = self._select_historical_best_seed_candidate(
                            task=task,
                            architecture=architecture,
                            current_config=self._load_config(config_path),
                            duplicate_classification=duplicate_classification,
                        )
                        if historical_seed_updates:
                            self._mark_historical_best_seed_used(
                                task,
                                duplicate_classification.get("source_fingerprint"),
                            )
                            self._notify_progress(
                                "historical_best_seed: Using retained best as a seed and training a non-duplicate variant."
                            )
                        else:
                            historical_seed_metadata = {
                                **historical_seed_metadata,
                                "repeat_run_blocked": True,
                                "repeat_skip_reason": skip_reason,
                            }
                            return AgentResult(
                                success=True,
                                data={
                                    "experiment_id": experiment.id,
                                    "config_path": str(config_path),
                                    "model_name": model_name,
                                    "custom_model": bool(model_status["needs_custom_model"] or reused_custom_model_path),
                                    "custom_model_path": str(model_path or reused_custom_model_path) if (model_path or reused_custom_model_path) else None,
                                    "model_blueprint_path": str(blueprint_path) if blueprint_path else None,
                                    "validation_report_path": str(validation_report_path) if validation_report_path else None,
                                    "model_generation_trace_path": str(generation_trace_path) if generation_trace_path else None,
                                    "validation_report": implement_result.get("validation_report") if (model_status["needs_custom_model"] or reused_custom_model_path) else None,
                                    "model_generation_metadata": implement_result.get("model_generation_metadata"),
                                    "config_generation_metadata": config_generation_metadata,
                                    **progressive_budget_metadata,
                                    "module_plan": implement_result.get("module_plan"),
                                    "selected_modules": implement_result.get("selected_modules"),
                                    "missing_module_ids": implement_result.get("missing_module_ids"),
                                    "fine_tuned": False,
                                    "tuning_updates": {},
                                    "tuning_metadata": historical_seed_metadata,
                                    "training_setup": training_setup,
                                    "experiment_signature": experiment_signature,
                                    "duplicate_experiment": duplicate_summary,
                                    "metrics": duplicate_metrics,
                                    "metrics_source": "historical_duplicate" if duplicate_metrics else None,
                                    "repeat_config_blocked": True,
                                    "fine_tune_space_exhausted": True,
                                    "duplicate_class": duplicate_classification.get("duplicate_class"),
                                    "seeded_from_historical_best": True,
                                    "source_fingerprint": duplicate_classification.get("source_fingerprint"),
                                    "source_path_id": duplicate_classification.get("source_path_id"),
                                    "source_metrics": duplicate_classification.get("source_metrics"),
                                    "repeat_skip_reason": skip_reason,
                                    "runtime_cost": self._runtime_cost_since(execution_started_at),
                                },
                                message=f"Experiment {experiment.id} skipped: {skip_reason}",
                            )
                    if not historical_seed_updates and duplicate_metrics:
                        return AgentResult(
                            success=True,
                            data={
                                "experiment_id": experiment.id,
                                "config_path": str(config_path),
                                "model_name": model_name,
                                "custom_model": bool(model_status["needs_custom_model"] or reused_custom_model_path),
                                "custom_model_path": str(model_path or reused_custom_model_path) if (model_path or reused_custom_model_path) else None,
                                "model_blueprint_path": str(blueprint_path) if blueprint_path else None,
                                "validation_report_path": str(validation_report_path) if validation_report_path else None,
                                "model_generation_trace_path": str(generation_trace_path) if generation_trace_path else None,
                                "validation_report": implement_result.get("validation_report") if (model_status["needs_custom_model"] or reused_custom_model_path) else None,
                                "model_generation_metadata": implement_result.get("model_generation_metadata"),
                                "config_generation_metadata": config_generation_metadata,
                                **progressive_budget_metadata,
                                "module_plan": implement_result.get("module_plan"),
                                "selected_modules": implement_result.get("selected_modules"),
                                "missing_module_ids": implement_result.get("missing_module_ids"),
                                "fine_tuned": False,
                                "tuning_updates": {},
                                "tuning_metadata": {
                                    "repeat_run_blocked": True,
                                    "repeat_skip_reason": skip_reason,
                                    **duplicate_classification,
                                },
                                "training_setup": training_setup,
                                "experiment_signature": experiment_signature,
                                "duplicate_experiment": duplicate_summary,
                                "metrics": duplicate_metrics,
                                "metrics_source": "historical_duplicate" if duplicate_metrics else None,
                                "repeat_config_blocked": True,
                                "fine_tune_space_exhausted": False,
                                "duplicate_class": duplicate_classification.get("duplicate_class"),
                                "seeded_from_historical_best": bool(duplicate_classification.get("seeded_from_historical_best")),
                                "source_fingerprint": duplicate_classification.get("source_fingerprint"),
                                "source_path_id": duplicate_classification.get("source_path_id"),
                                "source_metrics": duplicate_classification.get("source_metrics"),
                                "repeat_skip_reason": skip_reason,
                                "runtime_cost": self._runtime_cost_since(execution_started_at),
                            },
                            message=f"Experiment {experiment.id} skipped: {skip_reason}",
                        )
            if model_status["needs_custom_model"]:
                self._notify_progress("Generating or assembling custom model code...")
                implement_result = await self.implement_model(architecture, experiment=experiment)
                model_path = implement_result.get("model_path")
                blueprint_path = implement_result.get("blueprint_path")
                validation_report_path = implement_result.get("validation_report_path")
                generation_trace_path = implement_result.get("model_generation_trace_path")
                if model_path:
                    model_name = architecture.get("model_name", model_name)
            else:
                architecture["model_name"] = model_name
                if implement_result.get("blueprint") is not None and blueprint_path:
                    blueprint_path.write_text(implement_result["blueprint"].to_json(), encoding="utf-8")
                if implement_result.get("validation_report") is not None and validation_report_path:
                    validation_report_path.write_text(
                        json.dumps(implement_result["validation_report"], ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
            if hydrograph_execution and model_status["needs_custom_model"]:
                validation_report = implement_result.get("validation_report") or {}
                if not ModelRegistrar._validation_report_allows_publication(
                    validation_report
                ):
                    raise RuntimeError(
                        "HydroGraph candidate lacks a publishable G4/G5 report"
                    )
                model_path = ModelRegistrar.register_model(
                    model_name,
                    implement_result["class_name"],
                    implement_result["model_code"],
                    model_type="hybrid",
                    validation_report=validation_report,
                )
                implement_result["model_path"] = model_path
            elif (
                model_status["needs_custom_model"] or reused_custom_model_path
            ) and (
                model_status["needs_custom_model"] or self._is_preflight_enabled(task)
            ):
                preflight_repair_attempted = False
                while True:
                    self._notify_progress("Running NH model preflight check...")
                    preflight_report = self._model_generator.run_preflight_check(
                        implement_result["model_code"],
                        implement_result["class_name"],
                        self._load_config(config_path),
                        implement_result["blueprint"],
                    )
                    validation_report = self._model_generator.build_validation_report(
                        implement_result["model_code"],
                        implement_result["blueprint"],
                        preflight_report=preflight_report,
                    )
                    implement_result["validation_report"] = validation_report
                    if validation_report_path:
                        validation_report_path.write_text(
                            json.dumps(validation_report, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                    preflight_status = str(preflight_report.get("status") or "").strip().lower()
                    validation_status = str(validation_report.get("status") or "").strip().lower()
                    if preflight_status == "passed" and validation_status == "passed":
                        break
                    if preflight_status != "failed":
                        issues = validation_report.get("issues") or [
                            f"unexpected preflight status: {preflight_status or 'missing'}"
                        ]
                        raise RuntimeError(
                            "Model validation failed: "
                            + "; ".join(str(issue) for issue in issues[:2])
                        )
                    generation_metadata = implement_result.get("model_generation_metadata") or {}
                    generation_source = str(
                        generation_metadata.get("source_label") or generation_metadata.get("generation_source") or ""
                    )
                    if reused_custom_model_path and not preflight_repair_attempted:
                        preflight_repair_attempted = True
                        self._notify_progress("Preflight failed; regenerating custom model...")
                        architecture["requires_custom_model"] = True
                        model_status = await self.check_model_availability(architecture)
                        model_status["needs_custom_model"] = True
                        reused_custom_model_path = None
                        model_path = await self._repair_model_after_preflight_failure(
                            architecture,
                            implement_result,
                            preflight_report,
                            generation_trace_path,
                            model_name,
                        )
                        continue
                    if (
                        model_status["needs_custom_model"]
                        and not reused_custom_model_path
                        and not preflight_repair_attempted
                        and generation_source.startswith("llm_")
                    ):
                        preflight_repair_attempted = True
                        self._notify_progress("Preflight failed; requesting LLM repair...")
                        model_path = await self._repair_model_after_preflight_failure(
                            architecture,
                            implement_result,
                            preflight_report,
                            generation_trace_path,
                            model_name,
                        )
                        continue
                    issues = preflight_report.get("issues") or ["unknown runtime preflight error"]
                    raise RuntimeError(f"Model preflight failed: {'; '.join(str(issue) for issue in issues[:2])}")

                if model_status["needs_custom_model"] and not reused_custom_model_path:
                    model_path = ModelRegistrar.register_model(
                        model_name,
                        implement_result["class_name"],
                        implement_result["model_code"],
                        model_type=self._get_architecture_type(architecture),
                        validation_report=implement_result["validation_report"],
                    )
                    implement_result["model_path"] = model_path
            elif model_status["needs_custom_model"] or reused_custom_model_path:
                validation_report = self._model_generator.build_validation_report(
                    implement_result["model_code"],
                    implement_result["blueprint"],
                    preflight_report={
                        "status": "skipped",
                        "issues": [],
                        "reason": "Runtime preflight disabled by configuration.",
                    },
                )
                implement_result["validation_report"] = validation_report
                if validation_report_path:
                    validation_report_path.write_text(
                        json.dumps(validation_report, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
            if experiment_budget["level"] == "static_check":
                static_check = build_static_check_report(
                    architecture=architecture,
                    config_path=config_path,
                    experiment_signature=early_experiment_signature,
                    duplicate_entry=early_duplicate_entry,
                    validation_report=implement_result.get("validation_report"),
                )
                return AgentResult(
                    success=bool(static_check.get("passed")),
                    data={
                        "experiment_id": experiment.id,
                        "config_path": str(config_path),
                        "model_name": model_name,
                        "custom_model": bool(model_status["needs_custom_model"] or reused_custom_model_path),
                        "custom_model_path": str(model_path or reused_custom_model_path) if (model_path or reused_custom_model_path) else None,
                        "model_blueprint_path": str(blueprint_path) if blueprint_path else None,
                        "validation_report_path": str(validation_report_path) if validation_report_path else None,
                        "model_generation_trace_path": str(generation_trace_path) if generation_trace_path else None,
                        "validation_report": implement_result.get("validation_report") if (model_status["needs_custom_model"] or reused_custom_model_path) else None,
                        "model_generation_metadata": implement_result.get("model_generation_metadata"),
                        "config_generation_metadata": config_generation_metadata,
                        **progressive_budget_metadata,
                        "module_plan": implement_result.get("module_plan"),
                        "selected_modules": implement_result.get("selected_modules"),
                        "missing_module_ids": implement_result.get("missing_module_ids"),
                        "fine_tuned": False,
                        "tuning_updates": {},
                        "tuning_metadata": {},
                        "training_setup": early_training_setup,
                        "experiment_signature": early_experiment_signature,
                        "run_level": "static_check",
                        "static_check": static_check,
                        "training_skipped": True,
                        "metrics": {},
                        "runtime_cost": self._runtime_cost_since(execution_started_at),
                        "hydrograph_execution": hydrograph_execution,
                    },
                    message=f"Experiment {experiment.id} static check {'passed' if static_check.get('passed') else 'failed'}",
                )
            # ``resume_run_dir`` alone is not enough to identify a promotion.
            # A full-run fine-tune also resumes a checkpoint, but must apply
            # the evaluator's parameter updates (for example epochs + 10 or
            # a lower learning rate). Older task state without the explicit
            # marker keeps the historical promotion behavior; new Navigator
            # actions mark full-run fine-tunes explicitly.
            is_stage_promotion = self._is_stage_promotion_budget(experiment_budget)
            controlled_fresh_training = bool(
                hydrograph_execution
                and not is_adaptive_graph(hydrograph_execution)
                and hydrograph_execution.get("fresh_training_required", True)
            )
            if controlled_fresh_training:
                parameter_updates = {}
                tuning_metadata = {
                    "controlled_research_v1": True,
                    "fresh_architecture_training": True,
                    "parameter_updates_skipped": True,
                }
            elif is_stage_promotion:
                parameter_updates = {}
                tuning_metadata = {"stage_promotion": True, "parameter_updates_skipped": True}
            elif historical_seed_updates:
                parameter_updates, tuning_metadata = historical_seed_updates, historical_seed_metadata
            else:
                finetune_signature = inspect.signature(self._get_finetune_updates)
                if "architecture" in finetune_signature.parameters:
                    parameter_updates, tuning_metadata = await self._get_finetune_updates(
                        task,
                        config_path,
                        architecture=architecture,
                    )
                else:
                    parameter_updates, tuning_metadata = await self._get_finetune_updates(task, config_path)
            is_fine_tune = (
                not controlled_fresh_training
                and (
                    bool(historical_seed_updates)
                    or (
                        self._fine_tune_requested(task)
                        and bool(parameter_updates)
                    )
                )
            )
            if (
                not controlled_fresh_training
                and self._fine_tune_requested(task)
                and not parameter_updates
                and not is_stage_promotion
                and not self._allow_repeat_same_config(task)
            ):
                training_setup = self._build_training_setup_summary(config_path)
                skip_reason = self._build_repeat_skip_reason(tuning_metadata)
                return AgentResult(
                    success=True,
                    data={
                        "experiment_id": experiment.id,
                        "config_path": str(config_path),
                        "model_name": model_name,
                        "custom_model": bool(model_status["needs_custom_model"] or reused_custom_model_path),
                        "custom_model_path": str(model_path or reused_custom_model_path) if (model_path or reused_custom_model_path) else None,
                        "model_blueprint_path": str(blueprint_path) if blueprint_path else None,
                        "validation_report_path": str(validation_report_path) if validation_report_path else None,
                        "model_generation_trace_path": str(generation_trace_path) if generation_trace_path else None,
                        "validation_report": implement_result.get("validation_report") if (model_status["needs_custom_model"] or reused_custom_model_path) else None,
                        "model_generation_metadata": implement_result.get("model_generation_metadata"),
                        "config_generation_metadata": config_generation_metadata,
                        **progressive_budget_metadata,
                        "module_plan": implement_result.get("module_plan"),
                        "selected_modules": implement_result.get("selected_modules"),
                        "missing_module_ids": implement_result.get("missing_module_ids"),
                        "fine_tuned": False,
                        "tuning_updates": {},
                        "tuning_metadata": {
                            **tuning_metadata,
                            "repeat_run_blocked": True,
                            "repeat_skip_reason": skip_reason,
                        },
                        "training_setup": training_setup,
                        "repeat_config_blocked": True,
                        "fine_tune_space_exhausted": bool(tuning_metadata.get("fine_tune_space_exhausted")),
                        "repeat_skip_reason": skip_reason,
                        "runtime_cost": self._runtime_cost_since(execution_started_at),
                    },
                    message=f"Experiment {experiment.id} skipped: {skip_reason}",
                )
            if is_fine_tune:
                self._notify_progress("Applying evaluator-driven fine-tune updates...")
                tuning_metadata["baseline_tunable_config"] = self._extract_tunable_config(self._load_config(config_path))
                self._apply_parameter_updates_to_config(config_path, parameter_updates)
                task_overrides = self._config_generator._extract_task_overrides(task)
                if task_overrides:
                    self._apply_parameter_updates_to_config(config_path, task_overrides)
                    tuning_metadata["task_overrides_reapplied"] = task_overrides
                reapplied_proxy_metadata = self._reapply_proxy_budget_after_parameter_updates(
                    config_path,
                    experiment_budget,
                )
                if reapplied_proxy_metadata:
                    config_generation_metadata["proxy_budget_reapplied_after_tuning"] = reapplied_proxy_metadata
                reapplied_comparison_full_metadata = self._reapply_comparison_full_run_budget(
                    task=task,
                    config_path=config_path,
                    experiment_budget=experiment_budget,
                )
                if reapplied_comparison_full_metadata:
                    config_generation_metadata[
                        "comparison_full_budget_reapplied_after_tuning"
                    ] = reapplied_comparison_full_metadata
                tuning_metadata["updated_tunable_config"] = self._extract_tunable_config(self._load_config(config_path))
            apply_config_limits(task, architecture, config_path)
            if is_adaptive_graph(hydrograph_execution):
                resolved_config = self._load_config(config_path)
                shape_keys = ("hidden_size", "dynamics_embedding", "statics_embedding", "head",
                              "dynamic_inputs", "static_attributes", "target_variables", "output_dropout")
                checked_config = hydrograph_execution.get("preflight_config") or {}
                if any(resolved_config.get(key) != checked_config.get(key) for key in shape_keys):
                    hydrograph_execution = prepare_native_graph_training(
                        architecture=architecture, training_config=resolved_config,
                        options=(task.config.constraints or {}).get("graph_search") or {},
                        output_dir=Path(config_path).parent / "native_graph_tuned",
                    )
                # Reassert the compiled graph's model/loss and sealed-test boundary
                # after ordinary evaluator-driven tuning and budget application.
                patch_hydrograph_training_config(
                    config_path, execution=hydrograph_execution,
                    forbidden_test_basin_file=forbidden_test_basin_file,
                )
                tuning_metadata["graph_training_policy"] = "architecture_adaptive"
            study_request = self._resolve_study_configuration_request(
                task=task, architecture=architecture, config_path=config_path,
                experiment_budget=experiment_budget,
            )
            if study_request and study_request['action'] == 'reuse':
                source_result = study_request['result']
                return AgentResult(success=True, data={
                    **source_result,
                    'experiment_id': experiment.id, 'config_path': str(config_path),
                    'model_name': model_name, 'repeat_config_blocked': True,
                    'repeat_skip_reason': 'existing_configuration_already_completed',
                    'metrics_source': 'task_local_configuration_ledger',
                    'execution_mode': 'reused_evidence', 'independent_sample': False,
                    'run_level': study_request['source_level'],
                    'budget_stage': study_request['source_level'],
                    'configuration_id': study_request['configuration_id'],
                    'source_run_dir': source_result['run_dir'],
                    'runtime_cost': self._runtime_cost_since(execution_started_at),
                }, message='Existing configuration reused without a new training run')
            training_setup = self._build_training_setup_summary(config_path)
            experiment_signature = self._build_execution_signature(
                architecture=architecture,
                experiment_settings=self._load_config(config_path),
                experiment_budget=experiment_budget,
            )
            duplicate_entry = self._find_duplicate_experiment(task, experiment_signature)
            if duplicate_entry and not self._allow_repeat_same_config(task):
                skip_reason = self._build_duplicate_experiment_skip_reason(duplicate_entry, experiment_signature)
                duplicate_classification = self._classify_duplicate_entry(task, duplicate_entry, experiment_signature)
                duplicate_summary = {
                    **self._summarize_duplicate_entry(duplicate_entry),
                    **duplicate_classification,
                }
                duplicate_metrics = duplicate_summary.get("metrics") or {}
                if not duplicate_metrics:
                    history_duplicate_missing_metrics_retrained = True
                    history_duplicate_missing_metrics = duplicate_summary
                else:
                    return AgentResult(
                        success=True,
                        data={
                            "experiment_id": experiment.id,
                            "config_path": str(config_path),
                            "model_name": model_name,
                            "custom_model": bool(model_status["needs_custom_model"] or reused_custom_model_path),
                            "custom_model_path": str(model_path or reused_custom_model_path) if (model_path or reused_custom_model_path) else None,
                            "model_blueprint_path": str(blueprint_path) if blueprint_path else None,
                            "validation_report_path": str(validation_report_path) if validation_report_path else None,
                            "model_generation_trace_path": str(generation_trace_path) if generation_trace_path else None,
                            "validation_report": implement_result.get("validation_report") if (model_status["needs_custom_model"] or reused_custom_model_path) else None,
                            "model_generation_metadata": implement_result.get("model_generation_metadata"),
                            "config_generation_metadata": config_generation_metadata,
                            **progressive_budget_metadata,
                            "module_plan": implement_result.get("module_plan"),
                            "selected_modules": implement_result.get("selected_modules"),
                            "missing_module_ids": implement_result.get("missing_module_ids"),
                            "fine_tuned": is_fine_tune,
                            "tuning_updates": parameter_updates,
                            "tuning_metadata": {
                                **tuning_metadata,
                                "repeat_run_blocked": True,
                                "repeat_skip_reason": skip_reason,
                            },
                            "training_setup": training_setup,
                            "experiment_signature": experiment_signature,
                            "duplicate_experiment": duplicate_summary,
                            "metrics": duplicate_metrics,
                            "metrics_source": "historical_duplicate",
                            "repeat_config_blocked": True,
                            "fine_tune_space_exhausted": bool(tuning_metadata.get("fine_tune_space_exhausted")),
                            "duplicate_class": duplicate_classification.get("duplicate_class"),
                            "seeded_from_historical_best": bool(duplicate_classification.get("seeded_from_historical_best")),
                            "source_fingerprint": duplicate_classification.get("source_fingerprint"),
                            "source_path_id": duplicate_classification.get("source_path_id"),
                            "source_metrics": duplicate_classification.get("source_metrics"),
                            "repeat_skip_reason": skip_reason,
                            "runtime_cost": self._runtime_cost_since(execution_started_at),
                        },
                        message=f"Experiment {experiment.id} skipped: {skip_reason}",
                    )
            from hydroautoscientist.experimentation.study_budget import write_context
            write_context(task, architecture, config_path)
            self._notify_progress("Starting NeuralHydrology training...")
            self._emit_training_setup_summary(config_path)
            self._emit_external_output_state(True)
            try:
                results, progressive_training_metadata = await self._run_progressive_training(
                    config_path=config_path,
                    experiment=experiment,
                    experiment_budget=experiment_budget,
                )
            finally:
                self._emit_external_output_state(False)
            if architecture_graph_hash(architecture):
                # Promotion alignment happens inside the training service.
                # Report its actual configuration, not the pre-alignment draft.
                training_setup = self._build_training_setup_summary(config_path)
            if results.get("training_curve_summary"):
                tuning_metadata["training_curve_summary"] = results.get("training_curve_summary")
            if results.get("selected_checkpoint_epoch"):
                tuning_metadata["selected_checkpoint"] = {
                    "epoch": results.get("selected_checkpoint_epoch"),
                    "source": results.get("selected_checkpoint_source"),
                    "model_path": results.get("model_path"),
                    "test_metrics_path": results.get("test_metrics_path"),
                    "test_results_path": results.get("test_results_path"),
                }
            experiment.status = ExperimentStatus.COMPLETED
            if model_status["needs_custom_model"]:
                generated_candidate_modules = self._materialize_candidate_assets(
                    experiment,
                    implement_result,
                )

            self._register_task_local_experiment_fingerprint(
                task=task,
                experiment_signature=experiment_signature,
                architecture=architecture,
                experiment_id=experiment.id,
                training_setup=training_setup,
                metrics=results.get("metrics") if isinstance(results.get("metrics"), dict) else {},
                run_dir=results.get("run_dir"),
            )
            return AgentResult(
                success=True,
                data={
                    "experiment_id": experiment.id,
                    "config_path": str(config_path),
                    "model_name": model_name,
                    "custom_model": bool(model_status["needs_custom_model"] or reused_custom_model_path),
                    "custom_model_path": str(model_path or reused_custom_model_path) if (model_path or reused_custom_model_path) else None,
                    "model_blueprint_path": str(blueprint_path) if blueprint_path else None,
                    "validation_report_path": str(validation_report_path) if validation_report_path else None,
                    "model_generation_trace_path": str(generation_trace_path) if generation_trace_path else None,
                    "validation_report": implement_result.get("validation_report") if (model_status["needs_custom_model"] or reused_custom_model_path) else None,
                    "model_generation_metadata": implement_result.get("model_generation_metadata"),
                    "config_generation_metadata": config_generation_metadata,
                    **progressive_budget_metadata,
                    "module_plan": implement_result.get("module_plan"),
                    "selected_modules": implement_result.get("selected_modules"),
                    "missing_module_ids": implement_result.get("missing_module_ids"),
                    "generated_candidate_modules": generated_candidate_modules,
                    "fine_tuned": is_fine_tune,
                    "tuning_updates": parameter_updates,
                    "tuning_metadata": tuning_metadata,
                    "training_setup": training_setup,
                    "experiment_signature": experiment_signature,
                    "run_level": experiment_budget["level"],
                    "history_duplicate_missing_metrics_retrained": history_duplicate_missing_metrics_retrained,
                    "history_duplicate_missing_metrics": history_duplicate_missing_metrics,
                    "runtime_cost": self._runtime_cost_since(execution_started_at),
                    "hydrograph_execution": hydrograph_execution,
                    **progressive_training_metadata,
                    **results,
                },
                message=f"Experiment {experiment.id} completed successfully",
            )

        except DuplicateConfigurationError as e:
            # Feed the existing duplicate route, never the engineering-failure
            # counter (which aborts on errors shared by multiple architectures).
            return AgentResult(success=True, data={
                'experiment_id': experiment.id if experiment else None,
                'config_path': str(config_path) if config_path else None,
                'model_name': model_name,
                'repeat_config_blocked': True,
                'repeat_skip_reason': str(e),
                'execution_mode': 'rejected_duplicate', 'independent_sample': False,
                'metrics': {}, 'tuning_updates': parameter_updates,
                'runtime_cost': self._runtime_cost_since(execution_started_at),
            }, message='Duplicate configuration rejected before training')
        except Exception as e:
            return AgentResult(
                success=False,
                data={
                    "experiment_id": experiment.id if experiment else None,
                    "config_path": str(config_path) if config_path else None,
                    "model_name": model_name,
                    "custom_model": bool(model_status.get("needs_custom_model", False) or reused_custom_model_path),
                    "custom_model_path": str(model_path or reused_custom_model_path) if (model_path or reused_custom_model_path) else None,
                    "model_blueprint_path": str(blueprint_path) if blueprint_path else None,
                    "validation_report_path": str(validation_report_path) if validation_report_path else None,
                    "model_generation_trace_path": str(generation_trace_path) if generation_trace_path else None,
                    "validation_report": implement_result.get("validation_report") if (model_status.get("needs_custom_model", False) or reused_custom_model_path) else None,
                    "model_generation_metadata": implement_result.get("model_generation_metadata"),
                    "config_generation_metadata": config_generation_metadata,
                    **progressive_budget_metadata,
                    "module_plan": implement_result.get("module_plan"),
                    "selected_modules": implement_result.get("selected_modules"),
                    "missing_module_ids": implement_result.get("missing_module_ids"),
                    "generated_candidate_modules": generated_candidate_modules,
                    "fine_tuned": is_fine_tune,
                    "tuning_updates": parameter_updates,
                    "tuning_metadata": tuning_metadata,
                    "training_setup": training_setup or self._safe_build_training_setup_summary(config_path),
                    "experiment_signature": experiment_signature,
                    "run_level": experiment_budget["level"],
                    "runtime_cost": self._runtime_cost_since(execution_started_at),
                    "hydrograph_execution": self._hydrograph_execution(architecture),
                },
                message=f"Experiment failed: {str(e)}",
            )

    def _resolve_study_configuration_request(
        self, *, task, architecture, config_path, experiment_budget,
    ):
        """Recover omitted same-configuration promotions or reuse full evidence.

        The ledger controls configuration identity. Task-local fingerprints
        locate completed runs; the source config and training contract must
        independently agree before an existing checkpoint can be used.
        """
        from hydroautoscientist.experimentation.study_budget import (
            existing_configuration, configuration_identity, enabled, KEY,
        )
        constraints = task.config.constraints or {}
        if not enabled(constraints) or experiment_budget.get('resume_run_dir'):
            return None
        graph_hash = architecture_graph_hash(architecture)
        config = self._load_config(config_path)
        match = existing_configuration(constraints, graph_hash, config)
        if match is None:
            return None
        context = {'graph_hash': graph_hash,
                   'data_identity': constraints[KEY]['data_identity']}
        memory = self._task_local_fingerprint_memory(task)
        entries = (memory._load_jsonl_all(memory.fingerprint_path, memory.legacy_fingerprint_path)
                   if memory is not None else [])
        paths = [e.get('metadata', {}).get('run_dir') for e in entries
                 if e.get('metadata', {}).get('task_id') == task.id]
        reference = (constraints.get('graph_search') or {}).get('local_reference') or {}
        if reference.get('path') and Path(reference['path']).is_file():
            packet = json.loads(Path(reference['path']).read_text())
            paths.insert(0, (packet.get('retained_result') or {}).get('run_dir'))
        sources = []
        for raw_path in dict.fromkeys(p for p in paths if p):
            path = Path(raw_path)
            source_config_path = path / 'config.yml'
            state_path = path / 'optimizer_update_budget.json'
            if not source_config_path.is_file() or not state_path.is_file():
                continue
            source_config = self._load_config(source_config_path)
            if source_config.get('model') != config.get('model'):
                continue
            if configuration_identity(source_config, context)[0] != match['configuration_id']:
                continue
            state = json.loads(state_path.read_text())
            if (state.get('status') != 'completed'
                    or state.get('contract', {}).get('configuration_id') != match['configuration_id']):
                continue
            try:
                epoch = self._training_runner._latest_checkpoint_epoch(path)
            except RuntimeError:
                continue
            if not (path / f'optimizer_state_epoch{epoch:03d}.pt').is_file():
                continue
            sources.append((state['contract']['budget_level'], epoch, path,
                            int(state['contract']['max_epochs'])))
        if not sources:
            raise DuplicateConfigurationError('existing_configuration_source_unavailable')
        # Prefer completed full evidence, then the longest saved continuation.
        level, _, source, ceiling = max(sources, key=lambda s: (s[0] == 'full_run', s[1]))
        if level == 'proxy_run' and (experiment_budget.get('level') == 'full_run'
                                    or int(experiment_budget.get('max_epochs') or 0) > ceiling):
            experiment_budget.update(resume_run_dir=str(source),
                                     stage_promotion_continuation=True)
            experiment_budget.pop('full_run_finetune_continuation', None)
            self._notify_progress('Resuming the matching configuration from its completed proxy checkpoint.')
            return {'action': 'continue', 'configuration_id': match['configuration_id'],
                    'source_run_dir': str(source)}
        result = self._training_runner._load_results(source, period='validation')
        if not result.get('model_path') or not result.get('metrics'):
            raise DuplicateConfigurationError('existing_configuration_evidence_unavailable')
        return {'action': 'reuse', 'result': result, 'source_level': level,
                'configuration_id': match['configuration_id']}

    def _build_progressive_budget_result_metadata(
        self,
        *,
        experiment_budget: Dict[str, Any],
        proxy_metadata: Optional[Dict[str, Any]] = None,
        original_training_setup: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        applied = (proxy_metadata or {}).get("applied") or {}
        raw_epochs = (
            applied.get("target_full_epochs")
            or experiment_budget.get("target_full_epochs")
            or (original_training_setup or {}).get("epochs")
            or 1
        )
        metadata = {
            "budget_stage": (
                applied.get("budget_stage")
                or experiment_budget.get("budget_stage")
                or experiment_budget.get("level")
                or "full_run"
            ),
            "target_full_epochs": max(1, int(raw_epochs)),
        }
        for key in ("budget_source", "budget_rationale", "adaptive_scale_band", "estimated_train_windows"):
            value = applied.get(key) if key in applied else experiment_budget.get(key)
            if value not in (None, ""):
                metadata[key] = value
        max_epochs = applied.get("max_epochs") or experiment_budget.get("max_epochs")
        if max_epochs not in (None, ""):
            metadata["max_epochs"] = int(max_epochs)
        min_epochs = applied.get("min_epochs") or experiment_budget.get("min_epochs")
        if min_epochs not in (None, ""):
            metadata["min_epochs"] = int(min_epochs)
        for key in (
            "early_stopping",
            "patience_early_stopping",
            "minimum_epochs_before_early_stopping",
        ):
            value = applied.get(key) if key in applied else experiment_budget.get(key)
            if value not in (None, ""):
                metadata[key] = value
        budget_label = (proxy_metadata or {}).get("budget_label") or experiment_budget.get("budget_label")
        if budget_label not in (None, ""):
            metadata["budget_label"] = budget_label
        return metadata

    def _build_execution_signature(
        self, *, architecture: Dict[str, Any], experiment_settings: Dict[str, Any],
        experiment_budget: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Include the actual native training origin before duplicate checks.

        A new checkpoint is a new continuation opportunity even when the
        generated epoch ceiling and learning rate match an earlier request.
        Origin metadata stays in memory and is never written into NH config.
        """
        settings = copy.deepcopy(experiment_settings)
        if architecture_graph_hash(architecture):
            origin: Dict[str, Any] = {"kind": "fresh"}
            source = experiment_budget.get("resume_run_dir")
            if source and Path(str(source)).exists():
                source_path = Path(str(source))
                source_config = self._load_config(source_path / "config.yml")
                if source_config.get("model") == settings.get("model"):
                    if self._should_align_stage_promotion_resume(experiment_budget):
                        mutable = TrainingRunner._RESUME_MUTABLE_CONFIG_KEYS
                        settings = {**{k: v for k, v in settings.items() if k in mutable},
                                    **{k: v for k, v in source_config.items() if k not in mutable}}
                    try:
                        epoch = TrainingRunner()._latest_checkpoint_epoch(source_path)
                    except RuntimeError:
                        origin = {"kind": "resume_requested_without_checkpoint", "source_run_dir": str(source_path)}
                    else:
                        checkpoint = source_path / f"model_epoch{epoch:03d}.pt"
                        optimizer = source_path / f"optimizer_state_epoch{epoch:03d}.pt"
                        origin = {"kind": "continuation", "checkpoint_epoch": epoch,
                                  "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                                  "optimizer_sha256": hashlib.sha256(optimizer.read_bytes()).hexdigest() if optimizer.exists() else None}
            settings["_has_training_origin"] = origin
        return self._memory_store.build_experiment_signature(
            architecture=architecture, experiment_settings=settings,
        )

    def _align_stage_promotion_config_for_resume(
        self,
        *,
        config_path: Path,
        source_run_dir: Path,
    ) -> Dict[str, Any]:
        source_config_path = Path(source_run_dir) / "config.yml"
        if not source_config_path.exists() or not Path(config_path).exists():
            return {"applied": False, "reason": "source_or_target_config_missing"}

        yaml = YAML()
        with Path(config_path).open(encoding="utf-8") as handle:
            current_config = yaml.load(handle) or {}
        with source_config_path.open(encoding="utf-8") as handle:
            source_config = yaml.load(handle) or {}
        if not isinstance(current_config, dict) or not isinstance(source_config, dict):
            return {"applied": False, "reason": "invalid_config_mapping"}

        mutable_keys = set(getattr(TrainingRunner, "_RESUME_MUTABLE_CONFIG_KEYS", set()))
        changed_fields = []
        removed_fields = []
        for key, value in source_config.items():
            key_text = str(key)
            if key_text in mutable_keys:
                continue
            if key not in current_config or current_config.get(key) != value:
                current_config[key] = copy.deepcopy(value)
                changed_fields.append(key_text)

        for key in list(current_config.keys()):
            key_text = str(key)
            if key_text in mutable_keys or key in source_config:
                continue
            current_config.pop(key, None)
            removed_fields.append(key_text)

        if not changed_fields and not removed_fields:
            return {"applied": False, "reason": "already_aligned"}

        with Path(config_path).open("w", encoding="utf-8") as handle:
            yaml.dump(current_config, handle)
        return {
            "applied": True,
            "source_config_path": str(source_config_path),
            "changed_fields": sorted(changed_fields),
            "removed_fields": sorted(removed_fields),
        }

    @staticmethod
    def _is_stage_promotion_budget(experiment_budget: Dict[str, Any]) -> bool:
        """Return whether a resumed budget is a proxy-to-full promotion.

        ``resume_run_dir`` is shared by promotion and full-run fine-tuning.
        The explicit ``full_run_finetune_continuation`` marker takes
        precedence; a bare legacy resume remains a promotion for backward
        compatibility with older persisted tasks.
        """
        if not isinstance(experiment_budget, dict) or not experiment_budget.get("resume_run_dir"):
            return False
        if bool(experiment_budget.get("full_run_finetune_continuation")):
            return False
        if "stage_promotion_continuation" in experiment_budget:
            return bool(experiment_budget.get("stage_promotion_continuation"))
        return True

    @staticmethod
    def _should_align_stage_promotion_resume(experiment_budget: Dict[str, Any]) -> bool:
        if not isinstance(experiment_budget, dict) or not experiment_budget.get("resume_run_dir"):
            return False
        if bool(experiment_budget.get("stage_promotion_continuation")):
            return True
        stage = str(experiment_budget.get("budget_stage") or "").strip().lower()
        level = str(experiment_budget.get("level") or "").strip().lower()
        if not stage:
            return False
        return stage in {"extended_proxy_15", "full_run"} or level == "full_run"

    async def _run_progressive_training(self, *, config_path, experiment, experiment_budget):
        from hydroautoscientist.experimentation.study_budget import SIDECAR, training_scope
        if not (Path(config_path).parent / SIDECAR).exists():
            return await self._run_progressive_training_impl(
                config_path=config_path, experiment=experiment, experiment_budget=experiment_budget)
        source = experiment_budget.get('resume_run_dir')
        if source and self._should_align_stage_promotion_resume(experiment_budget):
            current = self._load_config(config_path).get('model')
            origin = Path(source) / 'config.yml'
            if origin.exists() and self._load_config(origin).get('model') == current:
                self._align_stage_promotion_config_for_resume(config_path=Path(config_path), source_run_dir=Path(source))
        with training_scope(config_path, experiment_budget) as accounting:
            results, metadata = await self._run_progressive_training_impl(
                config_path=config_path, experiment=experiment, experiment_budget=experiment_budget)
            results.update(accounting or {})
            metadata.update(accounting or {})
            return results, metadata

    async def _run_progressive_training_impl(
        self,
        *,
        config_path: Path,
        experiment: Experiment,
        experiment_budget: Dict[str, Any],
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        resume_run_dir = (experiment_budget or {}).get("resume_run_dir")
        evaluation_period = str(
            (experiment_budget or {}).get("evaluation_period") or "test"
        ).strip().lower()
        evaluation_epoch_raw = (experiment_budget or {}).get("evaluation_epoch")
        controlled_evaluation_kwargs: Dict[str, Any] = {}
        if "evaluation_period" in (experiment_budget or {}):
            controlled_evaluation_kwargs["evaluation_period"] = evaluation_period
        if evaluation_epoch_raw not in (None, ""):
            controlled_evaluation_kwargs["evaluation_epoch"] = int(evaluation_epoch_raw)
        checkpoint_reused = bool(resume_run_dir and Path(str(resume_run_dir)).exists())
        checkpoint_reuse_error = None
        if checkpoint_reused:
            current_model = str(self._load_config(config_path).get("model") or "") if Path(config_path).is_file() else ""
            source_path = Path(str(resume_run_dir)) / "config.yml"
            source_model = str(self._load_config(source_path).get("model") or "") if source_path.is_file() else ""
            if (current_model.startswith("has_graph_") or source_model.startswith("has_graph_")) and current_model != source_model:
                # Check before promotion alignment can copy the old model name
                # into the new config and hide a cross-graph checkpoint request.
                checkpoint_reused = False
                checkpoint_reuse_error = "canonical_graph_model_changed"
        stage_promotion_alignment: Dict[str, Any] = {}
        if checkpoint_reused and self._should_align_stage_promotion_resume(experiment_budget or {}):
            stage_promotion_alignment = self._align_stage_promotion_config_for_resume(
                config_path=Path(config_path),
                source_run_dir=Path(str(resume_run_dir)),
            )
        compatibility_checker = getattr(self._training_runner, "check_resume_compatibility", None)
        if not callable(compatibility_checker):
            compatibility_checker = TrainingRunner().check_resume_compatibility
        config_hasher = getattr(self._training_runner, "immutable_config_hash", None)
        if not callable(config_hasher):
            config_hasher = TrainingRunner().immutable_config_hash
        effective_config_hash = config_hasher(Path(config_path))
        source_effective_config_hash = None
        if checkpoint_reused:
            compatibility = compatibility_checker(
                config_path=Path(config_path),
                source_run_dir=Path(str(resume_run_dir)),
            )
            source_effective_config_hash = compatibility.get("source_immutable_config_hash")
            if not compatibility.get("compatible"):
                check_gpu = getattr(self._training_runner, "check_gpu_availability", None)
                checkpoint_reused = False
                checkpoint_reuse_error = str(compatibility.get("reason") or "checkpoint_incompatible")
                results = await self.run_training(
                    config_path,
                    experiment,
                    **controlled_evaluation_kwargs,
                )
            else:
                try:
                    check_gpu = getattr(self._training_runner, "check_gpu_availability", None)
                    gpu_info = check_gpu() if callable(check_gpu) else {"cuda_available": False}
                    gpu = 0 if gpu_info["cuda_available"] else -1
                    continuation_kwargs = {
                        "config_path": config_path,
                        "source_run_dir": Path(str(resume_run_dir)),
                        "gpu": gpu,
                        "progress_callback": getattr(self, "_progress_callback", None),
                    }
                    continuation_signature = inspect.signature(
                        self._training_runner.continue_training
                    )
                    if (
                        "evaluation_period" in continuation_signature.parameters
                        or any(
                            parameter.kind == inspect.Parameter.VAR_KEYWORD
                            for parameter in continuation_signature.parameters.values()
                        )
                    ):
                        continuation_kwargs["evaluation_period"] = evaluation_period
                    results = await self._training_runner.continue_training(
                        **continuation_kwargs
                    )
                except Exception as exc:
                    checkpoint_reused = False
                    checkpoint_reuse_error = str(exc)
                    results = await self.run_training(
                        config_path,
                        experiment,
                        **controlled_evaluation_kwargs,
                    )
        else:
            results = await self.run_training(
                config_path,
                experiment,
                **controlled_evaluation_kwargs,
            )
        execution_mode = str(
            results.get("execution_mode")
            or ("checkpoint_continuation" if checkpoint_reused else "fresh_training")
        )
        independent_sample = bool(
            results.get("independent_sample")
            if "independent_sample" in results
            else execution_mode != "reused_evidence"
        )
        # The adaptive ladder's full-run contract allows global-best early
        # stopping: a run that finished normally below target_full_epochs is
        # complete by contract.  Record the flag so the controlled-research
        # scheduler does not reject an early-stopped parent as incomplete.
        budget_target = _integer_or_none(experiment_budget.get("target_full_epochs"))
        completed_epochs = _integer_or_none(
            (results.get("training_curve_summary") or {}).get("final_epoch")
            or results.get("observed_epochs")
            or results.get("selected_checkpoint_epoch")
        )
        if (
            experiment_budget.get("early_stopping")
            and budget_target is not None
            and completed_epochs is not None
        ):
            # Only set when the budget carries the ladder target; the
            # wrapper's NH-config-derived marker stays authoritative
            # otherwise.
            results["early_stopped"] = bool(0 < completed_epochs < budget_target)
            if experiment_budget.get("early_stopping_floor_epochs") is not None:
                results["early_stopping_floor_epochs"] = int(
                    experiment_budget["early_stopping_floor_epochs"]
                )
        return results, {
            "checkpoint_reused": checkpoint_reused,
            "resume_run_dir": str(resume_run_dir) if resume_run_dir else None,
            "checkpoint_reuse_error": checkpoint_reuse_error,
            "execution_mode": execution_mode,
            "independent_sample": independent_sample,
            "effective_config_hash": results.get("effective_config_hash") or effective_config_hash,
            "source_effective_config_hash": results.get("source_effective_config_hash") or source_effective_config_hash,
            **({"stage_promotion_config_alignment": stage_promotion_alignment} if stage_promotion_alignment else {}),
            "evidence_id": results.get("evidence_id"),
            "source_evidence_id": results.get("source_evidence_id"),
        }

    def _should_reuse_existing_custom_model(
        self,
        architecture: Dict[str, Any],
        model_status: Dict[str, Any],
    ) -> bool:
        """Return whether a non-custom resolution should inspect old custom code."""
        body = architecture.get("architecture", architecture)
        module_plan = architecture.get("module_plan") or body.get("module_plan") or {}
        if isinstance(module_plan, dict):
            generation_mode = str(module_plan.get("generation_mode") or "").strip().lower()
            assembly_capability = str(module_plan.get("assembly_capability") or "").strip().lower()
            if generation_mode == "nh_builtin" or assembly_capability == "nh_builtin":
                return False
        reason = str(model_status.get("reason") or "").strip().lower()
        if self._get_architecture_type(architecture) == "pure_data_driven" and "in modelzoo" in reason:
            return False
        return True

    def _get_existing_custom_model_path(self, model_name: str) -> Optional[Path]:
        if not model_name:
            return None
        return ModelRegistrar.get_validated_model_path(model_name)

    def _inspect_existing_custom_model(
        self,
        architecture: Dict[str, Any],
        model_path: Path,
    ) -> Dict[str, Any]:
        model_code = model_path.read_text(encoding="utf-8")
        class_name = self._extract_custom_model_class_name(model_code, model_path)
        blueprint = self._model_generator.build_model_blueprint(architecture)
        validation_report = self._model_generator.build_validation_report(model_code, blueprint)
        module_plan = blueprint.module_plan or {}
        return {
            "model_path": model_path,
            "blueprint": blueprint,
            "class_name": class_name,
            "model_code": model_code,
            "validation_report": validation_report,
            "module_plan": module_plan,
            "selected_modules": blueprint.selected_modules,
            "missing_module_ids": list(module_plan.get("missing_module_ids") or []),
            "model_generation_metadata": {
                "generation_source": "reused_custom_model",
                "source_label": "reused_custom_model",
                "attempt_count": 0,
                "used_template": False,
                "used_module_library": False,
                "generation_mode": module_plan.get("generation_mode") or "reused_custom_model",
                "selected_module_ids": list(module_plan.get("selected_modules") or []),
                "missing_module_ids": list(module_plan.get("missing_module_ids") or []),
            },
        }

    def _extract_custom_model_class_name(self, model_code: str, model_path: Path) -> str:
        matches = re.findall(r"class\s+(\w+)\s*\([^)]*BaseModel", model_code)
        if matches:
            return matches[0]
        # Graph-executor wrappers inherit NH's BaseModel indirectly through
        # CompositeHydroModel; the literal-text scan must recognize that
        # registered base as well, otherwise every planner-generated graph
        # wrapper would be rejected as not NH-compatible.
        graph_matches = re.findall(
            r"class\s+(\w+)\s*\(\s*CompositeHydroModel\s*\)", model_code
        )
        if graph_matches:
            return graph_matches[0]
        raise RuntimeError(f"Unable to locate BaseModel subclass in {model_path}")

    async def _create_experiment(
        self,
        task: Task,
        architecture: Dict[str, Any],
    ) -> Experiment:
        exp_id = self._pop_resume_reuse_experiment_id(task)
        if exp_id is None:
            exp_num = self._next_experiment_number(task)
            exp_id = f"exp_{exp_num:03d}"
        model_name = architecture.get("model_name", "model")
        exp_name = f"{exp_id}_{model_name}"

        experiment = Experiment(
            id=exp_id,
            task_id=task.id,
            name=exp_name,
            description=f"Experiment with {model_name} architecture",
            model_type=model_name,
            status=ExperimentStatus.CREATED,
        )

        exp_workspace = task.workspace_path / "experiments" / exp_id
        if exp_workspace.exists():
            self._overwrite_resume_experiment_workspace(task, exp_workspace)
        exp_workspace.mkdir(parents=True, exist_ok=True)

        results_dir = exp_workspace / "results"
        results_dir.mkdir(exist_ok=True)

        experiment.config_path = exp_workspace / "config.yml"
        experiment.results_path = results_dir

        task.add_experiment(exp_id)
        return experiment

    def _pop_resume_reuse_experiment_id(self, task: Task) -> Optional[str]:
        """Consume the resume-only experiment id so later iterations return to normal numbering."""
        constraints = task.config.constraints or {}
        raw_value = constraints.pop("resume_reuse_experiment_id", None)
        task.config.constraints = constraints
        value = str(raw_value or "").strip()
        if re.fullmatch(r"exp_\d+", value):
            return value
        return None

    def _overwrite_resume_experiment_workspace(self, task: Task, exp_workspace: Path) -> None:
        """Overwrite an interrupted experiment directory that Navigator explicitly chose to reuse."""
        experiments_root = (task.workspace_path / "experiments").resolve()
        target = exp_workspace.resolve()
        try:
            target.relative_to(experiments_root)
        except ValueError as exc:
            raise RuntimeError(f"Refusing to overwrite experiment workspace outside task experiments: {target}") from exc
        shutil.rmtree(target)

    def _next_experiment_number(self, task: Task) -> int:
        """Choose the next exp_NNN after both in-memory and on-disk experiments."""
        numbers = []
        for exp_id in task.experiments:
            match = re.fullmatch(r"exp_(\d+)", str(exp_id))
            if match:
                numbers.append(int(match.group(1)))
        experiments_dir = task.workspace_path / "experiments" if task.workspace_path else None
        if experiments_dir and experiments_dir.exists():
            for item in experiments_dir.iterdir():
                if not item.is_dir():
                    continue
                match = re.fullmatch(r"exp_(\d+)", item.name)
                if match:
                    numbers.append(int(match.group(1)))
        return (max(numbers) + 1) if numbers else 1

    def validate_input(self, task: Task) -> bool:
        return (
            task.workspace_path is not None
            and task.config.data_config is not None
        )

    def _emit_training_setup_summary(self, config_path: Path) -> None:
        """Send a one-time training setup summary before NH training starts."""
        if not self._progress_callback:
            return
        summary = self._build_training_setup_summary(config_path)
        if summary:
            self._progress_callback(f"__TRAINING_SETUP__::{json.dumps(summary, ensure_ascii=False)}")

    def _emit_external_output_state(self, active: bool) -> None:
        """Notify listeners that NH is about to write live progress to terminal."""
        if not self._progress_callback:
            return
        self._progress_callback("__NH_OUTPUT_START__" if active else "__NH_OUTPUT_END__")

    def _build_training_setup_summary(self, config_path: Path) -> Dict[str, str]:
        """Build a compact training setup summary from config.yml."""
        config = self._load_config(config_path)
        if not config:
            return {}

        setup = {
            "model": str(config.get("model", "-")),
            "epochs": str(config.get("epochs", "-")),
            "batch_size": str(config.get("batch_size", "-")),
            "seq_length": str(config.get("seq_length", "-")),
            "hidden_size": str(config.get("hidden_size", "-")),
            "learning_rate": str(self._extract_base_learning_rate(config.get("learning_rate", "-"))),
        }
        seed = config.get("seed")
        if seed is not None:
            setup["seed"] = str(seed)
        return setup

    def _safe_build_training_setup_summary(self, config_path: Optional[Path]) -> Dict[str, str]:
        """Build setup metadata without masking the actual experiment failure."""
        if not config_path or not Path(config_path).exists():
            return {}
        try:
            return self._build_training_setup_summary(Path(config_path))
        except (TypeError, ValueError):
            config = self._load_config(Path(config_path))
            return {
                "model": str(config.get("model", "-")),
                "epochs": str(config.get("epochs", "-")),
                "batch_size": str(config.get("batch_size", "-")),
                "seq_length": str(config.get("seq_length", "-")),
                "hidden_size": str(config.get("hidden_size", "-")),
                "learning_rate": str(config.get("learning_rate", "-")),
            }

    def _is_preflight_enabled(self, task: Task) -> bool:
        """Resolve whether runtime preflight should run for this task."""
        constraints = task.config.constraints or {}
        override = constraints.get("preflight_enabled")
        if override is not None:
            if isinstance(override, bool):
                return override
            return str(override).strip().lower() in {"1", "true", "yes", "on"}

        return bool(self._skill.config.get("preflight_enabled", True))

    def _allow_repeat_same_config(self, task: Task) -> bool:
        """Whether identical fine-tune reruns are allowed for this task."""
        constraints = task.config.constraints or {}
        override = constraints.get("allow_repeat_same_config")
        if override is not None:
            if isinstance(override, bool):
                return override
            return str(override).strip().lower() in {"1", "true", "yes", "on"}
        return bool(self._skill.config.get("allow_repeat_same_config", False))

    def _build_repeat_skip_reason(self, tuning_metadata: Optional[Dict[str, Any]]) -> str:
        """Build a compact reason for skipping an unchanged fine-tune rerun."""
        if not tuning_metadata:
            return self.DEFAULT_REPEAT_BLOCK_REASON

        parts = []
        source = tuning_metadata.get("source")
        primary_parameter = tuning_metadata.get("primary_parameter")
        diagnosis = (tuning_metadata.get("training_curve_summary") or {}).get("diagnosis")
        candidate_status = tuning_metadata.get("candidate_selection_status")

        if source:
            parts.append(f"source={source}")
        if primary_parameter:
            parts.append(f"primary={primary_parameter}")
        if diagnosis:
            parts.append(f"curve={diagnosis}")
        if candidate_status:
            parts.append(f"candidate_status={candidate_status}")
        if tuning_metadata.get("fine_tune_space_exhausted"):
            parts.append("fine_tune_space_exhausted=true")

        if not parts:
            return self.DEFAULT_REPEAT_BLOCK_REASON
        return f"{self.DEFAULT_REPEAT_BLOCK_REASON} ({', '.join(parts)})"

    def _task_local_fingerprint_memory(self, task: Task) -> Optional[ExperienceMemory]:
        if task.workspace_path is None:
            return None
        paths = ArtifactPaths.for_task(Path(task.workspace_path))
        return ExperienceMemory(
            paths.experiences_path(),
            fingerprint_path=paths.experiment_fingerprints_path(),
        )

    def _find_duplicate_experiment(
        self,
        task: Task,
        experiment_signature: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Prefer task-local duplicate evidence before consulting shared memory."""
        fingerprint = str((experiment_signature or {}).get("fingerprint") or "").strip()
        memory = self._task_local_fingerprint_memory(task)
        if memory is not None and fingerprint:
            local_entry = memory.find_fingerprint(
                fingerprint,
                fingerprint_kind="training_config",
            )
            if local_entry is not None:
                metadata = local_entry.get("metadata") if isinstance(local_entry.get("metadata"), dict) else {}
                evaluation = metadata.get("evaluation") if isinstance(metadata.get("evaluation"), dict) else {}
                path_info = metadata.get("path_info") if isinstance(metadata.get("path_info"), dict) else {}
                return {
                    "task_id": metadata.get("task_id") or task.id,
                    "task_name": metadata.get("task_name") or task.name,
                    "experiment_id": metadata.get("experiment_id"),
                    "architecture": metadata.get("architecture") or {},
                    "experiment_settings": (
                        metadata.get("experiment_settings")
                        or metadata.get("training_setup")
                        or {}
                    ),
                    "path_info": path_info,
                    "evaluation": evaluation,
                    "experiment_signature": {
                        **dict(experiment_signature or {}),
                        "fingerprint": fingerprint,
                    },
                    "task_local_fingerprint": True,
                }

        protocol = experiment_protocol_from_constraints(task.config.constraints)
        if protocol.enabled and (
            protocol.historical_memory_mode == "disabled"
            or protocol.memory_scope in {"task_local", "frozen_vector"}
        ):
            return None

        memory_store = getattr(self, "_memory_store", None)
        finder = getattr(memory_store, "find_duplicate_experiment", None)
        if callable(finder):
            return finder(task, experiment_signature)
        return None

    def _register_task_local_experiment_fingerprint(
        self,
        *,
        task: Task,
        experiment_signature: Dict[str, Any],
        architecture: Dict[str, Any],
        experiment_id: Optional[str],
        training_setup: Dict[str, Any],
        metrics: Dict[str, Any],
        run_dir: Optional[Any] = None,
    ) -> None:
        """Persist completed training evidence without relying on the global lock."""
        fingerprint = str((experiment_signature or {}).get("fingerprint") or "").strip()
        if not fingerprint or not metrics:
            return
        memory = self._task_local_fingerprint_memory(task)
        if memory is None:
            return
        constraints = task.config.constraints or {}
        path_id = (
            constraints.get("value_guided_selected_path_id")
            or constraints.get("latest_search_node_id")
            or experiment_id
        )
        metadata = {
            "fingerprint_kind": "training_config",
            "task_id": task.id,
            "task_name": task.name,
            "experiment_id": experiment_id,
            "architecture": dict(architecture or {}),
            "experiment_settings": dict(training_setup or {}),
            "training_setup": dict(training_setup or {}),
            "path_info": {
                "path_id": path_id,
                "iteration": (
                    architecture.get("iteration")
                    or constraints.get("current_iteration")
                ),
            },
            "evaluation": {"metrics": dict(metrics or {})},
            "run_dir": str(run_dir) if run_dir else None,
        }
        try:
            memory.add_fingerprint(fingerprint, metadata)
        except (TimeoutError, OSError) as exc:
            self._notify_progress(
                "Task-local duplicate fingerprint could not be persisted: "
                f"{type(exc).__name__}: {exc}"
            )

    def _build_duplicate_experiment_skip_reason(
        self,
        duplicate_entry: Dict[str, Any],
        experiment_signature: Dict[str, Any],
    ) -> str:
        """Build a compact reason for skipping an already executed experiment."""
        path_info = duplicate_entry.get("path_info") or {}
        evaluation = duplicate_entry.get("evaluation") or {}
        metrics = evaluation.get("metrics") or {}
        path_id = path_info.get("path_id") or "unknown_path"
        nse = metrics.get("NSE", "N/A")
        fingerprint = experiment_signature.get("fingerprint", "unknown")
        return (
            "Duplicate experiment configuration blocked before training: "
            f"fingerprint={fingerprint}, matched_path={path_id}, previous_NSE={nse}."
        )

    def _summarize_duplicate_entry(self, duplicate_entry: Dict[str, Any]) -> Dict[str, Any]:
        path_info = duplicate_entry.get("path_info") or {}
        evaluation = duplicate_entry.get("evaluation") or {}
        settings = duplicate_entry.get("experiment_settings") or {}
        return {
            "task_name": duplicate_entry.get("task_name"),
            "path_id": path_info.get("path_id"),
            "iteration": path_info.get("iteration"),
            "model": settings.get("model"),
            "metrics": evaluation.get("metrics") or {},
            "fingerprint": (duplicate_entry.get("experiment_signature") or {}).get("fingerprint"),
        }

    def _classify_duplicate_entry(
        self,
        task: Task,
        duplicate_entry: Dict[str, Any],
        experiment_signature: Dict[str, Any],
    ) -> Dict[str, Any]:
        if duplicate_entry.get("task_local_fingerprint"):
            path_info = duplicate_entry.get("path_info") or {}
            evaluation = duplicate_entry.get("evaluation") or {}
            signature = duplicate_entry.get("experiment_signature") or experiment_signature or {}
            return {
                "duplicate_class": "task_local_duplicate",
                "seeded_from_historical_best": False,
                "source_fingerprint": signature.get("fingerprint"),
                "source_path_id": path_info.get("path_id"),
                "source_iteration": path_info.get("iteration"),
                "source_experiment_id": duplicate_entry.get("experiment_id"),
                "source_metrics": evaluation.get("metrics") or {},
            }
        classifier = getattr(self._memory_store, "classify_duplicate_experiment", None)
        if callable(classifier):
            return classifier(task, duplicate_entry, experiment_signature)
        path_info = duplicate_entry.get("path_info") or {}
        evaluation = duplicate_entry.get("evaluation") or {}
        signature = duplicate_entry.get("experiment_signature") or experiment_signature or {}
        return {
            "duplicate_class": "historical_duplicate",
            "seeded_from_historical_best": False,
            "source_fingerprint": signature.get("fingerprint"),
            "source_path_id": path_info.get("path_id"),
            "source_iteration": path_info.get("iteration"),
            "source_metrics": evaluation.get("metrics") or {},
        }

    def _historical_best_seed_already_used(self, task: Task, fingerprint: Any) -> bool:
        if not fingerprint:
            return False
        used = (task.config.constraints or {}).get("historical_best_seed_fingerprints") or []
        return str(fingerprint) in {str(item) for item in used}

    def _mark_historical_best_seed_used(self, task: Task, fingerprint: Any) -> None:
        if not fingerprint:
            return
        constraints = task.config.constraints or {}
        used = list(constraints.get("historical_best_seed_fingerprints") or [])
        if str(fingerprint) not in {str(item) for item in used}:
            used.append(str(fingerprint))
        constraints["historical_best_seed_fingerprints"] = used
        task.config.constraints = constraints

    def _select_historical_best_seed_candidate(
        self,
        *,
        task: Task,
        architecture: Optional[Dict[str, Any]],
        current_config: Dict[str, Any],
        duplicate_classification: Dict[str, Any],
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        current_lr = self._extract_base_learning_rate(current_config.get("learning_rate", {0: 0.001}))
        current_epochs = int(current_config.get("epochs", 30) or 30)
        primary_updates = {
            "learning_rate": {0: round(max(1e-5, current_lr * 0.5), 6)},
            "epochs": min(150, current_epochs + 10),
        }
        metadata = {
            "source": "historical_best_seed",
            "reasoning": "Historical best exact fingerprint is retained as overall best; training uses a derived non-duplicate candidate.",
            "expected_effect": "Explore near the retained historical best without rerunning the same experiment.",
            "primary_parameter": "learning_rate",
            "training_curve_summary": {},
            "tuning_history_summary": "",
            "duplicate_class": duplicate_classification.get("duplicate_class"),
            "seeded_from_historical_best": True,
            "source_fingerprint": duplicate_classification.get("source_fingerprint"),
            "source_path_id": duplicate_classification.get("source_path_id"),
            "source_iteration": duplicate_classification.get("source_iteration"),
            "source_experiment_id": duplicate_classification.get("source_experiment_id"),
            "source_metrics": duplicate_classification.get("source_metrics") or {},
        }
        updates, selected_metadata = self._select_finetune_candidate_for_current_path(
            task=task,
            architecture=architecture,
            current_config=current_config,
            primary_updates=primary_updates,
            metadata=metadata,
        )
        selected_metadata["duplicate_class"] = duplicate_classification.get("duplicate_class")
        selected_metadata["seeded_from_historical_best"] = True
        selected_metadata["source_fingerprint"] = duplicate_classification.get("source_fingerprint")
        selected_metadata["source_path_id"] = duplicate_classification.get("source_path_id")
        selected_metadata["source_metrics"] = duplicate_classification.get("source_metrics") or {}
        return updates, selected_metadata

    def _derive_parameter_updates(
        self,
        task: Task,
        config_path: Path,
        family_seq_bounds: Optional[Dict[str, int]] = None,
        feedback_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        constraints = task.config.constraints or {}
        if not self._fine_tune_requested(task):
            return {}

        current_config = self._load_config(config_path)
        feedback = (feedback_override if feedback_override is not None else
                    constraints.get("latest_evaluator_feedback") or "").lower()
        updates: Dict[str, Any] = {}

        if self._contains_any(feedback, ["hidden_size", "hidden size", "hidden layer", "lstm architecture", "network capacity"]):
            current_hidden = int(current_config.get("hidden_size", 64) or 64)
            updates["hidden_size"] = min(256, self._round_to_multiple(math.ceil(current_hidden * 1.5), 32))

        if self._contains_any(feedback, ["seq_length", "sequence length", "longer sequence", "temporal patterns", "timing performance"]):
            current_seq = int(current_config.get("seq_length", 365) or 365)
            seq_max = int((family_seq_bounds or {}).get("max", 730))
            updates["seq_length"] = min(seq_max, current_seq + 30)

        if self._contains_any(feedback, ["dropout", "regularization"]):
            current_dropout = float(current_config.get("output_dropout", 0.4))
            updates["output_dropout"] = max(0.1, round(current_dropout - 0.1, 3))

        if self._contains_any(feedback, ["learning_rate", "learning rate", "optimiz", "fine-tune", "parameter", "residual correction"]):
            current_lr = self._extract_base_learning_rate(current_config.get("learning_rate", {0: 0.001}))
            updates["learning_rate"] = {0: round(max(1e-4, current_lr * 0.5), 6)}

        if self._contains_any(feedback, ["epoch", "epochs", "train longer", "convergence", "gr4j parameter", "x1-x4", "base model performance", "base hydrological simulation"]):
            current_epochs = int(current_config.get("epochs", 30) or 30)
            updates["epochs"] = min(100, current_epochs + 10)

        if self._contains_any(feedback, ["batch_size", "batch size"]):
            current_batch = int(current_config.get("batch_size", 256) or 256)
            updates["batch_size"] = min(512, max(64, current_batch))

        if not updates:
            # Generic fallback for fine-tuning suggestions that do not name exact config keys.
            current_lr = self._extract_base_learning_rate(current_config.get("learning_rate", {0: 0.001}))
            current_epochs = int(current_config.get("epochs", 30) or 30)
            updates["learning_rate"] = {0: round(max(1e-4, current_lr * 0.5), 6)}
            updates["epochs"] = min(100, current_epochs + 10)

        return updates

    async def _get_finetune_updates(
        self,
        task: Task,
        config_path: Path,
        architecture: Optional[Dict[str, Any]] = None,
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        constraints = task.config.constraints or {}
        if not self._fine_tune_requested(task):
            return {}, {"source": "not_applicable"}

        family_seq_bounds = self._get_family_seq_bounds(architecture)
        current_config = self._load_config(config_path)
        evidence_context = self._graph_tuning_context(task, current_config, architecture)
        training_curve_summary = (evidence_context["training_curve_summary"] if evidence_context
                                  else self._extract_latest_training_curve_summary(task))
        tuning_history_summary = (json.dumps(evidence_context["history"], ensure_ascii=False) if evidence_context
                                  else self._memory_store.summarize_tuning_history(task, limit=5))
        llm_result = await self._suggest_parameter_updates_with_llm(task, current_config, architecture)
        if llm_result:
            sanitized = self._sanitize_parameter_updates(
                llm_result.get("parameter_updates") or {},
                current_config,
                training_curve_summary=training_curve_summary,
                primary_parameter=llm_result.get("primary_parameter"),
                family_seq_bounds=family_seq_bounds,
            )
            if sanitized:
                metadata = {
                    "source": "llm",
                    "reasoning": llm_result.get("reasoning", ""),
                    "expected_effect": llm_result.get("expected_effect", ""),
                    "llm_parameter_updates": llm_result.get("parameter_updates") or {},
                    "sanitized_parameter_updates": sanitized,
                    "primary_parameter": self._pick_primary_parameter(
                        sanitized,
                        training_curve_summary=training_curve_summary,
                        preferred=llm_result.get("primary_parameter"),
                    ),
                    "training_curve_summary": training_curve_summary,
                    "tuning_history_summary": tuning_history_summary,
                    "input_evidence_context": evidence_context,
                }
                return self._select_finetune_candidate_for_current_path(
                    task=task,
                    architecture=architecture,
                    current_config=current_config,
                    primary_updates=sanitized,
                    metadata=metadata,
                    family_seq_bounds=family_seq_bounds,
                )

        fallback = self._sanitize_parameter_updates(
            self._derive_parameter_updates(
                task, config_path, family_seq_bounds=family_seq_bounds,
                feedback_override=evidence_context["evaluator_feedback"] if evidence_context else None,
            ),
            current_config,
            training_curve_summary=training_curve_summary,
            family_seq_bounds=family_seq_bounds,
        )
        self._notify_progress("[FALLBACK:EXPERIMENTER_RULE_FINETUNE] Using constrained rule-based fine-tune update.")
        metadata = {
            "source": "rule_fallback",
            "fallback_marker": "FALLBACK:EXPERIMENTER_RULE_FINETUNE",
            "reasoning": "LLM output invalid, empty, or unchanged. Used rule-based fallback updates.",
            "expected_effect": "",
            "llm_parameter_updates": llm_result.get("parameter_updates") if llm_result else {},
            "sanitized_parameter_updates": fallback,
            "primary_parameter": self._pick_primary_parameter(fallback, training_curve_summary=training_curve_summary),
            "training_curve_summary": training_curve_summary,
            "tuning_history_summary": tuning_history_summary,
            "input_evidence_context": evidence_context,
        }
        return self._select_finetune_candidate_for_current_path(
            task=task,
            architecture=architecture,
            current_config=current_config,
            primary_updates=fallback,
            metadata=metadata,
            family_seq_bounds=family_seq_bounds,
        )

    def _select_finetune_candidate_for_current_path(
        self,
        *,
        task: Task,
        architecture: Optional[Dict[str, Any]],
        current_config: Dict[str, Any],
        primary_updates: Dict[str, Any],
        metadata: Dict[str, Any],
        family_seq_bounds: Optional[Dict[str, int]] = None,
    ) -> tuple[Dict[str, Any], Dict[str, Any]]:
        inactive = inactive_graph_tuning_parameters(architecture)
        allow_repeat = self._allow_repeat_same_config(task)
        from hydroautoscientist.experimentation.study_budget import enabled, existing_configuration
        constraints = getattr(getattr(task, 'config', None), 'constraints', {}) or {}
        configuration_mode = enabled(constraints)
        if not architecture or (allow_repeat and not inactive and not configuration_mode):
            return primary_updates, metadata

        if inactive:
            metadata = {**metadata, "inactive_tuning_parameters": inactive,
                        "inactive_primary_updates_removed": {
                            key: value for key, value in primary_updates.items() if key in inactive
                        }}

        training_curve_summary = metadata.get("training_curve_summary") or {}
        candidates = self._build_finetune_candidate_updates(
            primary_updates=primary_updates,
            current_config=current_config,
            training_curve_summary=training_curve_summary,
            primary_parameter=metadata.get("primary_parameter"),
            family_seq_bounds=family_seq_bounds,
            inactive_parameters=inactive,
        )
        if not candidates:
            exhausted_metadata = {
                **metadata,
                "sanitized_parameter_updates": {},
                "primary_parameter": None,
                "candidate_selection_status": "fine_tune_space_exhausted",
                "fine_tune_space_exhausted": True,
                "duplicate_candidate_skipped": [],
            }
            return {}, exhausted_metadata

        skipped: list[Dict[str, Any]] = []
        for index, candidate in enumerate(candidates):
            candidate_config = self._config_with_parameter_updates(current_config, candidate)
            if configuration_mode:
                candidate_config.update(self._config_generator._extract_task_overrides(task))
                if constraints.get('comparison_limits', {}).get('enabled'):
                    from hydroautoscientist.experimentation.comparison_limits import normalize_parameters
                    normalize_parameters(candidate_config, architecture['architecture_type'])
                match = existing_configuration(constraints, architecture_graph_hash(architecture), candidate_config)
                if match:
                    skipped.append({'candidate_index': index, 'parameter_updates': candidate,
                                    'configuration_id': match['configuration_id'],
                                    'reason': 'existing_effective_configuration'})
                    continue
            signature = self._memory_store.build_experiment_signature(
                architecture=architecture,
                experiment_settings=candidate_config,
            )
            duplicate_entry = None if allow_repeat else self._find_duplicate_experiment(task, signature)
            if duplicate_entry:
                skipped.append(
                    {
                        "candidate_index": index,
                        "fingerprint": signature.get("fingerprint"),
                        "parameter_updates": candidate,
                        "duplicate_experiment": self._summarize_duplicate_entry(duplicate_entry),
                    }
                )
                self._notify_progress(
                    "duplicate_candidate_skipped: Fine-tune candidate fingerprint already exists; trying next candidate."
                )
                continue

            selected_metadata = {
                **metadata,
                "sanitized_parameter_updates": candidate,
                "primary_parameter": self._pick_primary_parameter(
                    candidate,
                    training_curve_summary=training_curve_summary,
                    preferred=metadata.get("primary_parameter"),
                ),
                "candidate_selection_status": (
                    "selected_non_duplicate" if skipped else
                    "selected_active_parameter_alternative" if metadata.get("inactive_primary_updates_removed") else
                    "primary_selected"
                ),
                "candidate_index": index,
                "duplicate_candidate_skipped": skipped,
                "candidate_experiment_signature": signature,
            }
            return candidate, selected_metadata

        exhausted = self._fine_tune_space_exhausted(task, skipped_candidates=skipped, candidates=candidates)
        return {}, {
            **metadata,
            "sanitized_parameter_updates": {},
            "primary_parameter": None,
            "candidate_selection_status": "fine_tune_space_exhausted" if exhausted else "duplicate_candidates_only",
            "fine_tune_space_exhausted": exhausted,
            "duplicate_candidate_skipped": skipped,
        }

    def _build_finetune_candidate_updates(
        self,
        *,
        primary_updates: Dict[str, Any],
        current_config: Dict[str, Any],
        training_curve_summary: Optional[Dict[str, Any]] = None,
        primary_parameter: Optional[str] = None,
        family_seq_bounds: Optional[Dict[str, int]] = None,
        inactive_parameters: Optional[Dict[str, str]] = None,
    ) -> list[Dict[str, Any]]:
        candidates: list[Dict[str, Any]] = []

        def add_candidate(raw_updates: Dict[str, Any], preferred: Optional[str] = None) -> None:
            raw_updates = {key: value for key, value in raw_updates.items()
                           if key not in (inactive_parameters or {})}
            sanitized = self._sanitize_parameter_updates(
                raw_updates,
                current_config,
                training_curve_summary=training_curve_summary,
                primary_parameter=preferred,
                family_seq_bounds=family_seq_bounds,
            )
            if not sanitized:
                return
            encoded = json.dumps(sanitized, sort_keys=True, ensure_ascii=False, default=str)
            if encoded in seen:
                return
            seen.add(encoded)
            candidates.append(sanitized)

        seen: set[str] = set()
        add_candidate(primary_updates, preferred=primary_parameter)

        bounds = self._get_hyperparameter_bounds()
        current_lr = self._extract_base_learning_rate(current_config.get("learning_rate", {0: 0.001}))
        current_epochs = int(current_config.get("epochs", 30) or 30)
        current_hidden = int(current_config.get("hidden_size", 64) or 64)
        current_seq = int(current_config.get("seq_length", 365) or 365)
        current_dropout = float(current_config.get("output_dropout", 0.4))

        lr_min = float((bounds.get("learning_rate") or {}).get("min", 1e-4))
        lr_candidate = {0: round(max(lr_min, current_lr * 0.5), 6)}
        epoch_candidate = min(int((bounds.get("epochs") or {}).get("max", 100)), current_epochs + 10)
        hidden_step = int((bounds.get("hidden_size") or {}).get("step", 32))
        hidden_candidate = min(
            int((bounds.get("hidden_size") or {}).get("max", 256)),
            self._round_to_multiple(current_hidden + hidden_step, hidden_step),
        )
        seq_max = int((family_seq_bounds or {}).get("max", (bounds.get("seq_length") or {}).get("max", 730)))
        seq_candidate = min(seq_max, current_seq + 30)
        dropout_candidate = round(
            min(float((bounds.get("output_dropout") or {}).get("max", 0.8)), current_dropout + 0.1),
            3,
        )

        diagnosis = str((training_curve_summary or {}).get("diagnosis") or "").strip().lower()
        # Build a diverse pool that includes cross-parameter combinations so
        # that consecutive fine-tune cycles don't immediately exhaust all
        # candidates.  Each attempt tweaks a different parameter dimension.
        ordered: list[tuple[Dict[str, Any], Optional[str]]] = []
        if diagnosis == "undertrained":
            ordered = [
                ({"epochs": epoch_candidate}, "epochs"),
                ({"hidden_size": hidden_candidate}, "hidden_size"),
                ({"learning_rate": lr_candidate, "epochs": epoch_candidate}, "learning_rate"),
                ({"seq_length": seq_candidate}, "seq_length"),
                ({"hidden_size": hidden_candidate, "epochs": epoch_candidate}, "hidden_size"),
            ]
        elif diagnosis == "overfitting":
            dropout_mid = round(min(0.8, current_dropout + 0.2), 3)
            lr_lower = {0: round(max(lr_min, current_lr * 0.25), 6)}
            ordered = [
                ({"output_dropout": dropout_candidate}, "output_dropout"),
                ({"learning_rate": lr_candidate}, "learning_rate"),
                ({"hidden_size": max(32, current_hidden - hidden_step)}, "hidden_size"),
                ({"output_dropout": dropout_mid, "learning_rate": lr_lower}, "output_dropout"),
                ({"output_dropout": dropout_mid}, "output_dropout"),
            ]
        elif diagnosis == "plateau":
            lr_lower = {0: round(max(lr_min, current_lr * 0.25), 6)}
            hs_up = min(256, current_hidden + hidden_step * 2)
            ordered = [
                ({"learning_rate": lr_candidate}, "learning_rate"),
                ({"hidden_size": hidden_candidate}, "hidden_size"),
                ({"seq_length": seq_candidate}, "seq_length"),
                ({"learning_rate": lr_lower, "epochs": epoch_candidate}, "learning_rate"),
                ({"hidden_size": hs_up, "learning_rate": lr_lower}, "hidden_size"),
                ({"seq_length": seq_candidate + 30}, "seq_length"),
            ]
        else:
            ordered = [
                ({"learning_rate": lr_candidate}, "learning_rate"),
                ({"epochs": epoch_candidate}, "epochs"),
                ({"hidden_size": hidden_candidate}, "hidden_size"),
                ({"output_dropout": dropout_candidate}, "output_dropout"),
                ({"seq_length": seq_candidate}, "seq_length"),
                ({"hidden_size": hidden_candidate, "learning_rate": lr_candidate}, "hidden_size"),
            ]

        for raw_updates, preferred in ordered:
            add_candidate(raw_updates, preferred=preferred)

        return candidates

    def _config_with_parameter_updates(
        self,
        current_config: Dict[str, Any],
        parameter_updates: Dict[str, Any],
    ) -> Dict[str, Any]:
        candidate_config = copy.deepcopy(current_config)
        for key, value in parameter_updates.items():
            candidate_config[key] = value
        return candidate_config

    def _fine_tune_space_exhausted(
        self,
        task: Task,
        *,
        skipped_candidates: list[Dict[str, Any]],
        candidates: list[Dict[str, Any]],
    ) -> bool:
        if not candidates:
            return True
        if len(skipped_candidates) < len(candidates):
            return False
        # The current path tree is exhausted once every bounded candidate has
        # already been fingerprinted, regardless of whether the old runs were
        # good or bad; there is no new fine-tune point left to train.
        if len(skipped_candidates) == len(candidates):
            return True
        return False

    async def _suggest_parameter_updates_with_llm(
        self,
        task: Task,
        current_config: Dict[str, Any],
        architecture: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        inactive = inactive_graph_tuning_parameters(architecture)
        allowed = self.ALLOWED_FINETUNE_FIELDS - inactive.keys()
        memory_summary = self._memory_store.summarize_entries(task, limit=3)
        evidence_context = self._graph_tuning_context(task, current_config, architecture)
        training_curve_summary = (evidence_context["training_curve_summary"] if evidence_context
                                  else self._extract_latest_training_curve_summary(task))
        tuning_history_summary = (json.dumps(evidence_context["history"], ensure_ascii=False) if evidence_context
                                  else self._memory_store.summarize_tuning_history(task, limit=5))
        prompt = self._skill.get_prompt(
            "suggest_finetune_updates",
            current_config=json.dumps(self._extract_tunable_config(current_config), ensure_ascii=False, indent=2),
            current_metrics=json.dumps(evidence_context["current_metrics"] if evidence_context
                                       else self._extract_current_metrics(task), ensure_ascii=False, indent=2),
            training_curve_summary=json.dumps(training_curve_summary, ensure_ascii=False, indent=2),
            evaluator_feedback=(evidence_context["evaluator_feedback"] if evidence_context
                                else self._build_evaluator_feedback_context(task)),
            memory_summary=memory_summary,
            tuning_history_summary=tuning_history_summary,
            allowed_parameters=", ".join(sorted(allowed)),
        )
        if evidence_context:
            scope = {k: v for k, v in evidence_context.items() if k not in {
                "current_metrics", "training_curve_summary", "evaluator_feedback", "history",
            }}
            prompt = GRAPH_TUNING_INSTRUCTIONS + json.dumps(scope, ensure_ascii=False, indent=2) + "\n\n" + prompt
        if inactive:
            prompt += "\nDo not tune these inactive graph configuration fields: " + json.dumps(inactive)
        study = (task.config.constraints or {}).get("first_wave_settings")
        if study:
            prompt += "\nBinding study choices (override generic examples): " + json.dumps({
                "seq_length": study["sequence_lengths"], "hidden_size": study["hidden_sizes"],
                "batch_size": study["batch_sizes"], "output_dropout": study["output_dropouts"],
                "learning_rate": [study["learning_rate"]["minimum"], study["learning_rate"]["maximum"]],
            })

        try:
            self._notify_progress("Requesting LLM fine-tune parameter suggestion...")
            response = await self.llm_client.chat(
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            self._notify_progress("Parsing LLM fine-tune suggestion...")
            return self._parse_json_response(response)
        except Exception:
            return None

    def _sanitize_parameter_updates(
        self,
        parameter_updates: Dict[str, Any],
        current_config: Dict[str, Any],
        training_curve_summary: Optional[Dict[str, Any]] = None,
        primary_parameter: Optional[str] = None,
        family_seq_bounds: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        sanitized: Dict[str, Any] = {}
        bounds = self._get_hyperparameter_bounds()
        for key, value in (parameter_updates or {}).items():
            if key not in self.ALLOWED_FINETUNE_FIELDS:
                continue

            try:
                if key == "learning_rate":
                    normalized = self._normalize_learning_rate_value(value)
                    lr_bounds = bounds.get("learning_rate", {})
                    lr = self._extract_base_learning_rate(normalized)
                    lr = min(float(lr_bounds.get("max", 0.001)), max(float(lr_bounds.get("min", 1e-4)), lr))
                    normalized = {0: round(lr, 6)}
                    current_lr = self._extract_base_learning_rate(current_config.get("learning_rate", {0: 0.001}))
                    if abs(self._extract_base_learning_rate(normalized) - current_lr) > 1e-12:
                        sanitized[key] = normalized
                elif key == "epochs":
                    epoch_bounds = bounds.get("epochs", {})
                    new_value = max(int(epoch_bounds.get("min", 10)), min(int(epoch_bounds.get("max", 100)), int(value)))
                    if new_value != int(current_config.get("epochs", 30) or 30):
                        sanitized[key] = new_value
                elif key == "hidden_size":
                    current_hidden = int(current_config.get("hidden_size", 64) or 64)
                    hidden_bounds = bounds.get("hidden_size", {})
                    hidden_step = int(hidden_bounds.get("step", 32))
                    new_value = self._round_to_multiple(int(value), hidden_step)
                    new_value = min(int(hidden_bounds.get("max", 256)), max(int(hidden_bounds.get("min", 32)), new_value))
                    if new_value != current_hidden:
                        sanitized[key] = new_value
                elif key == "batch_size":
                    current_batch = int(current_config.get("batch_size", 256) or 256)
                    batch_bounds = bounds.get("batch_size", {})
                    new_value = min(int(batch_bounds.get("max", 512)), max(int(batch_bounds.get("min", 16)), int(value)))
                    if new_value != current_batch:
                        sanitized[key] = new_value
                elif key == "seq_length":
                    current_seq = int(current_config.get("seq_length", 365) or 365)
                    seq_min = int((family_seq_bounds or {}).get("min", bounds.get("seq_length", {}).get("min", 30)))
                    seq_max = int((family_seq_bounds or {}).get("max", bounds.get("seq_length", {}).get("max", 730)))
                    new_value = min(seq_max, max(seq_min, int(value)))
                    if new_value != current_seq:
                        sanitized[key] = new_value
                elif key == "output_dropout":
                    current_dropout = float(current_config.get("output_dropout", 0.4))
                    dropout_bounds = bounds.get("output_dropout", {})
                    new_value = round(
                        min(float(dropout_bounds.get("max", 0.8)), max(float(dropout_bounds.get("min", 0.0)), float(value))),
                        3,
                    )
                    if abs(new_value - current_dropout) > 1e-12:
                        sanitized[key] = new_value
                elif key == "initial_forget_bias":
                    current_bias = int(current_config.get("initial_forget_bias", 3) or 3)
                    bias_bounds = bounds.get("initial_forget_bias", {})
                    new_value = min(int(bias_bounds.get("max", 8)), max(int(bias_bounds.get("min", 0)), int(value)))
                    if new_value != current_bias:
                        sanitized[key] = new_value
            except (TypeError, ValueError):
                continue

        return self._limit_update_scope(
            sanitized,
            training_curve_summary=training_curve_summary,
            primary_parameter=primary_parameter,
        )

    def _load_config(self, config_path: Path) -> Dict[str, Any]:
        yaml = YAML(typ="safe")
        with config_path.open(encoding="utf-8") as f:
            return yaml.load(f) or {}

    def _apply_parameter_updates_to_config(
        self,
        config_path: Path,
        parameter_updates: Dict[str, Any],
    ) -> None:
        yaml = YAML()
        with config_path.open(encoding="utf-8") as f:
            config = yaml.load(f) or {}

        for key, value in parameter_updates.items():
            config[key] = value

        with config_path.open("w", encoding="utf-8") as f:
            yaml.dump(config, f)

    def _reapply_proxy_budget_after_parameter_updates(
        self,
        config_path: Path,
        experiment_budget: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Ensure fine-tune updates cannot exceed the selected proxy budget."""
        if not isinstance(experiment_budget, dict):
            return {}
        if str(experiment_budget.get("level") or "").strip().lower() != "proxy_run":
            return {}
        return apply_proxy_budget_to_config(config_path, experiment_budget)

    def _reapply_comparison_full_run_budget(
        self,
        *,
        task: Task,
        config_path: Path,
        experiment_budget: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Re-pin comparison full runs after evaluator hyperparameter updates.

        Native production workflows may intentionally increase epochs during a
        fine-tune.  The sealed comparison arm cannot do that: its resource
        unit is fixed by the manifest.  The marker is supplied only by the
        comparison adapter, so ordinary HAS tasks retain their adaptive
        training behavior.
        """
        if not isinstance(experiment_budget, dict):
            return {}
        if str(experiment_budget.get("level") or "").strip().lower() != "full_run":
            # Navigator can replace the budget with an adaptive proxy/full
            # ladder between iterations.  Comparison mode still requires the
            # fixed full-run fidelity, so do not use the incoming level as a
            # gate here.
            if self._comparison_full_run_epoch_budget(task) is None:
                return {}
        comparison_epoch_budget = self._comparison_full_run_epoch_budget(task)
        if comparison_epoch_budget is None:
            return {}
        pinned_budget = self._pin_comparison_full_run_budget(
            experiment_budget,
            comparison_epoch_budget,
        )
        return apply_full_run_budget_to_config(config_path, pinned_budget)

    @staticmethod
    def _comparison_full_run_epoch_budget(task: Task) -> Optional[int]:
        constraints = task.config.constraints or {}
        from hydroautoscientist.experimentation.study_budget import enabled
        if enabled(constraints):
            return None  # Stage-aware contracts replace the old blanket override.
        if constraints.get("comparison_resource_unit_limit") in (None, ""):
            return None
        raw = constraints.get("comparison_full_run_epoch_budget")
        if raw in (None, ""):
            return None
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _pin_comparison_full_run_budget(
        experiment_budget: Dict[str, Any],
        epoch_budget: int,
        *,
        allow_early_stopping: bool = False,
    ) -> Dict[str, Any]:
        """Return a full-run budget pinned to the frozen comparison fidelity."""
        fixed_epochs = max(1, int(epoch_budget))
        pinned = dict(experiment_budget or {})
        pinned.update(
            {
                "level": "full_run",
                "budget_stage": "full_run",
                "target_full_epochs": fixed_epochs,
                "max_epochs": fixed_epochs,
                "early_stopping": True,
            }
        )
        if allow_early_stopping:
            # Controlled Parent/Child comparisons freeze the ceiling, not the
            # observed epoch count.  Both arms use the same global-best
            # validation-loss stopper with a 20-epoch floor and 10-epoch
            # patience.
            pinned.update(
                {
                    "min_epochs": min(20, fixed_epochs),
                    "patience_early_stopping": 10,
                    "early_stopping_mode": "global_best",
                    "early_stopping_metric": "loss",
                }
            )
        else:
            pinned["min_epochs"] = fixed_epochs
        # Preserve an explicitly configured stopping policy, but keep its
        # absolute floor meaningful when a small comparison budget is used.
        try:
            floor = int(pinned.get("early_stopping_floor_epochs") or 20)
        except (TypeError, ValueError):
            floor = 20
        pinned["early_stopping_floor_epochs"] = min(fixed_epochs, max(1, floor))
        return normalize_experiment_budget(pinned)

    def _extract_base_learning_rate(self, value: Any) -> float:
        if isinstance(value, dict):
            normalized = {int(k): float(v) for k, v in value.items()}
            return normalized[min(normalized.keys())]
        return float(value or 0.001)

    def _normalize_learning_rate_value(self, value: Any) -> Dict[int, float]:
        if isinstance(value, dict):
            normalized = {int(k): float(v) for k, v in value.items()}
            return {min(normalized.keys()): max(1e-6, min(0.1, normalized[min(normalized.keys())]))}
        return {0: max(1e-6, min(0.1, float(value)))}

    def _round_to_multiple(self, value: int, base: int) -> int:
        return max(base, int(math.ceil(value / base) * base))

    def _get_family_seq_bounds(
        self,
        architecture: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, int]:
        """Return {min, max} seq_length bounds for the architecture family.

        Falls back to global hyperparameter_bounds.seq_length when the
        architecture dict is missing or the family is not configured.
        """
        family = ""
        if isinstance(architecture, dict):
            family = str(
                architecture.get("architecture_family")
                or architecture.get("architecture_type")
                or ""
            ).strip().lower()

        family_configs = self._settings.get_project_config(
            "agents", "experimenter", "family_seq_lengths", default={},
        )
        if isinstance(family_configs, dict) and family and family in family_configs:
            fc = family_configs[family]
            if isinstance(fc, dict):
                return {
                    "min": int(fc.get("min", 30)),
                    "max": int(fc.get("max", 730)),
                }

        bounds = self._get_hyperparameter_bounds().get("seq_length", {})
        return {
            "min": int(bounds.get("min", 30)),
            "max": int(bounds.get("max", 730)),
        }

    def _get_hyperparameter_bounds(self) -> Dict[str, Dict[str, Any]]:
        bounds = self._settings.get_project_config(
            "agents",
            "experimenter",
            "hyperparameter_bounds",
            default={},
        )
        return bounds if isinstance(bounds, dict) else {}

    def _contains_any(self, text: str, keywords: list[str]) -> bool:
        return any(keyword in text for keyword in keywords)

    def _extract_tunable_config(self, current_config: Dict[str, Any]) -> Dict[str, Any]:
        snapshot = {}
        for key in sorted(self.ALLOWED_FINETUNE_FIELDS):
            if key in current_config:
                snapshot[key] = current_config[key]
        return snapshot

    def _graph_tuning_context(
        self, task: Task, current_config: Dict[str, Any],
        architecture: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        if not architecture_graph_hash(architecture):
            return None
        signature = self._memory_store.build_experiment_signature(
            architecture=architecture, experiment_settings=current_config,
        )
        budget = (task.config.constraints or {}).get("experiment_budget") or {}
        signature["payload"]["training_origin"] = {
            "kind": "requested_not_yet_resolved_by_training_runner",
            "resume_run_dir": budget.get("resume_run_dir"),
            "checkpoint_path": current_config.get("checkpoint_path"),
        }
        from hydroautoscientist.search.local_trial_portfolio import source_tuning_entries
        return build_graph_tuning_context(
            task_id=str(task.id), architecture=architecture,
            current_signature=signature, entries=source_tuning_entries(task, self._memory_store) + self._memory_store.load_entries(task),
        )

    def _extract_current_metrics(self, task: Task) -> Dict[str, Any]:
        memory_entries = self._memory_store.load_entries(task)
        if not memory_entries:
            return {}
        latest = memory_entries[-1]
        return (latest.get("evaluation") or {}).get("metrics", {})

    def _extract_latest_training_curve_summary(self, task: Task) -> Dict[str, Any]:
        memory_entries = self._memory_store.load_entries(task)
        for entry in reversed(memory_entries):
            tuning = entry.get("tuning_metadata") or {}
            curve = tuning.get("training_curve_summary")
            if curve:
                return curve
        return {}

    def _pick_primary_parameter(
        self,
        updates: Dict[str, Any],
        training_curve_summary: Optional[Dict[str, Any]] = None,
        preferred: Optional[str] = None,
    ) -> Optional[str]:
        if not updates:
            return None

        if preferred in updates:
            return preferred

        diagnosis = (training_curve_summary or {}).get("diagnosis")
        if diagnosis == "undertrained":
            for candidate in ["epochs", "learning_rate", "hidden_size"]:
                if candidate in updates:
                    return candidate
        if diagnosis == "overfitting":
            for candidate in ["output_dropout", "hidden_size", "learning_rate"]:
                if candidate in updates:
                    return candidate
        if diagnosis == "plateau":
            for candidate in ["learning_rate", "hidden_size", "seq_length"]:
                if candidate in updates:
                    return candidate

        for candidate in ["learning_rate", "epochs", "hidden_size", "output_dropout", "seq_length", "batch_size", "initial_forget_bias"]:
            if candidate in updates:
                return candidate
        return next(iter(updates.keys()))

    def _limit_update_scope(
        self,
        updates: Dict[str, Any],
        training_curve_summary: Optional[Dict[str, Any]] = None,
        primary_parameter: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Keep fine-tuning changes small and attributable."""
        if len(updates) <= 1:
            return updates

        primary = self._pick_primary_parameter(
            updates,
            training_curve_summary=training_curve_summary,
            preferred=primary_parameter,
        )
        if not primary:
            return updates

        limited = {primary: updates[primary]}
        allowed_pair = {
            "learning_rate": "epochs",
            "epochs": "learning_rate",
            "hidden_size": "output_dropout",
            "output_dropout": "hidden_size",
        }.get(primary)

        if allowed_pair and allowed_pair in updates:
            limited[allowed_pair] = updates[allowed_pair]

        return limited

    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        json_match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(1))

        json_match = re.search(r"\{.*\}", response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))

        raise ValueError("No valid JSON found in LLM response")

    def _build_evaluator_feedback_context(self, task: Task) -> str:
        """Combine evaluator reasoning and suggestions for fine-tuning prompts."""
        constraints = task.config.constraints or {}
        reasoning = str(constraints.get("latest_evaluator_reasoning") or "").strip()
        suggestions = str(constraints.get("latest_evaluator_feedback") or "").strip()
        if reasoning and suggestions:
            return f"{reasoning} | {suggestions}"
        return reasoning or suggestions

    def _materialize_candidate_assets(
        self,
        experiment: Experiment,
        implement_result: Dict[str, Any],
    ) -> list[str]:
        module_plan = implement_result.get("module_plan") or {}
        if str(module_plan.get("generation_mode") or "").strip().lower() != "llm_branch_completion":
            return []

        missing_module_ids = [str(value).strip() for value in (module_plan.get("missing_module_ids") or []) if str(value).strip()]
        generation_metadata = implement_result.get("model_generation_metadata") or {}
        generated_assets = generation_metadata.get("generated_branch_assets") or {}
        blueprint = implement_result.get("blueprint")
        if not missing_module_ids or not generated_assets or blueprint is None:
            return []

        generated: list[str] = []
        for key, generated_asset in generated_assets.items():
            module_id = str(generated_asset.get("module_id") or "").strip()
            if not module_id or module_id not in missing_module_ids:
                continue
            module_spec = self._module_registry.get_module(module_id)
            if module_spec is None:
                continue
            asset_files = dict(generated_asset.get("asset_files") or {})
            if not asset_files:
                continue
            self._module_registry.create_candidate_asset(
                module_id=module_id,
                module_type=module_spec.module_type,
                source_task_id=experiment.task_id,
                asset_files=asset_files,
                entrypoint=module_spec.entrypoint,
                compatible_with=module_spec.compatible_with,
                data_requirements=blueprint.data_requirements,
                output_contract=module_spec.output_contract,
                config_requirements=module_spec.config_requirements,
            )
            generated.append(module_id)
        return generated


class PlaceholderExperimenterAgent(ExperimenterAgent):
    """Fail-fast placeholder used only in tests that explicitly inject it."""

    async def implement_model(self, architecture: Dict[str, Any]) -> Optional[Path]:
        raise RuntimeError("PlaceholderExperimenterAgent cannot implement real model code.")

    async def generate_config(
        self,
        task: Task,
        architecture: Dict[str, Any],
        experiment: Experiment,
    ) -> Path:
        raise RuntimeError("PlaceholderExperimenterAgent cannot generate NeuralHydrology configs.")

    async def run_training(
        self,
        config_path: Path,
        experiment: Experiment,
    ) -> Dict[str, Any]:
        raise RuntimeError("PlaceholderExperimenterAgent cannot run training or produce metrics.")

    async def execute(
        self,
        task: Task,
        architecture: Dict[str, Any] = None,
    ) -> AgentResult:
        return AgentResult(
            success=False,
            data={"fallback_marker": "REMOVED_PLACEHOLDER_EXPERIMENTER"},
            message=(
                "PlaceholderExperimenterAgent is disabled because mock metrics would "
                "pollute scientific iteration history."
            ),
        )
