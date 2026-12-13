"""
Config Generator - Generates neuralhydrology config.yml files.

This module generates training configuration files based on architecture
 designs from the Planner Agent and task configurations.
"""

import csv
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from ruamel.yaml import YAML

from hydroautoscientist.domain.architecture_semantics import (
    GR4J_CONCEPTUAL_MODULES,
    PET_NATIVE_ALIASES,
    PRECIPITATION_ALIASES,
    canonical_component_token,
    resolve_gr4j_pet_input_source,
)
from hydroautoscientist.config.model_registry import get_model_registry
from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.data.basin_files import resolve_task_basin_file
from hydroautoscientist.data.dataset_capabilities import (
    CAMELS_TO_CARAVAN_COLUMN_MAP,
    CARAVAN_TO_CAMELS_COLUMN_MAP,
    DatasetCapabilityStore,
)
from hydroautoscientist.data.feature_capabilities import (
    FeatureCapabilityResolver,
    canonical_static_feature_name,
)
from hydroautoscientist.experimentation.module_library import get_module_registry
from hydroautoscientist.experimentation.feature_aliases import (
    _all_aliases,
    canonical_dynamic_input_name,
)
from hydroautoscientist.experimentation.physical_target_scaler import (
    PHYSICAL_TARGET_SEMANTICS_VERSION,
)
from hydroautoscientist.model_clients.base import LLMClient
from hydroautoscientist.domain.experiment import Experiment
from hydroautoscientist.domain.task import Task
from hydroautoscientist.skills.loader import SkillConfig


class ConfigGenerator:
    """Generates neuralhydrology config.yml files."""

    def __init__(self, llm_client: Optional[LLMClient] = None, skill: Optional[SkillConfig] = None):
        self._llm_client = llm_client
        self._skill = skill
        self._settings = get_settings()
        self._yaml = YAML()
        self._yaml.preserve_quotes = True
        self._yaml.indent(mapping=2, sequence=4, offset=2)
        self._config_template_path = self._settings.resolve_project_path("config.yml.example")
        self._module_registry = get_module_registry()
        self._dataset_capability_store = DatasetCapabilityStore(settings=self._settings)
        self._config_template_text_cache: Optional[str] = None
        self._config_template_lines_cache: Optional[List[str]] = None
        self.last_generation_metadata: Dict[str, Any] = {}
        self._last_base_config_requirements_applied: List[str] = []
        self._last_gr4j_pet_input_source: Optional[str] = None
        self._last_static_attribute_filter: Dict[str, Any] = {}
        self._last_static_feature_resolution: Dict[str, Any] = {}
        self._last_regime_input_warnings: List[str] = []

    def _get_dataset_capability_store(self) -> DatasetCapabilityStore:
        if self._dataset_capability_store.settings is not self._settings:
            self._dataset_capability_store = DatasetCapabilityStore(settings=self._settings)
        return self._dataset_capability_store

    @property
    def llm_client(self) -> LLMClient:
        if self._llm_client is None:
            from hydroautoscientist.model_clients.openai_compatible import OpenAICompatibleClient
            settings = get_settings()
            self._llm_client = OpenAICompatibleClient(
                provider=settings.get_llm_provider_for_agent("experimenter"),
                model=settings.get_llm_model_for_agent("experimenter"),
                timeout=settings.get_llm_timeout_for_agent("experimenter"),
            )
        return self._llm_client

    @property
    def skill(self) -> SkillConfig:
        if self._skill is None:
            from hydroautoscientist.skills.loader import get_skill_loader
            self._skill = get_skill_loader().load_skill("experimenter")
        return self._skill

    async def generate_config(
        self,
        task: Task,
        architecture: Dict[str, Any],
        experiment: Experiment,
        use_llm: bool = True,
    ) -> Path:
        config = self._build_base_config(task, architecture, experiment)
        model_requirements = self._build_model_config_requirements(architecture)
        applied_config_requirements = list(self._last_base_config_requirements_applied)
        gr4j_pet_input_source = self._last_gr4j_pet_input_source
        config_override_keys: List[str] = []
        fallback_notes: List[str] = []
        study = (task.config.constraints or {}).get("first_wave_settings")
        parameter_audit: Dict[str, Any] = {}
        if use_llm:
            try:
                config_overrides = await self._suggest_model_specific_config_overrides(task, architecture, config)
                if config_overrides:
                    config.update(config_overrides)
                    config_override_keys = sorted(config_overrides.keys())
                    applied_config_requirements.extend(self._apply_model_config_requirements(config, architecture))
            except Exception as exc:
                if study:
                    from hydroautoscientist.experimentation.study_execution import StudyServicePaused
                    raise StudyServicePaused(f"Study model configuration failed; no default training: {exc}") from exc
                # TEMPORARY_FALLBACK: keep config generation running when optional
                # LLM config overrides fail, but surface the skipped step in
                # metadata so the failure does not disappear.
                fallback_notes.append(f"model_specific_config_overrides_failed: {exc}")

        if use_llm:
            try:
                hyperparams = await self._suggest_hyperparameters(task, architecture, config)
                valid_keys = {
                    "hidden_size",
                    "initial_forget_bias",
                    "output_dropout",
                    "dropout",
                    "epochs",
                    "batch_size",
                    "learning_rate",
                    "optimizer",
                    "loss",
                    "seq_length",
                    "predict_last_n",
                }
                filtered = {k: v for k, v in hyperparams.items() if k in valid_keys}
                if study:
                    sanitized = self._study_hyperparameters(hyperparams, study)
                else:
                    sanitized = self._sanitize_initial_hyperparameters(filtered, config, architecture)
                config.update(sanitized)
                parameter_audit = {"proposed": hyperparams, "accepted": sanitized,
                                   "study_ranges_used": bool(study)}
            except Exception as exc:
                if study:
                    from hydroautoscientist.experimentation.study_execution import StudyServicePaused
                    raise StudyServicePaused(f"Study parameter suggestion invalid; no default training: {exc}") from exc
                # TEMPORARY_FALLBACK: default hyperparameters are valid NH
                # inputs, but failed LLM tuning should remain visible.
                fallback_notes.append(f"hyperparameter_suggestion_failed: {exc}")

        config.update(self._extract_task_overrides(task))
        self._ensure_checkpoint_schedule(config)

        config_path = experiment.config_path
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, "w", encoding="utf-8") as f:
            self._yaml.dump(config, f)

        self.last_generation_metadata = {
            "model_name": str(config.get("model") or ""),
            "config_requirements_applied": sorted(set(applied_config_requirements)),
            "config_override_keys": config_override_keys,
            "allowed_override_fields": list(model_requirements.get("allowed_override_fields") or []),
            "template_sections_used": list(model_requirements.get("template_section_names") or []),
            "config_field_guidance_applied": sorted(
                (model_requirements.get("field_guidance") or {}).keys()
            ),
            "gr4j_pet_input_source": gr4j_pet_input_source,
            "static_attribute_filter": dict(self._last_static_attribute_filter),
            "static_feature_resolution": dict(self._last_static_feature_resolution),
            "regime_input_warnings": list(self._last_regime_input_warnings),
            "fallback_notes": fallback_notes,
            "parameter_suggestion_audit": parameter_audit,
            "fallback_marker": "FALLBACK:CONFIG_GENERATOR_LLM_STEP" if fallback_notes else "",
        }

        return config_path

    def _build_base_config(
        self,
        task: Task,
        architecture: Dict[str, Any],
        experiment: Experiment,
    ) -> Dict[str, Any]:
        default_config = self.skill.config.get("default_hyperparameters", {})
        experiment_defaults = self._settings.get_project_config("defaults", "experiment", default={})
        model_name = self._get_model_name(architecture)
        capabilities = self._discover_dataset_capabilities(task)
        basin_file = self._get_basin_file(task)
        self._last_regime_input_warnings = []
        dynamic_inputs = self._resolve_dynamic_inputs(task, architecture, capabilities)
        shm_conceptual_inputs: List[str] = []
        if model_name == "hybrid_model":
            shm_conceptual_inputs = self._resolve_shm_conceptual_inputs(capabilities["dynamic_inputs"])
            for variable in shm_conceptual_inputs:
                if variable not in dynamic_inputs:
                    dynamic_inputs.append(variable)
        gr4j_pet_input_source = self._resolve_gr4j_pet_input_source(architecture, dynamic_inputs)
        self._last_gr4j_pet_input_source = gr4j_pet_input_source
        static_attributes = self._resolve_static_attributes(task, architecture, capabilities)
        target_variables = self._resolve_target_variables(capabilities)
        forcings = self._resolve_forcings(task, capabilities)
        data_dir = self._get_data_dir(task)
        self._validate_camels_us_basin_coverage(task, basin_file, data_dir, forcings)
        basin_count = self._count_basins_in_file(basin_file)
        self._last_static_attribute_filter = {}

        keeps_statics_for_contract = model_name in {"ealstm"}
        single_basin_one_hot_fallback = model_name == "ealstm" and basin_count <= 1
        if single_basin_one_hot_fallback:
            # NH rejects zero-variance static columns for a single-basin
            # training set, while EA-LSTM still requires x_s or x_one_hot.
            # Use the constant one-hot basin contract instead of feeding
            # unnormalizable catchment attributes.
            self._last_static_attribute_filter = {
                "removed_static_attributes": list(static_attributes),
                "reason": "ealstm_single_basin_one_hot_fallback",
                "kept_static_attributes": [],
            }
            static_attributes = []
        elif basin_count <= 1 and not keeps_statics_for_contract:
            if static_attributes:
                self._last_static_attribute_filter = {
                    "removed_static_attributes": list(static_attributes),
                    "reason": "single_basin_static_normalization_risk",
                }
            static_attributes = []
        elif keeps_statics_for_contract:
            self._last_static_attribute_filter = {
                "kept_static_attributes": list(static_attributes),
                "reason": "ealstm_requires_static_inputs",
            }
        else:
            static_attributes = self._filter_zero_variance_static_attributes(
                task,
                basin_file,
                static_attributes,
            )
        self._reconcile_static_feature_resolution_after_filter(static_attributes)

        dataset_dynamic_inputs = self._map_to_dataset_column_names(
            task, dynamic_inputs, capabilities,
        )
        dataset_shm_conceptual_inputs = self._map_to_dataset_column_names(
            task, shm_conceptual_inputs, capabilities,
        )

        dataset_target_variables = self._map_to_dataset_column_names(
            task, target_variables, capabilities,
        )

        config = {
            "experiment_name": experiment.name,
            "run_dir": str(experiment.results_path),
            "seed": self._resolve_seed(task),
            "model": model_name,
            "checkpoint_path": None,
            "head": "regression",
            "output_activation": "linear",
            "dataset": task.config.data_config.dataset,
            "data_dir": str(data_dir),
            "train_start_date": task.config.data_config.train_start_date,
            "train_end_date": task.config.data_config.train_end_date,
            "validation_start_date": task.config.data_config.validation_start_date,
            "validation_end_date": task.config.data_config.validation_end_date,
            "test_start_date": task.config.data_config.test_start_date,
            "test_end_date": task.config.data_config.test_end_date,
            "per_basin_train_periods_file": None,
            "per_basin_validation_periods_file": None,
            "per_basin_test_periods_file": None,
            "train_basin_file": str(basin_file),
            "validation_basin_file": str(basin_file),
            "test_basin_file": str(basin_file),
            "cache_validation_data": True,
            "forcings": forcings,
            "dynamic_inputs": dataset_dynamic_inputs,
            "static_attributes": static_attributes,
            "hydroatlas_attributes": [],
            "evolving_attributes": [],
            "additional_feature_files": [],
            "use_basin_id_encoding": single_basin_one_hot_fallback,
            "number_of_basins": 1 if single_basin_one_hot_fallback else default_config.get("number_of_basins", 1),
            "target_variables": dataset_target_variables,
            "clip_targets_to_zero": list(dataset_target_variables),
            "hidden_size": default_config.get("hidden_size", 64),
            "initial_forget_bias": default_config.get("initial_forget_bias", 3),
            "output_dropout": default_config.get("dropout", 0.2),
            "epochs": self._resolve_adaptive_epochs(task, default_config),
            "batch_size": default_config.get("batch_size", 128),
            "learning_rate": self._normalize_learning_rate(default_config.get("learning_rate", {0: 0.001})),
            "optimizer": "Adam",
            "loss": "MSE",
            "seq_length": self._get_family_seq_config(architecture)["default"],
            "predict_last_n": default_config.get("predict_last_n", 1),
            "num_workers": default_config.get("num_workers", experiment_defaults.get("num_workers", 0)),
            "validate_every": experiment_defaults.get("validate_every", 1),
            "validate_n_random_basins": experiment_defaults.get("validate_n_random_basins", 4),
            "metrics": list(self.skill.config.get("default_metrics", experiment_defaults.get("metrics", ["NSE", "KGE", "Alpha-NSE", "Beta-NSE"]))),
            "log_interval": experiment_defaults.get("log_interval", 5),
            "log_tensorboard": experiment_defaults.get("log_tensorboard", True),
            "log_n_figures": default_config.get("log_n_figures", experiment_defaults.get("log_n_figures", 0)),
            "save_weights_every": experiment_defaults.get("save_weights_every", 1),
            "save_validation_results": experiment_defaults.get("save_validation_results", False),
            "save_train_data": experiment_defaults.get("save_train_data", False),
            "device": experiment_defaults.get("device", "cuda:0"),
        }

        if static_attributes:
            config["statics_embedding"] = {
                "type": "fc",
                "hiddens": [30, 20, 64],
                "activation": "tanh",
                "dropout": 0.0,
            }

        config["dynamics_embedding"] = {
            "type": "fc",
            "hiddens": [30, 20, 64],
            "activation": "tanh",
            "dropout": 0.0,
        }

        if model_name == "mclstm":
            # MC-LSTM requires a single mass input and unnormalized mass/target
            # variables, and does not support a dynamics embedding. The mass
            # input is declared via ``mass_inputs`` and must be excluded from
            # ``dynamic_inputs`` (NH loads it into ``x_d`` separately).
            standard_mass_input = self._first_matching_input(
                dynamic_inputs,
                PRECIPITATION_ALIASES,
            )
            if not standard_mass_input:
                raise ValueError("MC-LSTM requires a precipitation mass input")
            mass_input = self._map_to_dataset_column_names(task, [standard_mass_input], capabilities)[0]
            config["mass_inputs"] = [mass_input]
            config["dynamic_inputs"] = [
                variable for variable in dataset_dynamic_inputs if variable != mass_input
            ]
            config["custom_normalization"] = {
                mass_input: {"centering": None, "scaling": None},
                dataset_target_variables[0]: {"centering": None, "scaling": None},
            }
            config["dynamics_embedding"] = None

        self._apply_physical_input_duplicates(
            config,
            architecture,
            task,
            dataset_dynamic_inputs,
            capabilities=capabilities,
        )

        body = self._get_architecture_body(architecture)
        coupling_strategy = canonical_component_token(
            (body.get("coupling") or {}).get("strategy", "")
        )
        architecture_family = canonical_component_token(
            body.get("architecture_family")
            or body.get("architecture_type")
            or body.get("type")
            or ""
        )
        physical_prediction_couplings = {
            "dynamic_parameterization",
            "parallel_fusion",
            "residual_correction",
        }
        if (
            model_name != "hybrid_model"
            and (
                coupling_strategy in physical_prediction_couplings
                or architecture_family == "pure_conceptual"
            )
        ):
            # These paths return, add, or blend a conceptual discharge in
            # physical units. Keep neural inputs standardized, but train the
            # prediction head and loss against an unstandardized target so
            # values in mm/day are never combined with z-scores.
            custom = dict(config.get("custom_normalization") or {})
            for target in dataset_target_variables:
                custom[target] = {"centering": None, "scaling": None}
            config["custom_normalization"] = custom

        if model_name == "hybrid_model":
            # LEGACY_NH_COMPATIBILITY: old configurations may still request
            # NeuralHydrology's dedicated HybridModel explicitly.  New
            # dynamic_parameterization plans use the project-owned renderer.
            config["conceptual_model"] = "SHM"
            duplicate_features = {variable: 1 for variable in dataset_shm_conceptual_inputs}
            config["duplicate_features"] = duplicate_features
            config["dynamic_conceptual_inputs"] = [f"{variable}_copy1" for variable in dataset_shm_conceptual_inputs]
            config["warmup_period"] = int(config.get("warmup_period") or 0)
            config["custom_normalization"] = {
                variable: {"centering": None, "scaling": None}
                for variable in (config["dynamic_conceptual_inputs"] + dataset_target_variables)
            }

        self._last_base_config_requirements_applied = self._apply_model_config_requirements(config, architecture)

        return config

    def _apply_physical_input_duplicates(
        self,
        config: Dict[str, Any],
        architecture: Dict[str, Any],
        task: Task,
        dataset_dynamic_inputs: List[str],
        capabilities: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Give conceptual branches / physics constraints raw physical inputs.

        NH standardizes every dynamic input by default.  Conceptual and
        physics-constraint formulas assume physical units (mm/day, degC,
        W/m2), so a standardized column would silently break the mechanism.
        This mirrors the SHM path: NH's ``duplicate_features`` copies the raw
        column to ``{name}_copy1``, ``dynamic_conceptual_inputs`` keeps it in
        ``x_d``, and ``custom_normalization`` marks the copy as un-normalized.
        ``resolve_feature`` prefers ``_copy1`` so the branches automatically
        receive physical values while the data-driven branch keeps the
        standardized originals.
        """
        plan = self._extract_module_plan(architecture)
        model_name = str(self._get_model_name(architecture) or "").strip().lower()
        if model_name == "hybrid_model":
            # NH's SHM path already manages its own conceptual inputs; do not
            # add duplicate features on top of it.
            return
        selected_specs = self._module_registry.get_selected_module_specs(plan)
        physical_specs = [selected_specs.get(key) or {} for key in
                          ("selected_conceptual_module", "selected_physics_module")]
        body = self._get_architecture_body(architecture)
        graph = (body.get("canonical_graph_ir") or architecture.get("canonical_graph_ir")
                 or (body.get("hydrograph_execution") or {}).get("canonical_graph_ir"))
        if isinstance(graph, dict) and graph.get("nodes"):
            # Edited graphs carry a list of modules, without the legacy
            # one-conceptual/one-physics slots. Use the actual graph's union
            # of physical requirements; stale slots must not define its inputs.
            physical_specs = []
            for module_id in dict.fromkeys(node["module_id"] for node in graph["nodes"]):
                module = self._module_registry.get_module(module_id)
                if module is not None and module.module_type in {"conceptual", "physics"}:
                    physical_specs.append(module.to_dict())
        needed: List[str] = []
        for spec in physical_specs:
            requirements = spec.get("data_requirements") or {}
            needed.extend(requirements.get("required_dynamic_variables") or [])
            needed.extend(requirements.get("optional_dynamic_variables") or [])
        needed = [str(name).strip() for name in needed if str(name).strip()]
        if not needed:
            return

        duplicates = dict(config.get("duplicate_features") or {})
        conceptual_inputs = list(config.get("dynamic_conceptual_inputs") or [])
        custom = dict(config.get("custom_normalization") or {})
        # 原生列名（NH Caravan 数据集中实际存在的列）是写入
        # duplicate_features / dynamic_inputs 的唯一合法键。
        # capabilities 里的 dynamic_inputs 是标准名（如 prcp(mm/day)），
        # 不能直接用于写入，只能用于判断数据集是否具备该变量。
        native_available = {
            str(name).strip().lower() for name in dataset_dynamic_inputs
        }
        standard_capabilities = {
            str(name).strip().lower()
            for name in (capabilities.get("dynamic_inputs") or [])
        } if capabilities else set()
        for standard_name in needed:
            # 通过标准名→原生列映射得到 NH 实际列名（如 prcp(mm/day) →
            # total_precipitation_sum），这是写 duplicate_features 的唯一合法键。
            mapped = self._map_to_dataset_column_names(task, [standard_name], capabilities)
            dataset_name = str(mapped[0]) if mapped else standard_name
            # 数据集可用性判断：该变量的 capabilities 标准名（如 vp(Pa) 的
            # dewpoint_mean(C)）或任一别名必须出现在 capabilities 中。
            capability_name = CARAVAN_TO_CAMELS_COLUMN_MAP.get(
                dataset_name, standard_name
            )
            if not (
                str(capability_name).strip().lower() in standard_capabilities
                or str(standard_name).strip().lower() in standard_capabilities
                or any(
                    str(alias).strip().lower() in standard_capabilities
                    for alias in _all_aliases(standard_name)
                )
            ):
                continue
            copy_name = f"{dataset_name}_copy1"
            duplicates[dataset_name] = max(1, int(duplicates.get(dataset_name) or 1))
            if copy_name not in conceptual_inputs:
                conceptual_inputs.append(copy_name)
            custom[copy_name] = {"centering": None, "scaling": None}
            # Do *not* add ``dataset_name`` to ``dynamic_inputs`` here.
            # ``dynamic_inputs`` is consumed by NH's InputLayer and therefore
            # defines the data-driven branch's information set.  NH creates
            # ``duplicate_features`` before it prunes the raw dataframe and
            # retains the resulting ``*_copy1`` because it is listed in
            # ``dynamic_conceptual_inputs``.  Thus a mechanism can receive an
            # unnormalised physical auxiliary input without silently giving
            # that source variable to the LSTM as an additional neural input.

        if duplicates:
            config["duplicate_features"] = duplicates
        if conceptual_inputs:
            config["dynamic_conceptual_inputs"] = conceptual_inputs
        if custom:
            config["custom_normalization"] = custom

    def _resolve_gr4j_pet_input_source(self, architecture: Dict[str, Any], dynamic_inputs: List[str]) -> Optional[str]:
        body = self._get_architecture_body(architecture)
        graph = (body.get("canonical_graph_ir") or architecture.get("canonical_graph_ir")
                 or (body.get("hydrograph_execution") or {}).get("canonical_graph_ir"))
        if isinstance(graph, dict) and graph.get("nodes"):
            # Graph compilation validates explicit feature bindings and process
            # ports. Legacy conceptual labels must not impose a second, narrower
            # list of forcing names on an already explicit graph.
            return None
        conceptual = self._component_dict(body.get("conceptual_model"))
        conceptual_type = canonical_component_token(
            conceptual.get("model_type")
            or body.get("conceptual_module")
            or architecture.get("conceptual_module")
        )
        if conceptual_type not in GR4J_CONCEPTUAL_MODULES:
            return None
        source = resolve_gr4j_pet_input_source(dynamic_inputs)
        if not source:
            raise ValueError(
                "GR4J requires precipitation plus PET support: provide a native PET dynamic input "
                "or enough forcings to infer PET (tmax(C), tmin(C), srad(W/m2))"
            )
        return source

    def _resolve_shm_conceptual_inputs(self, available_dynamic_inputs: List[str]) -> List[str]:
        """Return SHM inputs in the positional order expected by NH's temporary builtin path."""
        precip = self._first_matching_input(available_dynamic_inputs, PRECIPITATION_ALIASES)
        pet = self._first_matching_input(available_dynamic_inputs, PET_NATIVE_ALIASES)
        tmax = self._first_matching_input(available_dynamic_inputs, {"tmax(c)", "tmax"})
        tmin = self._first_matching_input(available_dynamic_inputs, {"tmin(c)", "tmin"})
        missing = [
            label
            for label, value in [
                ("precipitation", precip),
                ("native potential evapotranspiration", pet),
                ("tmax(C)", tmax),
                ("tmin(C)", tmin),
            ]
            if not value
        ]
        if missing:
            raise ValueError(
                "NH HybridModel with SHM requires ordered conceptual inputs "
                "[precipitation, native PET, tmax(C), tmin(C)]; missing: "
                + ", ".join(missing)
            )
        return [precip, pet, tmax, tmin]

    def _first_matching_input(self, values: List[str], aliases: Set[str]) -> Optional[str]:
        normalized_aliases = {str(alias or "").strip().lower() for alias in aliases}
        for value in values:
            if str(value or "").strip().lower() in normalized_aliases:
                return value
        return None

    def _resolve_seed(self, task: Task) -> Optional[int]:
        """Resolve deterministic seed from task overrides or project defaults."""
        constraints = task.config.constraints or {}
        raw_override = constraints.get("seed_override")
        if raw_override not in (None, ""):
            try:
                return int(raw_override)
            except (TypeError, ValueError):
                pass

        project_seed = self._settings.get_project_config("defaults", "experiment", "seed", default=None)
        if project_seed in (None, ""):
            return None
        try:
            return int(project_seed)
        except (TypeError, ValueError):
            return None

    def _extract_task_overrides(self, task: Task) -> Dict[str, Any]:
        constraints = task.config.constraints or {}
        overrides: Dict[str, Any] = {}

        field_mapping = {
            "epochs_override": ("epochs", int),
            "batch_size_override": ("batch_size", int),
            "hidden_size_override": ("hidden_size", int),
            "seq_length_override": ("seq_length", int),
            "predict_last_n_override": ("predict_last_n", int),
            "initial_forget_bias_override": ("initial_forget_bias", int),
            "output_dropout_override": ("output_dropout", float),
            "learning_rate_override": ("learning_rate", float),
            "validate_every_override": ("validate_every", int),
            "validate_n_random_basins_override": ("validate_n_random_basins", int),
            "log_interval_override": ("log_interval", int),
            "log_n_figures_override": ("log_n_figures", int),
            "save_weights_every_override": ("save_weights_every", int),
            "num_workers_override": ("num_workers", int),
            "log_tensorboard_override": ("log_tensorboard", self._parse_bool_override),
            "save_validation_results_override": ("save_validation_results", self._parse_bool_override),
            "save_train_data_override": ("save_train_data", self._parse_bool_override),
        }

        for constraint_key, (config_key, caster) in field_mapping.items():
            raw_value = constraints.get(constraint_key)
            if raw_value in (None, ""):
                continue
            try:
                cast_value = caster(raw_value)
            except (TypeError, ValueError):
                continue
            if config_key == "learning_rate":
                overrides[config_key] = self._normalize_learning_rate(cast_value)
            else:
                overrides[config_key] = cast_value

        return overrides

    def _parse_bool_override(self, value: Any) -> bool:
        """Parse boolean task constraint overrides from CLI/profile strings."""
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in {"1", "true", "yes", "y", "on"}:
            return True
        if text in {"0", "false", "no", "n", "off"}:
            return False
        raise ValueError(f"Invalid boolean override: {value}")

    def _ensure_checkpoint_schedule(self, config: Dict[str, Any]) -> None:
        """Ensure NH saves at least one checkpoint before test evaluation."""
        try:
            epochs = int(config.get("epochs", 1) or 1)
            save_weights_every = int(config.get("save_weights_every", 1) or 1)
        except (TypeError, ValueError):
            return
        epochs = max(1, epochs)
        config["save_weights_every"] = max(1, min(save_weights_every, epochs))

    def _normalize_learning_rate(self, value: Any) -> Dict[int, float]:
        if isinstance(value, dict):
            return {int(k): float(v) for k, v in value.items()}
        if isinstance(value, (int, float)):
            return {0: float(value)}
        return {0: 0.001}

    def _extract_base_learning_rate(self, value: Any) -> float:
        """Return the initial learning rate from a scalar or NH schedule."""
        if isinstance(value, (int, float)):
            return float(value)
        normalized = self._normalize_learning_rate(value)
        if 0 in normalized:
            return float(normalized[0])
        first_epoch = min(normalized) if normalized else 0
        return float(normalized.get(first_epoch, 0.001))

    def _normalize_regularization_entries(self, value: Any) -> List[Any]:
        if value in (None, ""):
            return []
        if isinstance(value, list):
            return list(value)
        return [value]

    def _regularization_entry_name(self, entry: Any) -> str:
        if isinstance(entry, str):
            return entry.strip()
        if isinstance(entry, (list, tuple)) and entry:
            return str(entry[0]).strip()
        return ""

    def _requires_physics_penalty_regularization(self, architecture: Dict[str, Any]) -> bool:
        body = self._get_architecture_body(architecture)
        coupling = body.get("coupling") or {}
        coupling_strategy = str(
            coupling.get("strategy")
            or body.get("coupling_strategy")
            or ""
        ).strip().lower()
        if coupling_strategy == "physics_constraint_loss":
            return True

        module_plan = self._extract_module_plan(architecture)
        coupling_template = str(module_plan.get("selected_coupling_template") or "").strip().lower()
        selected_ids = {
            str(module_id).strip().lower()
            for module_id in (module_plan.get("selected_module_ids") or module_plan.get("selected_modules") or [])
            if str(module_id).strip()
        }
        if coupling_template:
            selected_ids.add(coupling_template)
        return bool(
            selected_ids.intersection(
                {
                    "cpl.physics_constraint_loss",
                    "cpl.physics_constraint_pde_residual",
                    # Legacy dedicated templates folded into the shared
                    # physics_constraint_loss renderer; kept for historical
                    # checkpoint replay compatibility.
                    "cpl.physics_constraint_baseflow_separation",
                    "cpl.physics_constraint_momentum_conservation",
                }
            )
        )

    def _resolve_physics_penalty_config(self) -> Any:
        """Return a fixed weight float or an adaptive parameter mapping.

        ``agents.experimenter.physics_penalty`` may declare
        ``{mode: adaptive, ...}`` for self-calibrating constraint weights;
        otherwise the legacy ``physics_penalty_weight`` float (default 0.1)
        is used unchanged.
        """
        value = self._settings.get_project_config(
            "agents",
            "experimenter",
            "physics_penalty",
            default=None,
        )
        if isinstance(value, dict):
            mode = str(value.get("mode") or "fixed").strip().lower()
            if mode == "adaptive":
                params = {
                    "mode": "adaptive",
                    "initial_weight": value.get("initial_weight", 0.1),
                    "min_weight": value.get("min_weight", 0.001),
                    "max_multiplier": value.get("max_multiplier", 10.0),
                    "max_weight": value.get("max_weight"),
                    "target_reduction": value.get("target_reduction", 0.5),
                    "sustain_weight": value.get("sustain_weight", 0.1),
                    "anneal_after_activation": value.get(
                        "anneal_after_activation", True
                    ),
                    "ema_decay": value.get("ema_decay", 0.99),
                    "growth_rate": value.get("growth_rate", 0.02),
                    "warmup_steps": value.get("warmup_steps", 20),
                }
                return params
        weight = self._settings.get_project_config(
            "agents",
            "experimenter",
            "physics_penalty_weight",
            default=0.1,
        )
        try:
            return float(weight)
        except (TypeError, ValueError):
            return 0.1

    def _get_architecture_body(self, architecture: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(architecture.get("architecture"), dict):
            return architecture["architecture"]
        return architecture

    def _get_model_name(self, architecture: Dict[str, Any]) -> str:
        if "model_name" in architecture:
            return architecture["model_name"]
        registry = get_model_registry()
        return registry.resolve_model_for_architecture(architecture)["model_name"]

    def _load_config_template_text(self) -> str:
        if self._config_template_text_cache is not None:
            return self._config_template_text_cache
        if self._config_template_path is None or not self._config_template_path.exists():
            self._config_template_text_cache = ""
            return self._config_template_text_cache
        self._config_template_text_cache = self._config_template_path.read_text(encoding="utf-8")
        return self._config_template_text_cache

    def _load_config_template_lines(self) -> List[str]:
        if self._config_template_lines_cache is None:
            self._config_template_lines_cache = self._load_config_template_text().splitlines()
        return self._config_template_lines_cache

    def _extract_template_section(self, heading: str) -> str:
        text = self._load_config_template_text()
        if not text:
            return ""
        marker = f"# ----> {heading} settings <----"
        start = text.find(marker)
        if start < 0:
            return ""
        remainder = text[start:]
        next_heading = remainder.find("# ---->", len(marker))
        return remainder[:next_heading].strip() if next_heading > 0 else remainder.strip()

    def _extract_field_guidance(self, field_name: str) -> str:
        target = f"{field_name}:"
        lines = self._load_config_template_lines()
        if not lines:
            return ""

        for index, raw_line in enumerate(lines):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if not line.startswith(target):
                continue

            guidance_lines: List[str] = []
            lookback = index - 1
            while lookback >= 0:
                previous = lines[lookback].rstrip()
                stripped = previous.strip()
                if not stripped:
                    if guidance_lines:
                        break
                    lookback -= 1
                    continue
                if stripped.startswith("# ---->"):
                    break
                if stripped.startswith("#"):
                    comment = stripped.lstrip("#").strip()
                    if comment:
                        guidance_lines.append(comment)
                    lookback -= 1
                    continue
                break

            guidance_lines.reverse()
            return " ".join(guidance_lines).strip()
        return ""

    def _summarize_dataset_capabilities(self, task: Task, base_config: Dict[str, Any]) -> str:
        dynamic_inputs = list(base_config.get("dynamic_inputs") or [])
        static_attributes = list(base_config.get("static_attributes") or [])
        target_variables = list(base_config.get("target_variables") or [])
        basin_count = self._count_basins_in_file(self._get_basin_file(task))
        feature_resolution = self._last_static_feature_resolution or {}
        return (
            f"dataset={task.config.data_config.dataset}; "
            f"time_scale={task.config.time_scale}; "
            f"basin_count={basin_count}; "
            f"dynamic_inputs={dynamic_inputs}; "
            f"static_attributes={len(static_attributes)}; "
            f"static_features={list((feature_resolution.get('resolved_static_features') or {}).keys())}; "
            f"unresolved_static_features={feature_resolution.get('unresolved_static_features') or []}; "
            f"targets={target_variables}; "
            f"single_basin={'yes' if basin_count <= 1 else 'no'}"
        )

    def _build_model_config_requirements(self, architecture: Dict[str, Any]) -> Dict[str, Any]:
        module_plan = self._extract_module_plan(architecture)
        selected_specs = self._module_registry.get_selected_module_specs(module_plan)
        data_module_spec = selected_specs.get("selected_data_driven_module") or {}
        module_requirements = dict(data_module_spec.get("config_requirements") or {})
        model_name = self._get_model_name(architecture).strip().lower()
        required_fields = dict(module_requirements.get("required_fields") or {})
        template_section_names = list(
            module_requirements.get("template_section_names")
            or module_requirements.get("template_sections")
            or []
        )
        guidance_notes = [str(note) for note in (module_requirements.get("guidance_notes") or []) if str(note).strip()]
        if model_name == "transformer":
            required_fields = {
                "transformer_nlayers": 4,
                "transformer_positional_encoding_type": "sum",
                "transformer_dim_feedforward": 32,
                "transformer_positional_dropout": 0.0,
                "transformer_dropout": 0.0,
                "transformer_nheads": 4,
                **required_fields,
            }
            template_section_names = template_section_names or ["Transformer", "Embedding network", "General"]
            guidance_notes.extend(
                [
                    "Transformer runs must include the Transformer section fields before training starts.",
                    "Only emit transformer_* keys that are supported by the NH template.",
                ]
            )
        if model_name in {"cudalstm", "customlstm", "ealstm", "embcudalstm", "gru", "mtslstm", "odelstm", "mamba"}:
            template_section_names = template_section_names or ["Embedding network", "General"]
            guidance_notes.extend(
                [
                    "Recurrent backbones should stay within the shared embedding/general NH sections.",
                    "Do not emit transformer-specific keys for recurrent models.",
                ]
            )
        template_sections = [self._extract_template_section(name) for name in template_section_names if name]
        field_guidance: Dict[str, str] = {}
        for key in required_fields.keys():
            guidance = self._extract_field_guidance(key)
            if guidance:
                field_guidance[key] = guidance
        allowed_override_fields = sorted(required_fields.keys())
        return {
            "required_fields": required_fields,
            "template_section_names": [name for name in template_section_names if name],
            "template_sections": [section for section in template_sections if section],
            "allowed_override_fields": allowed_override_fields,
            "guidance_notes": guidance_notes,
            "field_guidance": field_guidance,
        }

    def _apply_model_config_requirements(self, config: Dict[str, Any], architecture: Dict[str, Any]) -> List[str]:
        requirements = self._build_model_config_requirements(architecture)
        applied: List[str] = []
        for key, value in (requirements.get("required_fields") or {}).items():
            if config.get(key) in (None, ""):
                config[key] = value
                applied.append(key)
        if self._requires_physics_penalty_regularization(architecture):
            regularization = self._normalize_regularization_entries(config.get("regularization"))
            names = {self._regularization_entry_name(entry) for entry in regularization}
            if "physics_penalty" not in names:
                physics_penalty = self._resolve_physics_penalty_config()
                if isinstance(physics_penalty, dict):
                    physics_penalty = {
                        **physics_penalty,
                        "physical_target_semantics_version": (
                            PHYSICAL_TARGET_SEMANTICS_VERSION
                        ),
                    }
                regularization.append(["physics_penalty", physics_penalty])
                config["regularization"] = regularization
                applied.append("regularization.physics_penalty")
            else:
                for index, entry in enumerate(regularization):
                    if self._regularization_entry_name(entry) != "physics_penalty":
                        continue
                    if (
                        isinstance(entry, (list, tuple))
                        and len(entry) >= 2
                        and isinstance(entry[1], dict)
                    ):
                        params = dict(entry[1])
                        params["physical_target_semantics_version"] = (
                            PHYSICAL_TARGET_SEMANTICS_VERSION
                        )
                        regularization[index] = [entry[0], params]
                        config["regularization"] = regularization
                    break
        return applied

    def _build_config_prompt_guidance(self, architecture: Dict[str, Any]) -> str:
        requirements = self._build_model_config_requirements(architecture)
        required_fields = sorted((requirements.get("required_fields") or {}).keys())
        template_sections = [section for section in (requirements.get("template_sections") or []) if section]
        template_section_names = [section for section in (requirements.get("template_section_names") or []) if section]
        guidance_notes = [note for note in (requirements.get("guidance_notes") or []) if note]
        field_guidance = {
            key: value
            for key, value in (requirements.get("field_guidance") or {}).items()
            if str(value).strip()
        }
        parts: List[str] = []
        if required_fields:
            parts.append("Model-specific NH config fields: " + ", ".join(required_fields))
        if template_section_names:
            parts.append("Relevant template sections: " + ", ".join(template_section_names))
        if guidance_notes:
            parts.append("Config guidance:\n- " + "\n- ".join(guidance_notes))
        if field_guidance:
            parts.append(
                "Field guidance from config.yml.example comments:\n- "
                + "\n- ".join(f"{key}: {value}" for key, value in field_guidance.items())
            )
        if template_sections:
            parts.append("Relevant config template sections:\n" + "\n\n".join(template_sections))
        return "\n\n".join(parts) if parts else "Use the common NH config template and standard recurrent-model defaults."

    def _extract_module_plan(self, architecture: Dict[str, Any]) -> Dict[str, Any]:
        body = self._get_architecture_body(architecture)
        plan = architecture.get("module_plan") or body.get("module_plan")
        if isinstance(plan, dict):
            return plan
        return self._module_registry.build_module_plan(architecture)

    async def _suggest_model_specific_config_overrides(
        self,
        task: Task,
        architecture: Dict[str, Any],
        base_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        requirements = self._build_model_config_requirements(architecture)
        allowed_override_fields = list(requirements.get("allowed_override_fields") or [])
        if not allowed_override_fields:
            return {}

        prompt = self.skill.get_prompt(
            "generate_config",
            architecture_json=json.dumps(architecture, ensure_ascii=False, indent=2),
            task_name=task.name,
            objective=task.config.display_goal(),
            dataset=task.config.data_config.dataset,
            dataset_capability_summary=self._summarize_dataset_capabilities(task, base_config),
            train_start=task.config.data_config.train_start_date,
            train_end=task.config.data_config.train_end_date,
            val_start=task.config.data_config.validation_start_date,
            val_end=task.config.data_config.validation_end_date,
            test_start=task.config.data_config.test_start_date,
            test_end=task.config.data_config.test_end_date,
            target_variables=json.dumps(base_config.get("target_variables", []), ensure_ascii=False),
            config_template_guidance=self._build_config_prompt_guidance(architecture),
            allowed_model_fields=json.dumps(allowed_override_fields, ensure_ascii=False),
            current_base_config=json.dumps(base_config, ensure_ascii=False, indent=2),
        )

        response = await self.llm_client.chat(
            messages=[
                {"role": "system", "content": self.skill.system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        parsed = self._parse_json_from_response(response)
        if not isinstance(parsed, dict):
            raise ValueError("model-specific config override response was not a JSON object")

        overrides = {
            key: value
            for key, value in parsed.items()
            if key in allowed_override_fields
        }
        if not overrides:
            raise ValueError("model-specific config override response did not contain allowed NH fields")
        return overrides

    def _parse_json_from_response(self, response: str) -> Dict[str, Any]:
        json_match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(1))
        json_match = re.search(r"\{.*\}", response, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
        return {}

    def _get_data_dir(self, task: Task) -> Path:
        return self._get_dataset_capability_store().resolve_data_dir(task.config.data_config.data_dir)

    def _get_basin_file(self, task: Task) -> Path:
        if task.config.data_config.basin_file is not None:
            return resolve_task_basin_file(task, task.config.data_config.basin_file, settings=self._settings)

        default_basin = self._settings.default_basin_file
        if default_basin is not None:
            return default_basin
        return self._settings.workspace_path / "basins" / "10_basins.txt"

    def _discover_dataset_capabilities(self, task: Task) -> Dict[str, Any]:
        refresh = str((task.config.constraints or {}).get("refresh_dataset_summary") or "").strip().lower() in {"1", "true", "yes", "on"}
        summary = self._get_dataset_capability_store().get_or_analyze_for_task(task, refresh=refresh)
        return {
            "forcings": list(summary.get("forcings") or []),
            "dynamic_inputs": list(summary.get("dynamic_inputs") or []),
            "static_attributes": list(summary.get("static_attributes") or []),
            "static_feature_schema_version": summary.get("static_feature_schema_version"),
            "static_feature_capabilities": dict(summary.get("static_feature_capabilities") or {}),
            "target_variables": list(summary.get("target_variables") or []),
            "native_column_names": dict(summary.get("native_column_names") or {}),
        }

    def _resolve_forcings(self, task: Task, capabilities: Dict[str, List[str]]) -> List[str]:
        requested = task.config.data_config.forcings or []
        available = capabilities["forcings"]
        filtered = [forcing for forcing in requested if forcing in available]
        return filtered or available[:1] or ["daymet"]

    def _map_to_dataset_column_names(
        self,
        task: Task,
        column_names: List[str],
        capabilities: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Map CAMELS-standard names to dataset-native column names.

        For ``camels_us`` the CAMELS-standard names are already the NH config
        names (e.g. ``prcp(mm/day)``) so this is a no-op.  For ``caravan``,
        names must match the observed NetCDF columns, which may use short
        Daymet names or long Caravan names. The legacy map is used only when
        no observed column map is available.
        """
        dataset_name = str(
            task.config.data_config.dataset or ""
        ).strip().lower()
        if dataset_name != "caravan":
            return list(column_names)
        observed = (capabilities or {}).get("native_column_names") or {}
        mapped: List[str] = []
        for name in column_names:
            if observed:
                if name in observed.values():
                    mapped.append(name)
                    continue
                candidates = [name, canonical_dynamic_input_name(name), *_all_aliases(name)]
                native = next(
                    (observed[key] for candidate in candidates
                     if (key := CARAVAN_TO_CAMELS_COLUMN_MAP.get(candidate, candidate)) in observed),
                    name,
                )
                mapped.append(native)
                continue
            native = CAMELS_TO_CARAVAN_COLUMN_MAP.get(name)
            if native is None:
                # 通过 feature aliases 找 Caravan 原生列名。
                # vp(Pa) 的别名 dewpoint_temperature_2m_mean 是 CARAVAN 原生键。
                native = next(
                    (
                        alias
                        for alias in _all_aliases(name)
                        if alias in CARAVAN_TO_CAMELS_COLUMN_MAP
                    ),
                    name,
                )
            mapped.append(native)
        # A task may use native columns while retrieved regime requirements
        # use their scientific aliases. NH treats repeated column names as
        # repeated data selections, which can widen tensors unexpectedly.
        return list(dict.fromkeys(mapped))

    def _resolve_adaptive_epochs(
        self,
        task: Task,
        default_config: Dict[str, Any],
    ) -> int:
        """Return the adaptive epoch count from the experiment budget.

        Falls back to the default_hyperparameters epochs if no adaptive
        budget has been computed yet (e.g. before the first Experimenter
        call).
        """
        budget = (task.config.constraints or {}).get("experiment_budget") or {}
        target = budget.get("target_full_epochs")
        if target is not None:
            return int(target)
        return int(default_config.get("epochs", 30))

    def _resolve_dynamic_inputs(
        self,
        task: Task,
        architecture: Dict[str, Any],
        capabilities: Dict[str, List[str]],
    ) -> List[str]:
        available = capabilities["dynamic_inputs"]
        requested = self._requested_input_variables(architecture, "meteorological_forcings")
        fallback = task.config.data_config.dynamic_inputs or self.skill.config.get("default_dynamic_inputs", [])
        candidates = requested or fallback
        candidates = self._merge_regime_required_inputs(
            candidates,
            self._regime_required_inputs(task, "dynamic_inputs"),
            available,
            warning_prefix="missing_dynamic_input",
        )
        # Dataset capability summaries use their canonical dataset-side names
        # (e.g. Caravan ``dewpoint_mean(C)``), while profiles and mechanisms
        # may request the scientific interface name (``vp(Pa)``).  Preserve
        # the requested name for the later native-column mapper whenever the
        # meanings match; exact string matching here would otherwise drop a
        # declared shared neural input from the parent only.
        available_semantics = {
            canonical_dynamic_input_name(variable)
            for variable in available
            if canonical_dynamic_input_name(variable)
        }
        filtered = [
            variable
            for variable in candidates
            if variable in available
            or canonical_dynamic_input_name(variable) in available_semantics
        ]
        return filtered or available

    def _resolve_static_attributes(
        self,
        task: Task,
        architecture: Dict[str, Any],
        capabilities: Dict[str, List[str]],
    ) -> List[str]:
        available = list(capabilities["static_attributes"])
        feature_capabilities = self._static_feature_capabilities(capabilities)
        requested = self._requested_input_variables(architecture, "static_attributes")
        fallback = task.config.data_config.static_attributes or self.skill.config.get("default_static_attributes", [])
        candidates = requested or fallback
        candidates = self._merge_regime_required_static_attributes(
            candidates,
            self._regime_required_inputs(task, "static_attributes"),
            available,
            feature_capabilities,
            warning_prefix="missing_static_attribute",
        )
        requested_features = self._requested_input_variables(architecture, "static_features")
        requested_features = self._dedupe(
            list(requested_features or []) + self._regime_required_inputs(task, "static_features")
        )
        resolved_attributes: List[str] = []
        missing_attributes: List[str] = []
        for candidate in candidates:
            resolved = self._resolve_static_attribute_candidate(candidate, available, feature_capabilities)
            if resolved:
                resolved_attributes.extend(resolved)
            else:
                missing_attributes.append(candidate)
                warning = f"missing_static_attribute:{candidate}"
                if warning not in self._last_regime_input_warnings:
                    self._last_regime_input_warnings.append(warning)

        feature_resolution = FeatureCapabilityResolver().resolve_requested_static_features(
            requested_features,
            feature_capabilities,
        )
        for feature in feature_resolution["unresolved_static_features"]:
            warning = f"missing_static_feature:{feature}"
            if warning not in self._last_regime_input_warnings:
                self._last_regime_input_warnings.append(warning)
        resolved_attributes.extend(feature_resolution["resolved_static_attributes"])
        resolved_attributes = self._dedupe(resolved_attributes)
        self._last_static_feature_resolution = {
            "requested_static_attributes": self._dedupe(candidates),
            "requested_static_features": feature_resolution["requested_static_features"],
            "resolved_static_features": feature_resolution["resolved_static_features"],
            "resolved_static_attributes": resolved_attributes,
            "unresolved_static_features": feature_resolution["unresolved_static_features"],
            "missing_static_attributes": self._dedupe(missing_attributes),
        }
        return resolved_attributes

    def _regime_required_inputs(self, task: Task, field: str) -> List[str]:
        constraints = task.config.constraints or {}
        profile = constraints.get("basin_regime_profile") if isinstance(constraints.get("basin_regime_profile"), dict) else {}
        packet = constraints.get("memory_evidence_packet") if isinstance(constraints.get("memory_evidence_packet"), dict) else {}
        requirements = profile.get("regime_data_requirements") or packet.get("regime_data_requirements") or {}
        values = requirements.get(field) or []
        return [str(value).strip() for value in values if str(value).strip()]

    def _merge_regime_required_inputs(
        self,
        base_inputs: List[str],
        regime_inputs: List[str],
        available_inputs: List[str],
        *,
        warning_prefix: str,
    ) -> List[str]:
        available = set(available_inputs)
        merged: List[str] = []
        for value in list(base_inputs or []):
            if value and value not in merged:
                merged.append(value)
        for value in regime_inputs:
            if value not in available:
                warning = f"{warning_prefix}:{value}"
                if warning not in self._last_regime_input_warnings:
                    self._last_regime_input_warnings.append(warning)
                continue
            if value not in merged:
                merged.append(value)
        return merged

    def _merge_regime_required_static_attributes(
        self,
        base_inputs: List[str],
        regime_inputs: List[str],
        available_inputs: List[str],
        feature_capabilities: Dict[str, Dict[str, Any]],
        *,
        warning_prefix: str,
    ) -> List[str]:
        available = set(available_inputs)
        merged: List[str] = []
        for value in list(base_inputs or []):
            if value and value not in merged:
                merged.append(value)
        for value in regime_inputs:
            if value not in available and canonical_static_feature_name(value) not in feature_capabilities:
                warning = f"{warning_prefix}:{value}"
                if warning not in self._last_regime_input_warnings:
                    self._last_regime_input_warnings.append(warning)
                continue
            if value not in merged:
                merged.append(value)
        return merged

    def _static_feature_capabilities(self, capabilities: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        existing = capabilities.get("static_feature_capabilities") if isinstance(capabilities, dict) else {}
        if existing:
            return {str(key): dict(value) for key, value in existing.items() if isinstance(value, dict)}
        return FeatureCapabilityResolver().resolve_static_features(
            dataset="unknown",
            static_attributes=capabilities.get("static_attributes") or [],
        )

    def _resolve_static_attribute_candidate(
        self,
        candidate: str,
        available: List[str],
        feature_capabilities: Dict[str, Dict[str, Any]],
    ) -> List[str]:
        if candidate in available:
            return [candidate]
        feature = canonical_static_feature_name(candidate)
        capability = feature_capabilities.get(feature)
        if not capability:
            return []
        return [field for field in capability.get("source_fields") or [] if field in available]

    def _reconcile_static_feature_resolution_after_filter(self, static_attributes: List[str]) -> None:
        if not self._last_static_feature_resolution:
            return
        kept = set(static_attributes)
        removed = [
            item
            for item in self._last_static_feature_resolution.get("resolved_static_attributes") or []
            if item not in kept
        ]
        self._last_static_feature_resolution["resolved_static_attributes"] = [
            item
            for item in self._last_static_feature_resolution.get("resolved_static_attributes") or []
            if item in kept
        ]
        if removed:
            self._last_static_feature_resolution["removed_static_attributes_after_filter"] = removed

    def _filter_zero_variance_static_attributes(
        self,
        task: Task,
        basin_file: Path,
        static_attributes: List[str],
    ) -> List[str]:
        """Remove Caravan statics that NeuralHydrology cannot normalize for this subset."""
        if str(task.config.data_config.dataset or "").strip().lower() != "caravan":
            return list(static_attributes)
        if not static_attributes:
            return []

        basin_ids = self._read_basin_ids(basin_file)
        if len(basin_ids) <= 1:
            return list(static_attributes)

        attribute_rows = self._load_caravan_attribute_rows_by_basin(self._get_data_dir(task))
        if not attribute_rows:
            return list(static_attributes)

        filtered: List[str] = []
        removed: List[str] = []
        for attribute in static_attributes:
            values = self._static_attribute_subset_values(attribute_rows, basin_ids, attribute)
            if values is None:
                filtered.append(attribute)
                continue
            finite_values = [value for value in values if math.isfinite(value)]
            if len(finite_values) != len(values) or len(finite_values) < 2:
                removed.append(attribute)
                continue
            mean_value = sum(finite_values) / len(finite_values)
            variance = sum((value - mean_value) ** 2 for value in finite_values) / len(finite_values)
            if variance <= 0.0 or math.isnan(variance):
                removed.append(attribute)
            else:
                filtered.append(attribute)

        if removed:
            self._last_static_attribute_filter = {
                "removed_static_attributes": removed,
                "reason": "zero_variance_for_basin_subset",
            }
        return filtered

    def _load_caravan_attribute_rows_by_basin(self, data_dir: Path) -> Dict[str, Dict[str, str]]:
        rows: Dict[str, Dict[str, str]] = {}
        attrs_root = Path(data_dir) / "attributes"
        if not attrs_root.exists():
            return rows
        for csv_file in sorted(attrs_root.glob("*/*.csv")):
            try:
                with csv_file.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.DictReader(handle)
                    for row in reader:
                        gauge_id = str(row.get("gauge_id") or "").strip()
                        if not gauge_id:
                            continue
                        merged = rows.setdefault(gauge_id, {})
                        for key, value in row.items():
                            if key:
                                merged[str(key).strip()] = "" if value is None else str(value).strip()
            except OSError:
                continue
        return rows

    def _static_attribute_subset_values(
        self,
        attribute_rows: Dict[str, Dict[str, str]],
        basin_ids: List[str],
        attribute: str,
    ) -> Optional[List[float]]:
        aliases = self._static_attribute_aliases(attribute)
        values: List[float] = []
        found_any_column = False
        for basin_id in basin_ids:
            row = self._find_caravan_attribute_row(attribute_rows, basin_id)
            if row is None:
                return None
            raw_value = None
            for alias in aliases:
                if alias in row:
                    found_any_column = True
                    raw_value = row.get(alias)
                    break
            if raw_value in (None, ""):
                values.append(float("nan"))
                continue
            try:
                values.append(float(raw_value))
            except (TypeError, ValueError):
                values.append(float("nan"))
        return values if found_any_column else None

    def _find_caravan_attribute_row(
        self,
        attribute_rows: Dict[str, Dict[str, str]],
        basin_id: str,
    ) -> Optional[Dict[str, str]]:
        for candidate in self._basin_id_variants(basin_id):
            row = attribute_rows.get(candidate)
            if row is not None:
                return row
        return None

    def _basin_id_variants(self, basin_id: str) -> List[str]:
        value = str(basin_id or "").strip()
        if not value:
            return []
        variants = [value]
        if value.startswith("camels_"):
            variants.append(value.removeprefix("camels_"))
        else:
            variants.append(f"camels_{value}")
        return variants

    def _static_attribute_aliases(self, attribute: str) -> List[str]:
        aliases = {
            "frac_snow": ["frac_snow", "snw_pc_syr"],
            "aridity": ["aridity", "aridity_FAO_PM", "aridity_ERA5_LAND", "ari_ix_sav"],
            "area_gages2": ["area_gages2", "area", "area_fraction_used_for_aggregation"],
            "slope_mean": ["slope_mean", "slope", "slp_dg_sav"],
            "p_mean": ["p_mean", "pre_mm_syr"],
            "pet_mean": ["pet_mean", "pet_mean_FAO_PM", "pet_mean_ERA5_LAND", "pet_mm_syr"],
            "soil_water_capacity": ["soil_water_capacity", "soil_porosity", "porosity", "swc_pc_syr"],
            "soil_texture": ["cly_pc_sav", "slt_pc_sav", "snd_pc_sav"],
            "soil_conductivity_proxy": ["soil_conductivity", "ksat", "ero_kh_sav"],
        }
        return aliases.get(attribute, [attribute])

    def _dedupe(self, values: List[str]) -> List[str]:
        seen = set()
        result: List[str] = []
        for value in values:
            text = str(value or "").strip()
            if text and text not in seen:
                result.append(text)
                seen.add(text)
        return result

    def _count_basins_in_file(self, basin_file: Path) -> int:
        """Count basins in the resolved basin file to guard single-basin edge cases."""
        try:
            lines = [
                line.strip()
                for line in basin_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            return max(1, len(lines))
        except Exception:
            return 1

    def _read_basin_ids(self, basin_file: Path) -> List[str]:
        try:
            return [
                line.strip()
                for line in basin_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except Exception:
            return []

    def _validate_camels_us_basin_coverage(
        self,
        task: Task,
        basin_file: Path,
        data_dir: Path,
        forcings: List[str],
    ) -> None:
        """Fail early when a CAMELS-US basin list is not covered by required local files."""
        if task.config.data_config.dataset.lower() != "camels_us":
            return

        basins = self._read_basin_ids(basin_file)
        if not basins:
            return

        basin_set = set(basins)
        problems: List[str] = []

        coverage = self._get_dataset_capability_store().camels_us_basin_coverage(data_dir, forcings)
        attribute_ids = coverage.get("attributes", set())
        missing_attributes = sorted(basin_set - attribute_ids) if attribute_ids else []
        if missing_attributes:
            problems.append("missing static attributes: " + ", ".join(missing_attributes))

        streamflow_ids = coverage.get("streamflow", set())
        missing_streamflow = sorted(basin_set - streamflow_ids) if streamflow_ids else []
        if missing_streamflow:
            problems.append("missing streamflow: " + ", ".join(missing_streamflow))

        for forcing in forcings:
            forcing_ids = coverage.get(f"forcing:{forcing}", set())
            missing_forcing = sorted(basin_set - forcing_ids) if forcing_ids else []
            if missing_forcing:
                problems.append(f"missing {forcing} forcing: " + ", ".join(missing_forcing))

        if problems:
            raise ValueError(
                f"Basin file coverage check failed for {basin_file}: " + "; ".join(problems)
            )

    def _resolve_target_variables(self, capabilities: Dict[str, List[str]]) -> List[str]:
        return capabilities["target_variables"] or ["QObs(mm/d)"]

    def _requested_input_variables(self, architecture: Dict[str, Any], source: str) -> List[str]:
        body = self._get_architecture_body(architecture)
        data_driven = self._component_dict(body.get("data_driven_model"))
        for input_spec in data_driven.get("inputs", []):
            if input_spec.get("source") == source:
                return list(input_spec.get("variables", []))
        return []

    def _component_dict(self, value: Any) -> Dict[str, Any]:
        """Return component payloads as dicts, treating null/non-dict branches as absent."""
        return value if isinstance(value, dict) else {}

    async def _suggest_hyperparameters(
        self,
        task: Task,
        architecture: Dict[str, Any],
        base_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        basin_file = self._get_basin_file(task)
        basin_count = self._count_basins_in_file(basin_file)
        dynamic_input_count = len(base_config.get("dynamic_inputs", []))
        static_attribute_count = len(base_config.get("static_attributes", []))
        family_seq = self._get_family_seq_config(architecture)
        seq_length = int(base_config.get("seq_length", 365) or 365)
        seq_min = int(family_seq.get("min", 30))
        seq_max = int(family_seq.get("max", 730))
        estimated_train_windows = self._estimate_training_windows(
            task.config.data_config.train_start_date,
            task.config.data_config.train_end_date,
            basin_count,
            seq_length,
        )
        input_complexity = self._classify_input_complexity(dynamic_input_count, static_attribute_count)
        body = self._get_architecture_body(architecture)
        data_driven_model = self._component_dict(body.get("data_driven_model"))
        prompt = self.skill.get_prompt(
            "suggest_hyperparameters",
            model_type=data_driven_model.get("model_type", "conceptual"),
            architecture_type=body.get("architecture_type", body.get("type", "pure_data_driven")),
            dataset=task.config.data_config.dataset,
            basin_count=str(basin_count),
            input_complexity=input_complexity,
            dynamic_input_count=str(dynamic_input_count),
            static_attribute_count=str(static_attribute_count),
            train_start=task.config.data_config.train_start_date,
            train_end=task.config.data_config.train_end_date,
            seq_length=str(seq_length),
            seq_min=str(seq_min),
            seq_max=str(seq_max),
            estimated_train_windows=str(estimated_train_windows),
            dataset_scale="single_basin" if basin_count <= 1 else "multi_basin",
            config_template_guidance=self._build_config_prompt_guidance(architecture),
        )

        study = (task.config.constraints or {}).get("first_wave_settings")
        if study:
            # Replace the generic prompt's 365-day/64-unit example and narrower
            # learning-rate bounds with this experiment's frozen search space.
            prompt = (
                "Select initial training parameters for this hydrological architecture. "
                "Return one JSON object. Choose autonomously from the approved ranges; "
                "no particular option is preferred. Use training/validation information only.\n"
                f"Architecture: {json.dumps(architecture, default=str, ensure_ascii=False)}\n"
                f"Dataset: {task.config.data_config.dataset}; basins: {basin_count}; "
                f"training dates: {task.config.data_config.train_start_date} to {task.config.data_config.train_end_date}.\n"
                "Required keys and allowed values: " + json.dumps({
                    "seq_length": study["sequence_lengths"],
                    "hidden_size": study["hidden_sizes"],
                    "batch_size": study["batch_sizes"],
                    "output_dropout": study["output_dropouts"],
                    "learning_rate": [study["learning_rate"]["minimum"], study["learning_rate"]["maximum"]],
                    "physics_weight_index": {str(i): v for i, v in enumerate(study["physics_weight_options"])},
                }) + "\nLearning rate is continuous within the stated endpoints. "
                "The physics weight is applied only when this architecture has physical loss terms. "
                "Adam, MSE, last-day prediction, the 5/15/45/135 cumulative stages and ordinary early stopping are fixed. "
                "Do not change data dates, inputs, optimizer, loss, epochs or scoring."
            )

        try:
            response = await self.llm_client.chat(
                messages=[
                    {"role": "system", "content": self.skill.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
            )

            json_match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(1))

            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(0))

        except Exception as exc:
            # TEMPORARY_FALLBACK: the training config remains valid with
            # conservative defaults; callers record generation-level fallback
            # notes for the outer LLM step.
            raise RuntimeError(f"hyperparameter_suggestion_failed: {exc}") from exc

        raise RuntimeError("hyperparameter_suggestion_failed: response did not contain JSON")

    @staticmethod
    def _study_hyperparameters(suggested, study):
        """Validate required study choices; preserve values for the common projection."""
        if not isinstance(suggested, dict):
            raise ValueError("Expected a parameter object")
        values = dict(suggested)
        if "dropout" in values:
            if "output_dropout" in values and float(values["dropout"]) != float(values["output_dropout"]):
                raise ValueError("Conflicting dropout aliases")
            values["output_dropout"] = values["dropout"]
        keys = ("seq_length", "hidden_size", "batch_size", "output_dropout", "learning_rate")
        missing = [k for k in keys if k not in values]
        if missing:
            raise ValueError(f"Missing explicitly selected parameters: {missing}")
        result = {}
        for key in keys:
            value = values[key]
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError(f"Invalid numeric parameter: {key}")
            result[key] = value
        if "physics_weight_index" in values:
            ConfigGenerator._study_physics_weight_index(values["physics_weight_index"], study)
        return result

    @staticmethod
    def _study_physics_weight_index(index, study):
        """Accept an exact JSON option key or integer, without changing its choice."""
        # The prompt's JSON object necessarily presents option keys as strings.
        # Preserve the proposal in the audit; resolve only exact approved keys.
        if isinstance(index, str) and index in {str(i) for i in range(len(study["physics_weight_options"]))}:
            index = int(index)
        if isinstance(index, dict):
            matches = [i for i, option in enumerate(study["physics_weight_options"]) if index == option]
            if len(matches) == 1:
                index = matches[0]
            elif len(index) == 1:
                key, value = next(iter(index.items()))
                allowed = {str(i): option for i, option in enumerate(study["physics_weight_options"])}
                if key in allowed and value == allowed[key]:
                    index = int(key)
        if isinstance(index, bool) or not isinstance(index, int) or index not in range(len(study["physics_weight_options"])):
            raise ValueError("Invalid physics_weight_index")
        return index

    def _sanitize_initial_hyperparameters(
        self,
        suggested: Dict[str, Any],
        base_config: Dict[str, Any],
        architecture: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Apply conservative bounds to initial LLM-suggested hyperparameters."""
        sanitized: Dict[str, Any] = {}
        bounds = self._get_hyperparameter_bounds()

        estimated_train_windows = self._estimate_training_windows(
            str(base_config.get("train_start_date", "")),
            str(base_config.get("train_end_date", "")),
            self._count_basins_in_file(Path(str(base_config.get("train_basin_file", "")))),
            int(base_config.get("seq_length", 365) or 365),
        )
        batch_bounds = bounds.get("batch_size", {})
        min_batch_size = max(
            int(batch_bounds.get("min", 16)),
            self._infer_min_batch_size(estimated_train_windows),
        )
        max_batch_size = max(
            min_batch_size,
            min(
                int(batch_bounds.get("max", 512)),
                estimated_train_windows if estimated_train_windows > 0 else int(batch_bounds.get("max", 512)),
            ),
        )

        for key, value in (suggested or {}).items():
            try:
                if key == "learning_rate":
                    normalized = self._normalize_learning_rate(value)
                    lr_bounds = bounds.get("learning_rate", {})
                    lr = self._extract_base_learning_rate(normalized)
                    lr = min(float(lr_bounds.get("max", 0.001)), max(float(lr_bounds.get("min", 1e-4)), lr))
                    sanitized[key] = {0: round(lr, 6)}
                elif key == "hidden_size":
                    hidden_bounds = bounds.get("hidden_size", {})
                    hidden_step = int(hidden_bounds.get("step", 32))
                    rounded = self._round_to_multiple(int(value), hidden_step)
                    sanitized[key] = min(int(hidden_bounds.get("max", 256)), max(int(hidden_bounds.get("min", 32)), rounded))
                elif key == "initial_forget_bias":
                    bias_bounds = bounds.get("initial_forget_bias", {})
                    sanitized[key] = min(int(bias_bounds.get("max", 8)), max(int(bias_bounds.get("min", 0)), int(value)))
                elif key in {"output_dropout", "dropout"}:
                    dropout_bounds = bounds.get("output_dropout", {})
                    sanitized["output_dropout"] = round(
                        min(float(dropout_bounds.get("max", 0.8)), max(float(dropout_bounds.get("min", 0.0)), float(value))),
                        3,
                    )
                elif key == "epochs":
                    epoch_bounds = bounds.get("epochs", {})
                    sanitized[key] = min(int(epoch_bounds.get("max", 100)), max(int(epoch_bounds.get("min", 10)), int(value)))
                elif key == "batch_size":
                    requested = int(value)
                    sanitized[key] = min(max_batch_size, max(min_batch_size, requested))
                elif key == "seq_length":
                    family_seq = self._get_family_seq_config(architecture or {})
                    seq_min = int(family_seq.get("min", 30))
                    seq_max = int(family_seq.get("max", 730))
                    sanitized[key] = min(seq_max, max(seq_min, int(value)))
                elif key == "predict_last_n":
                    last_n_bounds = bounds.get("predict_last_n", {})
                    sanitized[key] = min(int(last_n_bounds.get("max", 30)), max(int(last_n_bounds.get("min", 1)), int(value)))
                elif key in {"optimizer", "loss"}:
                    sanitized[key] = value
            except (TypeError, ValueError):
                continue

        return sanitized

    def _get_family_seq_config(self, architecture: Dict[str, Any]) -> Dict[str, int]:
        """Return {default, min, max} seq_length for the architecture family.

        Falls back to global defaults when family config is absent or when
        the architecture dict does not carry a recognised family key.
        """
        body = self._get_architecture_body(architecture)
        family = str(
            body.get("architecture_family")
            or body.get("architecture_type")
            or body.get("type")
            or "pure_data_driven"
        ).strip().lower()

        family_configs = self._settings.get_project_config(
            "agents", "experimenter", "family_seq_lengths", default={},
        )
        if isinstance(family_configs, dict) and family in family_configs:
            fc = family_configs[family]
            if isinstance(fc, dict):
                return {
                    "default": int(fc.get("default", 365)),
                    "min": int(fc.get("min", 30)),
                    "max": int(fc.get("max", 730)),
                }

        # Fallback to global seq bounds / defaults
        default_config = self.skill.config.get("default_hyperparameters", {})
        bounds = self._get_hyperparameter_bounds().get("seq_length", {})
        return {
            "default": int(default_config.get("seq_length", 365)),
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

    def _estimate_training_windows(
        self,
        train_start: str,
        train_end: str,
        basin_count: int,
        seq_length: int,
    ) -> int:
        """Estimate number of training windows to provide scale context to the LLM."""
        try:
            start = datetime.strptime(train_start, "%d/%m/%Y")
            end = datetime.strptime(train_end, "%d/%m/%Y")
            total_days = max(1, (end - start).days + 1)
        except Exception:
            total_days = 365 * 5

        windows_per_basin = max(1, total_days - max(1, seq_length) + 1)
        return max(1, basin_count) * windows_per_basin

    def _classify_input_complexity(self, dynamic_input_count: int, static_attribute_count: int) -> str:
        total_inputs = dynamic_input_count + static_attribute_count
        if total_inputs <= 6:
            return "low"
        if total_inputs <= 18:
            return "medium"
        return "high"

    def _infer_min_batch_size(self, estimated_train_windows: int) -> int:
        if estimated_train_windows >= 1024:
            return 64
        if estimated_train_windows >= 256:
            return 32
        if estimated_train_windows >= 64:
            return 16
        if estimated_train_windows >= 16:
            return 8
        return 1

    def _round_to_multiple(self, value: int, multiple: int) -> int:
        if multiple <= 0:
            return value
        return max(multiple, int(round(value / multiple)) * multiple)

    def _count_basins_from_default_file(self) -> int:
        """Count basins from the configured default basin file for prompt context."""
        basin_file = self._settings.default_basin_file
        if basin_file is None or not basin_file.exists():
            return 1
        try:
            lines = [line.strip() for line in basin_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            return max(1, len(lines))
        except Exception:
            return 1

    def update_config(self, config_path: Path, updates: Dict[str, Any]) -> Path:
        with open(config_path, encoding="utf-8") as f:
            config = self._yaml.load(f)

        for key, value in updates.items():
            config[key] = value

        with open(config_path, "w", encoding="utf-8") as f:
            self._yaml.dump(config, f)

        return config_path
