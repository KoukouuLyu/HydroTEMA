"""
Reusable module library for Phase 2 experiment assembly.

This module keeps reusable module specifications separate from per-task
generated full-model artifacts.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from ruamel.yaml import YAML

from hydroautoscientist.domain.architecture_semantics import (
    COUPLING_BRANCH_CONTRACTS,
    COUPLING_DEFAULTS,
    HYBRID_COUPLING_STRATEGIES,
    INTERNAL_COUPLING_STRATEGIES,
    NH_BUILTIN_HYBRID_COUPLING_STRATEGIES,
    PET_INFERENCE_REQUIRED_FORCINGS,
    PET_NATIVE_ALIASES,
    PRECIPITATION_ALIASES,
    canonical_component_token,
    component_identity,
    physics_formula_token,
    validate_coupling_constraints,
)
from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.data.feature_capabilities import (
    FeatureCapabilityResolver,
    STATIC_FEATURE_SCHEMA_VERSION,
    canonical_static_feature_name,
)


INPUT_NAME_ALIASES = {
    "total_precipitation_sum": "prcp(mm/day)",
    "potential_evaporation_sum_fao_penman_monteith": "pet(mm/day)",
    "potential_evaporation_sum_era5_land": "pet(mm/day)",
    "temperature_2m_max": "tmax(c)",
    "temperature_2m_min": "tmin(c)",
    "surface_net_solar_radiation_mean": "srad(w/m2)",
    "dewpoint_temperature_2m_mean": "vp(pa)",
    "aridity_fao_pm": "aridity",
    "aridity_era5_land": "aridity",
    "ari_ix_sav": "aridity",
    "pet_mean_fao_pm": "pet_mean",
    "pet_mean_era5_land": "pet_mean",
    "pet_mm_syr": "pet_mean",
    "porosity": "soil_porosity",
    "soil_porosity": "soil_porosity",
    "soil_conductivity": "soil_conductivity",
    "p_mean": "p_mean",
    "pre_mm_syr": "p_mean",
}


@dataclass
class ModuleSpec:
    """Reusable module/library asset used during Phase 2 assembly."""

    module_id: str
    module_type: str
    implementation_mode: str
    entrypoint: str
    compatible_with: Dict[str, List[str]] = field(default_factory=dict)
    data_requirements: Dict[str, Any] = field(default_factory=dict)
    output_contract: Dict[str, Any] = field(default_factory=dict)
    config_requirements: Dict[str, Any] = field(default_factory=dict)
    applicability: Dict[str, Any] = field(default_factory=dict)
    status: str = "reference"
    new_experiment_status: str = "active"
    mechanism_family: str = ""
    module_level: str = ""
    process_role: List[str] = field(default_factory=list)
    parameterization: str = ""
    differentiable: Optional[bool] = None
    implementation_lineage: Dict[str, Any] = field(default_factory=dict)
    fidelity_scope: str = ""
    canonical_coupling: Dict[str, Any] = field(default_factory=dict)
    direct_endpoints: List[str] = field(default_factory=list)
    source_task_id: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "module_id": self.module_id,
            "module_type": self.module_type,
            "implementation_mode": self.implementation_mode,
            "entrypoint": self.entrypoint,
            "compatible_with": dict(self.compatible_with),
            "data_requirements": dict(self.data_requirements),
            "output_contract": dict(self.output_contract),
            "config_requirements": dict(self.config_requirements),
            "applicability": dict(self.applicability),
            "status": self.status,
            "new_experiment_status": self.new_experiment_status,
            "mechanism_family": self.mechanism_family,
            "module_level": self.module_level,
            "process_role": list(self.process_role),
            "parameterization": self.parameterization,
            "differentiable": self.differentiable,
            "implementation_lineage": dict(self.implementation_lineage),
            "fidelity_scope": self.fidelity_scope,
            "canonical_coupling": dict(self.canonical_coupling),
            "direct_endpoints": list(self.direct_endpoints),
            "source_task_id": self.source_task_id,
        }

    def supports_value(self, key: str, value: Optional[str]) -> bool:
        if value in (None, "", "none", "null"):
            return False
        allowed = [str(item).strip().lower() for item in self.compatible_with.get(key, [])]
        return str(value).strip().lower() in allowed


class ModuleRegistry:
    """Loads reusable module specifications."""

    def __init__(
        self,
        module_catalog_path: Optional[Path] = None,
    ) -> None:
        settings = get_settings()
        self._settings = settings
        self._yaml = YAML(typ="safe")
        self._module_catalog_path = module_catalog_path or settings.module_catalog_path
        self._asset_seed_root = settings.resolve_project_path("config/module_asset_seeds")
        self._modules: Dict[str, ModuleSpec] = {}
        self._nh_modelzoo_names = self._discover_nh_modelzoo_names()
        self._feature_capability_resolver = FeatureCapabilityResolver()
        self._last_module_data_support: Dict[str, Dict[str, Any]] = {}
        self._module_aliases: Dict[str, str] = {}
        self._load()

    def _load(self) -> None:
        self._modules = self._load_modules()
        self._materialize_workspace_candidate_library()

    def _load_modules(self) -> Dict[str, ModuleSpec]:
        if not self._module_catalog_path.exists():
            return {}
        raw = self._yaml.load(self._module_catalog_path.read_text(encoding="utf-8")) or {}
        self._module_aliases = {
            str(alias).strip(): str(target).strip()
            for alias, target in dict(raw.get("module_aliases") or {}).items()
            if str(alias).strip() and str(target).strip()
        }
        modules: Dict[str, ModuleSpec] = {}
        for item in raw.get("modules", []) or []:
            compatible_with = {
                str(key): [str(value).strip().lower() for value in values or []]
                for key, values in dict(item.get("compatible_with") or {}).items()
            }

            module = ModuleSpec(
                module_id=str(item.get("module_id") or "").strip(),
                module_type=str(item.get("module_type") or "").strip(),
                implementation_mode=str(item.get("implementation_mode") or "reference").strip(),
                entrypoint=str(item.get("entrypoint") or "").strip(),
                compatible_with=compatible_with,
                data_requirements=dict(item.get("data_requirements") or {}),
                output_contract=dict(item.get("output_contract") or {}),
                config_requirements=dict(item.get("config_requirements") or {}),
                applicability=dict(item.get("applicability") or {}),
                status=str(item.get("status") or "reference").strip(),
                new_experiment_status=str(item.get("new_experiment_status") or "active").strip(),
                mechanism_family=str(item.get("mechanism_family") or "").strip(),
                module_level=str(item.get("module_level") or "").strip(),
                process_role=[str(value).strip() for value in item.get("process_role", []) or []],
                parameterization=str(item.get("parameterization") or "").strip(),
                differentiable=(
                    bool(item.get("differentiable"))
                    if item.get("differentiable") is not None
                    else None
                ),
                implementation_lineage=dict(item.get("implementation_lineage") or {}),
                fidelity_scope=str(item.get("fidelity_scope") or "").strip(),
                canonical_coupling=dict(item.get("canonical_coupling") or {}),
                direct_endpoints=[str(value).strip() for value in item.get("direct_endpoints", []) or []],
                source_task_id=str(item.get("source_task_id") or "").strip(),
                notes=str(item.get("notes") or "").strip(),
            )
            if module.implementation_mode == "builtin_reference" and module.entrypoint:
                if module.entrypoint.strip().lower() not in self._nh_modelzoo_names:
                    module.implementation_mode = "llm_guided"
            if module.module_id:
                modules[module.module_id] = module
        return modules

    def _discover_nh_modelzoo_names(self) -> set[str]:
        nh_root = self._settings.neuralhydrology_path
        if not nh_root:
            return set()
        modelzoo_path = nh_root / "neuralhydrology" / "modelzoo"
        if not modelzoo_path.exists():
            return set()
        names = {
            path.stem.strip().lower()
            for path in modelzoo_path.glob("*.py")
            if path.is_file() and path.stem != "__init__"
        }
        if "customlstm" in names:
            names.add("lstm")
        return names

    def get_module(self, module_id: str) -> Optional[ModuleSpec]:
        return self._modules.get(self._canonical_module_id(module_id))

    def list_modules(self, module_type: Optional[str] = None) -> List[ModuleSpec]:
        modules = list(self._modules.values())
        if module_type:
            normalized_type = str(module_type).strip().lower()
            modules = [
                module
                for module in modules
                if str(module.module_type or "").strip().lower() == normalized_type
            ]
        return sorted(modules, key=lambda module: module.module_id)

    @property
    def module_aliases(self) -> Dict[str, str]:
        """Return historical module IDs mapped to their canonical IDs."""
        return dict(self._module_aliases)

    def canonical_module_id(self, module_id: str) -> str:
        """Resolve a historical module ID without hiding the mapping from callers."""
        return self._canonical_module_id(module_id)

    def module_new_experiment_issue(self, module: ModuleSpec) -> Optional[str]:
        """Explain why a registered module is not eligible for new experiments."""
        status = str(module.new_experiment_status or "active").strip().lower()
        if status in {"", "active"}:
            return None
        return f"module is registered for compatibility but new_experiment_status={status}"

    def list_data_compatible_modules(
        self,
        module_type: Optional[str] = None,
        *,
        dynamic_inputs: Optional[Iterable[Any]] = None,
        static_attributes: Optional[Iterable[Any]] = None,
    ) -> List[ModuleSpec]:
        return [
            module
            for module in self.list_modules(module_type=module_type)
            if self.module_data_support_issue(module, dynamic_inputs, static_attributes) is None
        ]

    def module_data_support_issue(
        self,
        module: ModuleSpec,
        dynamic_inputs: Optional[Iterable[Any]] = None,
        static_attributes: Optional[Iterable[Any]] = None,
        static_feature_capabilities: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        support = self.module_data_support(
            module,
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
            static_feature_capabilities=static_feature_capabilities,
        )
        issues = support.get("issues") or []
        return str(issues[0]) if issues else None

    def module_data_support(
        self,
        module: ModuleSpec,
        dynamic_inputs: Optional[Iterable[Any]] = None,
        static_attributes: Optional[Iterable[Any]] = None,
        static_feature_capabilities: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if dynamic_inputs is None and static_attributes is None:
            return {"status": "unknown", "issues": []}
        requirements = module.data_requirements or {}
        # Use the same semantic aliases as the physical runtime. NetCDF-safe
        # names such as "prcp" and "pet" must not hide otherwise legal modules.
        from hydroautoscientist.experimentation.feature_aliases import canonical_dynamic_input_name

        dynamic_values = list(dynamic_inputs or [])
        dynamic_available = self._normalized_names(dynamic_values) | {
            self._normalize_name(canonical_dynamic_input_name(value))
            for value in dynamic_values
        }
        static_available = self._normalized_names(static_attributes or [])
        feature_capabilities = self._normalize_feature_capabilities(
            static_feature_capabilities,
            static_attributes=static_attributes or [],
        )
        support: Dict[str, Any] = {
            "status": "available",
            "issues": [],
            "required_static_features": {},
            "alternative_static_feature_groups": {},
            "unresolved_static_features": [],
            "static_feature_schema_version": STATIC_FEATURE_SCHEMA_VERSION,
        }

        required_dynamic = list(requirements.get("required_dynamic_variables") or [])
        missing_dynamic = [
            str(variable)
            for variable in required_dynamic
            if self._normalize_name(canonical_dynamic_input_name(variable)) not in dynamic_available
        ]
        alternative_dynamic = list(
            requirements.get("alternative_dynamic_variables") or []
        )
        if (
            len(required_dynamic) == 1
            and missing_dynamic
            and any(
                self._normalize_name(canonical_dynamic_input_name(variable)) in dynamic_available
                for variable in alternative_dynamic
            )
        ):
            # A routing process may accept either observed upstream inflow or
            # an internally generated runoff series. The alternative is a
            # true substitute for the single required flux, not an optional
            # extra forcing.
            missing_dynamic = []
        if missing_dynamic:
            support["issues"].append("missing dynamic variables: " + ", ".join(missing_dynamic))

        missing_static = [
            str(attribute)
            for attribute in (requirements.get("required_static_attributes") or [])
            if self._normalize_name(attribute) not in static_available
            and canonical_static_feature_name(attribute) not in feature_capabilities
        ]
        if missing_static:
            support["issues"].append("missing static attributes: " + ", ".join(missing_static))

        for feature in (requirements.get("required_static_features") or []):
            name = canonical_static_feature_name(feature)
            capability = feature_capabilities.get(name)
            if capability:
                support["required_static_features"][name] = dict(capability)
            else:
                support["unresolved_static_features"].append(name)
                support["issues"].append(f"missing semantic static feature: {name}")

        groups = requirements.get("alternative_static_feature_groups") or {}
        if isinstance(groups, dict):
            for group_name, group_spec in groups.items():
                alternatives = [
                    canonical_static_feature_name(item)
                    for item in ((group_spec or {}).get("any_of") or [])
                ]
                resolved = {
                    feature: dict(feature_capabilities[feature])
                    for feature in alternatives
                    if feature in feature_capabilities
                }
                selected_feature = next((feature for feature in alternatives if feature in resolved), "")
                support["alternative_static_feature_groups"][str(group_name)] = {
                    "any_of": alternatives,
                    "selected_feature": selected_feature,
                    "capability": resolved.get(selected_feature, {}),
                    "alternatives": resolved,
                }
                if not selected_feature:
                    support["issues"].append(
                        "missing semantic static feature group: "
                        + f"{group_name} (any of {', '.join(alternatives)})"
                    )

        roles = {self._normalize_name(role) for role in (requirements.get("required_input_roles") or [])}
        support_modes = {
            self._normalize_name(mode)
            for mode in (requirements.get("input_support_modes") or [])
        }
        if "precipitation" in roles and not dynamic_available.intersection(PRECIPITATION_ALIASES):
            support["issues"].append("missing precipitation input")
        if "potential_evapotranspiration" in roles:
            has_native_pet = bool(dynamic_available.intersection(PET_NATIVE_ALIASES))
            allows_inferred_pet = not support_modes or "inferred_input" in support_modes
            has_inferred_pet = PET_INFERENCE_REQUIRED_FORCINGS.issubset(dynamic_available)
            if not has_native_pet and not (allows_inferred_pet and has_inferred_pet):
                if support_modes == {"native_input"}:
                    support["issues"].append("missing native potential evapotranspiration input")
                else:
                    support["issues"].append("missing native or inferred potential evapotranspiration support")

        if support["issues"]:
            support["status"] = "excluded"
        return support

    def collect_compatible_values(
        self,
        compatible_key: str,
        *,
        module_type: Optional[str] = None,
    ) -> List[str]:
        values = set()
        for module in self.list_modules(module_type=module_type):
            if str(module.status or "").strip().lower() == "abstract":
                continue
            if self.module_new_experiment_issue(module) is not None:
                continue
            for value in module.compatible_with.get(compatible_key, []) or []:
                normalized = str(value).strip().lower()
                if normalized:
                    values.add(normalized)
        return sorted(values)

    def collect_data_compatible_values(
        self,
        compatible_key: str,
        *,
        module_type: Optional[str] = None,
        dynamic_inputs: Optional[Iterable[Any]] = None,
        static_attributes: Optional[Iterable[Any]] = None,
    ) -> List[str]:
        values = set()
        for module in self.list_data_compatible_modules(
            module_type=module_type,
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        ):
            if str(module.status or "").strip().lower() == "abstract":
                continue
            if self.module_new_experiment_issue(module) is not None:
                continue
            for value in module.compatible_with.get(compatible_key, []) or []:
                normalized = canonical_component_token(value)
                if normalized:
                    values.add(normalized)
        return sorted(values)

    def build_architecture_search_space(self, dataset_summary: Dict[str, Any]) -> Dict[str, Any]:
        """Build task-level architecture candidates from dataset and module contracts."""
        dynamic_inputs = list((dataset_summary or {}).get("dynamic_inputs") or [])
        static_attributes = list((dataset_summary or {}).get("static_attributes") or [])
        static_feature_capabilities = self._normalize_feature_capabilities(
            (dataset_summary or {}).get("static_feature_capabilities"),
            static_attributes=static_attributes,
        )
        available_by_type: Dict[str, List[ModuleSpec]] = {}
        excluded_modules: List[Dict[str, Any]] = []
        missing_requirements: Dict[str, Dict[str, Any]] = {}
        self._last_module_data_support = {}

        for module_type in ["data_driven", "conceptual", "physics", "coupling_template"]:
            available_by_type[module_type] = []
            for module in self.list_modules(module_type=module_type):
                if str(module.status or "").strip().lower() == "abstract":
                    continue
                data_support = self.module_data_support(
                    module,
                    dynamic_inputs=dynamic_inputs,
                    static_attributes=static_attributes,
                    static_feature_capabilities=static_feature_capabilities,
                )
                lifecycle_issue = self.module_new_experiment_issue(module)
                issue = (
                    lifecycle_issue
                    or self._first_data_support_issue(data_support)
                    or self._module_runtime_support_issue(module)
                )
                self._last_module_data_support[module.module_id] = data_support
                if issue:
                    excluded_modules.append(self._excluded_module_candidate(module, issue))
                    # Lifecycle policy is not a missing dataset/runtime
                    # capability and must not become a bogus recommendation.
                    requirement = None if lifecycle_issue else self._missing_requirement_from_issue(issue)
                    if requirement:
                        record = missing_requirements.setdefault(
                            requirement,
                            {"requirement": requirement, "affected_modules": [], "reason": issue},
                        )
                        record["affected_modules"].append(module.module_id)
                    continue
                available_by_type[module_type].append(module)

        available_candidates = self._build_available_architecture_candidates(available_by_type)
        excluded_candidates = list(excluded_modules)
        excluded_candidates.extend(
            self._build_contract_excluded_candidates(available_by_type, excluded_modules)
        )

        missing_data_requirements = sorted(
            missing_requirements.values(),
            key=lambda item: item.get("requirement", ""),
        )
        recommendations = self._build_search_space_recommendations(missing_data_requirements)
        dataset_payload = {
            "dataset_id": (dataset_summary or {}).get("dataset_id"),
            "dataset": (dataset_summary or {}).get("dataset"),
            "status": (dataset_summary or {}).get("status"),
            "data_dir": (dataset_summary or {}).get("data_dir"),
            "forcings": list((dataset_summary or {}).get("forcings") or []),
            "basin_count": (dataset_summary or {}).get("basin_count"),
            "dynamic_inputs": dynamic_inputs,
            "static_attributes": static_attributes,
            "static_feature_schema_version": (dataset_summary or {}).get(
                "static_feature_schema_version",
                STATIC_FEATURE_SCHEMA_VERSION,
            ),
            "static_feature_capabilities": static_feature_capabilities,
            "target_variables": list((dataset_summary or {}).get("target_variables") or []),
            "support_flags": dict((dataset_summary or {}).get("support_flags") or {}),
            "issues": list((dataset_summary or {}).get("issues") or []),
        }

        return {
            "schema_version": 2,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "dataset_summary": dataset_payload,
            "available_candidates": available_candidates,
            "excluded_candidates": excluded_candidates,
            "missing_data_requirements": missing_data_requirements,
            "recommendations": recommendations,
        }

    def write_architecture_search_space(
        self,
        task_workspace: Path,
        search_space: Dict[str, Any],
    ) -> Dict[str, Path]:
        task_workspace.mkdir(parents=True, exist_ok=True)
        json_path = task_workspace / "architecture_search_space.json"
        md_path = task_workspace / "architecture_search_space.md"
        json_path.write_text(json.dumps(search_space, indent=2, ensure_ascii=False), encoding="utf-8")
        md_path.write_text(self.render_architecture_search_space_markdown(search_space), encoding="utf-8")
        return {"json": json_path, "markdown": md_path}

    def render_architecture_search_space_markdown(self, search_space: Dict[str, Any]) -> str:
        dataset = search_space.get("dataset_summary") or {}
        lines = [
            "# Architecture Search Space",
            "",
            "## Dataset",
            f"- dataset_id: `{dataset.get('dataset_id') or '-'}`",
            f"- status: `{dataset.get('status') or '-'}`",
            f"- dynamic_inputs: {', '.join(dataset.get('dynamic_inputs') or []) or '-'}",
            f"- static_attributes: {len(dataset.get('static_attributes') or [])}",
            "- static_feature_capabilities:",
        ]
        feature_capabilities = dataset.get("static_feature_capabilities") if isinstance(dataset.get("static_feature_capabilities"), dict) else {}
        if feature_capabilities:
            for feature, capability in sorted(feature_capabilities.items()):
                source = ", ".join(capability.get("source_fields") or []) or "-"
                level = capability.get("support_level") or "-"
                lines.append(f"  - {feature} <- {source} ({level})")
        else:
            lines.append("  - none")
        lines.extend([
            "",
            "## Available Candidates",
        ])
        for candidate in search_space.get("available_candidates") or []:
            applicability = candidate.get("applicability") if isinstance(candidate.get("applicability"), dict) else {}
            regime_tags = ", ".join(applicability.get("regime_tags") or [])
            data_support = self._candidate_data_support_summary(candidate)
            lines.append(
                "- "
                + f"`{candidate.get('candidate_id')}`: "
                + self._candidate_display(candidate)
                + f" | history: {candidate.get('history_status') or 'untried'}"
                + (f" | regimes: {regime_tags}" if regime_tags else "")
                + (f" | data_support: {data_support}" if data_support else "")
                + f" | modules: {', '.join(candidate.get('selected_module_ids') or []) or '-'}"
            )
        if not (search_space.get("available_candidates") or []):
            lines.append("- none")

        lines.extend(["", "## Excluded Candidates"])
        for candidate in search_space.get("excluded_candidates") or []:
            lines.append(
                "- "
                + f"`{candidate.get('candidate_id')}`: "
                + self._candidate_display(candidate)
                + f" | history: {candidate.get('history_status') or 'untried'}"
                + f" | reason: {'; '.join(candidate.get('reasons') or []) or '-'}"
            )
        if not (search_space.get("excluded_candidates") or []):
            lines.append("- none")

        lines.extend(["", "## Missing Data Requirements"])
        for item in search_space.get("missing_data_requirements") or []:
            modules = ", ".join(item.get("affected_modules") or [])
            lines.append(f"- {item.get('requirement')}: affects {modules or '-'}")
        if not (search_space.get("missing_data_requirements") or []):
            lines.append("- none")

        lines.extend(["", "## Recommendations"])
        for item in search_space.get("recommendations") or []:
            lines.append(f"- {item}")
        if not (search_space.get("recommendations") or []):
            lines.append("- Current dataset can support all registered data requirements.")
        return "\n".join(lines) + "\n"

    def _build_available_architecture_candidates(
        self,
        available_by_type: Dict[str, List[ModuleSpec]],
    ) -> List[Dict[str, Any]]:
        candidates: Dict[str, Dict[str, Any]] = {}
        data_driven_modules = available_by_type.get("data_driven") or []
        conceptual_modules = available_by_type.get("conceptual") or []
        physics_modules = available_by_type.get("physics") or []
        coupling_modules = available_by_type.get("coupling_template") or []

        for dd in data_driven_modules:
            for backbone in self._module_values(dd, "data_driven_model_type"):
                if self._supports_architecture(dd, "pure_data_driven"):
                    candidate = self._candidate(
                        architecture_family="pure_data_driven",
                        data_driven_backbone=backbone,
                        selected_module_ids=[dd.module_id],
                    )
                    self._upsert_candidate(candidates, candidate)

        for cm in conceptual_modules:
            for conceptual in self._module_values(cm, "conceptual_model_type"):
                if self._supports_architecture(cm, "pure_conceptual"):
                    candidate = self._candidate(
                        architecture_family="pure_conceptual",
                        conceptual_module=conceptual,
                        selected_module_ids=[cm.module_id],
                    )
                    self._upsert_candidate(candidates, candidate)

        for coupling in coupling_modules:
            for strategy in self._module_values(coupling, "coupling_strategy"):
                if strategy in HYBRID_COUPLING_STRATEGIES:
                    for dd in data_driven_modules:
                        if not self._supports_architecture(dd, "hybrid"):
                            continue
                        for backbone in self._module_values(dd, "data_driven_model_type"):
                            if not self._module_accepts_value(coupling, "data_driven_model_type", backbone):
                                continue
                            for cm in conceptual_modules:
                                if not self._supports_architecture(cm, "hybrid"):
                                    continue
                                for conceptual in self._module_values(cm, "conceptual_model_type"):
                                    if not self._module_accepts_value(coupling, "conceptual_model_type", conceptual):
                                        continue
                                    candidate = self._candidate(
                                        architecture_family="hybrid",
                                        data_driven_backbone=backbone,
                                        conceptual_module=conceptual,
                                        coupling_strategy=strategy,
                                        selected_module_ids=[dd.module_id, cm.module_id, coupling.module_id],
                                    )
                                    self._upsert_candidate(candidates, candidate)

                if strategy in INTERNAL_COUPLING_STRATEGIES:
                    for dd in data_driven_modules:
                        if not self._supports_architecture(dd, "physics_guided"):
                            continue
                        for backbone in self._module_values(dd, "data_driven_model_type"):
                            if not self._module_accepts_value(coupling, "data_driven_model_type", backbone):
                                continue
                            for physics in physics_modules:
                                if not self._supports_architecture(physics, "physics_guided"):
                                    continue
                                if not self._supports_constraints(
                                    physics,
                                    {"coupling_strategy": strategy},
                                ):
                                    continue
                                for physics_type in self._module_values(physics, "physics_module_type"):
                                    if not self._physics_supports_coupling(physics, coupling):
                                        continue
                                    candidate = self._candidate(
                                        architecture_family="physics_guided",
                                        data_driven_backbone=backbone,
                                        physics_module=physics_type,
                                        coupling_strategy=strategy,
                                        coupling_constraint_type=(
                                            self._first_module_value(physics, "coupling_constraint_type")
                                            or self._first_module_value(coupling, "coupling_constraint_type")
                                        ),
                                        selected_module_ids=[dd.module_id, physics.module_id, coupling.module_id],
                                    )
                                    self._upsert_candidate(candidates, candidate)

        return sorted(candidates.values(), key=lambda item: item["candidate_id"])

    def _build_contract_excluded_candidates(
        self,
        available_by_type: Dict[str, List[ModuleSpec]],
        excluded_modules: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for module in self.list_modules("coupling_template"):
            if str(module.status or "").strip().lower() == "abstract":
                continue
            for strategy in self._module_values(module, "coupling_strategy"):
                contract = COUPLING_BRANCH_CONTRACTS.get(strategy)
                if not contract:
                    continue
                reasons = []
                if "data_driven" in contract.get("required", ()) and not available_by_type.get("data_driven"):
                    reasons.append("no data-driven module is available under current data/runtime conditions")
                if "conceptual" in contract.get("required", ()) and not available_by_type.get("conceptual"):
                    reasons.append("no conceptual module is available under current data conditions")
                if "physics" in contract.get("required", ()) and not available_by_type.get("physics"):
                    reasons.append("no physics module is available under current data/runtime conditions")
                if reasons:
                    candidate = self._candidate(
                        architecture_family=str(contract.get("architecture_family") or ""),
                        coupling_strategy=strategy,
                        conceptual_module="",
                        selected_module_ids=[module.module_id],
                    )
                    candidate["candidate_id"] = "excluded:" + candidate["candidate_id"]
                    candidate["reasons"] = list(dict.fromkeys(reasons))
                    candidate["status"] = "excluded"
                    results.append(candidate)
        return results

    def _excluded_module_candidate(self, module: ModuleSpec, issue: str) -> Dict[str, Any]:
        compatible = module.compatible_with or {}
        architecture_family = self._first_module_value(module, "architecture_family")
        candidate = self._candidate(
            architecture_family=architecture_family,
            data_driven_backbone=self._first_module_value(module, "data_driven_model_type"),
            conceptual_module=self._first_module_value(module, "conceptual_model_type"),
            physics_module=self._first_module_value(module, "physics_module_type"),
            coupling_strategy=self._first_module_value(module, "coupling_strategy"),
            coupling_constraint_type=self._first_module_value(module, "coupling_constraint_type"),
            selected_module_ids=[module.module_id],
        )
        candidate["candidate_id"] = f"excluded_module:{module.module_id}"
        candidate["module_id"] = module.module_id
        candidate["module_type"] = module.module_type
        candidate["status"] = "excluded"
        candidate["reasons"] = [issue]
        if compatible:
            candidate["compatible_with"] = dict(compatible)
        return candidate

    def _candidate(
        self,
        *,
        architecture_family: str,
        data_driven_backbone: str = "",
        conceptual_module: str = "",
        physics_module: str = "",
        coupling_strategy: str = "",
        selected_module_ids: Optional[List[str]] = None,
        coupling_constraint_type: str = "",
        **kwargs: Any,
    ) -> Dict[str, Any]:
        family = canonical_component_token(architecture_family) or "none"
        backbone = canonical_component_token(data_driven_backbone) or "none"
        conceptual = canonical_component_token(conceptual_module) or "none"
        raw_physics = canonical_component_token(physics_module) or "none"
        strategy_part = canonical_component_token(coupling_strategy) or "none"
        selected_modules = list(selected_module_ids or [])

        strategy = "" if strategy_part == "none" else strategy_part
        raw_physics_value = "" if raw_physics == "none" else raw_physics
        constraint_type = canonical_component_token(coupling_constraint_type)
        defaults = COUPLING_DEFAULTS.get(strategy) or {}
        coupling_level = defaults.get("level", "")
        coupling_object = defaults.get("object", "")
        if strategy == "physics_constraint_loss":
            coupling_level = "constraint"
            if constraint_type == "pde_residual":
                coupling_object = "pde_residual"
            elif raw_physics_value in {
                "baseflow_separation",
                "momentum_conservation",
                "peak_flow_weighted",
            }:
                coupling_object = raw_physics_value
            else:
                coupling_object = "water_balance"
            constraint_type = constraint_type or defaults.get("constraint_type", "conservation")
        physics = self._candidate_physics_module_identity(
            raw_physics_value,
            strategy=strategy,
            coupling_object=coupling_object,
        )
        physics_formula = physics_formula_token(physics or raw_physics_value, coupling_object, constraint_type)
        physics_key = physics_formula if strategy == "physics_constraint_loss" and physics_formula else physics
        physics_part = physics_key or "none"

        parts = [family, backbone, conceptual, physics_part, strategy_part]
        aliases = []
        for raw, canonical in zip(
            [architecture_family, data_driven_backbone, conceptual_module, physics_module, coupling_strategy],
            [family, backbone, conceptual, raw_physics, strategy_part],
        ):
            normalized_raw = str(raw or "").strip().lower()
            if normalized_raw and normalized_raw != "none" and normalized_raw != canonical:
                aliases.append(normalized_raw)
        legacy_parts = [family, backbone, conceptual, raw_physics, strategy_part]
        legacy_candidate_id = ":".join(legacy_parts)
        canonical_candidate_id = ":".join(parts)
        if raw_physics != physics_part and raw_physics != "none":
            aliases.append(legacy_candidate_id)
        if raw_physics_value and raw_physics_value != physics:
            aliases.append(raw_physics_value)
        alias_parts = list(parts)
        if physics and physics not in alias_parts:
            alias_parts.append(physics)
        aliases.extend(self._candidate_aliases_from_modules(selected_modules, alias_parts))
        applicability = self._candidate_applicability(selected_modules)
        return {
            "candidate_id": canonical_candidate_id,
            "canonical_candidate_key": canonical_candidate_id,
            "aliases": sorted(dict.fromkeys(aliases)),
            "architecture_family": parts[0],
            "data_driven_backbone": "" if parts[1] == "none" else parts[1],
            "conceptual_module": "" if parts[2] == "none" else parts[2],
            "physics_module": physics,
            "physics_formula": physics_formula,
            "coupling_strategy": strategy,
            "coupling_level": coupling_level,
            "coupling_object": coupling_object,
            "coupling_constraint_type": constraint_type,
            "selected_module_ids": selected_modules,
            "applicability": applicability,
            "data_support": self._candidate_data_support(selected_modules),
            "status": "available",
        }

    def _candidate_physics_module_identity(
        self,
        physics_module: str,
        *,
        strategy: str,
        coupling_object: str,
    ) -> str:
        """Keep physics branch identity process-level while signatures use formula-level names."""
        physics = canonical_component_token(physics_module)
        if not physics or physics == "none":
            return ""
        if strategy != "physics_constraint_loss":
            return physics
        if physics in {
            "physics_constraint",
            "physics_constraint_loss",
            "constraint",
            "constraint_loss",
            "regularization",
        }:
            return canonical_component_token(coupling_object)
        if physics in {"water_balance_conservation", "water_balance_constraint"}:
            return "water_balance"
        if physics == "baseflow_separation_conservation":
            return "baseflow_separation"
        return physics

    def _candidate_semantic_issues(self, candidate: Dict[str, Any]) -> List[str]:
        return validate_coupling_constraints(
            architecture_type=str(candidate.get("architecture_family") or ""),
            strategy=str(candidate.get("coupling_strategy") or ""),
            data_driven_type=str(candidate.get("data_driven_backbone") or ""),
            conceptual_type=str(candidate.get("conceptual_module") or ""),
            physics_type=str(candidate.get("physics_module") or ""),
            level=str(candidate.get("coupling_level") or ""),
            obj=str(candidate.get("coupling_object") or ""),
        )

    def _upsert_candidate(self, candidates: Dict[str, Dict[str, Any]], candidate: Dict[str, Any]) -> None:
        if self._candidate_semantic_issues(candidate):
            return
        candidate_id = str(candidate.get("candidate_id") or "")
        existing = candidates.get(candidate_id)
        if existing is None:
            candidates[candidate_id] = candidate
            return
        existing["aliases"] = sorted(
            dict.fromkeys(list(existing.get("aliases") or []) + list(candidate.get("aliases") or []))
        )
        existing["selected_module_ids"] = sorted(
            dict.fromkeys(list(existing.get("selected_module_ids") or []) + list(candidate.get("selected_module_ids") or []))
        )
        if not existing.get("applicability"):
            existing["applicability"] = candidate.get("applicability") or {}
        existing["data_support"] = self._merge_data_support(
            existing.get("data_support") or {},
            candidate.get("data_support") or {},
        )

    def _candidate_aliases_from_modules(self, selected_module_ids: List[str], parts: List[str]) -> List[str]:
        aliases: List[str] = []
        canonical_parts = set(parts)
        for module_id in selected_module_ids:
            module = self.get_module(module_id)
            if module is None:
                continue
            for values in (module.compatible_with or {}).values():
                for value in values or []:
                    raw = str(value or "").strip().lower()
                    canonical = canonical_component_token(raw)
                    if raw and raw != canonical and canonical in canonical_parts:
                        aliases.append(raw)
        return aliases

    def _candidate_applicability(self, selected_module_ids: List[str]) -> Dict[str, Any]:
        merged: Dict[str, List[str]] = {}
        for module_id in selected_module_ids:
            module = self.get_module(module_id)
            if module is None:
                continue
            for key, values in (module.applicability or {}).items():
                if not isinstance(values, list):
                    continue
                bucket = merged.setdefault(key, [])
                for value in values:
                    text = str(value).strip()
                    if text and text not in bucket:
                        bucket.append(text)
        return merged

    def _candidate_data_support(self, selected_module_ids: List[str]) -> Dict[str, Any]:
        merged: Dict[str, Any] = {
            "required_static_features": {},
            "alternative_static_feature_groups": {},
            "unresolved_static_features": [],
            "issues": [],
        }
        for module_id in selected_module_ids:
            support = self._last_module_data_support.get(module_id) or {}
            merged = self._merge_data_support(merged, support)
        return merged

    def _merge_data_support(self, left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
        merged = {
            "required_static_features": dict(left.get("required_static_features") or {}),
            "alternative_static_feature_groups": dict(left.get("alternative_static_feature_groups") or {}),
            "unresolved_static_features": list(left.get("unresolved_static_features") or []),
            "issues": list(left.get("issues") or []),
            "static_feature_schema_version": left.get("static_feature_schema_version")
            or right.get("static_feature_schema_version")
            or STATIC_FEATURE_SCHEMA_VERSION,
        }
        merged["required_static_features"].update(right.get("required_static_features") or {})
        merged["alternative_static_feature_groups"].update(right.get("alternative_static_feature_groups") or {})
        merged["unresolved_static_features"] = sorted(
            dict.fromkeys(merged["unresolved_static_features"] + list(right.get("unresolved_static_features") or []))
        )
        merged["issues"] = sorted(dict.fromkeys(merged["issues"] + list(right.get("issues") or [])))
        return merged

    def _candidate_display(self, candidate: Dict[str, Any]) -> str:
        family = candidate.get("architecture_family") or "-"
        branches = [
            candidate.get("conceptual_module"),
            candidate.get("data_driven_backbone"),
            candidate.get("physics_module"),
        ]
        branch_text = " + ".join(str(value) for value in branches if value) or "-"
        coupling = candidate.get("coupling_strategy") or "-"
        constraint_type = candidate.get("coupling_constraint_type") or ""
        return f"{family} / {branch_text} / {coupling}{' / ' + constraint_type if constraint_type else ''}"

    def _candidate_data_support_summary(self, candidate: Dict[str, Any]) -> str:
        support = candidate.get("data_support") if isinstance(candidate.get("data_support"), dict) else {}
        parts: List[str] = []
        groups = (
            support.get("alternative_static_feature_groups")
            if isinstance(support.get("alternative_static_feature_groups"), dict)
            else {}
        )
        for group_name, group in sorted(groups.items()):
            selected = group.get("selected_feature") if isinstance(group, dict) else ""
            if selected:
                parts.append(f"{group_name}={selected}")
        required = (
            support.get("required_static_features")
            if isinstance(support.get("required_static_features"), dict)
            else {}
        )
        for feature, capability in sorted(required.items()):
            level = capability.get("support_level") if isinstance(capability, dict) else "-"
            parts.append(f"{feature}({level or '-'})")
        return ", ".join(parts)

    def _module_values(self, module: ModuleSpec, key: str) -> List[str]:
        values = [
            canonical_component_token(value)
            for value in module.compatible_with.get(key, []) or []
            if canonical_component_token(value)
        ]
        return list(dict.fromkeys(values))

    def _first_module_value(self, module: ModuleSpec, key: str) -> str:
        values = self._module_values(module, key)
        return values[0] if values else ""

    def _module_accepts_value(self, module: ModuleSpec, key: str, value: str) -> bool:
        allowed = self._module_values(module, key)
        return not allowed or canonical_component_token(value) in allowed

    def _physics_supports_coupling(self, physics: ModuleSpec, coupling: ModuleSpec) -> bool:
        """Check explicit 1:1 pairing via coupling_module_ids."""
        allowed = {
            str(module_id).strip().lower()
            for module_id in physics.compatible_with.get("coupling_module_ids", [])
            if str(module_id).strip()
        }
        coupling_id = str(coupling.module_id or "").strip().lower()
        if allowed and coupling_id in allowed:
            return True
        # fallback: also check coupling's compatible_physics_module_ids
        coupling_allowed = {
            str(module_id).strip().lower()
            for module_id in coupling.compatible_with.get("compatible_physics_module_ids", [])
            if str(module_id).strip()
        }
        physics_id = str(physics.module_id or "").strip().lower()
        if coupling_allowed and physics_id in coupling_allowed:
            return True
        return False

    def _missing_requirement_from_issue(self, issue: str) -> str:
        text = str(issue or "").strip()
        if text.startswith("missing "):
            return text[len("missing "):]
        return text

    def _first_data_support_issue(self, data_support: Dict[str, Any]) -> Optional[str]:
        issues = data_support.get("issues") if isinstance(data_support, dict) else []
        return str(issues[0]) if issues else None

    def _normalize_feature_capabilities(
        self,
        static_feature_capabilities: Optional[Dict[str, Any]],
        *,
        static_attributes: Iterable[Any],
    ) -> Dict[str, Dict[str, Any]]:
        if static_feature_capabilities:
            normalized: Dict[str, Dict[str, Any]] = {}
            for key, value in static_feature_capabilities.items():
                name = canonical_static_feature_name(key)
                if not name or not isinstance(value, dict):
                    continue
                payload = dict(value)
                payload.setdefault("feature", name)
                payload["source_fields"] = list(payload.get("source_fields") or [])
                normalized[name] = payload
            return normalized
        return self._feature_capability_resolver.resolve_static_features(
            dataset="unknown",
            static_attributes=static_attributes,
        )

    def _build_search_space_recommendations(self, missing_requirements: List[Dict[str, Any]]) -> List[str]:
        recommendations = []
        for item in missing_requirements:
            requirement = str(item.get("requirement") or "").strip()
            modules = ", ".join(item.get("affected_modules") or [])
            if not requirement:
                continue
            recommendations.append(
                f"Add or derive `{requirement}` to enable currently excluded modules: {modules or 'unknown'}."
            )
        return recommendations

    def _module_runtime_support_issue(self, module: ModuleSpec) -> Optional[str]:
        if module.module_type != "data_driven":
            return None
        try:
            from hydroautoscientist.config.model_registry import get_model_registry
        except Exception:
            return None
        registry = get_model_registry()
        issues: List[str] = []
        for value in self._module_values(module, "data_driven_model_type"):
            issues.extend(registry.model_runtime_issues(value))
        return "; ".join(dict.fromkeys(issues)) if issues else None

    def summarize_data_compatible_modules(
        self,
        *,
        dynamic_inputs: Optional[Iterable[Any]] = None,
        static_attributes: Optional[Iterable[Any]] = None,
        allowed_module_ids: Optional[Iterable[str]] = None,
        graph_module_ids: Optional[Iterable[str]] = None,
    ) -> str:
        lines: List[str] = []
        graph_ids = {str(value) for value in graph_module_ids or []}
        if graph_ids:
            lines.append("Graph context: required inputs of connected modules may be supplied by upstream processes or graph adapters. Inspect each candidate's actual edges; standalone forcing checks do not exclude a complete graph. Runtime preflight remains pending for untrained candidates.")
        allowed_ids = (
            {str(module_id) for module_id in allowed_module_ids if str(module_id).strip()}
            if allowed_module_ids is not None
            else None
        )
        for module_type, label in [
            ("data_driven", "Data-driven modules"),
            ("conceptual", "Conceptual modules"),
            ("physics", "Physics constraints"),
            ("coupling_template", "Coupling methods"),
        ]:
            available = self.list_data_compatible_modules(
                module_type=module_type,
                dynamic_inputs=dynamic_inputs,
                static_attributes=static_attributes,
            )
            available_ids = {module.module_id for module in available}
            available.extend(module for module in self.list_modules()
                             if module.module_type == module_type and module.module_id in graph_ids
                             and module.module_id not in available_ids)
            available = [
                module
                for module in available
                if str(module.status or "").strip().lower() != "abstract"
                and (allowed_ids is None or module.module_id in allowed_ids)
            ]
            lines.append(f"{label}:")
            if not available:
                lines.append("- none")
                continue
            for module in available:
                applicability = module.applicability or {}
                suitable = list(applicability.get("suitable_conditions") or [])
                required = list(applicability.get("required_data_conditions") or [])
                failures = list(applicability.get("known_failure_modes") or [])
                references = list(applicability.get("literature_refs") or [])
                if not suitable:
                    suitable = [module.entrypoint]
                if not required:
                    required = self._module_required_data_summary(module) or ["catalog_compatible_inputs"]
                if not failures:
                    failures = ["not_documented"]
                lines.append(
                    f"- `{module.module_id}` suitable={','.join(str(item) for item in suitable)}; "
                    f"required_data={','.join(str(item) for item in required)}; "
                    f"known_failures={','.join(str(item) for item in failures)}; "
                    f"literature={','.join(str(item) for item in references) or '-'}"
                )
        excluded = []
        for module in self.list_modules():
            issue = self.module_data_support_issue(module, dynamic_inputs, static_attributes)
            if issue and module.module_id not in graph_ids:
                excluded.append(f"- {module.module_id}: {issue}")
        if excluded:
            lines.append("- Excluded by data conditions:")
            lines.extend(excluded)
        return "\n".join(lines)

    @staticmethod
    def _module_required_data_summary(module: ModuleSpec) -> List[str]:
        requirements = module.data_requirements or {}
        values: List[str] = []
        for key in ("required_dynamic_variables", "required_static_features", "required_input_roles"):
            values.extend(str(item) for item in list(requirements.get(key) or []))
        return list(dict.fromkeys(values))

    def get_module_asset_path(self, module_id: str) -> Optional[Path]:
        module = self.get_module(module_id)
        if module is None:
            return None
        seed_dir = self._seed_asset_dir(module)
        return seed_dir if seed_dir.exists() else None

    def summarize_modules_for_architecture(self, module_plan: Dict[str, Any]) -> str:
        lines: List[str] = []
        for label, module_id in [
            ("Data-driven", module_plan.get("selected_data_driven_module")),
            ("Conceptual", module_plan.get("selected_conceptual_module")),
            ("Physics", module_plan.get("selected_physics_module")),
            ("Coupling", module_plan.get("selected_coupling_template")),
        ]:
            if not module_id:
                continue
            module = self.get_module(str(module_id))
            if not module:
                continue
            lines.append(f"- {label}: {module.module_id} [{module.implementation_mode}]")
        return "\n".join(lines) if lines else "No reusable modules selected yet."

    def build_module_plan(
        self,
        architecture: Dict[str, Any],
        *,
        dynamic_inputs: Optional[Iterable[Any]] = None,
        static_attributes: Optional[Iterable[Any]] = None,
    ) -> Dict[str, Any]:
        body = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
        explicit = architecture.get("module_plan") or body.get("module_plan") or {}

        architecture_type = str(
            body.get("architecture_family")
            or body.get("architecture_type")
            or body.get("type")
            or architecture.get("architecture_family")
            or architecture.get("architecture_type")
            or "pure_data_driven"
        ).strip().lower()
        coupling_context = self._extract_coupling_context(body, architecture)
        coupling_strategy = coupling_context.get("strategy") or ""
        data_driven_model = self._extract_component_value(
            body=body,
            architecture=architecture,
            nested_key="data_driven_model",
            nested_fields=("model_type",),
            flat_key="data_driven_backbone",
        )
        conceptual_model = self._extract_component_value(
            body=body,
            architecture=architecture,
            nested_key="conceptual_model",
            nested_fields=("model_type",),
            flat_key="conceptual_module",
        )
        physics_module = self._extract_component_value(
            body=body,
            architecture=architecture,
            nested_key="physics_module",
            nested_fields=("module_type", "model_type"),
            flat_key="physics_module",
        )
        physics_module = canonical_component_token(physics_module) if physics_module else ""

        explicit_selected = self._resolve_explicit_selected_modules(explicit)

        selected_data_driven_module = explicit_selected.get("selected_data_driven_module") or self._explicit_module_value(explicit, "selected_data_driven_module") or self._find_best_module_id(
            module_type="data_driven",
            architecture_type=architecture_type,
            model_key="data_driven_model_type",
            model_value=data_driven_model,
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )
        selected_conceptual_module = explicit_selected.get("selected_conceptual_module") or self._explicit_module_value(explicit, "selected_conceptual_module") or self._find_best_module_id(
            module_type="conceptual",
            architecture_type=architecture_type,
            model_key="conceptual_model_type",
            model_value=conceptual_model,
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )
        selected_physics_module = explicit_selected.get("selected_physics_module") or self._explicit_module_value(explicit, "selected_physics_module") or self._find_best_module_id(
            module_type="physics",
            architecture_type=architecture_type,
            model_key="physics_module_type",
            model_value=physics_module,
            extra_constraints={
                "coupling_strategy": coupling_strategy,
            },
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )
        selected_coupling_template = explicit_selected.get("selected_coupling_template") or self._explicit_module_value(explicit, "selected_coupling_template") or self._find_best_module_id(
            module_type="coupling_template",
            architecture_type=architecture_type,
            model_key="coupling_strategy",
            model_value=coupling_strategy,
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )
        selected_coupling_template = self._ensure_selected_module_compatible(
            selected_module_id=selected_coupling_template,
            module_type="coupling_template",
            architecture_type=architecture_type,
            model_key="coupling_strategy",
            model_value=coupling_strategy,
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )
        # Cross-check: if the physics module declares specific coupling templates,
        # prefer one of those over the generic first-match.
        if selected_physics_module and selected_coupling_template:
            physics_mod = self.get_module(selected_physics_module)
            if physics_mod:
                preferred = self._module_values(physics_mod, "coupling_module_ids")
                if preferred and selected_coupling_template not in preferred:
                    for pref_id in preferred:
                        alt = self.get_module(pref_id)
                        if alt and self._module_accepts_value(alt, "coupling_strategy", coupling_strategy):
                            selected_coupling_template = pref_id
                            break

        selected_data_driven_module = self._ensure_selected_module_compatible(
            selected_module_id=selected_data_driven_module,
            module_type="data_driven",
            architecture_type=architecture_type,
            model_key="data_driven_model_type",
            model_value=data_driven_model,
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )
        selected_conceptual_module = self._ensure_selected_module_compatible(
            selected_module_id=selected_conceptual_module,
            module_type="conceptual",
            architecture_type=architecture_type,
            model_key="conceptual_model_type",
            model_value=conceptual_model,
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )
        selected_physics_module = self._ensure_selected_module_compatible(
            selected_module_id=selected_physics_module,
            module_type="physics",
            architecture_type=architecture_type,
            model_key="physics_module_type",
            model_value=physics_module,
            extra_constraints={
                "coupling_strategy": coupling_strategy,
            },
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )

        selected_modules = [
            module_id
            for module_id in [
                selected_data_driven_module,
                selected_conceptual_module,
                selected_physics_module,
                selected_coupling_template,
            ]
            if module_id
        ]
        missing_module_ids = self._collect_missing_module_ids(selected_modules)

        assembly_capability = self._determine_assembly_capability(
            architecture_type=architecture_type,
            coupling_strategy=coupling_strategy,
            selected_data_driven_module=selected_data_driven_module,
            selected_conceptual_module=selected_conceptual_module,
            selected_physics_module=selected_physics_module,
            selected_coupling_template=selected_coupling_template,
        )
        generation_mode = self._determine_generation_mode(
            assembly_capability=assembly_capability,
            selected_modules=selected_modules,
            missing_module_ids=missing_module_ids,
        )

        return {
            "architecture_type": architecture_type,
            "coupling_strategy": coupling_strategy,
            "data_driven_model_type": data_driven_model,
            "conceptual_model_type": conceptual_model,
            "physics_module_type": physics_module,
            "selected_data_driven_module": selected_data_driven_module,
            "selected_conceptual_module": selected_conceptual_module,
            "selected_physics_module": selected_physics_module,
            "selected_coupling_template": selected_coupling_template,
            "selected_modules": selected_modules,
            "missing_module_ids": missing_module_ids,
            "assembly_capability": assembly_capability,
            "generation_mode": generation_mode,
            "selection_rationale": explicit.get("selection_rationale")
            or self._default_selection_rationale(
                coupling_strategy=coupling_strategy,
                assembly_capability=assembly_capability,
            ),
        }

    def _extract_coupling_context(self, body: Dict[str, Any], architecture: Dict[str, Any]) -> Dict[str, str]:
        coupling = dict(body.get("coupling") or {})
        strategy = canonical_component_token(
            coupling.get("strategy")
            or body.get("coupling_strategy")
            or architecture.get("coupling_strategy")
            or ""
        )
        constraint_type = canonical_component_token(
            coupling.get("constraint_type")
            or body.get("coupling_constraint_type")
            or architecture.get("coupling_constraint_type")
            or ""
        )
        obj = canonical_component_token(
            coupling.get("object")
            or body.get("coupling_object")
            or architecture.get("coupling_object")
            or ""
        )

        if strategy == "physics_constraint_loss":
            if obj == "pde_residual" or constraint_type == "pde_residual":
                return {"strategy": strategy, "constraint_type": "pde_residual"}
            return {"strategy": strategy, "constraint_type": constraint_type or "conservation"}
        return {"strategy": strategy, "constraint_type": constraint_type}

    def _resolve_explicit_selected_modules(self, explicit: Dict[str, Any]) -> Dict[str, str]:
        selected_module_ids = [str(value).strip() for value in (explicit.get("selected_module_ids") or []) if str(value).strip()]
        resolved: Dict[str, str] = {}
        for module_id in selected_module_ids:
            module = self.get_module(module_id)
            if module is None:
                continue
            key = {
                "data_driven": "selected_data_driven_module",
                "conceptual": "selected_conceptual_module",
                "physics": "selected_physics_module",
                "coupling_template": "selected_coupling_template",
            }.get(module.module_type)
            if key and key not in resolved:
                resolved[key] = module.module_id
        return resolved

    def _canonical_module_id(self, module_id: str) -> str:
        current = str(module_id or "").strip()
        visited: set[str] = set()
        while current in self._module_aliases and current not in visited:
            visited.add(current)
            current = self._module_aliases[current]
        return current

    def _explicit_module_value(self, explicit: Dict[str, Any], key: str) -> Optional[str]:
        raw = explicit.get(key)
        if not raw:
            return None
        module = self.get_module(str(raw))
        if module is not None:
            return module.module_id
        return str(raw).strip()

    def get_selected_module_specs(self, module_plan: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        output: Dict[str, Dict[str, Any]] = {}
        for key in [
            "selected_data_driven_module",
            "selected_conceptual_module",
            "selected_physics_module",
            "selected_coupling_template",
        ]:
            module_id = module_plan.get(key)
            module = self.get_module(str(module_id)) if module_id else None
            if module is not None:
                output[key] = self._compact_module_payload(module)
        return output

    def get_missing_module_specs(self, module_plan: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        output: Dict[str, Dict[str, Any]] = {}
        for key in [
            "selected_data_driven_module",
            "selected_conceptual_module",
            "selected_physics_module",
            "selected_coupling_template",
        ]:
            module_id = module_plan.get(key)
            module = self.get_module(str(module_id)) if module_id else None
            if module is None or module.implementation_mode != "llm_guided":
                continue
            output[key] = self._compact_module_payload(module)
        return output

    def determine_generation_source(self, module_plan: Dict[str, Any]) -> str:
        assembly_capability = str(module_plan.get("assembly_capability") or "").strip().lower()
        if assembly_capability == "nh_builtin":
            return "nh_builtin"
        if assembly_capability == "library_assembled":
            return "module_library_assembled"
        return "llm_generated"

    def summarize_missing_modules(self, module_plan: Dict[str, Any]) -> str:
        missing_specs = self.get_missing_module_specs(module_plan)
        if not missing_specs:
            return "No missing module requires LLM completion."
        lines: List[str] = []
        for key, spec in missing_specs.items():
            lines.append(
                f"- {key}: {spec.get('module_id')} [{spec.get('module_type')}, mode={spec.get('implementation_mode')}]"
            )
        return "\n".join(lines)

    def create_candidate_asset(
        self,
        module_id: str,
        module_type: str,
        source_task_id: str,
        asset_files: Dict[str, str],
        *,
        entrypoint: Optional[str] = None,
        compatible_with: Optional[Dict[str, Any]] = None,
        data_requirements: Optional[Dict[str, Any]] = None,
        output_contract: Optional[Dict[str, Any]] = None,
        config_requirements: Optional[Dict[str, Any]] = None,
    ) -> Path:
        asset_dir = self._settings.module_library_candidates_path / self._category_dir_name(module_type) / module_id
        asset_dir.mkdir(parents=True, exist_ok=True)
        self._write_yaml_if_changed(
            asset_dir / "module.yaml",
            {
                "module_id": module_id,
                "module_type": module_type,
                "implementation_mode": "llm_guided",
                "entrypoint": entrypoint or module_id,
                "compatible_with": compatible_with or {},
                "data_requirements": data_requirements or {},
                "output_contract": output_contract or {},
                "config_requirements": config_requirements or {},
                "status": "candidate",
                "source_task_id": source_task_id,
            },
        )
        self._write_text_if_changed(
            asset_dir / "README.md",
            (
                f"# {module_id}\n\n"
                f"- status: `candidate`\n"
                f"- source_task_id: `{source_task_id}`\n"
                f"- module_type: `{module_type}`\n"
            ),
        )
        for filename, content in asset_files.items():
            self._write_text_if_changed(asset_dir / filename, content)
        return asset_dir

    def _find_best_module_id(
        self,
        module_type: str,
        architecture_type: str,
        model_key: str,
        model_value: str,
        extra_constraints: Optional[Dict[str, str]] = None,
        dynamic_inputs: Optional[Iterable[Any]] = None,
        static_attributes: Optional[Iterable[Any]] = None,
    ) -> Optional[str]:
        for module in self._modules.values():
            if module.module_type != module_type:
                continue
            if str(module.status or "").strip().lower() == "abstract":
                continue
            if self.module_data_support_issue(module, dynamic_inputs, static_attributes):
                continue
            allowed_architectures = [str(value).strip().lower() for value in module.compatible_with.get("architecture_family", [])]
            if allowed_architectures and architecture_type not in allowed_architectures:
                continue
            if model_value and module.supports_value(model_key, model_value):
                if not self._supports_constraints(module, extra_constraints or {}):
                    continue
                return module.module_id
        return None

    def _ensure_selected_module_compatible(
        self,
        selected_module_id: Optional[str],
        module_type: str,
        architecture_type: str,
        model_key: str,
        model_value: str,
        extra_constraints: Optional[Dict[str, str]] = None,
        dynamic_inputs: Optional[Iterable[Any]] = None,
        static_attributes: Optional[Iterable[Any]] = None,
    ) -> Optional[str]:
        if not selected_module_id:
            return selected_module_id
        module = self.get_module(str(selected_module_id))
        if module is None:
            return selected_module_id
        if (
            module.module_type == module_type
            and str(module.status or "").strip().lower() != "abstract"
            and self._supports_architecture(module, architecture_type)
            and module.supports_value(model_key, model_value)
            and self._supports_constraints(module, extra_constraints or {})
            and self.module_data_support_issue(module, dynamic_inputs, static_attributes) is None
        ):
            return module.module_id
        replacement = self._find_best_module_id(
            module_type=module_type,
            architecture_type=architecture_type,
            model_key=model_key,
            model_value=model_value,
            extra_constraints=extra_constraints,
            dynamic_inputs=dynamic_inputs,
            static_attributes=static_attributes,
        )
        has_data_context = dynamic_inputs is not None or static_attributes is not None
        return replacement or (None if has_data_context else selected_module_id)

    def _normalized_names(self, values: Iterable[Any]) -> set[str]:
        return {self._normalize_name(value) for value in values if str(value or "").strip()}

    def _normalize_name(self, value: Any) -> str:
        normalized = str(value or "").strip().lower()
        return INPUT_NAME_ALIASES.get(normalized, normalized)

    def _supports_architecture(self, module: ModuleSpec, architecture_type: str) -> bool:
        allowed_architectures = [str(value).strip().lower() for value in module.compatible_with.get("architecture_family", [])]
        return not allowed_architectures or architecture_type in allowed_architectures

    def _supports_constraints(self, module: ModuleSpec, constraints: Dict[str, str]) -> bool:
        for key, value in constraints.items():
            normalized = str(value or "").strip().lower()
            if not normalized:
                continue
            allowed = [str(item).strip().lower() for item in module.compatible_with.get(key, [])]
            if allowed and normalized not in allowed:
                return False
        return True

    def _extract_component_value(
        self,
        body: Dict[str, Any],
        architecture: Dict[str, Any],
        nested_key: str,
        nested_fields: Iterable[str],
        flat_key: str,
    ) -> str:
        value = ""
        for raw in [
            body.get(nested_key),
            body.get(flat_key),
            architecture.get(flat_key),
        ]:
            value = component_identity(raw, *nested_fields)
            if value:
                break
        return self._canonical_component_value(nested_key, value)

    def _canonical_component_value(self, component_key: str, value: str) -> str:
        normalized = canonical_component_token(value)
        if component_key == "conceptual_model":
            aliases = {
                "dhbv": "differentiable_hbv",
                "dpl_hbv": "differentiable_hbv",
                "diff_hbv": "differentiable_hbv",
                "hbv_differentiable": "differentiable_hbv",
                "gr4j_differentiable": "differentiable_gr4j",
                "diff_gr4j": "differentiable_gr4j",
                "dxaj": "differentiable_xaj",
                "diff_xaj": "differentiable_xaj",
                "dpl_xaj": "differentiable_xaj",
                "xaj_differentiable": "differentiable_xaj",
                "xinanjiang": "xaj",
            }
            return aliases.get(normalized, normalized)
        return normalized

    def _canonical_physics_module_for_coupling(
        self,
        physics_module: str,
        coupling_strategy: str,
        coupling_constraint_type: str,
    ) -> str:
        normalized = canonical_component_token(physics_module)
        if coupling_strategy == "physics_constraint_loss" and coupling_constraint_type == "pde_residual":
            if normalized in {"water_balance", "water_balance_constraint", "water_balance_conservation", "differentiable_water_balance"}:
                return "water_balance_residual"
        if coupling_strategy == "physics_constraint_loss" and coupling_constraint_type in {"conservation", "consistency", "water_balance"}:
            if normalized in {"water_balance_residual", "water_balance_pde_residual", "storage_conservation_residual"}:
                return "water_balance"
        return normalized

    def _determine_assembly_capability(
        self,
        architecture_type: str,
        coupling_strategy: str,
        selected_data_driven_module: Optional[str],
        selected_conceptual_module: Optional[str],
        selected_physics_module: Optional[str],
        selected_coupling_template: Optional[str],
    ) -> str:
        if (
            architecture_type == "hybrid"
            and coupling_strategy in NH_BUILTIN_HYBRID_COUPLING_STRATEGIES
            and selected_data_driven_module
            and selected_conceptual_module
            and selected_coupling_template
            and not selected_physics_module
        ):
            for module_id in [selected_data_driven_module, selected_conceptual_module, selected_coupling_template]:
                module = self.get_module(str(module_id))
                if module is None or module.implementation_mode != "builtin_reference":
                    return "llm_guided"
            return "nh_builtin"

        if (
            architecture_type == "pure_data_driven"
            and selected_data_driven_module
            and not selected_conceptual_module
            and not selected_physics_module
            and not selected_coupling_template
        ):
            data_spec = self.get_module(str(selected_data_driven_module))
            if data_spec is None:
                return "llm_guided"
            if data_spec.implementation_mode == "builtin_reference":
                return "nh_builtin"
            if (
                data_spec.implementation_mode == "renderer"
                and self._module_has_asset(data_spec.module_id, "branch.py")
            ):
                return "library_assembled"
            return "llm_guided"

        if (
            architecture_type == "pure_conceptual"
            and selected_conceptual_module
            and not selected_data_driven_module
            and not selected_physics_module
            and not selected_coupling_template
        ):
            conceptual_spec = self.get_module(str(selected_conceptual_module))
            if conceptual_spec is None:
                return "llm_guided"
            if conceptual_spec.implementation_mode not in {"renderer", "builtin_reference"}:
                return "llm_guided"
            if not self._module_has_asset(conceptual_spec.module_id, "branch.py"):
                return "llm_guided"
            return "library_assembled"

        coupling_spec = self.get_module(str(selected_coupling_template)) if selected_coupling_template else None
        if coupling_spec is None:
            return "llm_guided"
        if coupling_spec.implementation_mode != "renderer":
            return "llm_guided"
        if not self._module_has_asset(str(selected_coupling_template), "renderer.py"):
            return "llm_guided"

        required_module_ids: List[Optional[str]] = []
        if architecture_type == "hybrid":
            required_module_ids.extend([selected_data_driven_module, selected_conceptual_module])
        elif architecture_type == "physics_guided":
            if coupling_strategy == "physics_constraint_loss":
                required_module_ids.extend([selected_data_driven_module, selected_physics_module])
            else:
                required_module_ids.append(selected_data_driven_module)
        elif architecture_type == "pure_conceptual":
            required_module_ids.append(selected_conceptual_module)
        else:
            required_module_ids.append(selected_data_driven_module)

        for module_id in required_module_ids:
            module = self.get_module(str(module_id)) if module_id else None
            if module is None:
                return "llm_guided"
            if str(module.status or "").strip().lower() == "abstract":
                return "llm_guided"
            if module.implementation_mode not in {"renderer", "builtin_reference"}:
                return "llm_guided"
            required_asset = "spec.yaml" if module.module_type == "physics" else "branch.py"
            if not self._module_has_asset(module.module_id, required_asset):
                return "llm_guided"
        return "library_assembled"

    def _determine_generation_mode(
        self,
        assembly_capability: str,
        selected_modules: List[str],
        missing_module_ids: List[str],
    ) -> str:
        if assembly_capability == "nh_builtin":
            return "nh_builtin"
        if assembly_capability == "library_assembled":
            return "module_library_assembled"
        if self._supports_branch_completion(selected_modules, missing_module_ids):
            return "llm_branch_completion"
        return "full_llm_generation"

    def _supports_branch_completion(
        self,
        selected_modules: List[str],
        missing_module_ids: List[str],
    ) -> bool:
        if not missing_module_ids:
            return False

        selected_specs = [self.get_module(module_id) for module_id in selected_modules]
        coupling_specs = [module for module in selected_specs if module and module.module_type == "coupling_template"]
        if len(coupling_specs) != 1:
            return False

        coupling_spec = coupling_specs[0]
        if coupling_spec.implementation_mode != "renderer":
            return False
        if not self._module_has_asset(coupling_spec.module_id, "renderer.py"):
            return False

        for module_id in missing_module_ids:
            module = self.get_module(module_id)
            if module is None:
                return False
            if module.module_type == "coupling_template":
                return False
            if module.module_type not in {"data_driven", "conceptual", "physics"}:
                return False

        return True

    def _collect_missing_module_ids(self, module_ids: List[str]) -> List[str]:
        missing: List[str] = []
        for module_id in module_ids:
            module = self.get_module(module_id)
            if module is None:
                continue
            if module.implementation_mode == "llm_guided" and module.module_id not in missing:
                missing.append(module.module_id)
        return missing

    def _default_selection_rationale(
        self,
        coupling_strategy: str,
        assembly_capability: str,
    ) -> str:
        if assembly_capability == "nh_builtin":
            if coupling_strategy in NH_BUILTIN_HYBRID_COUPLING_STRATEGIES:
                return "Selected an explicitly requested NH built-in hybrid path."
            return "Selected an NH built-in/reference data-driven module directly."
        if assembly_capability == "library_assembled":
            return f"Selected reusable modules for `{coupling_strategy}` from the module library."
        return (
            f"Selected reusable module references for `{coupling_strategy}`, "
            "but at least one required branch still needs LLM generation."
        )

    def _materialize_workspace_candidate_library(self) -> None:
        candidate_root = self._settings.module_library_candidates_path
        candidate_root.mkdir(parents=True, exist_ok=True)
        self._write_text_if_changed(
            candidate_root / "README.md",
            (
                "# module_library_candidates\n\n"
                "This directory stores candidate module assets extracted from successful runs.\n"
                "Candidate assets must be manually promoted before they become part of the formal module library.\n"
            ),
        )

    def _category_dir_name(self, module_type: str) -> str:
        normalized = str(module_type or "").strip().lower()
        mapping = {
            "data_driven": "data_driven",
            "conceptual": "conceptual",
            "physics": "physics",
            "coupling_template": "coupling_templates",
        }
        return mapping.get(normalized, normalized or "misc")

    def _module_has_asset(self, module_id: str, filename: str) -> bool:
        module = self.get_module(module_id)
        if module is None:
            return False
        return self._asset_file_path(module, filename) is not None

    def _compact_module_payload(self, module: ModuleSpec) -> Dict[str, Any]:
        seed_dir = self._seed_asset_dir(module)
        asset_path = str(seed_dir) if seed_dir.exists() else ""
        return {
            "module_id": module.module_id,
            "module_type": module.module_type,
            "implementation_mode": module.implementation_mode,
            "entrypoint": module.entrypoint,
            "compatible_with": dict(module.compatible_with),
            "data_requirements": dict(module.data_requirements),
            "output_contract": dict(module.output_contract),
            "config_requirements": dict(module.config_requirements),
            "status": module.status,
            "new_experiment_status": module.new_experiment_status,
            "mechanism_family": module.mechanism_family,
            "module_level": module.module_level,
            "process_role": list(module.process_role),
            "parameterization": module.parameterization,
            "differentiable": module.differentiable,
            "implementation_lineage": dict(module.implementation_lineage),
            "fidelity_scope": module.fidelity_scope,
            "canonical_coupling": dict(module.canonical_coupling),
            "direct_endpoints": list(module.direct_endpoints),
            "aliases": sorted(
                alias
                for alias, target in self._module_aliases.items()
                if self._canonical_module_id(target) == module.module_id
            ),
            "asset_path": asset_path,
            "asset_files": self._asset_file_map(module),
            "category_dir": self._category_dir_name(module.module_type),
        }

    def _seed_asset_dir(self, module: ModuleSpec) -> Path:
        return self._asset_seed_root / self._category_dir_name(module.module_type) / module.module_id

    def _asset_file_path(self, module: ModuleSpec, filename: str) -> Optional[Path]:
        seed_dir = self._seed_asset_dir(module)
        path = seed_dir / filename
        return path if path.exists() else None

    def _asset_file_map(self, module: ModuleSpec) -> Dict[str, str]:
        asset_files: Dict[str, str] = {}
        for filename in ["branch.py", "renderer.py", "spec.yaml"]:
            path = self._asset_file_path(module, filename)
            if path is not None:
                asset_files[filename] = str(path)
        return asset_files

    def _write_text_if_changed(self, path: Path, content: str) -> None:
        existing = path.read_text(encoding="utf-8") if path.exists() else None
        if existing == content:
            return
        path.write_text(content, encoding="utf-8")

    def _write_yaml_if_changed(self, path: Path, payload: Dict[str, Any]) -> None:
        stream = StringIO()
        yaml = YAML()
        yaml.default_flow_style = False
        yaml.sort_base_mapping_type_on_output = False
        yaml.dump(payload, stream)
        content = stream.getvalue()
        existing = path.read_text(encoding="utf-8") if path.exists() else None
        if existing == content:
            return
        path.write_text(content, encoding="utf-8")


_registry: Optional[ModuleRegistry] = None


def get_module_registry() -> ModuleRegistry:
    global _registry
    if _registry is None:
        _registry = ModuleRegistry()
    return _registry


def refresh_module_registry() -> ModuleRegistry:
    global _registry
    _registry = ModuleRegistry()
    return _registry
