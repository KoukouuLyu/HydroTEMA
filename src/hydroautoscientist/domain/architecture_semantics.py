"""Central architecture and coupling semantics used across agents."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

try:
    from ruamel.yaml import YAML
except Exception:  # pragma: no cover - import failure should not break core normalization.
    YAML = None


ARCHITECTURE_FAMILIES = ["pure_data_driven", "pure_conceptual", "hybrid", "physics_guided"]

DATA_DRIVEN_BACKBONES = ["lstm", "gru", "transformer", "mamba", "tcn", "informer", "itransformer"]
DATA_DRIVEN_BACKBONE_ALIASES = {
    "cudalstm": "lstm",
    "customlstm": "lstm",
    "non_cudnn_lstm": "lstm",
    "pytorch_lstm": "lstm",
    "standard_lstm": "lstm",
    "vanilla_lstm": "lstm",
    # tcn 模块在 module_library.yaml 注册了 tcn / temporal_convolutional_network 两个 backbone 别名，
    # 若不折叠为同一 canonical，枚举器会对同一 dd.tcn.reference 产出 hybrid:tcn:* 与
    # hybrid:temporal_convolutional_network:* 两套候选，凭空翻倍 hybrid / physics_guided 候选，
    # 污染"系统遍历耦合空间"的科学主张与统计。此处统一折叠为 tcn。
    "temporal_convolutional_network": "tcn",
}
COMPONENT_ALIASES = {
    "dhbv": "differentiable_hbv",
    "diffhbv": "differentiable_hbv",
    "differentiablehbv": "differentiable_hbv",
    "dpl_hbv": "differentiable_hbv",
    "diff_hbv": "differentiable_hbv",
    "hbv_differentiable": "differentiable_hbv",
    # GR4J's former "standard" and "differentiable" assets implement the
    # same differentiable process equations. Keep the old spellings only as
    # historical aliases so new search spaces contain one GR4J action.
    "differentiable_gr4j": "gr4j",
    "gr4j_differentiable": "gr4j",
    "diffgr4j": "gr4j",
    "dgr4j": "gr4j",
    "diff_gr4j": "gr4j",
    "dxaj": "differentiable_xaj",
    "diff_xaj": "differentiable_xaj",
    "diffxaj": "differentiable_xaj",
    "dxinanjiang": "differentiable_xaj",
    "dpl_xaj": "differentiable_xaj",
    "xaj_differentiable": "differentiable_xaj",
    "xinanjiang": "xaj",
    "arid_bucket": "dryland_bucket",
    "muskingum_cunge": "differentiable_muskingum",
    "muskingum": "differentiable_muskingum",
    "snow_melt": "snow_process",
    "snow17": "snow_process",
    "temperature_index_snow": "snow_process",
    "baseflow_recession": "baseflow_separation",
    "recession_constraint": "baseflow_separation",
    "water_balance_pde_residual": "water_balance_residual",
    "storage_conservation_residual": "water_balance_residual",
    "saint_venant_momentum": "momentum_conservation",
    "kinematic_wave_momentum": "momentum_conservation",
    # Legacy dedicated physics-constraint coupling tokens are folded into the
    # single physics_constraint_loss strategy.  They are kept only for
    # historical task/memory compatibility; new candidates always use the
    # shared cpl.physics_constraint_loss template.
    "physics_constraint_baseflow_separation": "physics_constraint_loss",
    "physics_constraint_momentum_conservation": "physics_constraint_loss",
}
CONCEPTUAL_MODULES = [
    "gr4j",
    "hbv",
    "differentiable_gr4j",
    "differentiable_hbv",
    "shm",
    "xaj",
    "differentiable_xaj",
    "dryland_bucket",
    "differentiable_muskingum",
    "snow_process",
    "arid_bucket",
]

EXTERNAL_COUPLING_STRATEGIES = [
    "residual_correction",
    "parallel_fusion",
    "serial_cascade",
]
STRUCTURAL_HYBRID_COUPLING_STRATEGIES = [
    "differentiable_embedding",
]
PARAMETER_HYBRID_COUPLING_STRATEGIES = [
    "dynamic_parameterization",
]
INTERNAL_COUPLING_STRATEGIES = [
    "physics_constraint_loss",
]
HYBRID_COUPLING_STRATEGIES = (
    EXTERNAL_COUPLING_STRATEGIES
    + STRUCTURAL_HYBRID_COUPLING_STRATEGIES
    + PARAMETER_HYBRID_COUPLING_STRATEGIES
)
COUPLING_STRATEGIES = HYBRID_COUPLING_STRATEGIES + INTERNAL_COUPLING_STRATEGIES

COUPLING_LEVELS = ["prediction", "state", "structure", "parameter", "constraint"]
COUPLING_OBJECTS = [
    "prediction_residual",
    "prediction",
    "conceptual_state",
    "differentiable_conceptual_module",
    "conceptual_parameters",
    "water_balance",
    "baseflow_separation",
    "momentum_conservation",
    "peak_flow_weighted",
    "pde_residual",
]
COUPLING_CONSTRAINT_TYPES = ["conservation", "pde_residual", "consistency"]
GENERATION_MODES = ["nh_builtin", "module_library_assembled", "llm_branch_completion", "full_llm_generation"]

EVALUATION_DECISIONS = ["fine_tune", "redesign", "abort"]
EVALUATION_MODES = ["rule_fallback", "llm", "hybrid"]
FAILURE_CATEGORIES = [
    "planner_semantic_invalid",
    "model_generation_failure",
    "preflight_failure",
    "config_invalid",
    "training_failure",
    "no_training_metrics",
    "metric_underperformance",
    "tuning_stagnation",
    "duplicate_historical_path",
    "non_recoverable_failure",
]
REDESIGN_CHANGE_TYPES = [
    "architecture_family",
    "data_driven_backbone",
    "conceptual_module",
    "coupling_strategy",
    "coupling_level",
    "coupling_object",
    "generation_mode",
    "constraint_type",
]
REDESIGN_REASON_CODES = [
    "low_nse",
    "low_kge",
    "high_bias",
    "worse_than_previous_best",
    "repeated_branch_failure",
    "curve_plateau",
    "overfitting",
    "invalid_contract",
    "runtime_failure",
    "duplicate_path",
    "no_training_metrics",
]
SELECTION_STATUSES = ["candidate", "task_best", "superseded", "invalid", "skipped_duplicate"]
PATH_OUTCOMES = ["evaluated", "promising", "redirected", "aborted", "engineering_failed", "skipped_duplicate"]
TRAINING_CURVE_DIAGNOSES = ["stable", "undertrained", "overfitting", "plateau", "unavailable"]

NH_BUILTIN_HYBRID_COUPLING_STRATEGIES = {
    "nh_hybrid",
    "builtin_hybrid",
}
# The project-owned renderer consumes the common DataDrivenBranch contract.
DYNAMIC_PARAMETERIZATION_BACKBONES = {
    "lstm",
    "gru",
    "transformer",
    "mamba",
    "tcn",
    "informer",
    "itransformer",
}
DYNAMIC_PARAMETERIZATION_CONCEPTUAL_MODULES = {"shm", "gr4j", "hbv", "xaj"}
GR4J_CONCEPTUAL_MODULES = {"gr4j", "differentiable_gr4j", "gr4j_differentiable"}
XAJ_CONCEPTUAL_MODULES = {"xaj", "differentiable_xaj", "dxaj", "diff_xaj"}
PET_NATIVE_ALIASES = {
    "pet",
    "pet(mm/day)",
    "potential_evapotranspiration",
    "potential_evapotranspiration(mm/day)",
}
PRECIPITATION_ALIASES = {"prcp", "prcp(mm/day)", "precip", "precipitation", "precipitation(mm/day)"}
PET_INFERENCE_REQUIRED_FORCINGS = {"tmax(c)", "tmin(c)", "srad(w/m2)"}

COUPLING_DEFAULTS: Dict[str, Dict[str, str]] = {
    "residual_correction": {
        "level": "prediction",
        "object": "prediction_residual",
    },
    "parallel_fusion": {
        "level": "prediction",
        "object": "prediction",
    },
    "serial_cascade": {
        "level": "state",
        "object": "conceptual_state",
    },
    "differentiable_embedding": {
        "level": "structure",
        "object": "differentiable_conceptual_module",
    },
    "dynamic_parameterization": {
        "level": "parameter",
        "object": "conceptual_parameters",
    },
    "physics_constraint_loss": {
        "level": "constraint",
        "object": "water_balance",
        "constraint_type": "conservation",
    },
}

COUPLING_BRANCH_CONTRACTS: Dict[str, Dict[str, Any]] = {
    "residual_correction": {
        "architecture_family": "hybrid",
        "required": ("data_driven", "conceptual"),
        "forbidden": ("physics",),
    },
    "parallel_fusion": {
        "architecture_family": "hybrid",
        "required": ("data_driven", "conceptual"),
        "forbidden": ("physics",),
    },
    "serial_cascade": {
        "architecture_family": "hybrid",
        "required": ("data_driven", "conceptual"),
        "forbidden": ("physics",),
    },
    "differentiable_embedding": {
        "architecture_family": "hybrid",
        "required": ("data_driven", "conceptual"),
        "forbidden": ("physics",),
    },
    "dynamic_parameterization": {
        "architecture_family": "hybrid",
        "required": ("data_driven", "conceptual"),
        "forbidden": ("physics",),
    },
    "physics_constraint_loss": {
        "architecture_family": "physics_guided",
        "required": ("data_driven", "physics"),
        "forbidden": ("conceptual",),
    },
}

ABSENT_COMPONENT_TOKENS = {
    "",
    "none",
    "null",
    "false",
    "0",
    "no",
    "off",
    "disabled",
    "[]",
    "{}",
    "{'enabled': false}",
    '{"enabled": false}',
}

DEFAULT_MODULE_ID_COMPONENT_ALIASES = {
    "dd.cudalstm.reference": "lstm",
    "dd.gru.reference": "gru",
    "dd.transformer.reference": "transformer",
    "dd.mamba.reference": "mamba",
    "dd.tcn.reference": "tcn",
    "cm.gr4j.reference": "gr4j",
    "cm.hbv.reference": "hbv",
    "cm.differentiable_gr4j.reference": "gr4j",
    "cm.differentiable_hbv.reference": "differentiable_hbv",
    "cm.dryland_bucket.reference": "dryland_bucket",
    "cm.shm.reference": "shm",
    "cpl.residual_correction": "residual_correction",
    "cpl.parallel_fusion": "parallel_fusion",
    "cpl.serial_cascade": "serial_cascade",
    "cpl.differentiable_embedding": "differentiable_embedding",
    "cpl.dynamic_parameterization": "dynamic_parameterization",
    "cpl.physics_constraint_loss": "physics_constraint_loss",
    "cpl.physics_constraint_pde_residual": "physics_constraint_loss",
    "phy.water_balance.constraint": "water_balance",
    "phy.water_balance_residual.storage_conservation": "water_balance_residual",
    "dd.informer.reference": "informer",
    "dd.itransformer.reference": "itransformer",
    "cm.xaj.reference": "xaj",
    "cm.differentiable_xaj.reference": "differentiable_xaj",
    "phy.baseflow_separation.constraint": "baseflow_separation",
    "phy.momentum_conservation.constraint": "momentum_conservation",
    "phy.peak_flow_weighted.constraint": "peak_flow_weighted",
}
# Backward-compatible name for older callers/tests. Runtime normalization uses
# get_module_id_component_aliases(), which derives aliases from module metadata.
MODULE_ID_COMPONENT_ALIASES = DEFAULT_MODULE_ID_COMPONENT_ALIASES


def _project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "config" / "module_library.yaml").exists():
            return parent
    return Path(__file__).resolve().parents[2]


def _first_compatible_value(item: Dict[str, Any], keys: Iterable[str]) -> str:
    compatible = item.get("compatible_with") or {}
    if not isinstance(compatible, dict):
        return ""
    for key in keys:
        values = compatible.get(key) or []
        if values:
            return normalize_token(values[0])
    return ""


def _alias_from_module_item(item: Dict[str, Any]) -> str:
    module_type = normalize_token(item.get("module_type"))
    if module_type == "data_driven":
        return _first_compatible_value(item, ["data_driven_model_type"])
    if module_type == "conceptual":
        return _first_compatible_value(item, ["conceptual_model_type"])
    if module_type == "coupling_template":
        return _first_compatible_value(item, ["coupling_strategy"])
    if module_type == "physics":
        return _first_compatible_value(item, ["physics_module_type"])
    return ""


def _load_module_catalog_aliases() -> Dict[str, str]:
    if YAML is None:
        return {}
    catalog_path = _project_root() / "config" / "module_library.yaml"
    if not catalog_path.exists():
        return {}
    try:
        raw = YAML(typ="safe").load(catalog_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}
    aliases: Dict[str, str] = {}
    for item in raw.get("modules", []) or []:
        if not isinstance(item, dict):
            continue
        module_id = normalize_token(item.get("module_id"))
        alias = _alias_from_module_item(item)
        if module_id and alias:
            aliases[module_id] = alias
    return aliases


@lru_cache(maxsize=1)
def get_module_id_component_aliases() -> Dict[str, str]:
    """Return module-id aliases, preferring module catalog metadata."""
    aliases = dict(DEFAULT_MODULE_ID_COMPONENT_ALIASES)
    aliases.update(_load_module_catalog_aliases())
    return aliases


def normalize_token(value: Any) -> str:
    """Normalize free-form architecture tokens without treating aliases here."""
    return str(value or "").strip().lower().replace("-", "_")


def canonical_component_token(value: Any) -> str:
    """Normalize planner component values and collapse known module ids to semantic names."""
    normalized = normalize_token(value)
    aliases = get_module_id_component_aliases()
    if normalized in aliases:
        alias = aliases[normalized]
        return COMPONENT_ALIASES.get(alias, DATA_DRIVEN_BACKBONE_ALIASES.get(alias, alias))
    if normalized.startswith(("dd.", "cm.", "cpl.", "phy.")):
        parts = normalized.split(".")
        if len(parts) >= 2 and parts[1]:
            part = parts[1]
            return COMPONENT_ALIASES.get(part, DATA_DRIVEN_BACKBONE_ALIASES.get(part, part))
    return COMPONENT_ALIASES.get(normalized, DATA_DRIVEN_BACKBONE_ALIASES.get(normalized, normalized))


def _is_absent_scalar(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return not value
    return str(value).strip().lower().replace("-", "_") in ABSENT_COMPONENT_TOKENS


def _dict_explicitly_disabled(value: Dict[str, Any]) -> bool:
    return "enabled" in value and _is_absent_scalar(value.get("enabled"))


def component_identity(value: Any, *type_keys: str) -> str:
    """Return a canonical component identity, treating disabled/no-op payloads as absent."""
    if _is_absent_scalar(value):
        return ""

    if isinstance(value, dict):
        if _dict_explicitly_disabled(value):
            return ""
        candidate_keys = []
        for key in list(type_keys) + [
            "model_type",
            "module_type",
            "strategy",
            "constraint_type",
            "id",
            "model_id",
            "module_id",
            "type",
            "name",
        ]:
            if key not in candidate_keys:
                candidate_keys.append(key)
        for key in candidate_keys:
            if key not in value:
                continue
            candidate = component_identity(value.get(key), *type_keys)
            if candidate:
                return candidate
        return ""

    if isinstance(value, (list, tuple, set)):
        for item in value:
            candidate = component_identity(item, *type_keys)
            if candidate:
                return candidate
        return ""

    return canonical_component_token(value)


def physics_formula_token(
    physics_module: Any,
    coupling_object: Any = None,
    coupling_constraint_type: Any = None,
) -> str:
    """Return a canonical physical-formula identity for architecture signatures."""
    physics = component_identity(
        physics_module,
        "module_type",
        "model_type",
        "physics_module",
        "physics_module_type",
    )
    obj = component_identity(coupling_object, "object", "coupling_object")
    constraint = component_identity(
        coupling_constraint_type,
        "constraint_type",
        "coupling_constraint_type",
    )
    generic_physics = {
        "",
        "none",
        "physics_constraint",
        "physics_constraint_loss",
        "constraint",
        "constraint_loss",
        "regularization",
        "pde_residual",
    }
    formula = obj if physics in generic_physics and obj else physics
    if not formula:
        formula = obj
    if not formula:
        return ""
    if constraint and constraint not in formula:
        formula = f"{formula}_{constraint}"
    return formula


def component_enabled(value: Any) -> bool:
    """Return whether a component field contains a usable branch identity."""
    return bool(component_identity(value))


def resolve_gr4j_pet_input_source(dynamic_inputs: Iterable[Any]) -> Optional[str]:
    """Return how a GR4J branch can obtain PET from available dynamic inputs."""
    normalized = {str(value or "").strip().lower() for value in dynamic_inputs or []}
    if not normalized.intersection(PRECIPITATION_ALIASES):
        return None
    if normalized.intersection(PET_NATIVE_ALIASES):
        return "native_input"
    if PET_INFERENCE_REQUIRED_FORCINGS.issubset(normalized):
        return "inferred_input"
    return None


def gr4j_input_support_issue(conceptual_type: Any, dynamic_inputs: Iterable[Any]) -> Optional[str]:
    """Return a validation issue when selected GR4J modules lack PET support."""
    conceptual = normalize_token(conceptual_type)
    if conceptual not in GR4J_CONCEPTUAL_MODULES:
        return None
    if resolve_gr4j_pet_input_source(dynamic_inputs):
        return None
    return (
        "GR4J requires precipitation plus PET support: provide a native PET dynamic input "
        "or enough forcings to infer PET (tmax(C), tmin(C), srad(W/m2))"
    )


def resolve_xaj_pet_input_source(dynamic_inputs: Iterable[Any]) -> Optional[str]:
    """Return how an XAJ branch can obtain PET from available dynamic inputs."""
    normalized = {str(value or "").strip().lower() for value in dynamic_inputs or []}
    if not normalized.intersection(PRECIPITATION_ALIASES):
        return None
    if normalized.intersection(PET_NATIVE_ALIASES):
        return "native_input"
    if PET_INFERENCE_REQUIRED_FORCINGS.issubset(normalized):
        return "inferred_input"
    return None


def xaj_input_support_issue(conceptual_type: Any, dynamic_inputs: Iterable[Any]) -> Optional[str]:
    """Return a validation issue when selected XAJ modules lack PET support."""
    conceptual = normalize_token(conceptual_type)
    if conceptual not in XAJ_CONCEPTUAL_MODULES:
        return None
    if resolve_xaj_pet_input_source(dynamic_inputs):
        return None
    return (
        "XAJ requires precipitation plus PET support: provide a native PET dynamic input "
        "or enough forcings to infer PET (tmax(C), tmin(C), srad(W/m2))"
    )


def normalize_coupling_config(
    coupling: Optional[Dict[str, Any]],
    architecture_type: str,
) -> Optional[Dict[str, Any]]:
    """Normalize coupling fields and fill strategy-specific semantic defaults."""
    if not coupling:
        return None

    normalized = dict(coupling)
    strategy = canonical_component_token(normalized.get("strategy"))
    if strategy:
        normalized["strategy"] = strategy

    defaults = COUPLING_DEFAULTS.get(strategy)
    if defaults:
        for key, value in defaults.items():
            normalized.setdefault(key, value)

    if strategy == "physics_constraint_loss":
        if (
            canonical_component_token(normalized.get("object")) == "pde_residual"
            or canonical_component_token(normalized.get("constraint_type")) == "pde_residual"
        ):
            normalized["object"] = "pde_residual"
            normalized["constraint_type"] = "pde_residual"
        else:
            normalized.setdefault("object", "water_balance")
            normalized.setdefault("constraint_type", "conservation")
    elif not defaults:
        arch = normalize_token(architecture_type)
        if arch == "physics_guided":
            normalized.setdefault("level", "constraint")
        elif arch == "hybrid":
            normalized.setdefault("level", "prediction")

    # level/object are DERIVED from coupling_strategy via COUPLING_DEFAULTS. A
    # stale explicit value that conflicts with the chosen strategy is an
    # inconsistency (e.g. switching strategy from dynamic_parameterization to
    # serial_cascade while carrying level=parameter/object=conceptual_parameters),
    # not a scientific choice — realign it so the coupling tuple is always
    # self-consistent after normalization. physics_constraint_loss objects
    # (water_balance / pde_residual / baseflow_separation / momentum_conservation)
    # are permitted variants handled by the special case above, so they are left
    # untouched here.
    if defaults and strategy != "physics_constraint_loss":
        if "level" in normalized and defaults.get("level"):
            normalized["level"] = defaults["level"]
        if "object" in normalized and defaults.get("object"):
            normalized["object"] = defaults["object"]

    if "level" in normalized:
        level = canonical_component_token(normalized["level"])
        fallback = defaults.get("level") if defaults else "prediction"
        normalized["level"] = level if level in COUPLING_LEVELS else fallback

    if "object" in normalized:
        obj = canonical_component_token(normalized["object"])
        if obj:
            normalized["object"] = obj

    if "constraint_type" in normalized:
        constraint_type = canonical_component_token(normalized["constraint_type"])
        if constraint_type:
            normalized["constraint_type"] = constraint_type

    return normalized


def validate_coupling_constraints(
    *,
    architecture_type: str,
    strategy: str,
    data_driven_type: Optional[str] = None,
    conceptual_type: Optional[str] = None,
    physics_type: Optional[str] = None,
    level: Optional[str] = None,
    obj: Optional[str] = None,
) -> list[str]:
    """Return strategy-specific semantic issues not captured by architecture family checks."""
    issues: list[str] = []
    normalized_strategy = component_identity(strategy, "strategy")
    normalized_architecture = normalize_token(architecture_type)
    normalized_data = component_identity(data_driven_type, "model_type")
    normalized_conceptual = component_identity(conceptual_type, "model_type")
    normalized_physics = component_identity(physics_type, "module_type", "model_type")
    normalized_level = component_identity(level, "level")
    normalized_object = component_identity(obj, "object")

    if normalized_architecture in {"pure_data_driven", "pure_conceptual"} and normalized_strategy:
        issues.append(f"{normalized_architecture} architecture must not define a coupling strategy")

    contract = COUPLING_BRANCH_CONTRACTS.get(normalized_strategy)
    if contract:
        expected_architecture = str(contract.get("architecture_family") or "")
        if normalized_architecture and normalized_architecture != expected_architecture:
            issues.append(f"{normalized_strategy} is only valid for {expected_architecture} architectures")
        branch_values = {
            "data_driven": normalized_data,
            "conceptual": normalized_conceptual,
            "physics": normalized_physics,
        }
        for branch in contract.get("required", ()):
            if not branch_values.get(branch):
                label = {
                    "data_driven": "data-driven model",
                    "conceptual": "conceptual model",
                    "physics": "physics module",
                }[branch]
                issues.append(f"{normalized_strategy} requires an explicit {label}")
        for branch in contract.get("forbidden", ()):
            if not branch_values.get(branch):
                continue
            if branch == "physics":
                issues.append(
                    f"{normalized_strategy} is defined over data-driven and conceptual branches; do not define a physics module"
                )
            elif branch == "conceptual":
                issues.append(
                    f"{normalized_strategy} is defined over data-driven and physics branches; do not define a conceptual module"
                )
            else:
                issues.append(f"{normalized_strategy} must not define a {branch.replace('_', '-')} branch")

    defaults = COUPLING_DEFAULTS.get(normalized_strategy) or {}
    expected_level = defaults.get("level")
    expected_object = defaults.get("object")
    if expected_level and normalized_level and normalized_level != expected_level:
        issues.append(f"{normalized_strategy} requires coupling_level={expected_level}")
    if expected_object and normalized_object and normalized_object != expected_object:
        if normalized_strategy == "physics_constraint_loss":
            allowed_objects = {"water_balance", "pde_residual"}
            if normalized_physics in {
                "baseflow_separation",
                "momentum_conservation",
                "peak_flow_weighted",
            }:
                allowed_objects.add(normalized_physics)
            if normalized_object not in allowed_objects:
                allowed_text = ", ".join(sorted(allowed_objects))
                issues.append(f"{normalized_strategy} requires coupling_object in {{{allowed_text}}}")
        else:
            issues.append(f"{normalized_strategy} requires coupling_object={expected_object}")

    if normalized_strategy != "dynamic_parameterization":
        return issues

    if normalized_conceptual and normalized_conceptual not in DYNAMIC_PARAMETERIZATION_CONCEPTUAL_MODULES:
        issues.append(
            "dynamic_parameterization selected a conceptual module without the local dynamic-parameter protocol"
        )
    if normalized_data and normalized_data not in DYNAMIC_PARAMETERIZATION_BACKBONES:
        issues.append(
            "dynamic_parameterization selected a data-driven backbone without a reusable branch asset"
        )
    if normalized_level and normalized_level != "parameter":
        issues.append("dynamic_parameterization requires coupling_level=parameter")
    if normalized_object and normalized_object != "conceptual_parameters":
        issues.append("dynamic_parameterization requires coupling_object=conceptual_parameters")

    return issues


def _architecture_branch_identities(architecture: Dict[str, Any]) -> Dict[str, str]:
    body = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
    body = body or {}
    coupling = body.get("coupling") or {}
    return {
        "architecture_family": normalize_token(
            body.get("architecture_family")
            or body.get("architecture_type")
            or body.get("type")
        ),
        "data_driven_backbone": component_identity(
            body.get("data_driven_model") or body.get("data_driven_backbone"),
            "model_type",
        ),
        "conceptual_module": component_identity(
            body.get("conceptual_model") or body.get("conceptual_module"),
            "model_type",
        ),
        "physics_module": component_identity(
            body.get("physics_module") or body.get("physics_module_type"),
            "module_type",
            "model_type",
        ),
        "coupling_strategy": component_identity(
            coupling.get("strategy") or body.get("coupling_strategy"),
            "strategy",
        ),
        "coupling_level": component_identity(
            coupling.get("level") or body.get("coupling_level"),
            "level",
        ),
        "coupling_object": component_identity(
            coupling.get("object") or body.get("coupling_object"),
            "object",
        ),
        "coupling_constraint_type": component_identity(
            coupling.get("constraint_type") or body.get("coupling_constraint_type"),
            "constraint_type",
        ),
    }


def semantic_issue_to_replan_policy(issue: str, architecture: Dict[str, Any]) -> Dict[str, Any]:
    """Map a semantic validation issue to local fields Planner may change."""
    issue_text = str(issue or "").lower()
    fields_to_change: list[str] = []

    def add_fields(*fields: str) -> None:
        for field in fields:
            if field not in fields_to_change:
                fields_to_change.append(field)

    if "architecture" in issue_text and "only valid" in issue_text:
        add_fields("architecture_family", "coupling_strategy")
    if "dynamic_parameterization requires" in issue_text:
        add_fields(
            "coupling",
            "coupling_strategy",
            "coupling.level",
            "coupling_level",
            "coupling.object",
            "coupling_object",
        )
    if "shm requires" in issue_text and "dynamic_parameterization" in issue_text:
        add_fields("conceptual_model", "conceptual_module")
    if (
        "memory candidate" in issue_text
        or "memory_override_reason" in issue_text
        or "novel_applicable/neutral candidate" in issue_text
    ):
        add_fields(
            "architecture_family",
            "data_driven_model",
            "data_driven_backbone",
            "conceptual_model",
            "conceptual_module",
            "physics_module",
            "physics_module_type",
            "coupling",
            "coupling_strategy",
            "coupling.level",
            "coupling_level",
            "coupling.object",
            "coupling_object",
            "coupling.constraint_type",
            "coupling_constraint_type",
        )
    if (
        "family-level diversity" in issue_text
        or "different conceptual/physics/data-driven family" in issue_text
    ):
        add_fields(
            "architecture_family",
            "data_driven_model",
            "data_driven_backbone",
            "conceptual_model",
            "conceptual_module",
            "physics_module",
            "physics_module_type",
            "coupling",
            "coupling_strategy",
            "coupling.level",
            "coupling_level",
            "coupling.object",
            "coupling_object",
            "coupling.constraint_type",
            "coupling_constraint_type",
        )
    if "architecture_search_space" in issue_text or "available candidate" in issue_text:
        add_fields(
            "architecture_family",
            "data_driven_model",
            "data_driven_backbone",
            "conceptual_model",
            "conceptual_module",
            "physics_module",
            "physics_module_type",
            "coupling",
            "coupling_strategy",
            "coupling.constraint_type",
            "coupling_constraint_type",
        )
    if "architecture_family" in issue_text:
        add_fields("architecture_family")
    if "data-driven" in issue_text or "data_driven" in issue_text or "backbone" in issue_text:
        add_fields("data_driven_model", "data_driven_backbone")
    if "conceptual" in issue_text:
        add_fields("conceptual_model", "conceptual_module")
    if "physics module" in issue_text or "physics_module" in issue_text:
        add_fields("physics_module", "physics_module_type")
    if "coupling strategy" in issue_text or "coupling_strategy" in issue_text:
        add_fields("coupling", "coupling_strategy")
        # coupling strategy, level, and object form a logical tuple --
        # changing strategy almost always requires changing level/object.
        # Free all three so retry can self-consistently repair the design.
        add_fields("coupling.level", "coupling_level", "coupling.object", "coupling_object")
    if "coupling_level" in issue_text or "level=" in issue_text:
        add_fields("coupling.level", "coupling_level")
    if "coupling_object" in issue_text or "object=" in issue_text:
        add_fields("coupling.object", "coupling_object")
    if "constraint type" in issue_text or "constraint_type" in issue_text:
        add_fields("coupling.constraint_type", "coupling_constraint_type")
    if "is not a valid" in issue_text and ("coupling" in issue_text or "strategy" in issue_text):
        add_fields(
            "coupling", "coupling_strategy",
            "coupling.level", "coupling_level",
            "coupling.object", "coupling_object",
        )
    if not fields_to_change:
        add_fields("module selections")

    identities = _architecture_branch_identities(architecture)
    field_groups = {
        "architecture_family": {"architecture_family"},
        "data_driven_backbone": {"data_driven_model", "data_driven_backbone"},
        "conceptual_module": {"conceptual_model", "conceptual_module"},
        "physics_module": {"physics_module", "physics_module_type"},
        "coupling_strategy": {"coupling", "coupling_strategy"},
        "coupling_level": {"coupling.level", "coupling_level"},
        "coupling_object": {"coupling.object", "coupling_object"},
        "coupling_constraint_type": {"coupling.constraint_type", "coupling_constraint_type"},
    }
    change_set = set(fields_to_change)
    stable_fields = [
        f"{label}={value}"
        for label, value in identities.items()
        if value and not field_groups.get(label, {label}).intersection(change_set)
    ]
    retry_instruction = (
        "Change only these fields while fixing the semantic issue: "
        + ", ".join(fields_to_change)
        + ". Preserve stable_fields exactly unless they directly conflict with the issue."
    )
    return {
        "fields_to_change": fields_to_change,
        "stable_fields": stable_fields,
        "retry_instruction": retry_instruction,
    }
