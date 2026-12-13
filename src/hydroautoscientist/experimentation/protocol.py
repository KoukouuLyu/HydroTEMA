"""Auditable experiment protocol switches for goal-driven ablations.

The protocol is opt-in. Tasks created before this module keep their historical
behaviour unless an experiment_protocol mapping is present in constraints.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping

from hydroautoscientist.memory.source_selection import validate_selection_channels


ATTRIBUTION_MODES = {"physical", "metric_only"}
ATTRIBUTION_PACKET_MODES = {"full", "withheld"}
SEARCH_SELECTION_MODES = {"value_guided", "uniform"}
BUDGET_MODES = {"progressive", "full_run"}
HISTORICAL_MEMORY_MODES = {"disabled", "label_blind", "advisory", "enforced"}
MEMORY_SCOPES = {"combined", "task_local", "frozen_vector"}


@dataclass(frozen=True)
class ExperimentProtocol:
    schema_version: int = 1
    enabled: bool = False
    attribution_mode: str = "physical"
    attribution_packet_mode: str = "full"
    search_selection_mode: str = "value_guided"
    budget_mode: str = "progressive"
    historical_memory_mode: str = "advisory"
    experiment_group_id: str = ""
    pair_id: str = ""
    pair_arm: str = ""
    common_start_id: str = ""
    common_start_signature: str = ""
    common_start_strategy: str = ""
    history_snapshot_id: str = ""
    memory_scope: str = "combined"
    memory_snapshot_path: str = ""
    intervention_snapshot_id: str = ""
    intervention_snapshot_path: str = ""
    memory_top_k: int = 20
    memory_max_per_basin: int = 4
    memory_applicability: Dict[str, Any] = field(default_factory=dict)
    memory_source_selection: Dict[str, Any] = field(default_factory=dict)
    experiment_seed: int | None = None
    planner_temperature: float | None = None
    validation_warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["validation_warnings"] = list(self.validation_warnings)
        return payload


def experiment_protocol_from_constraints(
    constraints: Mapping[str, Any] | None,
    *,
    strict: bool = False,
) -> ExperimentProtocol:
    """Normalize a task constraint mapping into one protocol object."""

    constraints = constraints if isinstance(constraints, Mapping) else {}
    raw_protocol = constraints.get("experiment_protocol")
    enabled = isinstance(raw_protocol, Mapping)
    raw: Dict[str, Any] = dict(raw_protocol) if enabled else {}

    # Flat keys are accepted for resumed/legacy task configs and make agent
    # access robust if a serializer flattens the profile.
    for key in (
        "attribution_mode",
        "attribution_packet_mode",
        "search_selection_mode",
        "budget_mode",
        "historical_memory_mode",
        "experiment_group_id",
        "pair_id",
        "pair_arm",
        "common_start_id",
        "common_start_signature",
        "common_start_strategy",
        "history_snapshot_id",
        "memory_scope",
        "memory_snapshot_path",
        "intervention_snapshot_id",
        "intervention_snapshot_path",
        "memory_top_k",
        "memory_max_per_basin",
        "memory_applicability",
        "memory_source_selection",
        "experiment_seed",
        "planner_temperature",
    ):
        if key not in raw and constraints.get(key) not in (None, ""):
            raw[key] = constraints.get(key)

    warnings: list[str] = []
    attribution_mode = _mode(
        raw.get("attribution_mode"),
        ATTRIBUTION_MODES,
        "physical",
        "attribution_mode",
        warnings,
        strict,
    )
    attribution_packet_mode = _mode(
        raw.get("attribution_packet_mode"),
        ATTRIBUTION_PACKET_MODES,
        "full",
        "attribution_packet_mode",
        warnings,
        strict,
    )
    search_selection_mode = _mode(
        raw.get("search_selection_mode"),
        SEARCH_SELECTION_MODES,
        "value_guided",
        "search_selection_mode",
        warnings,
        strict,
    )
    budget_mode = _mode(
        raw.get("budget_mode"),
        BUDGET_MODES,
        "progressive",
        "budget_mode",
        warnings,
        strict,
    )
    historical_memory_mode = _mode(
        raw.get("historical_memory_mode") or constraints.get("historical_memory_mode"),
        HISTORICAL_MEMORY_MODES,
        "advisory",
        "historical_memory_mode",
        warnings,
        strict,
    )

    memory_scope = _mode(
        raw.get("memory_scope"),
        MEMORY_SCOPES,
        "combined",
        "memory_scope",
        warnings,
        strict,
    )
    memory_snapshot_path = _text(raw.get("memory_snapshot_path"))
    memory_applicability = raw.get("memory_applicability") or {}
    if not isinstance(memory_applicability, Mapping):
        raise ValueError("memory_applicability must be a mapping")
    if memory_applicability and memory_scope != "frozen_vector":
        raise ValueError("memory_applicability requires frozen_vector memory scope")
    intervention_snapshot_id = _text(raw.get("intervention_snapshot_id"))
    intervention_snapshot_path = _text(raw.get("intervention_snapshot_path"))
    history_snapshot_id = _text(raw.get("history_snapshot_id"))
    source_selection = raw.get("memory_source_selection", {})
    if not isinstance(source_selection, Mapping):
        raise ValueError("memory_source_selection must be a mapping")
    if source_selection:
        # Flattened/resumed source-scoped configs must retain isolation too.
        enabled = True
        validate_selection_channels(constraints, source_selection)
        if (intervention_snapshot_path or memory_applicability
                or constraints.get("intervention_snapshot_path") or constraints.get("memory_applicability")):
            raise ValueError("Source-scoped memory excludes separate intervention/applicability history")
        if source_selection["source_count"] == 0:
            if (historical_memory_mode != "disabled" or memory_scope != "task_local"
                    or memory_snapshot_path or history_snapshot_id):
                raise ValueError("Zero-source selection requires disabled, task-local memory without a snapshot")
        else:
            if memory_scope != "frozen_vector" or historical_memory_mode == "disabled":
                raise ValueError("Nonzero source selection requires enabled frozen_vector memory")
            if source_selection.get("subset_snapshot_id") != history_snapshot_id:
                raise ValueError("Source selection subset snapshot ID mismatch")
            for key in ("master_snapshot_id", "master_snapshot_sha256", "master_manifest_sha256"):
                if not source_selection.get(key):
                    raise ValueError(f"Source selection requires {key}; build the subset before binding")
    memory_top_k = _optional_int(
        raw.get("memory_top_k"), "memory_top_k", warnings, strict
    )
    memory_top_k = 20 if memory_top_k is None else memory_top_k
    memory_max_per_basin = _optional_int(
        raw.get("memory_max_per_basin"),
        "memory_max_per_basin",
        warnings,
        strict,
    )
    memory_max_per_basin = (
        4 if memory_max_per_basin is None else memory_max_per_basin
    )
    for name, value, default_value in (
        ("memory_top_k", memory_top_k, 20),
        ("memory_max_per_basin", memory_max_per_basin, 4),
    ):
        if value <= 0:
            message = f"{name} must be positive"
            if strict:
                raise ValueError(message)
            warnings.append(message)
            if name == "memory_top_k":
                memory_top_k = default_value
            else:
                memory_max_per_basin = default_value
    if memory_scope == "frozen_vector":
        missing = []
        if history_snapshot_id.lower() in {"", "auto", "unpinned", "disabled"}:
            missing.append("history_snapshot_id")
        if not memory_snapshot_path:
            missing.append("memory_snapshot_path")
        if historical_memory_mode == "disabled":
            missing.append("historical_memory_mode must enable memory")
        if missing:
            message = (
                "frozen_vector memory requires pinned snapshot metadata: "
                + ", ".join(missing)
            )
            if strict:
                raise ValueError(message)
            warnings.append(message)

    if intervention_snapshot_path:
        missing = []
        if intervention_snapshot_id.lower() in {"", "auto", "unpinned", "disabled"}:
            missing.append("intervention_snapshot_id")
        if historical_memory_mode == "disabled":
            missing.append("historical_memory_mode must enable memory")
        if missing:
            message = (
                "intervention evidence snapshot requires pinned metadata: "
                + ", ".join(missing)
            )
            if strict:
                raise ValueError(message)
            warnings.append(message)

    experiment_seed = _optional_int(raw.get("experiment_seed"), "experiment_seed", warnings, strict)
    planner_temperature = _optional_float(
        raw.get("planner_temperature"),
        "planner_temperature",
        warnings,
        strict,
    )
    if planner_temperature is not None and not 0.0 <= planner_temperature <= 2.0:
        message = "planner_temperature must be between 0 and 2"
        if strict:
            raise ValueError(message)
        warnings.append(message)
        planner_temperature = None

    return ExperimentProtocol(
        schema_version=_optional_int(raw.get("schema_version"), "schema_version", [], False) or 1,
        enabled=enabled,
        attribution_mode=attribution_mode,
        attribution_packet_mode=attribution_packet_mode,
        search_selection_mode=search_selection_mode,
        budget_mode=budget_mode,
        historical_memory_mode=historical_memory_mode,
        experiment_group_id=_text(raw.get("experiment_group_id")),
        pair_id=_text(raw.get("pair_id")),
        pair_arm=_text(raw.get("pair_arm")),
        common_start_id=_text(raw.get("common_start_id")),
        common_start_signature=_text(raw.get("common_start_signature")),
        common_start_strategy=_text(raw.get("common_start_strategy")),
        history_snapshot_id=history_snapshot_id,
        memory_scope=memory_scope,
        memory_snapshot_path=memory_snapshot_path,
        intervention_snapshot_id=intervention_snapshot_id,
        intervention_snapshot_path=intervention_snapshot_path,
        memory_top_k=memory_top_k,
        memory_max_per_basin=memory_max_per_basin,
        memory_applicability=dict(memory_applicability),
        memory_source_selection=dict(source_selection),
        experiment_seed=experiment_seed,
        planner_temperature=planner_temperature,
        validation_warnings=tuple(warnings),
    )


def protocol_constraints_payload(protocol: Mapping[str, Any]) -> Dict[str, Any]:
    """Return nested plus compatibility-flat constraints for a run profile."""

    normalized = experiment_protocol_from_constraints(
        {"experiment_protocol": dict(protocol)},
        strict=True,
    )
    nested = {
        key: value
        for key, value in normalized.to_dict().items()
        if key not in {"enabled", "validation_warnings"} and value not in (None, "", [])
    }
    payload: Dict[str, Any] = {"experiment_protocol": nested}
    for key in (
        "attribution_mode",
        "attribution_packet_mode",
        "search_selection_mode",
        "budget_mode",
        "historical_memory_mode",
        "experiment_group_id",
        "pair_id",
        "pair_arm",
        "common_start_id",
        "common_start_signature",
        "common_start_strategy",
        "history_snapshot_id",
        "memory_scope",
        "memory_snapshot_path",
        "intervention_snapshot_id",
        "intervention_snapshot_path",
        "memory_top_k",
        "memory_max_per_basin",
        "memory_applicability",
        "memory_source_selection",
        "experiment_seed",
        "planner_temperature",
    ):
        value = nested.get(key)
        if value not in (None, ""):
            payload[key] = value
    if normalized.experiment_seed is not None:
        payload["seed_override"] = str(normalized.experiment_seed)
    return payload


def _mode(
    value: Any,
    allowed: set[str],
    default: str,
    name: str,
    warnings: list[str],
    strict: bool,
) -> str:
    candidate = _text(value).lower() or default
    if candidate in allowed:
        return candidate
    message = f"{name} must be one of {sorted(allowed)}; got {candidate!r}"
    if strict:
        raise ValueError(message)
    warnings.append(message)
    return default


def _optional_int(value: Any, name: str, warnings: list[str], strict: bool) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        message = f"{name} must be an integer"
        if strict:
            raise ValueError(message)
        warnings.append(message)
        return None


def _optional_float(value: Any, name: str, warnings: list[str], strict: bool) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        message = f"{name} must be numeric"
        if strict:
            raise ValueError(message)
        warnings.append(message)
        return None


def _text(value: Any) -> str:
    return str(value or "").strip()
