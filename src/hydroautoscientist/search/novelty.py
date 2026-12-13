"""Canonical architecture-graph signatures and novelty provenance."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, Mapping

from hydroautoscientist.domain.architecture_semantics import (
    canonical_component_token,
    component_identity,
    physics_formula_token,
)


FALLBACK_SOURCES = {"search_space_fallback", "planner_fallback"}
MEMORY_SOURCES = {"memory_replay", "historical_best_seed", "historical_duplicate"}


def canonical_architecture_graph(architecture: Mapping[str, Any] | None) -> Dict[str, Any]:
    """Return a stable graph-level representation, excluding train settings."""

    source = architecture if isinstance(architecture, Mapping) else {}
    body = source.get("architecture", source)
    body = body if isinstance(body, Mapping) else {}
    coupling = body.get("coupling") if isinstance(body.get("coupling"), Mapping) else {}

    family = _token(
        body.get("architecture_family")
        or body.get("architecture_type")
        or body.get("type")
        or source.get("architecture_family")
    )
    data_driven = component_identity(
        body.get("data_driven_model")
        or body.get("data_driven_backbone")
        or source.get("data_driven_backbone"),
        "model_type",
    )
    conceptual = component_identity(
        body.get("conceptual_model")
        or body.get("conceptual_module")
        or source.get("conceptual_module"),
        "model_type",
    )
    physics = component_identity(
        body.get("physics_module")
        or body.get("physics_module_type")
        or source.get("physics_module"),
        "module_type",
        "model_type",
    )
    strategy = component_identity(
        coupling.get("strategy")
        or body.get("coupling_strategy")
        or source.get("coupling_strategy"),
        "strategy",
    )
    level = component_identity(
        coupling.get("level")
        or body.get("coupling_level")
        or source.get("coupling_level"),
        "level",
    )
    obj = component_identity(
        coupling.get("object")
        or body.get("coupling_object")
        or source.get("coupling_object"),
        "object",
    )
    constraint = component_identity(
        coupling.get("constraint_type")
        or body.get("coupling_constraint_type")
        or source.get("coupling_constraint_type"),
        "constraint_type",
    )
    formula = component_identity(body.get("physics_formula") or source.get("physics_formula"))
    if not formula:
        formula = physics_formula_token(physics, obj, constraint)

    nodes = []
    for role, component in (
        ("data_driven", data_driven),
        ("conceptual", conceptual),
        ("physics", physics),
    ):
        token = _token(component)
        if token and token not in {"none", "null", "false"}:
            nodes.append({"role": role, "component": token})
    nodes.sort(key=lambda item: (item["role"], item["component"]))

    edge = {
        "strategy": _token(strategy),
        "level": _token(level),
        "object": _token(obj),
        "constraint_type": _token(constraint),
    }
    edge = {key: value for key, value in edge.items() if value and value not in {"none", "null"}}
    edges = [edge] if edge else []

    return {
        "schema_version": 1,
        "architecture_family": family or "unknown",
        "nodes": nodes,
        "edges": edges,
        "physics_formula": _token(formula),
    }


def architecture_graph_signature(architecture: Mapping[str, Any] | None) -> str:
    graph = canonical_architecture_graph(architecture)
    encoded = json.dumps(graph, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def architecture_component_ids(architecture: Mapping[str, Any] | None) -> list[str]:
    graph = canonical_architecture_graph(architecture)
    return sorted({str(node["component"]) for node in graph["nodes"] if node.get("component")})


def classify_architecture_novelty(
    architecture: Mapping[str, Any] | None,
    *,
    source: str,
    known_search_architectures: Iterable[Mapping[str, Any]] = (),
    known_history_architectures: Iterable[Mapping[str, Any]] = (),
    known_component_ids: Iterable[str] = (),
) -> Dict[str, Any]:
    """Classify novelty without allowing fallback or memory replay to claim it."""

    normalized_source = _token(source) or "unknown"
    signature = architecture_graph_signature(architecture)
    search_signatures = {
        architecture_graph_signature(item)
        for item in known_search_architectures
        if isinstance(item, Mapping)
    }
    history_signatures = {
        architecture_graph_signature(item)
        for item in known_history_architectures
        if isinstance(item, Mapping)
    }
    component_ids = architecture_component_ids(architecture)
    known_components = {_token(item) for item in known_component_ids if _token(item)}
    new_components = [item for item in component_ids if known_components and item not in known_components]

    if normalized_source in FALLBACK_SOURCES:
        level = "N0_fallback"
        reason = "fallback architectures are never eligible for novelty claims"
        eligible = False
    elif normalized_source in MEMORY_SOURCES:
        level = "N0_memory_replay"
        reason = "historical replay is not a newly discovered graph"
        eligible = False
    elif signature in search_signatures:
        level = "N0_search_space"
        reason = "graph already exists in the initial architecture search space"
        eligible = False
    elif signature in history_signatures:
        level = "N0_historical"
        reason = "graph already exists in historical memory"
        eligible = False
    elif new_components:
        level = "N2_novel_component"
        reason = "native Planner graph includes component ids absent from the registered baseline"
        eligible = normalized_source == "planner_native"
    else:
        level = "N1_novel_graph"
        reason = "native Planner produced a graph signature absent from search space and history"
        eligible = normalized_source == "planner_native"

    return {
        "schema_version": 1,
        "source": normalized_source,
        "graph_signature": signature,
        "canonical_graph": canonical_architecture_graph(architecture),
        "novelty_level": level,
        "novelty_claim_eligible": eligible,
        "reason": reason,
        "component_ids": component_ids,
        "new_component_ids": new_components,
        "known_search_graph_count": len(search_signatures),
        "known_history_graph_count": len(history_signatures),
        "requires_scientific_review": eligible,
    }


def _token(value: Any) -> str:
    return canonical_component_token(value)
