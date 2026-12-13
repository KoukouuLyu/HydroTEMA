"""Expand evaluated native HAS graphs through the existing registered editors."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.domain.mechanism_graph import HydroGraph
from hydroautoscientist.experimentation.mechanism_graph.action_mapping import (
    FunctionalActionGraphEnumerator, TEMPLATE_TO_COUPLING,
)
from hydroautoscientist.experimentation.mechanism_graph.gates import build_strict_graph_validator
from hydroautoscientist.experimentation.mechanism_graph.forcing_processes import (
    SNOW_MODULE, prepend_snow_liquid_input, remove_snow_liquid_input,
)
from hydroautoscientist.experimentation.mechanism_graph.mutations import (
    GraphMutationEnumerator, RegisteredGraphMutation, graph_from_canonical,
)
from hydroautoscientist.experimentation.mechanism_graph.search_space import (
    make_native_graph_candidate, validate_graph_identity,
)
from hydroautoscientist.experimentation.module_library import ModuleRegistry


GRAPH_EXPANSION_VERSION = "native_registered_edits_v2"


def _graph_descriptor(graph: HydroGraph, modules: ModuleRegistry) -> dict[str, Any]:
    def label(module_id: str, field: str) -> str:
        spec = modules.get_module(module_id)
        return next(iter(spec.compatible_with.get(field) or []), module_id) if spec else module_id

    neural = next(node for node in graph.nodes if node.role == "data_driven")
    processes = [node for node in graph.nodes if node.node_type in {"process", "conceptual"}]
    constraints = [node for node in graph.nodes if node.node_type == "constraint"]
    conceptual_id = (graph.process_chain_registrations[0].composite_module_id
                     if graph.process_chain_registrations else processes[0].module_id if processes else "")
    return {
        "architecture_family": "hybrid" if processes else "physics_guided" if constraints else "pure_data_driven",
        "data_driven_backbone": label(neural.module_id, "data_driven_model_type"),
        "conceptual_module": label(conceptual_id, "conceptual_model_type") if conceptual_id else "",
        "physics_module": constraints[0].module_id if constraints else "",
        "coupling_strategy": TEMPLATE_TO_COUPLING.get(graph.template_id, ""),
        "status": "available", "graph_template": graph.template_id,
    }


def _module_edges(graph: HydroGraph) -> set[tuple[str, str, str, str, str, str]]:
    nodes = {node.node_id: node for node in graph.nodes}
    return {(nodes[e.source_node].module_id, nodes[e.source_node].role, e.source_port,
             nodes[e.target_node].module_id, nodes[e.target_node].role, e.target_port) for e in graph.edges}


def expand_native_graph(
    *, architecture: Mapping[str, Any], module_registry: ModuleRegistry,
    dataset_summary: Mapping[str, Any], options: Mapping[str, Any],
    feedback: Mapping[str, Any] | None = None,
    parent_node_id: str | None = None,
) -> dict[str, Any]:
    """Enumerate all configured legal edits; feedback is advice, not a hard gate.

    The same graph and operator configuration produce the same candidate set
    for ordinary and experience-guided selection. Every candidate carries the
    exact parent hash and module/connection changes for later decision analysis.
    """
    limits = options.get("comparison_graph_limits") or {}
    depth = int(architecture.get("comparison_edit_depth", 0))
    if limits.get("edit_depth") is not None and depth >= limits["edit_depth"]:
        return {"expansion_version": GRAPH_EXPANSION_VERSION, "parent_graph_hash": architecture["canonical_graph_hash"],
                "candidates": [], "exclusions": [], "training_run": 0}
    parent = validate_graph_identity(architecture)
    parent_dsl = graph_from_canonical(parent)
    settings = get_settings()
    validator = build_strict_graph_validator(
        module_registry=module_registry,
        manifest_path=settings.resolve_project_path(options.get("mechanism_manifest") or "workspace/analysis/mechanism_library/m3/stage_a_candidate_manifest.yaml"),
        contracts_path=settings.resolve_project_path(options.get("mechanism_contracts") or "workspace/analysis/mechanism_library/m3/mechanism_contracts.yaml"),
    )
    enumerator = FunctionalActionGraphEnumerator(
        module_registry=module_registry, validator=validator, composed_process_edits=True,
    )
    families = list(options.get("action_families") or enumerator.actions.list_action_families())
    unknown = set(families) - set(enumerator.actions.list_action_families())
    if unknown:
        raise ValueError(f"Unregistered graph edit families: {sorted(unknown)}")
    # Graph head dimensions use a stable reference width; actual widths belong
    # to each candidate's ordinary NH configuration and runtime preflight.
    capabilities = {**dict(dataset_summary), "hidden_size": 64}
    graph_sets = enumerator.enumerate_decision_set(parent, families, capabilities)
    candidates = [candidate for graph_set in graph_sets for candidate in graph_set.candidates]
    exclusions = [item.model_dump(mode="json") for graph_set in graph_sets for item in graph_set.exclusions]

    def replace_backbone(graph: HydroGraph, context: Mapping[str, Any]):
        current = next(node for node in graph.nodes if node.role == "data_driven")
        for module in module_registry.list_modules():
            if module.module_type != "data_driven" or module.module_id == current.module_id:
                continue
            labels = module.compatible_with.get("data_driven_model_type") or []
            if options.get("backbones") and not set(labels).intersection(options["backbones"]):
                continue
            asset = module_registry.get_module_asset_path(module.module_id)
            if asset is None or not (asset / "branch.py").is_file():
                continue
            if module_registry.module_data_support_issue(
                module, dynamic_inputs=context.get("dynamic_inputs") or [],
                static_attributes=context.get("static_attributes") or [],
                static_feature_capabilities=context.get("static_feature_capabilities"),
            ):
                continue
            child = graph.model_copy(deep=True)
            node = next(node for node in child.nodes if node.node_id == current.node_id)
            node.module_id = module.module_id
            node.source_hash = None
            yield child

    if options.get("replace_backbone", True):
        mutations = GraphMutationEnumerator([
            RegisteredGraphMutation("replace_registered_neural_branch_v1", "replace_neural_backbone", replace_backbone)
        ], validator=validator)
        candidates.extend(mutations.enumerate(parent, "replace_neural_backbone", capabilities))

    if "represent_snow_accumulation_melt" in families:
        def prepend_snow(graph: HydroGraph, context: Mapping[str, Any]):
            module = module_registry.get_module(SNOW_MODULE)
            if module is None or module_registry.module_data_support_issue(
                module, dynamic_inputs=context.get("dynamic_inputs") or [],
                static_attributes=context.get("static_attributes") or [],
            ):
                return
            try:
                yield prepend_snow_liquid_input(graph)
            except ValueError:
                return

        mutations = GraphMutationEnumerator([
            RegisteredGraphMutation("prepend_snow_liquid_precipitation_v1", "represent_snow_accumulation_melt", prepend_snow)
        ], validator=validator)
        candidates.extend(mutations.enumerate(parent, "represent_snow_accumulation_melt", capabilities))

    if any(node.role == "snow_process" for node in parent_dsl.nodes):
        def remove_snow(graph: HydroGraph, context: Mapping[str, Any]):
            try:
                yield remove_snow_liquid_input(graph)
            except ValueError:
                return

        mutations = GraphMutationEnumerator([
            RegisteredGraphMutation("remove_snow_liquid_precipitation_v1", "remove_mechanism_component", remove_snow)
        ], validator=validator)
        candidates.extend(mutations.enumerate(parent, "remove_mechanism_component", capabilities))

    feedback = dict(feedback or {})
    targets = list((feedback.get("defect_context") or {}).get("functional_targets") or [])
    parent_modules = {node.module_id for node in parent.nodes if node.node_type in {"process", "conceptual", "constraint", "data_driven"}}
    parent_edges = _module_edges(parent_dsl)
    unique: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        child = graph_from_canonical(candidate.graph)
        child_modules = {node.module_id for node in child.nodes if node.node_type in {"process", "conceptual", "constraint", "data_driven"}}
        derivation = {
            "expansion_version": GRAPH_EXPANSION_VERSION,
            "parent_graph_hash": parent.canonical_graph_hash, "parent_node_id": parent_node_id,
            "action_family": candidate.action_family, "mutation_id": candidate.mutation_id,
            "added_modules": sorted(child_modules - parent_modules),
            "removed_modules": sorted(parent_modules - child_modules),
            "added_connections": sorted(_module_edges(child) - parent_edges),
            "removed_connections": sorted(parent_edges - _module_edges(child)),
            "feedback_experiment_id": feedback.get("experiment_id"),
            "feedback_targets": targets,
            "feedback_relevance": candidate.action_family in targets if targets else None,
            "feedback_role": "advisory_not_causal_or_admission_evidence",
            "parent_metrics": deepcopy(feedback.get("metrics") or {}),
            "parent_failure_attribution": deepcopy(feedback.get("failure_attribution") or {}),
            "parent_evidence_path": feedback.get("evidence_path"),
            "parent_evaluator_output_path": feedback.get("evaluator_output_path"),
            "parent_training_state": deepcopy(feedback.get("training_state")),
        }
        try:
            row = make_native_graph_candidate(child, descriptor=_graph_descriptor(child, module_registry),
                                               derivation=derivation)
        except ValueError as exc:
            exclusions.append({"action_family": candidate.action_family, "mutation_id": candidate.mutation_id,
                               "reason_code": "native_runtime_binding_invalid", "message": str(exc)})
            continue
        row["architecture"]["comparison_edit_depth"] = depth + 1
        from hydroautoscientist.experimentation.comparison_limits import graph_within_limits
        if not graph_within_limits(row["architecture"], limits):
            exclusions.append({"reason_code": "comparison_graph_size_limit", "graph_hash": row["canonical_graph_hash"]})
            continue
        if row["canonical_graph_hash"] == parent.canonical_graph_hash:
            continue
        if row["canonical_graph_hash"] in unique:
            unique[row["canonical_graph_hash"]]["graph_derivations"].append(derivation)
        else:
            unique[row["canonical_graph_hash"]] = row
    return {
        "expansion_version": GRAPH_EXPANSION_VERSION, "parent_graph_hash": parent.canonical_graph_hash,
        "parent_node_id": parent_node_id, "feedback_experiment_id": feedback.get("experiment_id"),
        "action_families": families, "candidates": list(unique.values()), "exclusions": exclusions,
        "candidate_set_depends_on_feedback": False, "training_run": 0,
    }


def merge_graph_expansion(search_space: dict[str, Any], expansion: Mapping[str, Any]) -> int:
    """Keep one executable graph while retaining distinct paths to that graph."""
    existing = {row["canonical_graph_hash"]: row for row in search_space["available_candidates"]}
    added = 0
    for row in expansion["candidates"]:
        graph_hash = row["canonical_graph_hash"]
        if graph_hash not in existing:
            existing[graph_hash] = deepcopy(row)
            added += 1
        else:
            derivations = existing[graph_hash].setdefault("graph_derivations", [])
            for derivation in row.get("graph_derivations") or []:
                if derivation not in derivations:
                    derivations.append(deepcopy(derivation))
    search_space["available_candidates"] = list(existing.values())
    return added
