"""Native HAS graph candidates, built from registered modules and process chains.

The catalog is a starting frontier, not a claim that every legal graph has been
enumerated. Runtime preflight and architecture-specific training happen later.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.domain.mechanism_graph import CanonicalGraphIR, HydroGraph, architecture_graph_hash
from hydroautoscientist.experimentation.mechanism_graph.canonical import canonicalize_graph
from hydroautoscientist.experimentation.mechanism_graph.compiler import HydroGraphCompiler
from hydroautoscientist.experimentation.mechanism_graph.forcing_processes import SNOW_MODULE, prepend_snow_liquid_input
from hydroautoscientist.experimentation.mechanism_graph.gates import build_strict_graph_validator
from hydroautoscientist.experimentation.mechanism_graph.legacy import LegacyArchitectureToHydroGraph
from hydroautoscientist.experimentation.mechanism_graph.mutations import graph_from_canonical
from hydroautoscientist.experimentation.mechanism_graph.process_chains import ProcessChainGraphBuilder
from hydroautoscientist.experimentation.mechanism_graph.validator import GraphValidator
from hydroautoscientist.experimentation.module_library import ModuleRegistry


def graph_search_enabled(constraints: Mapping[str, Any] | None) -> bool:
    options = (constraints or {}).get("graph_search")
    return isinstance(options, dict) and options.get("enabled") is True


def candidate_architecture(candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Legacy labels are display context; the full graph is authoritative."""
    if candidate.get("canonical_graph_hash") and candidate.get("architecture"):
        architecture = deepcopy(candidate["architecture"])
        derivations = candidate.get("graph_derivations") or []
        if derivations:
            # An edited graph may already exist as a seed. Preserve the same
            # deterministic comparison parent when selecting that merged row.
            architecture["hydrograph_execution"]["graph_derivation"] = {
                **deepcopy(derivations[0]),
                "comparison_parent_selection": "first_registered_derivation",
            }
        return architecture
    family = candidate["architecture_family"]
    result: dict[str, Any] = {
        "architecture_type": family,
        "conceptual_model": {"enabled": False},
        "physics_module": {"enabled": False},
        "requires_custom_model": family == "physics_guided",
        "coupling": None,
    }
    for field, slot, kind in (
        ("data_driven_backbone", "data_driven_model", "model_type"),
        ("conceptual_module", "conceptual_model", "model_type"),
        ("physics_module", "physics_module", "module_type"),
    ):
        value = candidate.get(field)
        if value and value not in {"none", "null"}:
            result[slot] = {"enabled": True, kind: value}
    if candidate.get("coupling_strategy") not in (None, "", "none"):
        result["coupling"] = {
            key: candidate[source]
            for key, source in (
                ("strategy", "coupling_strategy"), ("level", "coupling_level"),
                ("object", "coupling_object"), ("constraint_type", "coupling_constraint_type"),
            )
            if candidate.get(source) not in (None, "", "none")
        }
    return result


def validate_graph_identity(architecture: Mapping[str, Any]) -> CanonicalGraphIR:
    """Recompute the graph hash; declared identity alone is insufficient."""
    architecture_graph_hash(architecture)
    body = architecture.get("architecture", architecture)
    execution = body.get("hydrograph_execution") or {}
    canonical = CanonicalGraphIR.model_validate(
        body.get("canonical_graph_ir") or execution.get("canonical_graph_ir") or {}
    )
    rebuilt = canonicalize_graph(graph_from_canonical(canonical))
    if rebuilt.canonical_graph_hash != canonical.canonical_graph_hash:
        raise ValueError("Graph content does not match its canonical hash")
    if body.get("canonical_graph_hash") != canonical.canonical_graph_hash:
        raise ValueError("Architecture and graph hash differ")
    GraphValidator().require_valid(graph_from_canonical(canonical))
    return canonical


def make_native_graph_candidate(
    graph: HydroGraph, *, descriptor: Mapping[str, Any],
    module_plan: Mapping[str, Any] | None = None,
    derivation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Use one package contract for seed graphs and subsequent graph edits."""
    graph = graph.model_copy(deep=True)
    for node in graph.nodes:
        if node.module_id == "runtime.nh_prediction_head":
            node.config.setdefault("runtime_neural_width_offset", int(node.config["n_in"]) - 64)
    GraphValidator().require_valid(graph)
    canonical = canonicalize_graph(graph)
    plan = HydroGraphCompiler().compile_canonical(canonical)
    graph_hash = canonical.canonical_graph_hash
    candidate_id = "graph_" + graph_hash
    modules = sorted({node.module_id for node in graph.nodes
                      if node.node_type in {"conceptual", "process", "data_driven", "constraint"}})
    execution = {
        "schema_version": 1, "training_policy": "architecture_adaptive",
        "canonical_graph_hash": graph_hash,
        "canonical_graph_ir": canonical.model_dump(mode="json"),
        "executable_plan": plan.model_dump(mode="json"),
        "model_name": "has_graph_" + graph_hash[:16],
        "class_name": "HASGraphModel_" + graph_hash[:12],
        "candidate_graph_id": candidate_id, "test_access": "forbidden",
    }
    if derivation:
        execution["graph_derivation"] = deepcopy(dict(derivation))
    architecture = candidate_architecture(descriptor)
    architecture.update({
        "canonical_graph_hash": graph_hash,
        "canonical_graph_ir": execution["canonical_graph_ir"],
        "hydrograph_execution": execution, "model_name": execution["model_name"],
        "requires_custom_model": True,
        "module_plan": {**dict(module_plan or {}), "candidate_id": candidate_id,
                        "generation_mode": "hydrograph_compiled",
                        "assembly_capability": "hydrograph_compiled",
                        "selected_module_ids": modules, "missing_module_ids": []},
    })
    return {
        **dict(descriptor), "candidate_id": candidate_id, "canonical_candidate_key": candidate_id,
        "canonical_graph_hash": graph_hash, "architecture": architecture,
        "selected_module_ids": modules,
        "process_module_ids": [node.module_id for node in graph.nodes if node.node_type in {"process", "conceptual"}],
        "process_chains": [item.chain_id for item in graph.process_chain_registrations],
        "graph_edges": [f"{edge.source_node}.{edge.source_port} -> {edge.target_node}.{edge.target_port}" for edge in graph.edges],
        "graph_derivations": [deepcopy(dict(derivation))] if derivation else [],
        "preflight_status": "not_run",
    }


def build_graph_search_space(
    *, module_registry: ModuleRegistry, dataset_summary: dict[str, Any],
    options: Mapping[str, Any],
) -> dict[str, Any]:
    """Translate supported seeds and expand registered multi-process chains."""
    legacy_space = module_registry.build_architecture_search_space(dataset_summary)
    translator = LegacyArchitectureToHydroGraph(module_registry)
    chains = ProcessChainGraphBuilder(module_registry=module_registry)
    available: dict[str, dict[str, Any]] = {}
    excluded = list(legacy_space.get("excluded_candidates") or [])
    for candidate in legacy_space.get("available_candidates") or []:
        if options.get("backbones") and candidate.get("data_driven_backbone") not in options["backbones"]:
            continue
        if options.get("families") and candidate.get("architecture_family") not in options["families"]:
            continue
        architecture = candidate_architecture(candidate)
        try:
            module_plan = module_registry.build_module_plan(architecture)
            graph = (translator.native_data_graph(module_plan)
                     if candidate["architecture_family"] == "pure_data_driven"
                     else translator.translate(architecture, module_plan=module_plan))
            chain = chains.chains.find(
                composite_module_id=str(module_plan.get("selected_conceptual_module") or ""),
                coupling_strategy=str(candidate.get("coupling_strategy") or ""),
            )
            if chain is not None:
                graph = chains.build_parallel_fusion(
                    chain_id=chain.chain_id,
                    data_driven_module_id=module_plan["selected_data_driven_module"],
                )
            row = make_native_graph_candidate(graph, descriptor=candidate, module_plan=module_plan)
        except (ValueError, KeyError) as exc:
            excluded.append({**candidate, "graph_exclusion_reason": str(exc)})
            continue
        available[row["canonical_graph_hash"]] = row
    if not available:
        raise ValueError("Native graph search has no structurally valid candidates")
    compositions: list[dict[str, Any]] = []
    if options.get("initial_process_compositions", False):
        settings = get_settings()
        validator = build_strict_graph_validator(
            module_registry=module_registry,
            manifest_path=settings.resolve_project_path(options.get("mechanism_manifest") or "workspace/analysis/mechanism_library/m3/stage_a_candidate_manifest.yaml"),
            contracts_path=settings.resolve_project_path(options.get("mechanism_contracts") or "workspace/analysis/mechanism_library/m3/mechanism_contracts.yaml"),
        )
        snow = module_registry.get_module(SNOW_MODULE)
        support_issue = ("Snow module is not registered" if snow is None else module_registry.module_data_support_issue(
            snow, dynamic_inputs=dataset_summary.get("dynamic_inputs") or [],
            static_attributes=dataset_summary.get("static_attributes") or [],
            static_feature_capabilities=dataset_summary.get("static_feature_capabilities"),
        ))
        # One pass over original seeds: the source is a structural recipe, not
        # an observed/trained parent or a recursively privileged search path.
        for parent in list(available.values()):
            if parent.get("architecture_family") != "hybrid":
                continue
            try:
                if support_issue:
                    raise ValueError(support_issue)
                graph = prepend_snow_liquid_input(graph_from_canonical(validate_graph_identity(parent["architecture"])))
                validator.require_valid(graph)
                descriptor = {key: deepcopy(value) for key, value in parent.items()
                              if key not in {"architecture", "canonical_graph_hash", "candidate_id", "canonical_candidate_key"}}
                descriptor["aliases"] = []
                row = make_native_graph_candidate(graph, descriptor=descriptor)
            except (ValueError, KeyError) as exc:
                excluded.append({"seed_candidate_id": parent["candidate_id"],
                                 "composition": "snow_liquid_input_v2", "graph_exclusion_reason": str(exc)})
                continue
            provenance = {"version": "snow_liquid_input_v2", "seed_graph_hash": parent["canonical_graph_hash"],
                          "source_role": "untrained_structural_recipe", "feedback_used": False}
            row["seed_composition"] = provenance
            row["architecture"]["hydrograph_execution"]["seed_composition"] = deepcopy(provenance)
            available[row["canonical_graph_hash"]] = row
            compositions.append({"candidate_id": row["candidate_id"], **provenance})
    partition_candidates: list[str] = []
    if options.get("internal_flux_partitions", False):
        from hydroautoscientist.experimentation.mechanism_graph.flux_partition import build_flux_partition_graph

        for parent in list(available.values()):
            if (parent.get("process_chains") != ["chain.gr4j_production_muskingum.v1"]
                    or parent.get("seed_composition")):
                continue
            neural = next(n for n in parent["architecture"]["canonical_graph_ir"]["nodes"]
                          if n["node_type"] == "data_driven")
            graph = build_flux_partition_graph(module_registry=module_registry,
                data_driven_module_id=neural["module_id"])
            descriptor = {key: deepcopy(parent.get(key)) for key in (
                "architecture_family", "data_driven_backbone", "conceptual_module", "physics_module")}
            descriptor.update(coupling_strategy="dynamic_parameterization", coupling_level="parameter",
                              coupling_object="conceptual_parameters", aliases=[])
            row = make_native_graph_candidate(graph, descriptor=descriptor)
            row["interface_description"] = (
                "Neural features allocate generated water between immediate and Muskingum-routed paths. "
                "Allocation is bounded and complementary; no independent neural discharge is added. "
                "This controller sets a routing fraction, not the original conceptual parameter vector. "
                "Split conservation does not establish whole-model physical validity or improved accuracy."
            )
            row["architecture"]["hydrograph_execution"]["interface_description"] = row["interface_description"]
            available[row["canonical_graph_hash"]] = row
            partition_candidates.append(row["candidate_id"])
    if options.get("comparison_graph_limits"):
        # Use the same existing asset/legality gate before either random or
        # agent selection. A stale catalog entry is not a runnable candidate.
        from hydroautoscientist.experimentation.comparison_limits import graph_within_limits
        settings = get_settings()
        validator = build_strict_graph_validator(module_registry=module_registry,
            manifest_path=settings.resolve_project_path(options.get("mechanism_manifest") or "workspace/analysis/mechanism_library/m3/stage_a_candidate_manifest.yaml"),
            contracts_path=settings.resolve_project_path(options.get("mechanism_contracts") or "workspace/analysis/mechanism_library/m3/mechanism_contracts.yaml"))
        for key, row in list(available.items()):
            try:
                architecture = candidate_architecture(row)
                if not graph_within_limits(architecture, options["comparison_graph_limits"]):
                    raise ValueError("comparison_graph_size_limit")
                validator.require_valid(graph_from_canonical(validate_graph_identity(architecture)))
            except ValueError as exc:
                excluded.append({"candidate_id": row["candidate_id"], "reason_code": "shared_preselection_legality_gate", "message": str(exc)})
                del available[key]
    return {**legacy_space, "representation": "hydrograph", "frontier_policy": "graph_catalog",
            "available_candidates": list(available.values()), "excluded_candidates": excluded,
            "initial_process_compositions": compositions,
            "internal_flux_partition_candidates": partition_candidates,
            "runtime_preflight": "selected_candidates_only",
            "scope": "registered seeds and explicit process-chain expansions; not exhaustive graph search"}
