"""Conditional, observational experience about actual graph edits.

These records compare architecture-training services, not fixed-parameter
causal interventions. A completed full-run budget is not proof of optimality.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from hydroautoscientist.domain.mechanism_graph import architecture_graph_hash
from hydroautoscientist.memory.hydrologic_vector import HYDROLOGIC_VECTOR_COLUMNS, coerce_hydrologic_vector
from hydroautoscientist.memory.graph_interface_experience import outlet_constraint_interface


def _key(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _graph(architecture: Mapping[str, Any]) -> Mapping[str, Any]:
    return architecture.get("canonical_graph_ir") or (architecture.get("hydrograph_execution") or {}).get("canonical_graph_ir") or {}


def freeze_graph_replan_reference(tree: Mapping[str, Any], replan_context: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze the explicitly requested redesign reference before selecting a graph.

    A graph chosen from another seed is a real search transition too. It need
    not be a registered single edit. Never infer its reference from recency.
    """
    nodes = tree.get("nodes") or {}
    parent_id = replan_context.get("search_tree_parent_node_id")
    if parent_id:
        parent = nodes.get(parent_id) or {}
    else:
        previous_hash = architecture_graph_hash(replan_context.get("previous_architecture") or {})
        matches = [(node_id, node) for node_id, node in nodes.items()
                   if previous_hash and architecture_graph_hash(node.get("architecture") or {}) == previous_hash]
        if len(matches) != 1:
            return {}
        parent_id, parent = matches[0]
    architecture = parent.get("architecture") or {}
    attempts = parent.get("training_attempts") or []
    scored = [attempt for attempt in attempts if (attempt.get("metrics") or {}).get("NSE") is not None
              and math.isfinite(float(attempt["metrics"]["NSE"]))]
    if not _graph(architecture) or not scored:
        return {}
    selected = max(scored, key=lambda attempt: float(attempt["metrics"]["NSE"]))
    return deepcopy({
        "reference_kind": "explicit_planner_replan", "parent_node_id": parent_id,
        "parent_graph_hash": architecture_graph_hash(architecture),
        "parent_metrics": selected["metrics"],
        "parent_training_state": {"last_training_attempt": attempts[-1], "selected_training_attempt": selected},
        "metric_selection": "best_observed_validation_NSE_before_replan",
        "replan_reason": replan_context.get("search_tree_route_reason") or replan_context.get("navigator_redesign_request"),
        "single_edit_claim": False,
    })


def graph_edit_context(parent: Mapping[str, Any], child: Mapping[str, Any]) -> dict[str, Any]:
    """Describe actual changed connections without relying on legacy slot names."""
    def parts(architecture):
        graph = _graph(architecture)
        nodes = {node["node_id"]: node for node in graph["nodes"]}
        modules = Counter((node["role"], node["module_id"]) for node in nodes.values())
        edges = Counter((nodes[edge["source_node"]]["role"], nodes[edge["source_node"]]["module_id"], edge["source_port"],
                         nodes[edge["target_node"]]["role"], nodes[edge["target_node"]]["module_id"], edge["target_port"])
                        for edge in graph["edges"])
        return graph, modules, edges

    parent_graph, parent_modules, parent_edges = parts(parent)
    child_graph, child_modules, child_edges = parts(child)
    added_modules = sorted((child_modules - parent_modules).elements())
    removed_modules = sorted((parent_modules - child_modules).elements())
    added_edges = sorted((child_edges - parent_edges).elements())
    removed_edges = sorted((parent_edges - child_edges).elements())
    # Unchanged module identities condition transfer rather than defining the
    # edit itself: snow before production may be tried with another soil model.
    changed = set(added_modules + removed_modules)
    def pattern(edge):
        sr, sm, sp, tr, tm, tp = edge
        return sr, sm if (sr, sm) in changed else "existing", sp, tr, tm if (tr, tm) in changed else "existing", tp

    edit = {"added_modules": added_modules, "removed_modules": removed_modules,
            "added_connections": sorted(pattern(edge) for edge in added_edges),
            "removed_connections": sorted(pattern(edge) for edge in removed_edges),
            "template_change": [parent_graph.get("template_id"), child_graph.get("template_id")]}
    # One-hop context of the touched roles, including direction and ports.
    touched = {edge[0] for edge in added_edges + removed_edges} | {edge[3] for edge in added_edges + removed_edges}
    context = [json.dumps(edge) for edge in parent_edges.elements() if edge[0] in touched or edge[3] in touched]
    context.extend(json.dumps(item) for item in parent_modules.elements() if item[0] in touched)
    return {"edit_key": _key(edit), "edit": edit, "parent_context": sorted(context),
            "parent_graph_hash": architecture_graph_hash(parent), "child_graph_hash": architecture_graph_hash(child),
            **outlet_constraint_interface(parent, child, edit)}


def collect_graph_edit_cases(tree: Mapping[str, Any], *, basin_id: str,
                            vector: Mapping[str, Any] | None, data_contract: Mapping[str, Any],
                            task_id: str) -> list[dict[str, Any]]:
    """Read recorded parent state and executed child attempts; do not invent pairs."""
    nodes = list((tree.get("nodes") or {}).values())
    parents = {architecture_graph_hash(node.get("architecture") or {}): node for node in nodes}
    result = {}
    for node in nodes:
        child = node.get("architecture") or {}
        execution = child.get("hydrograph_execution") or {}
        derivation = execution.get("graph_derivation") or execution.get("graph_replan_transition") or {}
        parent = parents.get(derivation.get("parent_graph_hash"))
        if not parent or architecture_graph_hash(child) == derivation.get("parent_graph_hash"):
            continue
        replan = execution.get("graph_replan_transition") or {}
        # An edit may have been generated from a later, worse parameter attempt.
        # Prefer the explicitly frozen retained checkpoint at the real decision,
        # but only when it refers to the same structural parent. Never substitute
        # a different graph or a parent score observed after the child decision.
        reference = (replan if replan.get("parent_graph_hash") == derivation.get("parent_graph_hash")
                     and replan.get("parent_metrics") else derivation)
        parent_attempt = (reference.get("parent_training_state") or {}).get("last_training_attempt") or {}
        parent_metrics = reference.get("parent_metrics") or {}
        parent_score = parent_metrics.get("NSE")
        if parent_score is None or not math.isfinite(float(parent_score)):
            continue
        context = graph_edit_context(parent["architecture"], child)
        selected_attempt = None
        for attempt in node.get("training_attempts") or []:
            score = (attempt.get("metrics") or {}).get("NSE")
            if score is None or not math.isfinite(float(score)):
                continue
            # The service may retain an earlier checkpoint after continuation
            # deteriorates. Preserve both selected and last-attempt states.
            if selected_attempt is None or float(score) > float(selected_attempt["metrics"]["NSE"]):
                selected_attempt = attempt
            selected_score = float(selected_attempt["metrics"]["NSE"])
            # Same-stage comparison; hyperparameter values need not be equal.
            adaptive = all((architecture.get("hydrograph_execution") or {}).get("training_policy") == "architecture_adaptive"
                           for architecture in (parent["architecture"], child))
            comparable = adaptive and parent_attempt.get("run_level") == attempt.get("run_level") == "full_run"
            case_id = _key([task_id, context["parent_graph_hash"], context["child_graph_hash"],
                            parent_attempt.get("experiment_fingerprint"), attempt.get("experiment_fingerprint"),
                            attempt.get("experiment_id")])
            result[case_id] = {
                "case_id": case_id, "task_id": task_id, "basin_id": basin_id, "vector": dict(vector or {}),
                **context, "data_contract_key": _key(data_contract),
                "training_service": "native_architecture_adaptive_v1" if adaptive else "other_or_unknown",
                "parent_training_state": parent_attempt, "child_training_state": dict(attempt),
                "parent_selected_training_state": (reference.get("parent_training_state") or {}).get("selected_training_attempt"),
                "child_selected_training_state": dict(selected_attempt),
                "parent_nse": float(parent_score), "child_nse": selected_score, "child_attempt_nse": float(score),
                "delta_nse": selected_score - float(parent_score),
                "metric_selection": "best_observed_child_validation_NSE_to_this_attempt_minus_frozen_parent",
                "parent_metric_selection": reference.get("metric_selection") or "registered_expansion_parent_observation",
                "registered_expansion_parent_nse": ((execution.get("graph_derivation") or {}).get("parent_metrics") or {}).get("NSE"),
                "comparison_level": "architecture_service_comparison" if comparable else "unequal_stage_observation",
                "source": ("explicit_planner_replan_and_training_attempts" if reference.get("reference_kind") == "explicit_planner_replan"
                           else "actual_graph_derivation_and_training_attempts"),
                "single_edit_claim": False,
                "causal_effect_established": False,
            }
    return list(result.values())


def summarize_graph_edit_support(*, context: Mapping[str, Any], cases: Sequence[Mapping[str, Any]],
                                 basin_id: str, vector: Mapping[str, Any] | None,
                                 normalization: Mapping[str, Any] | None,
                                 data_contract_key: str, max_per_basin: int = 2,
                                 condition_on_graph: bool = True, match_interface: bool = False) -> dict[str, Any]:
    """Compute a transparent analogical mean; never exclude an executable graph.

    Nearby basins receive weight 1/(1+d14). Graph context uses multiset Jaccard
    overlap. Repeated attempts of one child collapse to its latest observation;
    source caps limit domination by one basin. Negative outcomes retain sign.
    """
    latest = {}
    for case in cases:
        same_edit = case.get("edit_key") == context["edit_key"]
        same_interface = bool(match_interface and context.get("interface_edit_key")
                              and case.get("interface_edit_key") == context["interface_edit_key"])
        if not (same_edit or same_interface) or case.get("data_contract_key") != data_contract_key:
            continue
        if case.get("comparison_level") != "architecture_service_comparison":
            continue
        if case.get("training_service") != "native_architecture_adaptive_v1":
            continue
        group = (case["task_id"], case["parent_graph_hash"], case["child_graph_hash"])
        old = latest.get(group)
        if old is None or int(case["child_training_state"].get("iteration") or 0) > int(old["child_training_state"].get("iteration") or 0):
            latest[group] = case
    selected = []
    query_context = Counter(context["parent_context"])
    for case in latest.values():
        if case["basin_id"] == basin_id:
            distance = 0.0
        else:
            try:
                query = coerce_hydrologic_vector(vector or {})
                source = coerce_hydrologic_vector(case.get("vector") or {})
                stds = coerce_hydrologic_vector((normalization or {}).get("std") or {})
                if any(value <= 0 for value in stds.values()):
                    continue
                distance = math.sqrt(sum(((query[k] - source[k]) / stds[k]) ** 2 for k in HYDROLOGIC_VECTOR_COLUMNS) / len(HYDROLOGIC_VECTOR_COLUMNS))
            except (TypeError, ValueError):
                continue  # Missing a vector means unknown cross-basin distance.
        source_context = Counter(case["parent_context"])
        union = sum((query_context | source_context).values())
        overlap = sum((query_context & source_context).values()) / union if union else 1.0
        weight = (overlap if condition_on_graph else 1.0) / (1.0 + distance)
        if weight > 0:
            selected.append({"case_id": case["case_id"], "basin_id": case["basin_id"],
                             "distance_14d": distance, "context_overlap": overlap,
                             "weight": weight, "delta_nse": case["delta_nse"],
                             "match_kind": "exact_graph_edit" if case.get("edit_key") == context["edit_key"] else "physical_outlet_constraint_interface"})
    selected.sort(key=lambda row: (-row["weight"], row["case_id"]))
    counts = Counter()
    retained = []
    for row in selected:
        if counts[row["basin_id"]] < max_per_basin:
            retained.append(row)
            counts[row["basin_id"]] += 1
    total = sum(row["weight"] for row in retained)
    return {
        "status": "analogical_support" if retained else "no_comparable_graph_edit_evidence",
        "weighted_delta_nse": sum(row["weight"] * row["delta_nse"] for row in retained) / total if total else None,
        "observed_delta_range": [min(row["delta_nse"] for row in retained), max(row["delta_nse"] for row in retained)] if retained else None,
        "source_basin_count": len(counts), "records": retained,
        "candidate_excluded": False, "causal_effect_established": False,
        "interpretation": "Architecture-service observations; training adequacy and target-basin benefit remain uncertain.",
    }


def build_graph_experience_context(*, tree: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]],
                                   basin_profile: Mapping[str, Any], data: Mapping[str, Any], task_id: str,
                                   source_packet: Mapping[str, Any], mode: str,
                                   replan_reference: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Expose the same raw cases to every arm and optionally add graph retrieval.

    ``frozen`` still sees local raw results, while its computed guidance uses
    only the pinned source cases. ``flat`` removes graph context weighting.
    """
    if mode not in {"raw", "conditioned", "frozen", "flat", "interface", "interface_frozen"}:
        raise ValueError(f"Unknown graph experience mode: {mode}")
    representation = basin_profile.get("continuous_basin_representation") or {}
    basin_id = str(representation.get("basin_id") or basin_profile.get("basin_id") or task_id)
    vector = representation.get("embedding") or {}
    data_contract = {k: v for k, v in data.items() if k not in {"data_dir", "basin_file", "test_start_date", "test_end_date"}}
    local = collect_graph_edit_cases(tree, basin_id=basin_id, vector=vector, data_contract=data_contract, task_id=task_id)
    source = list(source_packet.get("cases") or [])
    records = {case["case_id"]: case for case in source + local}
    packet = {"version": "graph_context_experience_v1.1", "mode": mode, "raw_cases": list(records.values()),
              "replan_reference": dict(replan_reference or {}),
              "local_case_count": len(local), "source_case_count": len(source), "candidate_support": {}}
    if mode == "raw":
        return packet
    cases = source if mode in {"frozen", "interface_frozen"} else list(records.values())
    parents = {architecture_graph_hash(node.get("architecture") or {}): node.get("architecture") or {}
               for node in (tree.get("nodes") or {}).values()}
    for row in candidates:
        architecture = row["architecture"]
        derivations = row.get("graph_derivations") or []
        derivation = (derivations[0] if derivations else (architecture.get("hydrograph_execution") or {}).get("graph_derivation")) or replan_reference or {}
        parent = parents.get(derivation.get("parent_graph_hash"))
        parent_attempt = (derivation.get("parent_training_state") or {}).get("last_training_attempt") or {}
        if not parent or parent_attempt.get("run_level") != "full_run":
            support = {"status": "no_comparable_parent_state", "candidate_excluded": False}
        else:
            support = summarize_graph_edit_support(context=graph_edit_context(parent, architecture), cases=cases,
                basin_id=basin_id, vector=vector, normalization=source_packet.get("normalization"),
                data_contract_key=_key(data_contract), condition_on_graph=mode != "flat",
                match_interface=mode in {"interface", "interface_frozen"})
        support["comparison_parent_graph_hash"] = derivation.get("parent_graph_hash")
        packet["candidate_support"][row["candidate_id"]] = support
    return packet


def build_graph_relation_experience(
    *, tree: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]],
    relations: Sequence[Mapping[str, Any]], basin_profile: Mapping[str, Any],
    data: Mapping[str, Any], task_id: str, source_packet: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach conditional observations to legal pairs with untrained parents.

    A proposal pair is not an observed target trial. Source/local records retain
    their actual parent states and data contracts; no target parent NSE is made
    up. Both supports and the same raw records are retained for all controls.
    """
    raw = build_graph_experience_context(tree=tree, candidates=candidates, basin_profile=basin_profile,
        data=data, task_id=task_id, source_packet=source_packet, mode="raw")
    representation = basin_profile.get("continuous_basin_representation") or {}
    basin_id = str(representation.get("basin_id") or basin_profile.get("basin_id") or task_id)
    contract = {key: value for key, value in data.items()
                if key not in {"data_dir", "basin_file", "test_start_date", "test_end_date"}}
    by_id = {row["candidate_id"]: row for row in candidates}
    pairs = []
    for relation in relations:
        parent, child = by_id[relation["parent_candidate"]], by_id[relation["child_candidate"]]
        context = graph_edit_context(parent["architecture"], child["architecture"])
        support = {mode: summarize_graph_edit_support(context=context, cases=cases, basin_id=basin_id,
            vector=representation.get("embedding") or {}, normalization=source_packet.get("normalization"),
            data_contract_key=_key(contract), match_interface=True)
            for mode, cases in (("frozen", source_packet.get("cases") or []), ("updated", raw["raw_cases"]))}
        pairs.append({**dict(relation), "context": context, "support": support,
                      "counterpart_state": "both_untried_no_target_effect_observed"})
    return {"version": "graph_relation_experience_v1", "raw_cases": raw["raw_cases"],
            "source_case_count": raw["source_case_count"], "local_case_count": raw["local_case_count"],
            "pairs": pairs, "scope": "Proposed edit analogy only; no target parent score or causal effect is inferred."}
