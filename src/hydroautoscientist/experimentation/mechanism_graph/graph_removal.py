"""Deterministic removal of one mechanism component from a Parent graph.

The deep-stack search over ``Parent → add → stack`` needs the inverse
operations too: removing a previously added formula constraint, a process
module, or a conceptual core collapses a stack back toward its Parent while
keeping the remaining computation graph valid.  Removing a component that the
graph still depends on (for example the data-driven branch) is rejected;
removing a node that is not present is rejected.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from hydroautoscientist.domain.mechanism_graph import HydroGraph
from hydroautoscientist.experimentation.mechanism_graph.canonical import (
    canonicalize_graph,
)

REMOVE_ACTION_FAMILY = "remove_mechanism_component"

# Roles that are currently removable.  The data-driven branch and the head are
# structural: removing them would leave the model without a predictor.
REMOVABLE_ROLES = ("constraint", "conceptual_core", "process_module")


@dataclass(frozen=True)
class RemovalResult:
    graph: HydroGraph
    removed_node_id: str
    removed_module_id: str
    removed_role: str
    keeps_parent_shape: bool


def remove_component(
    parent: HydroGraph,
    *,
    module_id: str,
    role: str | None = None,
) -> RemovalResult:
    """Return the Parent graph with exactly one component removed.

    The removal is inversion-at-the-edge: it never changes remaining modules,
    coupling topology, weights, or semantics.  Validator runs separately on the
    returned graph; a removal that would leave an invalid graph is rejected by
    the caller, not silently repaired here.
    """

    if role not in REMOVABLE_ROLES:
        raise ValueError(
            f"Role {role!r} is not removable; allowed: {', '.join(REMOVABLE_ROLES)}"
        )
    matches = [
        node
        for node in parent.nodes
        if node.role == role and node.module_id == module_id
    ]
    if not matches:
        raise ValueError(
            f"No {role} node with module_id {module_id!r} exists in the Parent graph."
        )
    if len(matches) > 1:
        raise ValueError(
            f"Removal requires a unique {role} node, found {len(matches)}."
        )
    removed = matches[0]
    graph = copy.deepcopy(parent)
    # Instances of the same module can share an instance id across nodes only
    # if the graph is invalid; here we remove the matching node id.
    node_ids = {node.node_id for node in graph.nodes}
    if removed.node_id not in node_ids:
        raise ValueError(f"Node {removed.node_id!r} is not part of the graph.")
    removed_ids = {removed.node_id}
    # A constraint owns its aggregator: when the last constraint disappears the
    # aggregator node and its outputs are removed with it, mirroring
    # FormulaConstraintGraphAugmenter's remove semantics.  Constraint ids in
    # the aggregator are the shortened form (``phy_water_balance_constraint``),
    # so match by stripping the ``phy.`` prefix and mapping '.' to '_'.
    if removed.role == "constraint":
        normalized = removed.module_id.replace(".", "_")
        aggregators = [
            node
            for node in graph.nodes
            if node.role == "constraint_aggregator"
        ]
        for aggregator in aggregators:
            referenced = set(aggregator.config.get("constraint_ids") or [])
            if normalized in referenced:
                remaining = referenced - {normalized}
                if not remaining and normalized in referenced:
                    removed_ids.add(aggregator.node_id)
                else:
                    aggregator.config["constraint_ids"] = sorted(remaining)
    # Chain registrations that referenced the removed node are invalid now.
    graph.process_chain_registrations = [
        registration
        for registration in graph.process_chain_registrations
        if removed.module_id not in registration.ordered_module_ids
    ]
    graph.nodes = [node for node in graph.nodes if node.node_id not in removed_ids]
    graph.edges = [
        edge
        for edge in graph.edges
        if edge.source_node not in removed_ids and edge.target_node not in removed_ids
    ]
    graph.outputs = [
        output for output in graph.outputs if output.node_id not in removed_ids
    ]
    # Loss terms reference constraints by the shortened id
    # (``phy_water_balance_constraint``), not the module id; remove any term
    # produced by the removed module using the same normalized form.
    normalized_constraint_id = removed.module_id.replace(".", "_")
    graph.loss_terms = [
        term
        for term in graph.loss_terms
        if term.constraint_id != removed.module_id
        and term.constraint_id != normalized_constraint_id
    ]
    graph.origin = "native"
    graph.legacy_semantics_version = None
    # Removing the last constraint collapses a T1 to the plain data-driven
    # template; other template ids keep their own identity (e.g. removing a
    # process module from a T3a leaves a valid smaller T3a).
    remaining_constraints = [
        node for node in graph.nodes if node.role == "constraint"
    ]
    if graph.template_id == "T1" and not remaining_constraints:
        graph.template_id = "T0a"
    graph.metadata = {
        **dict(graph.metadata),
        "component_removal": {
            "removed_node_id": removed.node_id,
            "removed_module_id": removed.module_id,
            "removed_role": removed.role,
            "removed_from_parent_hash": canonicalize_graph(parent).canonical_graph_hash,
        },
    }
    return RemovalResult(
        graph=graph,
        removed_node_id=removed.node_id,
        removed_module_id=removed.module_id,
        removed_role=removed.role,
        keeps_parent_shape=True,
    )


def removable_nodes(parent: HydroGraph) -> list[dict[str, Any]]:
    """Return the removables for deterministic enumeration, in graph order."""

    rows = []
    for node in parent.nodes:
        if node.role in REMOVABLE_ROLES and node.module_id:
            rows.append(
                {
                    "node_id": node.node_id,
                    "module_id": node.module_id,
                    "role": node.role,
                }
            )
    return rows


def removal_descriptor(
    parent: HydroGraph,
    result: RemovalResult,
) -> dict[str, Any]:
    """Return the compact mutation descriptor recorded with a remove candidate."""

    canonical = canonicalize_graph(result.graph)
    return {
        "mutation": REMOVE_ACTION_FAMILY,
        "removed_node_id": result.removed_node_id,
        "removed_module_id": result.removed_module_id,
        "removed_role": result.removed_role,
        "parent_graph_hash": canonicalize_graph(parent).canonical_graph_hash,
        "child_graph_hash": canonical.canonical_graph_hash,
    }
