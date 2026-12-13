"""Canonicalization and content hashing for HydroGraph."""

from __future__ import annotations

import hashlib
import heapq
import json
from collections import defaultdict
from typing import Any

from hydroautoscientist.domain.mechanism_graph import (
    CanonicalGraphIR,
    GraphEdge,
    GraphNode,
    GraphOutput,
    HydroGraph,
)


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _node_semantic_key(node: GraphNode) -> tuple[str, ...]:
    payload = node.model_dump(mode="json", exclude={"node_id"})
    return (
        node.slot,
        node.role,
        node.node_type,
        node.module_id,
        _stable_json(payload),
    )


def topological_node_ids(graph: HydroGraph) -> list[str]:
    """Return a deterministic topological order or raise on a directed cycle."""

    node_by_id = {node.node_id: node for node in graph.nodes}
    indegree = {node_id: 0 for node_id in node_by_id}
    outgoing: dict[str, list[str]] = defaultdict(list)
    incoming_signatures: dict[str, list[str]] = defaultdict(list)

    for edge in graph.edges:
        if edge.source_node not in node_by_id or edge.target_node not in node_by_id:
            continue
        outgoing[edge.source_node].append(edge.target_node)
        indegree[edge.target_node] += 1
        incoming_signatures[edge.target_node].append(
            f"{edge.source_port}->{edge.target_port}:{edge.adapter_id or ''}"
        )

    heap: list[tuple[tuple[str, ...], str]] = []
    for node_id, degree in indegree.items():
        if degree == 0:
            node = node_by_id[node_id]
            key = (*_node_semantic_key(node), _stable_json(sorted(incoming_signatures[node_id])))
            heapq.heappush(heap, (key, node_id))

    result: list[str] = []
    while heap:
        _, node_id = heapq.heappop(heap)
        result.append(node_id)
        for target in sorted(outgoing[node_id], key=lambda item: _node_semantic_key(node_by_id[item])):
            indegree[target] -= 1
            if indegree[target] == 0:
                node = node_by_id[target]
                key = (*_node_semantic_key(node), _stable_json(sorted(incoming_signatures[target])))
                heapq.heappush(heap, (key, target))

    if len(result) != len(graph.nodes):
        remaining = sorted(node_id for node_id, degree in indegree.items() if degree > 0)
        raise ValueError(f"HydroGraph contains a directed cycle involving {remaining}")
    return result


def canonicalize_graph(graph: HydroGraph) -> CanonicalGraphIR:
    """Rename nodes deterministically and hash computation-relevant fields."""

    order = topological_node_ids(graph)
    node_by_id = {node.node_id: node for node in graph.nodes}
    canonical_ids = {node_id: f"n{index:03d}" for index, node_id in enumerate(order)}

    nodes: list[GraphNode] = []
    for node_id in order:
        node = node_by_id[node_id]
        payload = node.model_dump()
        payload["node_id"] = canonical_ids[node_id]
        payload["inputs"] = dict(sorted(payload.get("inputs", {}).items()))
        payload["outputs"] = dict(sorted(payload.get("outputs", {}).items()))
        payload["owns_processes"] = sorted(set(payload.get("owns_processes", [])))
        payload["replaceable_processes"] = sorted(
            set(payload.get("replaceable_processes", []))
        )
        payload["exposes_extension_ports"] = sorted(
            set(payload.get("exposes_extension_ports", []))
        )
        nodes.append(GraphNode.model_validate(payload))

    edges = sorted(
        [
            GraphEdge(
                source_node=canonical_ids[edge.source_node],
                source_port=edge.source_port,
                target_node=canonical_ids[edge.target_node],
                target_port=edge.target_port,
                adapter_id=edge.adapter_id,
            )
            for edge in graph.edges
        ],
        key=lambda edge: (
            edge.source_node,
            edge.source_port,
            edge.target_node,
            edge.target_port,
            edge.adapter_id or "",
        ),
    )
    outputs = sorted(
        [
            GraphOutput(
                output_key=output.output_key,
                node_id=canonical_ids[output.node_id],
                port=output.port,
            )
            for output in graph.outputs
        ],
        key=lambda output: output.output_key,
    )
    loss_terms = sorted(
        graph.loss_terms,
        key=lambda term: (term.constraint_id, term.output_key, term.weight, term.adaptive),
    )
    process_chain_registrations = sorted(
        graph.process_chain_registrations,
        key=lambda item: (
            item.chain_id,
            item.registration_version,
            item.composite_module_id,
            item.ordered_module_ids,
        ),
    )

    hash_payload = {
        "schema_version": graph.schema_version,
        "template_id": graph.template_id,
        "template_version": graph.template_version,
        "origin": graph.origin,
        "legacy_semantics_version": graph.legacy_semantics_version,
        "nodes": [node.model_dump(mode="json") for node in nodes],
        "edges": [edge.model_dump(mode="json") for edge in edges],
        "outputs": [output.model_dump(mode="json") for output in outputs],
        "loss_terms": [term.model_dump(mode="json") for term in loss_terms],
    }
    # Preserve every pre-process-chain canonical hash exactly. The new field
    # enters the computation identity only when a graph actually uses it.
    if process_chain_registrations:
        hash_payload["process_chain_registrations"] = [
            item.model_dump(mode="json") for item in process_chain_registrations
        ]
    digest = hashlib.sha256(_stable_json(hash_payload).encode("utf-8")).hexdigest()
    return CanonicalGraphIR(
        **hash_payload,
        canonical_graph_hash=digest,
    )
