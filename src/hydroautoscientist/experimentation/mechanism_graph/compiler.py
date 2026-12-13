"""Compile validated canonical HydroGraphs into deterministic execution plans."""

from __future__ import annotations

from collections import defaultdict
from typing import Union

from hydroautoscientist.domain.mechanism_graph import (
    CanonicalGraphIR,
    ExecutableBinding,
    ExecutableOperation,
    ExecutablePlan,
    HydroGraph,
    ValidatedHydrologicGraph,
)
from hydroautoscientist.experimentation.mechanism_graph.canonical import (
    canonicalize_graph,
)
from hydroautoscientist.experimentation.mechanism_graph.validator import (
    GraphValidator,
)


class HydroGraphCompiler:
    """Deterministic graph-to-plan compiler; it never generates Python source."""

    compiler_version = "1.0"

    def __init__(self, validator: GraphValidator | None = None):
        self._validator = validator or GraphValidator()

    def compile(
        self,
        graph: Union[HydroGraph, ValidatedHydrologicGraph, CanonicalGraphIR],
    ) -> ExecutablePlan:
        if isinstance(graph, CanonicalGraphIR):
            canonical = graph
        else:
            raw = graph.graph if isinstance(graph, ValidatedHydrologicGraph) else graph
            validated = self._validator.require_valid(raw)
            canonical = canonicalize_graph(validated.graph)
        return self.compile_canonical(canonical)

    def compile_canonical(self, graph: CanonicalGraphIR) -> ExecutablePlan:
        incoming: dict[str, list[ExecutableBinding]] = defaultdict(list)
        for edge in graph.edges:
            incoming[edge.target_node].append(
                ExecutableBinding(
                    input_port=edge.target_port,
                    source_node=edge.source_node,
                    source_port=edge.source_port,
                    adapter_id=edge.adapter_id,
                )
            )

        operations: list[ExecutableOperation] = []
        for index, node in enumerate(graph.nodes):
            bindings = sorted(
                incoming.get(node.node_id, []),
                key=lambda binding: (
                    binding.input_port,
                    binding.source_node,
                    binding.source_port,
                    binding.adapter_id or "",
                ),
            )
            operations.append(
                ExecutableOperation(
                    operation_index=index,
                    node_id=node.node_id,
                    module_id=node.module_id,
                    node_type=node.node_type,
                    bindings=bindings,
                    output_ports=sorted(node.outputs),
                    config=dict(node.config),
                )
            )

        return ExecutablePlan(
            plan_version=self.compiler_version,
            graph_schema_version=graph.schema_version,
            canonical_graph_hash=graph.canonical_graph_hash,
            operations=operations,
            outputs=graph.outputs,
            loss_terms=graph.loss_terms,
        )
