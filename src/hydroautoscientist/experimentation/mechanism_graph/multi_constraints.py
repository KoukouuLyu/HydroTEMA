"""Deterministic T1 construction for multiple independent formula constraints."""

from __future__ import annotations

import re
from typing import Any, Dict, Mapping, Optional, Sequence

from hydroautoscientist.domain.mechanism_graph import (
    GraphEdge,
    GraphLossTerm,
    GraphNode,
    GraphOutput,
    HydroGraph,
    PortSpec,
)
from hydroautoscientist.experimentation.mechanism_graph.legacy import (
    LegacyArchitectureToHydroGraph,
)
from hydroautoscientist.experimentation.module_library import ModuleRegistry


def _safe_id(module_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", str(module_id)).strip("_").lower()


class MultiConstraintGraphBuilder:
    """Build one shared data path plus registered side-constraint nodes."""

    def __init__(self, module_registry: Optional[ModuleRegistry] = None):
        self._modules = module_registry or ModuleRegistry()
        self._legacy = LegacyArchitectureToHydroGraph(self._modules)

    def build(
        self,
        *,
        architecture: Dict[str, Any],
        data_driven_module_id: str,
        physics_module_ids: Sequence[str],
        weights: Optional[Mapping[str, float]] = None,
    ) -> HydroGraph:
        unique_modules = list(dict.fromkeys(str(item) for item in physics_module_ids))
        if not unique_modules:
            raise ValueError("MultiConstraintGraphBuilder requires at least one physics module")
        if len(unique_modules) != len(physics_module_ids):
            raise ValueError("Duplicate physics modules are not allowed in one T1 graph")
        weights = dict(weights or {})

        single_graphs = [
            self._legacy.translate(
                architecture,
                module_plan={
                    "selected_data_driven_module": data_driven_module_id,
                    "selected_physics_module": module_id,
                    "selected_coupling_template": "cpl.physics_constraint_loss",
                    "selected_module_ids": [
                        data_driven_module_id,
                        module_id,
                        "cpl.physics_constraint_loss",
                    ],
                },
            )
            for module_id in unique_modules
        ]
        base = single_graphs[0].model_copy(deep=True)
        base.origin = "native"
        base.legacy_semantics_version = None
        base.metadata = {
            "construction": "registered_multi_constraint_builder",
            "physics_module_ids": unique_modules,
        }
        base.nodes = [node for node in base.nodes if node.role != "constraint"]
        constraint_ids = {
            module_id: _safe_id(module_id) for module_id in unique_modules
        }
        removed_node_ids = {
            node.node_id
            for graph in single_graphs
            for node in graph.nodes
            if node.role == "constraint"
        }
        base.edges = [
            edge
            for edge in base.edges
            if edge.source_node not in removed_node_ids and edge.target_node not in removed_node_ids
        ]
        base.outputs = [
            output
            for output in base.outputs
            if output.output_key in {"y_hat", "h_n", "c_n"}
        ]
        base.loss_terms = []

        role_nodes = {node.role: node for node in base.nodes}
        forcing = role_nodes["forcing_input"]
        data_node = role_nodes["data_driven"]
        head = role_nodes["prediction_head"]
        constraint_nodes: list[tuple[str, str, GraphNode]] = []
        for source_graph, module_id in zip(single_graphs, unique_modules):
            constraint_id = constraint_ids[module_id]
            source = next(node for node in source_graph.nodes if node.role == "constraint")
            constraint = source.model_copy(deep=True)
            constraint.node_id = f"constraint__{constraint_id}"
            constraint.slot = f"constraint:{constraint_id}"
            base.nodes.append(constraint)
            constraint_nodes.append((module_id, constraint_id, constraint))
            base.edges.extend(
                [
                    GraphEdge(
                        source_node=forcing.node_id,
                        source_port="nh_data",
                        target_node=constraint.node_id,
                        target_port="data",
                    ),
                    GraphEdge(
                        source_node=head.node_id,
                        source_port="y_hat",
                        target_node=constraint.node_id,
                        target_port="y_hat",
                    ),
                    GraphEdge(
                        source_node=data_node.node_id,
                        source_port="sequence_features",
                        target_node=constraint.node_id,
                        target_port="sequence_features",
                    ),
                ]
            )

        aggregator_inputs: dict[str, PortSpec] = {}
        aggregator_outputs: dict[str, PortSpec] = {
            "physics_penalty": PortSpec(
                name="physics_penalty",
                semantic_name="constraints__unweighted_total_penalty",
                kind="penalty",
                normalization="none",
                tensor_layout=(),
            )
        }
        aggregator = GraphNode(
            node_id="constraint_aggregator",
            module_id="op.multi_constraint_aggregator",
            node_type="operator",
            role="constraint_aggregator",
            slot="constraint_aggregator",
            inputs=aggregator_inputs,
            outputs=aggregator_outputs,
            config={"constraint_ids": list(constraint_ids.values())},
        )
        for module_id, constraint_id, constraint in constraint_nodes:
            source_penalty = constraint.outputs["physics_penalty"]
            aggregator.inputs[constraint_id] = source_penalty.model_copy(
                update={"name": constraint_id}
            )
            term_key = f"physics_penalty__{constraint_id}"
            aggregator.outputs[term_key] = source_penalty.model_copy(
                update={"name": term_key}
            )
            base.edges.append(
                GraphEdge(
                    source_node=constraint.node_id,
                    source_port="physics_penalty",
                    target_node=aggregator.node_id,
                    target_port=constraint_id,
                )
            )
            base.outputs.append(
                GraphOutput(
                    output_key=term_key,
                    node_id=aggregator.node_id,
                    port=term_key,
                )
            )
            base.loss_terms.append(
                GraphLossTerm(
                    constraint_id=constraint_id,
                    output_key=term_key,
                    weight=float(weights.get(module_id, 1.0)),
                )
            )
            for auxiliary_key in ("residual_terms", "base_flow", "recession_constant_days"):
                if auxiliary_key in constraint.outputs:
                    base.outputs.append(
                        GraphOutput(
                            output_key=f"{auxiliary_key}__{constraint_id}",
                            node_id=constraint.node_id,
                            port=auxiliary_key,
                        )
                    )
        base.nodes.append(aggregator)
        base.outputs.append(
            GraphOutput(
                output_key="physics_penalty",
                node_id=aggregator.node_id,
                port="physics_penalty",
            )
        )
        return base
