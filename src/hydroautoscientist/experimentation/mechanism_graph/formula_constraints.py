"""Registered incremental formula constraints for existing mechanism graphs."""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Sequence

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
from hydroautoscientist.experimentation.mechanism_graph.multi_constraints import (
    MultiConstraintGraphBuilder,
)
from hydroautoscientist.experimentation.module_library import ModuleRegistry


def _safe_id(module_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", str(module_id)).strip("_").lower()


class FormulaConstraintGraphAugmenter:
    """Add formula loss nodes without changing the Parent prediction path."""

    SUPPORTED_PARENT_TEMPLATES = frozenset(
        {"T0a", "T1", "T2a", "T2b", "T3a", "T3b"}
    )

    def __init__(self, module_registry: Optional[ModuleRegistry] = None):
        self.modules = module_registry or ModuleRegistry()
        self.legacy = LegacyArchitectureToHydroGraph(self.modules)
        self.multi_constraints = MultiConstraintGraphBuilder(self.modules)

    def add(
        self,
        parent_graph: HydroGraph,
        *,
        physics_module_ids: Sequence[str],
        weights: Optional[Mapping[str, float]] = None,
        hidden_size: int = 64,
    ) -> HydroGraph:
        requested = [str(item).strip() for item in physics_module_ids if str(item).strip()]
        if not requested:
            raise ValueError("At least one formula constraint module is required")
        if len(requested) != len(set(requested)):
            raise ValueError("Duplicate formula constraints are not allowed")
        if parent_graph.template_id not in self.SUPPORTED_PARENT_TEMPLATES:
            raise ValueError(
                f"Template {parent_graph.template_id!r} has no registered formula-constraint augmentation"
            )
        data_node = self._one_role(parent_graph, "data_driven")
        existing_modules = [
            node.module_id for node in parent_graph.nodes if node.role == "constraint"
        ]
        all_modules = list(dict.fromkeys([*existing_modules, *requested]))
        if len(all_modules) != len(existing_modules) + len(requested):
            duplicate = sorted(set(existing_modules).intersection(requested))
            raise ValueError(
                "Formula constraint is already present: " + ", ".join(duplicate)
            )
        if parent_graph.template_id == "T0a":
            architecture = {
                "architecture_type": "physics_guided",
                "data_driven_model": {
                    "model_type": data_node.module_id,
                    "hidden_size": int(hidden_size),
                },
                "coupling": {"strategy": "physics_constraint_loss"},
            }
            return self.multi_constraints.build(
                architecture=architecture,
                data_driven_module_id=data_node.module_id,
                physics_module_ids=all_modules,
                weights=weights,
            )

        graph = parent_graph.model_copy(deep=True)
        forcing = self._one_role(graph, "forcing_input")
        data_node = self._one_role(graph, "data_driven")
        feature_node, feature_port = self._sequence_feature_source(graph)
        prediction_output = next(
            (item for item in graph.outputs if item.output_key == "y_hat"), None
        )
        if prediction_output is None:
            raise ValueError("Parent graph does not expose y_hat")
        prediction_node = next(
            node for node in graph.nodes if node.node_id == prediction_output.node_id
        )
        prediction_port = prediction_node.outputs[prediction_output.port]

        removed_ids = {
            node.node_id
            for node in graph.nodes
            if node.role in {"constraint", "constraint_aggregator"}
        }
        old_weight_by_constraint = {
            term.constraint_id: term.weight for term in graph.loss_terms
        }
        old_adaptive_by_constraint = {
            term.constraint_id: term.adaptive for term in graph.loss_terms
        }
        graph.nodes = [node for node in graph.nodes if node.node_id not in removed_ids]
        graph.edges = [
            edge
            for edge in graph.edges
            if edge.source_node not in removed_ids and edge.target_node not in removed_ids
        ]
        graph.outputs = [
            output for output in graph.outputs if output.node_id not in removed_ids
        ]
        graph.loss_terms = [
            term
            for term in graph.loss_terms
            if term.constraint_id not in {_safe_id(item) for item in existing_modules}
        ]
        graph.origin = "native"
        graph.legacy_semantics_version = None
        graph.metadata = {
            **dict(graph.metadata),
            "formula_constraint_augmentation": {
                "physics_module_ids": all_modules,
                "prediction_domain": prediction_port.normalization,
            },
        }

        constraint_nodes: list[tuple[str, str, GraphNode]] = []
        for module_id in all_modules:
            constraint_id = _safe_id(module_id)
            constraint = self._constraint_node(
                data_driven_module_id=data_node.module_id,
                physics_module_id=module_id,
                hidden_size=hidden_size,
            )
            constraint.node_id = f"constraint__{constraint_id}"
            constraint.slot = f"constraint:{constraint_id}"
            constraint.inputs["y_hat"] = prediction_port.model_copy(
                update={"name": "y_hat"}
            )
            constraint.inputs["sequence_features"] = feature_port.model_copy(
                update={"name": "sequence_features"}
            )
            constraint.config["prediction_domain"] = (
                "physical"
                if prediction_port.normalization == "physical"
                else "standardized"
            )
            graph.nodes.append(constraint)
            constraint_nodes.append((module_id, constraint_id, constraint))
            graph.edges.extend(
                [
                    GraphEdge(
                        source_node=forcing.node_id,
                        source_port="nh_data",
                        target_node=constraint.node_id,
                        target_port="data",
                    ),
                    GraphEdge(
                        source_node=prediction_node.node_id,
                        source_port=prediction_output.port,
                        target_node=constraint.node_id,
                        target_port="y_hat",
                    ),
                    GraphEdge(
                        source_node=feature_node.node_id,
                        source_port=feature_port.name,
                        target_node=constraint.node_id,
                        target_port="sequence_features",
                    ),
                ]
            )

        aggregator = self._aggregator(constraint_nodes)
        graph.nodes.append(aggregator)
        requested_weights = dict(weights or {})
        for module_id, constraint_id, constraint in constraint_nodes:
            graph.edges.append(
                GraphEdge(
                    source_node=constraint.node_id,
                    source_port="physics_penalty",
                    target_node=aggregator.node_id,
                    target_port=constraint_id,
                )
            )
            term_key = f"physics_penalty__{constraint_id}"
            graph.outputs.append(
                GraphOutput(
                    output_key=term_key,
                    node_id=aggregator.node_id,
                    port=term_key,
                )
            )
            graph.loss_terms.append(
                GraphLossTerm(
                    constraint_id=constraint_id,
                    output_key=term_key,
                    adaptive=old_adaptive_by_constraint.get(constraint_id, False),
                    weight=float(
                        requested_weights.get(
                            module_id,
                            old_weight_by_constraint.get(constraint_id, 1.0),
                        )
                    ),
                )
            )
            for key in ("residual_terms", "base_flow", "recession_constant_days"):
                if key in constraint.outputs:
                    graph.outputs.append(
                        GraphOutput(
                            output_key=f"{key}__{constraint_id}",
                            node_id=constraint.node_id,
                            port=key,
                        )
                    )
        graph.outputs.append(
            GraphOutput(
                output_key="physics_penalty",
                node_id=aggregator.node_id,
                port="physics_penalty",
            )
        )
        return graph

    def _constraint_node(
        self,
        *,
        data_driven_module_id: str,
        physics_module_id: str,
        hidden_size: int,
    ) -> GraphNode:
        source = self.legacy.translate(
            {
                "architecture_type": "physics_guided",
                "data_driven_model": {
                    "model_type": data_driven_module_id,
                    "hidden_size": int(hidden_size),
                },
                "coupling": {"strategy": "physics_constraint_loss"},
            },
            module_plan={
                "selected_data_driven_module": data_driven_module_id,
                "selected_physics_module": physics_module_id,
                "selected_coupling_template": "cpl.physics_constraint_loss",
            },
        )
        return next(node for node in source.nodes if node.role == "constraint").model_copy(
            deep=True
        )

    @staticmethod
    def _one_role(graph: HydroGraph, role: str) -> GraphNode:
        nodes = [node for node in graph.nodes if node.role == role]
        if len(nodes) != 1:
            raise ValueError(f"Expected exactly one {role!r} node; found {len(nodes)}")
        return nodes[0]

    @staticmethod
    def _sequence_feature_source(graph: HydroGraph) -> tuple[GraphNode, PortSpec]:
        sources = [
            (node, port)
            for node in graph.nodes
            for port in node.outputs.values()
            if port.name == "sequence_features"
        ]
        if len(sources) != 1:
            raise ValueError(
                "Formula constraints require exactly one reusable sequence_features output"
            )
        return sources[0]

    @staticmethod
    def _aggregator(
        constraints: Sequence[tuple[str, str, GraphNode]],
    ) -> GraphNode:
        inputs: dict[str, PortSpec] = {}
        outputs: dict[str, PortSpec] = {
            "physics_penalty": PortSpec(
                name="physics_penalty",
                semantic_name="constraints__unweighted_total_penalty",
                kind="penalty",
                normalization="none",
                tensor_layout=(),
            )
        }
        ids: list[str] = []
        for _, constraint_id, node in constraints:
            ids.append(constraint_id)
            penalty = node.outputs["physics_penalty"]
            inputs[constraint_id] = penalty.model_copy(update={"name": constraint_id})
            key = f"physics_penalty__{constraint_id}"
            outputs[key] = penalty.model_copy(update={"name": key})
        return GraphNode(
            node_id="constraint_aggregator",
            module_id="op.multi_constraint_aggregator",
            node_type="operator",
            role="constraint_aggregator",
            slot="constraint_aggregator",
            inputs=inputs,
            outputs=outputs,
            config={"constraint_ids": ids},
        )
