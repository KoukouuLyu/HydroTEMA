"""Deterministic translation of existing single-coupling architectures to HydroGraph."""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

from ruamel.yaml import YAML

from hydroautoscientist.domain.architecture_semantics import canonical_component_token
from hydroautoscientist.domain.mechanism_graph import (
    GraphEdge,
    GraphLossTerm,
    GraphNode,
    GraphOutput,
    HydroGraph,
    PortSpec,
)
from hydroautoscientist.experimentation.module_library import ModuleRegistry


LEGACY_SEMANTICS_VERSION = "legacy-renderer-semantics-v1"
LEGACY_COUPLING_STRATEGIES = frozenset(
    {
        "residual_correction",
        "parallel_fusion",
        "serial_cascade",
        "differentiable_embedding",
        "dynamic_parameterization",
        "physics_constraint_loss",
    }
)


def _port(
    name: str,
    semantic_name: str,
    kind: str,
    *,
    unit: str = "1",
    normalization: str = "physical",
    mass_domain: Optional[str] = None,
    layout: Iterable[str] = ("batch", "time", "feature"),
    optional: bool = False,
) -> PortSpec:
    return PortSpec(
        name=name,
        semantic_name=semantic_name,
        kind=kind,
        unit=unit,
        normalization=normalization,
        mass_domain=mass_domain,
        tensor_layout=tuple(layout),
        optional=optional,
    )


def _nh_data(name: str = "nh_data") -> PortSpec:
    return _port(
        name,
        "hydrology__nh_input_dictionary",
        "mapping",
        normalization="mixed",
        layout=(),
    )


def _features(name: str = "sequence_features") -> PortSpec:
    return _port(
        name,
        "model__sequence_features",
        "feature",
        normalization="standardized",
    )


def _embedded_features(name: str = "embedded_forcing") -> PortSpec:
    return _port(
        name,
        "model__embedded_forcing",
        "feature",
        normalization="standardized",
        layout=("time", "batch", "feature"),
    )


def _recurrent_feature(name: str) -> PortSpec:
    return _port(
        name,
        f"model__{name}",
        "feature",
        normalization="none",
        layout=("batch", "layer", "feature"),
        optional=True,
    )


def _conceptual_state(name: str = "conceptual_state") -> PortSpec:
    return _port(
        name,
        "hydrology__conceptual_state_vector",
        "state",
        unit="mixed",
        normalization="physical",
        mass_domain="water",
    )


def _physical_flow(name: str, semantic_name: str = "basin_outlet__runoff_flux") -> PortSpec:
    return _port(
        name,
        semantic_name,
        "flux",
        unit="mm/day",
        normalization="physical",
        mass_domain="water",
    )


def _standardized_flow(name: str) -> PortSpec:
    return _port(
        name,
        "basin_outlet__standardized_runoff",
        "target",
        unit="standardized(Q)",
        normalization="standardized",
        mass_domain="water",
    )


class _GraphBuilder:
    def __init__(self, template_id: str, strategy: str, module_plan: Dict[str, Any]):
        self.graph = HydroGraph(
            template_id=template_id,
            origin="legacy_import",
            legacy_semantics_version=LEGACY_SEMANTICS_VERSION,
            metadata={
                "legacy_coupling_strategy": strategy,
                "selected_module_ids": list(
                    module_plan.get("selected_module_ids")
                    or module_plan.get("selected_modules")
                    or []
                ),
            },
        )

    def node(self, **kwargs: Any) -> GraphNode:
        node = GraphNode(**kwargs)
        self.graph.nodes.append(node)
        return node

    def edge(
        self,
        source: GraphNode,
        source_port: str,
        target: GraphNode,
        target_port: str,
        adapter_id: Optional[str] = None,
    ) -> None:
        self.graph.edges.append(
            GraphEdge(
                source_node=source.node_id,
                source_port=source_port,
                target_node=target.node_id,
                target_port=target_port,
                adapter_id=adapter_id,
            )
        )

    def output(self, key: str, node: GraphNode, port: str) -> None:
        self.graph.outputs.append(GraphOutput(output_key=key, node_id=node.node_id, port=port))


class LegacyArchitectureToHydroGraph:
    """Translate frozen current architecture semantics without LLM intervention."""

    def __init__(self, module_registry: Optional[ModuleRegistry] = None):
        self._modules = module_registry or ModuleRegistry()

    def translate(
        self,
        architecture: Dict[str, Any],
        *,
        module_plan: Optional[Dict[str, Any]] = None,
    ) -> HydroGraph:
        body = self._body(architecture)
        plan = dict(
            module_plan
            or body.get("module_plan")
            or architecture.get("module_plan")
            or self._modules.build_module_plan(architecture)
        )
        family = canonical_component_token(
            body.get("architecture_family")
            or body.get("architecture_type")
            or body.get("type")
            or "pure_data_driven"
        )
        coupling = dict(body.get("coupling") or {})
        strategy = canonical_component_token(
            coupling.get("strategy")
            or body.get("coupling_strategy")
            or plan.get("coupling_strategy")
            or ""
        )

        if not strategy and family == "pure_data_driven":
            return self._pure_data(plan)
        if not strategy and family == "pure_conceptual":
            return self._pure_conceptual(plan)
        if strategy not in LEGACY_COUPLING_STRATEGIES:
            raise ValueError(f"Unsupported legacy coupling strategy {strategy!r}")

        translators = {
            "residual_correction": self._residual_correction,
            "parallel_fusion": self._parallel_fusion,
            "serial_cascade": self._serial_cascade,
            "differentiable_embedding": self._differentiable_embedding,
            "dynamic_parameterization": self._dynamic_parameterization,
            "physics_constraint_loss": self._physics_constraint_loss,
        }
        return translators[strategy](body, plan)

    @staticmethod
    def _body(architecture: Dict[str, Any]) -> Dict[str, Any]:
        nested = architecture.get("architecture")
        return dict(nested) if isinstance(nested, dict) else dict(architecture)

    @staticmethod
    def _module_id(plan: Dict[str, Any], field: str, fallback: str) -> str:
        return str(plan.get(field) or fallback).strip()

    @staticmethod
    def _input_node(builder: _GraphBuilder) -> GraphNode:
        return builder.node(
            node_id="forcing",
            module_id="builtin.graph_input",
            node_type="input",
            role="forcing_input",
            slot="forcing",
            outputs={"nh_data": _nh_data()},
        )

    @staticmethod
    def _hidden_size(body: Dict[str, Any]) -> int:
        data = body.get("data_driven_model") or {}
        return int(data.get("hidden_size") or body.get("hidden_size") or 64)

    def _conceptual_contract(self, plan: Dict[str, Any]) -> tuple[int, int]:
        module_id = self._module_id(
            plan, "selected_conceptual_module", "legacy.conceptual.unknown"
        )
        module = self._modules.get_module(module_id)
        output = dict(module.output_contract) if module is not None else {}
        return int(output.get("state_size") or 5), int(output.get("parameter_count") or 0)

    def _constraint_name(self, module_id: str) -> str:
        root = self._modules.get_module_asset_path(module_id)
        if root is None or not (root / "spec.yaml").is_file():
            return "water_balance_conservation"
        payload = YAML(typ="safe").load((root / "spec.yaml").read_text(encoding="utf-8")) or {}
        return str(
            payload.get("constraint_name")
            or payload.get("equation_id")
            or "water_balance_conservation"
        ).strip()

    @staticmethod
    def _input_embedding(builder: _GraphBuilder) -> GraphNode:
        return builder.node(
            node_id="input_embedding",
            module_id="runtime.nh_input_layer",
            node_type="operator",
            role="input_adapter",
            slot="input_embedding",
            inputs={"nh_data": _nh_data()},
            outputs={"embedded_forcing": _embedded_features()},
            config={"call_style": "single"},
        )

    def _data_node(self, builder: _GraphBuilder, plan: Dict[str, Any], *, direct_y: bool = False) -> GraphNode:
        outputs = {"y_hat": _standardized_flow("y_hat")} if direct_y else {
            "sequence_features": _features(),
            "h_n": _recurrent_feature("h_n"),
            "c_n": _recurrent_feature("c_n"),
        }
        inputs = {"nh_data": _nh_data()} if direct_y else {
            "embedded_forcing": _embedded_features()
        }
        return builder.node(
            node_id="data_driven",
            module_id=self._module_id(
                plan, "selected_data_driven_module", "legacy.data_driven.unknown"
            ),
            node_type="data_driven",
            role="data_driven",
            slot="data_driven",
            inputs=inputs,
            outputs=outputs,
            config={"call_style": "single"},
        )

    def _conceptual_node(
        self,
        builder: _GraphBuilder,
        plan: Dict[str, Any],
        *,
        dynamic: bool = False,
    ) -> GraphNode:
        inputs = {"data": _nh_data("data")}
        if dynamic:
            inputs["dynamic_parameter_logits"] = _port(
                "dynamic_parameter_logits",
                "model__conceptual_parameter_logits",
                "parameter",
                normalization="none",
            )
        conceptual_module_id = self._module_id(
            plan, "selected_conceptual_module", "legacy.conceptual.unknown"
        )
        outputs = {
            "conceptual_state": _conceptual_state(),
            "conceptual_prediction": _physical_flow("conceptual_prediction"),
            "base_flow": _physical_flow("base_flow", "basin_outlet__baseflow_flux"),
        }
        module = self._modules.get_module(conceptual_module_id)
        declared_outputs = set(
            (module.output_contract if module is not None else {}).get(
                "expected_outputs", []
            )
            or []
        )
        if dynamic or "conceptual_parameters" in declared_outputs:
            outputs["conceptual_parameters"] = _port(
                "conceptual_parameters",
                "model__decoded_conceptual_parameters",
                "parameter",
                normalization="physical",
            )
        return builder.node(
            node_id="conceptual",
            module_id=conceptual_module_id,
            node_type="conceptual",
            role="conceptual_core",
            slot="conceptual_core",
            inputs=inputs,
            outputs=outputs,
            config={
                "call_style": "kwargs" if dynamic else "single",
                # In the frozen dynamic-parameterization semantics, the
                # controller logits replace the conceptual branch's static
                # global parameters. Those dormant parameters therefore do
                # not participate in this particular graph by design.
                "gradient_required": not dynamic,
            },
        )

    def _prediction_head(
        self,
        builder: _GraphBuilder,
        *,
        node_id: str,
        input_name: str,
        input_port: PortSpec,
        output_name: str,
        output_port: PortSpec,
        role: str = "prediction_head",
        n_in: int = 64,
        apply_dropout: bool = True,
    ) -> GraphNode:
        return builder.node(
            node_id=node_id,
            module_id="runtime.nh_prediction_head",
            node_type="operator",
            role=role,
            slot=node_id,
            inputs={input_name: input_port},
            outputs={output_name: output_port},
            config={
                "call_style": "single",
                "n_in": int(n_in),
                "output_key": output_name,
                "apply_dropout": bool(apply_dropout),
            },
        )

    def _pure_data(self, plan: Dict[str, Any]) -> HydroGraph:
        builder = _GraphBuilder("T0a", "", plan)
        forcing = self._input_node(builder)
        data = self._data_node(builder, plan, direct_y=True)
        builder.edge(forcing, "nh_data", data, "nh_data")
        builder.output("y_hat", data, "y_hat")
        return builder.graph

    def native_data_graph(self, module_plan: Dict[str, Any], *, hidden_size: int = 64) -> HydroGraph:
        """Expose the reusable neural branch with its actual input and head nodes."""
        builder = _GraphBuilder("T0a", "", module_plan)
        forcing = self._input_node(builder)
        embedding = self._input_embedding(builder)
        data = self._data_node(builder, module_plan)
        head = self._prediction_head(
            builder, node_id="prediction_head", input_name="sequence_features",
            input_port=_features(), output_name="y_hat",
            output_port=_standardized_flow("y_hat"),
            n_in=hidden_size,
        )
        builder.edge(forcing, "nh_data", embedding, "nh_data")
        builder.edge(embedding, "embedded_forcing", data, "embedded_forcing")
        builder.edge(data, "sequence_features", head, "sequence_features")
        builder.output("y_hat", head, "y_hat")
        return builder.graph

    def _pure_conceptual(self, plan: Dict[str, Any]) -> HydroGraph:
        builder = _GraphBuilder("T0b", "", plan)
        forcing = self._input_node(builder)
        conceptual = self._conceptual_node(builder, plan)
        builder.edge(forcing, "nh_data", conceptual, "data")
        builder.output("y_hat", conceptual, "conceptual_prediction")
        builder.output("conceptual_state", conceptual, "conceptual_state")
        builder.output("conceptual_prediction", conceptual, "conceptual_prediction")
        return builder.graph

    def _residual_correction(self, body: Dict[str, Any], plan: Dict[str, Any]) -> HydroGraph:
        builder = _GraphBuilder("T4", "residual_correction", plan)
        forcing = self._input_node(builder)
        embedding = self._input_embedding(builder)
        data = self._data_node(builder, plan)
        conceptual = self._conceptual_node(builder, plan)
        residual = self._prediction_head(
            builder,
            node_id="residual_head",
            input_name="sequence_features",
            input_port=_features(),
            output_name="residual",
            output_port=_physical_flow("residual", "model__runoff_residual_flux"),
            n_in=self._hidden_size(body),
        )
        merge = builder.node(
            node_id="residual_merge",
            module_id="op.residual_merge",
            node_type="operator",
            role="residual_merge",
            slot="prediction_merge",
            inputs={
                "physical_prediction": _physical_flow("physical_prediction"),
                "residual": _physical_flow("residual", "model__runoff_residual_flux"),
            },
            outputs={"y_hat": _physical_flow("y_hat")},
            config={"merge_mode": "legacy_unbounded_addition"},
        )
        builder.edge(forcing, "nh_data", embedding, "nh_data")
        builder.edge(embedding, "embedded_forcing", data, "embedded_forcing")
        builder.edge(forcing, "nh_data", conceptual, "data")
        builder.edge(data, "sequence_features", residual, "sequence_features")
        builder.edge(conceptual, "conceptual_prediction", merge, "physical_prediction")
        builder.edge(residual, "residual", merge, "residual")
        builder.output("y_hat", merge, "y_hat")
        builder.output("h_n", data, "h_n")
        builder.output("c_n", data, "c_n")
        builder.output("conceptual_state", conceptual, "conceptual_state")
        builder.output("base_flow", conceptual, "base_flow")
        builder.output("conceptual_prediction", conceptual, "conceptual_prediction")
        return builder.graph

    def _parallel_fusion(self, body: Dict[str, Any], plan: Dict[str, Any]) -> HydroGraph:
        builder = _GraphBuilder("T3a", "parallel_fusion", plan)
        forcing = self._input_node(builder)
        embedding = self._input_embedding(builder)
        data = self._data_node(builder, plan)
        conceptual = self._conceptual_node(builder, plan)
        concat = builder.node(
            node_id="prediction_concat",
            module_id="op.tensor_concat",
            node_type="operator",
            role="prediction_concat",
            slot="prediction_concat",
            inputs={
                "neural_features": _features("neural_features"),
                "conceptual_prediction": _physical_flow("conceptual_prediction"),
            },
            outputs={
                "fused_features": _port(
                    "fused_features",
                    "model__prediction_fusion_features",
                    "feature",
                    unit="mixed",
                    normalization="mixed",
                )
            },
            config={"input_order": ["neural_features", "conceptual_prediction"]},
        )
        head = self._prediction_head(
            builder,
            node_id="fusion_head",
            input_name="fused_features",
            input_port=concat.outputs["fused_features"].model_copy(update={"name": "fused_features"}),
            output_name="fusion_prediction",
            output_port=_physical_flow("fusion_prediction"),
            n_in=self._hidden_size(body) + 1,
        )
        fusion = builder.node(
            node_id="prediction_fusion",
            module_id="op.learnable_convex_fusion",
            node_type="operator",
            role="prediction_fusion",
            slot="prediction_fusion",
            inputs={
                "fusion_prediction": _physical_flow("fusion_prediction"),
                "conceptual_prediction": _physical_flow("conceptual_prediction"),
            },
            outputs={"y_hat": _physical_flow("y_hat")},
            config={"initial_raw_weight": 0.5},
        )
        builder.edge(forcing, "nh_data", embedding, "nh_data")
        builder.edge(embedding, "embedded_forcing", data, "embedded_forcing")
        builder.edge(forcing, "nh_data", conceptual, "data")
        builder.edge(data, "sequence_features", concat, "neural_features")
        builder.edge(conceptual, "conceptual_prediction", concat, "conceptual_prediction")
        builder.edge(concat, "fused_features", head, "fused_features")
        builder.edge(head, "fusion_prediction", fusion, "fusion_prediction")
        builder.edge(conceptual, "conceptual_prediction", fusion, "conceptual_prediction")
        builder.output("y_hat", fusion, "y_hat")
        builder.output("h_n", data, "h_n")
        builder.output("c_n", data, "c_n")
        builder.output("conceptual_state", conceptual, "conceptual_state")
        builder.output("base_flow", conceptual, "base_flow")
        builder.output("conceptual_prediction", conceptual, "conceptual_prediction")
        return builder.graph

    def _serial_cascade(self, body: Dict[str, Any], plan: Dict[str, Any]) -> HydroGraph:
        builder = _GraphBuilder("T2b", "serial_cascade", plan)
        forcing = self._input_node(builder)
        conceptual = self._conceptual_node(builder, plan)
        embedding = self._input_embedding(builder)
        embedding_batch = builder.node(
            node_id="embedding_to_batch_first",
            module_id="op.tensor_transpose",
            node_type="operator",
            role="input_adapter",
            slot="embedding_to_batch_first",
            inputs={"tensor": _embedded_features("tensor")},
            outputs={"embedded_forcing_batch": _features("embedded_forcing_batch")},
            config={"dim0": 0, "dim1": 1},
        )
        concat = builder.node(
            node_id="state_concat",
            module_id="op.tensor_concat",
            node_type="operator",
            role="state_concat",
            slot="state_concat",
            inputs={
                "embedded_forcing": _features("embedded_forcing"),
                "conceptual_state": _conceptual_state(),
            },
            outputs={
                "conditioned_features": _port(
                    "conditioned_features",
                    "model__conceptual_conditioned_features",
                    "feature",
                    unit="mixed",
                    normalization="mixed",
                )
            },
            config={"input_order": ["embedded_forcing", "conceptual_state"]},
        )
        data = builder.node(
            node_id="data_driven",
            module_id=self._module_id(
                plan, "selected_data_driven_module", "legacy.data_driven.unknown"
            ),
            node_type="data_driven",
            role="data_driven",
            slot="data_driven",
            inputs={
                "conditioned_sequence": _port(
                    "conditioned_sequence",
                    "model__conceptual_conditioned_sequence",
                    "feature",
                    unit="mixed",
                    normalization="mixed",
                    layout=("time", "batch", "feature"),
                )
            },
            outputs={
                "sequence_features": _features(),
                "h_n": _recurrent_feature("h_n"),
                "c_n": _recurrent_feature("c_n"),
            },
            config={
                "call_style": "single",
                "input_size_extra": self._conceptual_contract(plan)[0],
            },
        )
        conditioned_sequence = builder.node(
            node_id="conditioned_to_sequence_first",
            module_id="op.tensor_transpose",
            node_type="operator",
            role="input_adapter",
            slot="conditioned_to_sequence_first",
            inputs={
                "tensor": concat.outputs["conditioned_features"].model_copy(
                    update={"name": "tensor"}
                )
            },
            outputs={
                "conditioned_sequence": data.inputs["conditioned_sequence"].model_copy(
                    update={"name": "conditioned_sequence"}
                )
            },
            config={"dim0": 0, "dim1": 1},
        )
        head = self._prediction_head(
            builder,
            node_id="prediction_head",
            input_name="sequence_features",
            input_port=_features(),
            output_name="y_hat",
            output_port=_standardized_flow("y_hat"),
            n_in=self._hidden_size(body),
            apply_dropout=False,
        )
        builder.edge(forcing, "nh_data", conceptual, "data")
        builder.edge(forcing, "nh_data", embedding, "nh_data")
        builder.edge(embedding, "embedded_forcing", embedding_batch, "tensor")
        builder.edge(embedding_batch, "embedded_forcing_batch", concat, "embedded_forcing")
        builder.edge(conceptual, "conceptual_state", concat, "conceptual_state")
        builder.edge(concat, "conditioned_features", conditioned_sequence, "tensor")
        builder.edge(conditioned_sequence, "conditioned_sequence", data, "conditioned_sequence")
        builder.edge(data, "sequence_features", head, "sequence_features")
        builder.output("y_hat", head, "y_hat")
        builder.output("h_n", data, "h_n")
        builder.output("c_n", data, "c_n")
        builder.output("conceptual_state", conceptual, "conceptual_state")
        builder.output("base_flow", conceptual, "base_flow")
        builder.output("conceptual_prediction", conceptual, "conceptual_prediction")
        return builder.graph

    def _differentiable_embedding(
        self, body: Dict[str, Any], plan: Dict[str, Any]
    ) -> HydroGraph:
        builder = _GraphBuilder("T3b", "differentiable_embedding", plan)
        forcing = self._input_node(builder)
        embedding = self._input_embedding(builder)
        data = self._data_node(builder, plan)
        conceptual = self._conceptual_node(builder, plan)
        state_size, _ = self._conceptual_contract(plan)
        projection = builder.node(
            node_id="state_projection",
            module_id="op.state_projection",
            node_type="operator",
            role="state_projection",
            slot="state_projection",
            inputs={"state": _conceptual_state("state")},
            outputs={
                "projected_state": _port(
                    "projected_state",
                    "model__projected_conceptual_state",
                    "feature",
                    normalization="none",
                )
            },
            config={
                "in_features": state_size,
                "out_features": self._hidden_size(body),
                "activation": "tanh",
            },
        )
        concat = builder.node(
            node_id="state_feature_concat",
            module_id="op.tensor_concat",
            node_type="operator",
            role="state_feature_concat",
            slot="state_feature_concat",
            inputs={
                "sequence_features": _features(),
                "projected_state": projection.outputs["projected_state"].model_copy(
                    update={"name": "projected_state"}
                ),
            },
            outputs={
                "fused_features": _port(
                    "fused_features",
                    "model__state_embedded_features",
                    "feature",
                    normalization="none",
                )
            },
            config={"input_order": ["sequence_features", "projected_state"]},
        )
        head = self._prediction_head(
            builder,
            node_id="prediction_head",
            input_name="fused_features",
            input_port=concat.outputs["fused_features"].model_copy(update={"name": "fused_features"}),
            output_name="y_hat",
            output_port=_standardized_flow("y_hat"),
            n_in=self._hidden_size(body) * 2,
        )
        builder.edge(forcing, "nh_data", embedding, "nh_data")
        builder.edge(embedding, "embedded_forcing", data, "embedded_forcing")
        builder.edge(forcing, "nh_data", conceptual, "data")
        builder.edge(conceptual, "conceptual_state", projection, "state")
        builder.edge(data, "sequence_features", concat, "sequence_features")
        builder.edge(projection, "projected_state", concat, "projected_state")
        builder.edge(concat, "fused_features", head, "fused_features")
        builder.output("y_hat", head, "y_hat")
        builder.output("h_n", data, "h_n")
        builder.output("c_n", data, "c_n")
        builder.output("conceptual_state", conceptual, "conceptual_state")
        builder.output("base_flow", conceptual, "base_flow")
        builder.output("conceptual_prediction", conceptual, "conceptual_prediction")
        return builder.graph

    def _dynamic_parameterization(
        self, body: Dict[str, Any], plan: Dict[str, Any]
    ) -> HydroGraph:
        builder = _GraphBuilder("T2a", "dynamic_parameterization", plan)
        forcing = self._input_node(builder)
        embedding = self._input_embedding(builder)
        data = self._data_node(builder, plan)
        conceptual = self._conceptual_node(builder, plan, dynamic=True)
        _, parameter_count = self._conceptual_contract(plan)
        if parameter_count <= 0:
            raise ValueError(
                "Dynamic parameterization requires a conceptual module with parameter_count"
            )
        parameter_head = builder.node(
            node_id="parameter_head",
            module_id="op.conceptual_parameter_head",
            node_type="parameter_head",
            role="parameter_head",
            slot="conceptual_parameter_head",
            inputs={"sequence_features": _features()},
            outputs={
                "parameter_logits": _port(
                    "parameter_logits",
                    "model__conceptual_parameter_logits",
                    "parameter",
                    normalization="none",
                )
            },
            config={
                "hidden_size": self._hidden_size(body),
                "parameter_count": parameter_count,
            },
        )
        builder.edge(forcing, "nh_data", embedding, "nh_data")
        builder.edge(embedding, "embedded_forcing", data, "embedded_forcing")
        builder.edge(data, "sequence_features", parameter_head, "sequence_features")
        builder.edge(forcing, "nh_data", conceptual, "data")
        builder.edge(parameter_head, "parameter_logits", conceptual, "dynamic_parameter_logits")
        builder.output("y_hat", conceptual, "conceptual_prediction")
        builder.output("h_n", data, "h_n")
        builder.output("c_n", data, "c_n")
        builder.output("conceptual_state", conceptual, "conceptual_state")
        builder.output("base_flow", conceptual, "base_flow")
        builder.output("conceptual_prediction", conceptual, "conceptual_prediction")
        builder.output("conceptual_parameters", conceptual, "conceptual_parameters")
        builder.output("parameter_logits", parameter_head, "parameter_logits")
        return builder.graph

    def _physics_constraint_loss(
        self, body: Dict[str, Any], plan: Dict[str, Any]
    ) -> HydroGraph:
        builder = _GraphBuilder("T1", "physics_constraint_loss", plan)
        forcing = self._input_node(builder)
        embedding = self._input_embedding(builder)
        data = self._data_node(builder, plan)
        head = self._prediction_head(
            builder,
            node_id="prediction_head",
            input_name="sequence_features",
            input_port=_features(),
            output_name="y_hat",
            output_port=_standardized_flow("y_hat"),
            n_in=self._hidden_size(body),
        )
        physics_module_id = self._module_id(
            plan, "selected_physics_module", "legacy.physics.unknown"
        )
        constraint_name = self._constraint_name(physics_module_id)
        constraint_id = physics_module_id.replace(".", "_")
        constraint_outputs = {
            "physics_penalty": _port(
                "physics_penalty",
                f"constraint__{constraint_id}__penalty",
                "penalty",
                normalization="none",
                layout=(),
            )
        }
        if constraint_name in {
            "water_balance_residual.storage_conservation",
            "momentum_conservation_kinematic_wave",
        }:
            constraint_outputs["residual_terms"] = _port(
                "residual_terms",
                f"constraint__{constraint_id}__residual_terms",
                "diagnostic",
                normalization="none",
                layout=(),
            )
        if constraint_name == "baseflow_separation_recession":
            constraint_outputs["base_flow"] = _physical_flow(
                "base_flow", "basin_outlet__baseflow_flux"
            )
            constraint_outputs["recession_constant_days"] = _port(
                "recession_constant_days",
                "constraint__baseflow_recession_constant",
                "parameter",
                unit="day",
                normalization="physical",
                layout=(),
            )
        constraint = builder.node(
            node_id="constraint",
            module_id=physics_module_id,
            node_type="constraint",
            role="constraint",
            slot=f"constraint:{constraint_id}",
            inputs={
                "data": _nh_data("data"),
                "y_hat": _standardized_flow("y_hat"),
                "sequence_features": _features(),
            },
            outputs=constraint_outputs,
            config={
                "call_style": "kwargs",
                "constraint_name": constraint_name,
                "legacy_coupling_module": self._module_id(
                    plan,
                    "selected_coupling_template",
                    "cpl.physics_constraint_loss",
                ),
            },
        )
        builder.edge(forcing, "nh_data", embedding, "nh_data")
        builder.edge(embedding, "embedded_forcing", data, "embedded_forcing")
        builder.edge(data, "sequence_features", head, "sequence_features")
        builder.edge(forcing, "nh_data", constraint, "data")
        builder.edge(head, "y_hat", constraint, "y_hat")
        builder.edge(data, "sequence_features", constraint, "sequence_features")
        builder.output("y_hat", head, "y_hat")
        builder.output("h_n", data, "h_n")
        builder.output("c_n", data, "c_n")
        builder.output("physics_penalty", constraint, "physics_penalty")
        for auxiliary_key in ("residual_terms", "base_flow", "recession_constant_days"):
            if auxiliary_key in constraint.outputs:
                builder.output(auxiliary_key, constraint, auxiliary_key)
        builder.graph.loss_terms.append(
            GraphLossTerm(
                constraint_id=constraint_id,
                output_key="physics_penalty",
                weight=1.0,
            )
        )
        return builder.graph
