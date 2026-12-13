"""Fixed generic executor for compiled HydroGraph plans."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping, Optional

import torch
import torch.nn as nn

from hydroautoscientist.domain.mechanism_graph import (
    ExecutableOperation,
    ExecutablePlan,
)
from hydroautoscientist.experimentation.mechanism_graph.operators import (
    build_registered_operator,
)
from hydroautoscientist.experimentation.mechanism_participation import (
    MechanismParticipationTracker,
)

try:
    from neuralhydrology.modelzoo.basemodel import BaseModel as NHBaseModel
except ModuleNotFoundError:  # pragma: no cover - only used in minimal local installs.
    class NHBaseModel(nn.Module):  # type: ignore[no-redef]
        def __init__(self, cfg: Any):
            super().__init__()
            self.cfg = cfg


NodeFactory = Callable[[dict[str, Any]], nn.Module]
Adapter = Callable[[torch.Tensor], torch.Tensor]


def select_mechanism_participation_signal(output_keys: list[str]) -> Optional[str]:
    """Choose the closest public tensor through which a graph mechanism acts."""

    available = {str(key) for key in output_keys}
    for preferred in ("physics_penalty", "conceptual_prediction", "conceptual_state"):
        if preferred in available:
            return preferred
    constraint_terms = sorted(
        key for key in available if key.startswith("physics_penalty__")
    )
    return constraint_terms[0] if constraint_terms else None


class RegisteredNodeFactory:
    """Explicit registry for module constructors; no import or LLM fallback."""

    def __init__(self, factories: Optional[Mapping[str, NodeFactory]] = None):
        self._factories: dict[str, NodeFactory] = dict(factories or {})

    def register(self, module_id: str, factory: NodeFactory) -> None:
        module_id = str(module_id).strip()
        if not module_id:
            raise ValueError("module_id must be non-empty")
        if module_id in self._factories:
            raise ValueError(f"Duplicate HydroGraph module factory {module_id!r}")
        self._factories[module_id] = factory

    def create(self, operation: ExecutableOperation) -> nn.Module:
        if operation.module_id.startswith("op."):
            return build_registered_operator(operation.module_id, operation.config)
        factory = self._factories.get(operation.module_id)
        if factory is None:
            raise KeyError(
                f"No registered HydroGraph factory for module {operation.module_id!r}"
            )
        module = factory(dict(operation.config))
        if not isinstance(module, nn.Module):
            raise TypeError(f"Factory for {operation.module_id!r} did not return nn.Module")
        return module


GLOBAL_NODE_FACTORY = RegisteredNodeFactory()


def register_hydrograph_module(module_id: str, factory: NodeFactory) -> None:
    """Register one deterministic runtime module constructor."""

    GLOBAL_NODE_FACTORY.register(module_id, factory)


class GraphExecutor(nn.Module):
    """Execute a frozen plan using registered modules and port bindings."""

    def __init__(
        self,
        plan: ExecutablePlan,
        *,
        node_factory: Optional[RegisteredNodeFactory] = None,
        adapters: Optional[Mapping[str, Adapter]] = None,
    ):
        super().__init__()
        self.plan = plan
        self._node_factory = node_factory or GLOBAL_NODE_FACTORY
        self._adapters: dict[str, Adapter] = dict(adapters or {})
        self.nodes = nn.ModuleDict()
        for operation in self.plan.operations:
            if operation.node_type == "input":
                continue
            self.nodes[operation.node_id] = self._node_factory.create(operation)

    def forward(self, data: Any) -> dict[str, Any]:
        values: MutableMapping[tuple[str, str], Any] = {}
        for operation in self.plan.operations:
            if operation.node_type == "input":
                self._execute_input(operation, data, values)
                continue
            inputs = self._bind_inputs(operation, values)
            result = self._call_node(self.nodes[operation.node_id], operation, inputs)
            outputs = self._normalize_outputs(operation, result)
            for port, value in outputs.items():
                self._check_runtime_value(operation.node_id, port, value)
                values[(operation.node_id, port)] = value

        public: dict[str, Any] = {}
        for output in self.plan.outputs:
            key = (output.node_id, output.port)
            if key not in values:
                raise KeyError(
                    f"Execution plan did not produce public output {output.output_key!r} "
                    f"from {output.node_id}.{output.port}"
                )
            public[output.output_key] = values[key]
        return public

    def _execute_input(
        self,
        operation: ExecutableOperation,
        data: Any,
        values: MutableMapping[tuple[str, str], Any],
    ) -> None:
        if not operation.output_ports:
            raise ValueError(f"Input node {operation.node_id!r} has no output ports")
        for port in operation.output_ports:
            if port == "nh_data":
                values[(operation.node_id, port)] = data
            elif isinstance(data, Mapping) and port in data:
                values[(operation.node_id, port)] = data[port]
            else:
                raise KeyError(
                    f"Input node {operation.node_id!r} cannot resolve graph input {port!r}"
                )

    def _bind_inputs(
        self,
        operation: ExecutableOperation,
        values: Mapping[tuple[str, str], Any],
    ) -> dict[str, Any]:
        inputs: dict[str, Any] = {}
        for binding in operation.bindings:
            source_key = (binding.source_node, binding.source_port)
            if source_key not in values:
                raise KeyError(
                    f"Missing value for {binding.source_node}.{binding.source_port} "
                    f"while binding {operation.node_id}.{binding.input_port}"
                )
            value = values[source_key]
            if binding.adapter_id:
                adapter = self._adapters.get(binding.adapter_id)
                if adapter is None:
                    raise KeyError(f"Runtime adapter {binding.adapter_id!r} is not registered")
                value = adapter(value)
            inputs[binding.input_port] = value
        return inputs

    @staticmethod
    def _call_node(
        module: nn.Module,
        operation: ExecutableOperation,
        inputs: dict[str, Any],
    ) -> Any:
        call_style = str(operation.config.get("call_style") or "kwargs").strip().lower()
        if call_style == "kwargs":
            return module(**inputs)
        if call_style == "mapping":
            return module(inputs)
        if call_style == "single":
            if len(inputs) != 1:
                raise ValueError(
                    f"single call_style requires one input; got {sorted(inputs)}"
                )
            return module(next(iter(inputs.values())))
        raise ValueError(f"Unsupported node call_style {call_style!r}")

    @staticmethod
    def _normalize_outputs(
        operation: ExecutableOperation,
        result: Any,
    ) -> dict[str, Any]:
        if isinstance(result, Mapping):
            missing = [port for port in operation.output_ports if port not in result]
            if missing:
                raise KeyError(
                    f"Node {operation.node_id!r} did not return output ports {missing}"
                )
            return {port: result[port] for port in operation.output_ports}
        if len(operation.output_ports) == 1:
            return {operation.output_ports[0]: result}
        if isinstance(result, (list, tuple)) and len(result) == len(operation.output_ports):
            return dict(zip(operation.output_ports, result))
        raise TypeError(
            f"Node {operation.node_id!r} must return a mapping or exactly "
            f"{len(operation.output_ports)} ordered values"
        )

    @staticmethod
    def _check_runtime_value(node_id: str, port: str, value: Any) -> None:
        if torch.is_tensor(value) and not torch.isfinite(value).all():
            raise FloatingPointError(f"Non-finite tensor from {node_id}.{port}")


def _load_plan(value: Any) -> ExecutablePlan:
    if isinstance(value, ExecutablePlan):
        return value
    if isinstance(value, Mapping):
        return ExecutablePlan.model_validate(value)
    if isinstance(value, (str, Path)):
        path = Path(value)
        return ExecutablePlan.model_validate_json(path.read_text(encoding="utf-8"))
    raise TypeError("hydrograph_executable_plan must be a plan, mapping or JSON path")


class CompositeHydroModel(NHBaseModel):
    """NH-compatible fixed model that delegates computation to GraphExecutor."""

    module_parts = ["graph_executor"]

    def __init__(
        self,
        cfg: Any,
        *,
        plan: Optional[ExecutablePlan] = None,
        node_factory: Optional[RegisteredNodeFactory] = None,
        adapters: Optional[Mapping[str, Adapter]] = None,
    ):
        super().__init__(cfg=cfg)
        raw_plan = plan if plan is not None else getattr(cfg, "hydrograph_executable_plan", None)
        if raw_plan is None:
            raise ValueError("CompositeHydroModel requires hydrograph_executable_plan")
        if node_factory is None:
            from hydroautoscientist.experimentation.mechanism_graph.runtime import (
                HydroGraphRuntimeFactory,
            )

            node_factory = HydroGraphRuntimeFactory(cfg)
        resolved_plan = _load_plan(raw_plan)
        self.graph_executor = GraphExecutor(
            resolved_plan,
            node_factory=node_factory,
            adapters=adapters,
        )
        self._mechanism_signal_key = select_mechanism_participation_signal(
            [output.output_key for output in resolved_plan.outputs]
        )
        self._mechanism_participation = (
            MechanismParticipationTracker(
                cfg,
                mechanism=f"hydrograph:{resolved_plan.canonical_graph_hash}",
                signal=self._mechanism_signal_key,
            )
            if self._mechanism_signal_key is not None
            else None
        )

    def forward(self, data: Any) -> dict[str, Any]:
        outputs = self.graph_executor(data)
        if self._mechanism_participation is not None:
            signal = outputs.get(self._mechanism_signal_key)
            if torch.is_tensor(signal):
                outputs[self._mechanism_signal_key] = (
                    self._mechanism_participation.record(signal)
                )
        return outputs
