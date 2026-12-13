"""Exact registered process-chain graph expansions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ruamel.yaml import YAML

from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.domain.mechanism_graph import (
    GraphEdge,
    GraphNode,
    GraphOutput,
    HydroGraph,
    PortSpec,
    ProcessChainRegistration,
)
from hydroautoscientist.experimentation.mechanism_graph.legacy import (
    LegacyArchitectureToHydroGraph,
)
from hydroautoscientist.experimentation.module_library import ModuleRegistry


@dataclass(frozen=True)
class ProcessChainSpec:
    chain_id: str
    registration_version: str
    composite_module_id: str
    ordered_module_ids: tuple[str, ...]
    builder_id: str
    coupling_strategies: tuple[str, ...]
    flux_bindings: tuple[dict[str, str], ...]


class ProcessChainRegistry:
    """Load exact reviewed chains; arbitrary module permutations are unsupported."""

    SUPPORTED_BUILDERS = frozenset({"gr4j_production_to_muskingum_parallel_v1",
                                    "gr4j_production_partition_muskingum_v1"})

    def __init__(self, path: Optional[Path] = None):
        settings = get_settings()
        self.path = Path(
            path or settings.resolve_project_path("config/process_chain_registry.yaml")
        )
        payload = YAML(typ="safe").load(self.path.read_text(encoding="utf-8")) or {}
        self.schema_version = int(payload.get("schema_version") or 0)
        self.registry_version = str(payload.get("registry_version") or "").strip()
        if self.schema_version != 1 or not self.registry_version:
            raise ValueError("Process chain registry requires schema_version=1 and a version")
        chains: dict[str, ProcessChainSpec] = {}
        for raw in payload.get("chains", []) or []:
            spec = ProcessChainSpec(
                chain_id=str(raw.get("chain_id") or "").strip(),
                registration_version=str(raw.get("registration_version") or "").strip(),
                composite_module_id=str(raw.get("composite_module_id") or "").strip(),
                ordered_module_ids=tuple(
                    str(item).strip() for item in raw.get("ordered_module_ids", []) or []
                ),
                builder_id=str(raw.get("builder_id") or "").strip(),
                coupling_strategies=tuple(
                    str(item).strip() for item in raw.get("coupling_strategies", []) or []
                ),
                flux_bindings=tuple(
                    {str(key): str(value) for key, value in dict(item).items()}
                    for item in raw.get("flux_bindings", []) or []
                ),
            )
            if not all(
                (
                    spec.chain_id,
                    spec.registration_version,
                    spec.composite_module_id,
                    spec.builder_id,
                )
            ) or len(spec.ordered_module_ids) < 2:
                raise ValueError("Process chain registrations require full identity and two members")
            if spec.builder_id not in self.SUPPORTED_BUILDERS:
                raise ValueError(f"Unsupported process chain builder {spec.builder_id!r}")
            if spec.chain_id in chains:
                raise ValueError(f"Duplicate process chain {spec.chain_id!r}")
            chains[spec.chain_id] = spec
        self._chains = chains

    def get(self, chain_id: str) -> Optional[ProcessChainSpec]:
        return self._chains.get(str(chain_id).strip())

    def find(
        self,
        *,
        composite_module_id: str,
        coupling_strategy: str,
    ) -> Optional[ProcessChainSpec]:
        matches = [
            item
            for item in self._chains.values()
            if item.composite_module_id == composite_module_id
            and coupling_strategy in item.coupling_strategies
        ]
        if len(matches) > 1:
            raise ValueError("Multiple process chains match one composite/coupling pair")
        return matches[0] if matches else None

    def list_ids(self) -> list[str]:
        return sorted(self._chains)


def _nh_data(name: str) -> PortSpec:
    return PortSpec(
        name=name,
        semantic_name="hydrology__nh_input_dictionary",
        kind="mapping",
        normalization="mixed",
        tensor_layout=(),
    )


def _flow(name: str, semantic_name: str) -> PortSpec:
    return PortSpec(
        name=name,
        semantic_name=semantic_name,
        kind="flux",
        unit="mm/day",
        normalization="physical",
        mass_domain="water",
    )


def _state(name: str, semantic_name: str) -> PortSpec:
    return PortSpec(
        name=name,
        semantic_name=semantic_name,
        kind="state",
        unit="mixed",
        normalization="physical",
        mass_domain="water",
    )


class ProcessChainGraphBuilder:
    """Expand only registered composites whose node-level semantics are frozen."""

    def __init__(
        self,
        module_registry: Optional[ModuleRegistry] = None,
        chain_registry: Optional[ProcessChainRegistry] = None,
    ):
        self.modules = module_registry or ModuleRegistry()
        self.chains = chain_registry or ProcessChainRegistry()
        self.legacy = LegacyArchitectureToHydroGraph(self.modules)

    def build_parallel_fusion(
        self,
        *,
        chain_id: str,
        data_driven_module_id: str,
        hidden_size: int = 64,
    ) -> HydroGraph:
        spec = self.chains.get(chain_id)
        if spec is None:
            raise ValueError(f"Unregistered process chain {chain_id!r}")
        if spec.builder_id != "gr4j_production_to_muskingum_parallel_v1":
            raise ValueError(f"No fixed builder for {spec.builder_id!r}")
        expected_members = (
            "cm.gr4j_production.reference",
            "cm.differentiable_muskingum.reference",
        )
        if spec.ordered_module_ids != expected_members:
            raise ValueError("GR4J-Muskingum builder member order is not the frozen order")
        graph = self.legacy.translate(
            {
                "architecture_type": "hybrid",
                "data_driven_model": {
                    "model_type": data_driven_module_id,
                    "hidden_size": int(hidden_size),
                },
                "conceptual_model": {"model_type": spec.composite_module_id},
                "coupling": {"strategy": "parallel_fusion"},
            },
            module_plan={
                "selected_data_driven_module": data_driven_module_id,
                "selected_conceptual_module": spec.composite_module_id,
                "selected_coupling_template": "cpl.parallel_fusion",
            },
        )
        old = next(node for node in graph.nodes if node.role == "conceptual_core")
        forcing = next(node for node in graph.nodes if node.role == "forcing_input")
        old_outgoing = [edge for edge in graph.edges if edge.source_node == old.node_id]
        graph.nodes = [node for node in graph.nodes if node.node_id != old.node_id]
        graph.edges = [
            edge
            for edge in graph.edges
            if edge.source_node != old.node_id and edge.target_node != old.node_id
        ]
        graph.outputs = [
            output for output in graph.outputs if output.node_id != old.node_id
        ]

        production = GraphNode(
            node_id="process__gr4j_production",
            module_id=expected_members[0],
            node_type="process",
            role="conceptual_core",
            slot="runoff_production",
            inputs={"data": _nh_data("data")},
            outputs={
                "conceptual_state": _state(
                    "conceptual_state", "hydrology__gr4j_production_state"
                ),
                "generated_runoff": _flow(
                    "generated_runoff", "catchment__generated_runoff_flux"
                ),
            },
            config={"call_style": "single"},
            owns_processes=["production_store", "evapotranspiration", "generated_runoff"],
            exposes_extension_ports=["generated_runoff"],
        )
        injector = GraphNode(
            node_id="adapter__generated_runoff",
            module_id="op.nh_data_feature_injector",
            node_type="operator",
            role="input_adapter",
            slot="generated_runoff_to_routing",
            inputs={
                "data": _nh_data("data"),
                "feature": _flow("feature", "catchment__generated_runoff_flux"),
            },
            outputs={"data_with_feature": _nh_data("data_with_feature")},
            config={
                "call_style": "kwargs",
                "feature_name": "generated_runoff(mm/day)",
                "override_feature_names": [
                    "upstream_inflow(mm/day)",
                    "generated_runoff(mm/day)",
                ],
            },
        )
        routing = GraphNode(
            node_id="process__muskingum_routing",
            module_id=expected_members[1],
            node_type="process",
            role="routing",
            slot="channel_routing",
            inputs={"data": _nh_data("data")},
            outputs={
                "conceptual_state": _state(
                    "conceptual_state", "hydrology__muskingum_routing_state"
                ),
                "conceptual_prediction": _flow(
                    "conceptual_prediction", "basin_outlet__runoff_flux"
                ),
            },
            config={"call_style": "single"},
            owns_processes=["channel_routing"],
        )
        graph.nodes.extend([production, injector, routing])
        graph.edges.extend(
            [
                GraphEdge(
                    source_node=forcing.node_id,
                    source_port="nh_data",
                    target_node=production.node_id,
                    target_port="data",
                ),
                GraphEdge(
                    source_node=forcing.node_id,
                    source_port="nh_data",
                    target_node=injector.node_id,
                    target_port="data",
                ),
                GraphEdge(
                    source_node=production.node_id,
                    source_port="generated_runoff",
                    target_node=injector.node_id,
                    target_port="feature",
                ),
                GraphEdge(
                    source_node=injector.node_id,
                    source_port="data_with_feature",
                    target_node=routing.node_id,
                    target_port="data",
                ),
            ]
        )
        for edge in old_outgoing:
            if edge.source_port != "conceptual_prediction":
                raise ValueError(
                    f"Frozen parallel graph has unsupported conceptual edge {edge.source_port!r}"
                )
            graph.edges.append(
                edge.model_copy(
                    update={
                        "source_node": routing.node_id,
                        "source_port": "conceptual_prediction",
                    }
                )
            )
        graph.outputs.extend(
            [
                GraphOutput(
                    output_key="conceptual_prediction",
                    node_id=routing.node_id,
                    port="conceptual_prediction",
                ),
                GraphOutput(
                    output_key="conceptual_state",
                    node_id=routing.node_id,
                    port="conceptual_state",
                ),
                GraphOutput(
                    output_key="conceptual_state__gr4j_production",
                    node_id=production.node_id,
                    port="conceptual_state",
                ),
                GraphOutput(
                    output_key="generated_runoff",
                    node_id=production.node_id,
                    port="generated_runoff",
                ),
            ]
        )
        graph.origin = "native"
        graph.legacy_semantics_version = None
        graph.process_chain_registrations = [
            ProcessChainRegistration(
                chain_id=spec.chain_id,
                registration_version=spec.registration_version,
                composite_module_id=spec.composite_module_id,
                ordered_module_ids=spec.ordered_module_ids,
            )
        ]
        graph.metadata = {
            "construction": "registered_process_chain_expansion",
            "process_chain_id": spec.chain_id,
        }
        return graph
