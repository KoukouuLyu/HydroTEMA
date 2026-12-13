"""An explicit conservative split before routing, using existing process nodes.

The neural network controls where generated water goes, not an extra discharge
added at the outlet. This does not establish catchment-wide physical validity.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
from torch import nn

from hydroautoscientist.domain.mechanism_graph import GraphEdge, GraphNode, GraphOutput, HydroGraph, PortSpec
from hydroautoscientist.experimentation.module_library import ModuleRegistry
from hydroautoscientist.experimentation.mechanism_graph.legacy import _standardized_flow
from hydroautoscientist.experimentation.physical_target_scaler import require_physical_target_scaler
from hydroautoscientist.experimentation.mechanism_graph.process_chains import (
    ProcessChainGraphBuilder, _flow,
)


class ConservativeFluxPartition(nn.Module):
    """Allocate a nonnegative physical flux without adding or discarding water."""

    def __init__(self, mode: str = "dynamic", initial_fraction: float = 0.9):
        super().__init__()
        if mode not in {"dynamic", "learned_constant", "all_routed"}:
            raise ValueError("Unknown flux partition controller")
        if not 0 < initial_fraction < 1:
            raise ValueError("initial_fraction must be strictly between zero and one")
        self.mode = mode
        raw = torch.tensor(math.log(initial_fraction / (1 - initial_fraction)))
        if mode == "learned_constant":
            self.raw_fraction = nn.Parameter(raw)
        else:
            self.register_buffer("raw_fraction", raw)

    def forward(self, flux: torch.Tensor, logits: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if flux.ndim != 3 or flux.shape[-1] != 1:
            raise ValueError("Flux must be [batch, time, 1]")
        if torch.any(flux < 0):
            raise ValueError("A water partition cannot accept negative inflow")
        if self.mode == "dynamic":
            if logits is None or logits.shape != flux.shape:
                raise ValueError("Dynamic allocation requires one logit per input flux")
            fraction = torch.sigmoid(logits + self.raw_fraction)
        elif logits is not None:
            raise ValueError("Static allocation must not silently ignore neural logits")
        elif self.mode == "all_routed":
            fraction = torch.ones_like(flux)
        else:
            fraction = torch.sigmoid(self.raw_fraction).expand_as(flux)
        routed = fraction * flux
        return {"routed_inflow": routed, "direct_flow": flux - routed,
                "routing_fraction": fraction}


class PhysicalFluxMerge(nn.Module):
    def __init__(self, output_domain: str = "physical", target_variables: list[str] | None = None):
        super().__init__()
        if output_domain not in {"physical", "standardized"}:
            raise ValueError("Unknown physical merge output domain")
        self.output_domain = output_domain
        if output_domain == "standardized":
            center, scale = require_physical_target_scaler(SimpleNamespace(target_variables=target_variables))
            self.register_buffer("target_center", torch.tensor(center).view(1, 1, -1), persistent=False)
            self.register_buffer("target_scale", torch.tensor(scale).view(1, 1, -1), persistent=False)

    def forward(self, direct_flow: torch.Tensor, routed_flow: torch.Tensor) -> dict[str, torch.Tensor]:
        if direct_flow.shape != routed_flow.shape:
            raise ValueError("Both water branches must use the same batch/time layout")
        physical = direct_flow + routed_flow
        prediction = physical
        if self.output_domain == "standardized":
            if physical.shape[-1] != self.target_center.shape[-1]:
                raise ValueError("Physical output width does not match the training target scaler")
            prediction = (physical - self.target_center) / self.target_scale
        return {"y_hat": prediction, "physical_runoff": physical}


def build_flux_partition_graph(*, module_registry: ModuleRegistry, data_driven_module_id: str,
                               mode: str = "dynamic", hidden_size: int = 64) -> HydroGraph:
    """Reuse the registered production and routing chain with a declared fork.

    Static and all-routed graphs are explicit physical controls without unused
    neural branches. No old composite-parity claim is inherited by this graph.
    """
    if mode not in {"dynamic", "learned_constant", "all_routed"}:
        raise ValueError("Unknown flux partition controller")
    builder = ProcessChainGraphBuilder(module_registry=module_registry)
    graph = builder.build_parallel_fusion(chain_id="chain.gr4j_production_muskingum.v1",
        data_driven_module_id=data_driven_module_id, hidden_size=hidden_size)
    spec = builder.chains.get("chain.gr4j_partition_muskingum.v1")
    if spec is None:
        raise ValueError("The partitioned process chain must be registered")
    production = next(n for n in graph.nodes if n.role == "conceptual_core")
    routing = next(n for n in graph.nodes if n.role == "routing")
    neural = next(n for n in graph.nodes if n.role == "data_driven")
    incoming = next(e for e in graph.edges if e.source_node == production.node_id
                    and e.source_port == "generated_runoff")
    logit_port = PortSpec(name="logits", semantic_name="routing__allocation_logit",
                         kind="parameter", normalization="none")
    splitter = GraphNode(node_id="routing_allocation", module_id="op.conservative_flux_partition",
        node_type="operator", role="flow_partition", slot="routing_allocation",
        inputs={"flux": _flow("flux", "catchment__generated_runoff_flux"),
                **({"logits": logit_port} if mode == "dynamic" else {})},
        outputs={"routed_inflow": _flow("routed_inflow", "catchment__generated_runoff_flux"),
                 "direct_flow": _flow("direct_flow", "basin_outlet__runoff_flux"),
                 "routing_fraction": PortSpec(name="routing_fraction", semantic_name="routing__water_fraction",
                                               kind="parameter", normalization="none")},
        config={"mode":mode, "initial_fraction":0.9, "call_style":"kwargs"},
        owns_processes=["generated_water_partition"])
    merge = GraphNode(node_id="outlet_water_sum", module_id="op.physical_flux_merge",
        node_type="operator", role="flow_merge", slot="outlet_water_sum",
        inputs={"direct_flow":_flow("direct_flow", "basin_outlet__runoff_flux"),
                "routed_flow":_flow("routed_flow", "basin_outlet__runoff_flux")},
        outputs={"y_hat":_standardized_flow("y_hat"),
                 "physical_runoff":_flow("physical_runoff", "basin_outlet__runoff_flux")},
        config={"call_style":"kwargs", "output_domain":"standardized"})
    graph.nodes.extend([splitter,merge])
    graph.edges.remove(incoming)
    graph.edges.extend([
        GraphEdge(source_node=production.node_id,source_port="generated_runoff",
                  target_node=splitter.node_id,target_port="flux"),
        incoming.model_copy(update={"source_node":splitter.node_id,"source_port":"routed_inflow"}),
        GraphEdge(source_node=splitter.node_id,source_port="direct_flow",
                  target_node=merge.node_id,target_port="direct_flow"),
        GraphEdge(source_node=routing.node_id,source_port="conceptual_prediction",
                  target_node=merge.node_id,target_port="routed_flow"),
    ])
    if mode == "dynamic":
        head = GraphNode(node_id="allocation_parameter_head",module_id="op.conceptual_parameter_head",
            node_type="parameter_head",role="parameter_head",slot="routing_allocation_logit",
            inputs={"sequence_features":neural.outputs["sequence_features"].model_copy(update={"name":"sequence_features"})},
            outputs={"logits":logit_port},config={"hidden_size":hidden_size,"parameter_count":1})
        graph.nodes.append(head)
        graph.edges.extend([
            GraphEdge(source_node=neural.node_id,source_port="sequence_features",
                      target_node=head.node_id,target_port="sequence_features"),
            GraphEdge(source_node=head.node_id,source_port="logits",
                      target_node=splitter.node_id,target_port="logits"),
        ])
    graph.outputs = [GraphOutput(output_key=key,node_id=node,port=port) for key,node,port in [
        ("y_hat",merge.node_id,"y_hat"),
        ("physical_runoff",merge.node_id,"physical_runoff"),
        ("generated_runoff",production.node_id,"generated_runoff"),
        ("routed_inflow",splitter.node_id,"routed_inflow"),
        ("direct_flow",splitter.node_id,"direct_flow"),
        ("routing_fraction",splitter.node_id,"routing_fraction"),
        ("routing_flow",routing.node_id,"conceptual_prediction"),
        ("production_state",production.node_id,"conceptual_state"),
        ("routing_state",routing.node_id,"conceptual_state"),
    ]]
    # Remove the old unconstrained prediction/fusion head, including dormant NN
    # nodes from the physical controls. Keep only ancestors of declared outputs.
    retained = {row.node_id for row in graph.outputs}
    while True:
        expanded = retained | {e.source_node for e in graph.edges if e.target_node in retained}
        if expanded == retained:
            break
        retained = expanded
    graph.nodes = [n for n in graph.nodes if n.node_id in retained]
    graph.edges = [e for e in graph.edges if e.source_node in retained and e.target_node in retained]
    graph.template_id = "T2c"
    graph.origin = "native"
    graph.process_chain_registrations = [graph.process_chain_registrations[0].model_copy(update={
        "chain_id":spec.chain_id,"registration_version":spec.registration_version})]
    graph.metadata = {"construction":"conservative_internal_flux_partition_v1","controller":mode,
                      "scope":"split mass identity only; original routing numerics and physical limits remain"}
    return graph
