"""Registered liquid-precipitation insertion before a rainfall-runoff process."""

from __future__ import annotations

from hydroautoscientist.domain.mechanism_graph import GraphEdge, GraphNode, GraphOutput, HydroGraph, PortSpec


SNOW_MODULE = "cm.snow_process.reference"
# These branches consume liquid precipitation without an internal snow store.
# HBV is deliberately absent: its own snow partition must not be applied twice.
LIQUID_PRECIPITATION_TARGETS = frozenset({
    "cm.gr4j_production.reference", "cm.gr4j.reference", "cm.xaj.reference",
})
# Residual T4 seeds currently use a legacy-only, unbounded addition. Keep that
# restriction until a native residual contract is explicitly adopted.
SNOW_INPUT_TEMPLATES = frozenset({"T2a", "T2b", "T3a", "T3b"})


def prepend_snow_liquid_input(parent: HydroGraph) -> HydroGraph:
    """Keep the neural and downstream routing paths; transform physical rainfall.

    The existing snow branch's conceptual_prediction is rainfall plus actual
    melt (mm/day), as defined in its module contract. Only the chosen production
    branch sees this substituted input. All original neural forcings remain.
    """
    if parent.template_id not in SNOW_INPUT_TEMPLATES:
        raise ValueError("Snow forcing insertion requires a registered neural-process coupling")
    if any(node.module_id == SNOW_MODULE or node.role == "snow_process" for node in parent.nodes):
        raise ValueError("A snow process is already present")
    targets = [node for node in parent.nodes
               if node.role == "conceptual_core" and node.module_id in LIQUID_PRECIPITATION_TARGETS]
    if len(targets) != 1:
        raise ValueError("Snow insertion requires one registered liquid-precipitation consumer")
    target = targets[0]
    forcing = next(node for node in parent.nodes if node.role == "forcing_input")
    old_inputs = [edge for edge in parent.edges if edge.target_node == target.node_id and edge.target_port == "data"]
    if len(old_inputs) != 1 or old_inputs[0].source_node != forcing.node_id:
        raise ValueError("The production input is already transformed; no duplicate forcing insertion")
    graph = parent.model_copy(deep=True)
    mapping = lambda name: PortSpec(name=name, semantic_name="hydrology__nh_input_dictionary",
                                    kind="mapping", normalization="mixed", tensor_layout=())
    flux = lambda name: PortSpec(name=name, semantic_name="catchment__liquid_precipitation_flux",
                                 kind="flux", unit="mm/day", normalization="physical", mass_domain="water")
    snow = GraphNode(
        node_id="process__snow_liquid_input", module_id=SNOW_MODULE,
        node_type="process", role="snow_process", slot="snow_before_production",
        inputs={"data": mapping("data")},
        outputs={"conceptual_prediction": flux("conceptual_prediction"),
                 "conceptual_state": PortSpec(name="conceptual_state", semantic_name="hydrology__snow_process_state",
                                               kind="state", unit="mixed", normalization="physical", mass_domain="water")},
        config={"call_style": "single"}, owns_processes=["snow_accumulation", "snow_melt"],
        exposes_extension_ports=["conceptual_prediction"],
    )
    injector = GraphNode(
        node_id="adapter__liquid_precipitation", module_id="op.nh_data_feature_injector",
        node_type="operator", role="input_adapter", slot="liquid_precipitation_to_production",
        inputs={"data": mapping("data"), "feature": flux("feature")},
        outputs={"data_with_feature": mapping("data_with_feature")},
        config={"call_style": "kwargs", "feature_name": "prcp(mm/day)",
                "override_feature_names": ["prcp(mm/day)", "total_precipitation_sum"]},
    )
    graph.nodes.extend([snow, injector])
    graph.edges = [edge for edge in graph.edges if edge != old_inputs[0]]
    graph.edges.extend([
        GraphEdge(source_node=forcing.node_id, source_port=old_inputs[0].source_port, target_node=snow.node_id, target_port="data"),
        GraphEdge(source_node=forcing.node_id, source_port=old_inputs[0].source_port, target_node=injector.node_id, target_port="data"),
        GraphEdge(source_node=snow.node_id, source_port="conceptual_prediction", target_node=injector.node_id, target_port="feature"),
        GraphEdge(source_node=injector.node_id, source_port="data_with_feature", target_node=target.node_id, target_port="data"),
    ])
    graph.outputs.extend([
        GraphOutput(output_key="snow_liquid_input", node_id=snow.node_id, port="conceptual_prediction"),
        GraphOutput(output_key="snow_process_state", node_id=snow.node_id, port="conceptual_state"),
    ])
    graph.origin = "native"
    graph.legacy_semantics_version = None
    return graph


def remove_snow_liquid_input(parent: HydroGraph) -> HydroGraph:
    """Undo the registered forcing insertion while preserving downstream paths."""
    snow = [node for node in parent.nodes if node.role == "snow_process" and node.module_id == SNOW_MODULE]
    adapters = [node for node in parent.nodes if node.slot == "liquid_precipitation_to_production"
                and node.module_id == "op.nh_data_feature_injector"]
    if len(snow) != 1 or len(adapters) != 1:
        raise ValueError("Require one registered snow forcing insertion to remove")
    snow, adapter = snow[0], adapters[0]
    incoming = [edge for edge in parent.edges if edge.target_node == adapter.node_id and edge.target_port == "data"]
    outgoing = [edge for edge in parent.edges if edge.source_node == adapter.node_id]
    snow_edges = [edge for edge in parent.edges if edge.source_node == snow.node_id]
    if (len(incoming) != 1 or len(outgoing) != 1 or len(snow_edges) != 1
            or snow_edges[0].target_node != adapter.node_id
            or snow_edges[0].target_port != "feature"):
        raise ValueError("Snow insertion has additional dependencies; cannot remove it alone")
    graph = parent.model_copy(deep=True)
    removed = {snow.node_id, adapter.node_id}
    graph.nodes = [node for node in graph.nodes if node.node_id not in removed]
    graph.edges = [edge for edge in graph.edges if edge.source_node not in removed and edge.target_node not in removed]
    graph.edges.append(GraphEdge(source_node=incoming[0].source_node, source_port=incoming[0].source_port,
                                 target_node=outgoing[0].target_node, target_port=outgoing[0].target_port))
    graph.outputs = [output for output in graph.outputs if output.node_id not in removed]
    graph.origin = "native"
    graph.legacy_semantics_version = None
    return graph


def preserve_snow_liquid_input(parent: HydroGraph, replacement: HydroGraph) -> HydroGraph:
    """Retain an existing upstream snow process across a compatible core edit."""
    if not any(node.role == "snow_process" for node in parent.nodes):
        return replacement
    # Verify that the upstream wiring is the registered, reversible transform.
    remove_snow_liquid_input(parent)
    graph = prepend_snow_liquid_input(replacement)
    for node in graph.nodes:
        if node.role == "snow_process" or node.slot == "liquid_precipitation_to_production":
            original = next(item for item in parent.nodes
                            if item.module_id == node.module_id and item.slot == node.slot)
            node.config = original.model_copy(deep=True).config
    return graph
