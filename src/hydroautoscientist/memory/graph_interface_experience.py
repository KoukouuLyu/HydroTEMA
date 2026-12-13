"""Describe a narrowly verified physical-output constraint insertion.

This identifies an operation across output heads, not equal effects across
architectures. The existing constraint converts standardized Q to physical Q.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from typing import Any, Mapping


def outlet_constraint_interface(parent: Mapping[str, Any], child: Mapping[str, Any],
                                edit: Mapping[str, Any]) -> dict[str, Any]:
    def graph(architecture):
        return architecture.get("canonical_graph_ir") or (architecture.get("hydrograph_execution") or {}).get("canonical_graph_ir") or {}

    before, after = graph(parent), graph(child)
    modules = sorted(tuple(item) for item in edit.get("added_modules") or [])
    expected = sorted([("constraint", "phy.water_balance.constraint"),
                       ("constraint_aggregator", "op.multi_constraint_aggregator")])
    if (modules != expected or edit.get("removed_modules") or edit.get("removed_connections")
            or before.get("loss_terms")):
        return {}
    outputs = [out for out in after.get("outputs", []) if out["output_key"] == "y_hat"]
    if len(outputs) != 1:
        return {}
    nodes = {node["node_id"]: node for node in after["nodes"]}
    output = outputs[0]
    producer = nodes[output["node_id"]]
    constraints = [node for node in nodes.values() if node["module_id"] == "phy.water_balance.constraint"]
    if len(constraints) != 1:
        return {}
    constraint = constraints[0]
    edges = [edge for edge in after["edges"] if edge["target_node"] == constraint["node_id"] and edge["target_port"] == "y_hat"]
    if len(edges) != 1 or (edges[0]["source_node"], edges[0]["source_port"]) != (output["node_id"], output["port"]):
        return {}  # Internal storage/flux penalties are different operations.
    port = producer["outputs"][output["port"]]
    domain = port.get("normalization")
    known = {"physical": ("basin_outlet__runoff_flux", "mm/day"),
             "standardized": ("basin_outlet__standardized_runoff", "standardized(Q)")}
    if (domain not in known or (port.get("semantic_name"), port.get("unit")) != known[domain]
            or port.get("mass_domain") != "water"
            or constraint["config"].get("prediction_domain") != domain
            or constraint["config"].get("constraint_name") != "water_balance_conservation"):
        return {}
    # Keep every other connection and module in the operation signature.
    operation = deepcopy(dict(edit))
    operation.pop("template_change", None)
    operation["added_connections"] = [
        ["exported_outlet_prediction", "existing", "physical_Q", *edge[3:]]
        if edge[0] == producer["role"] and edge[2] == output["port"] and tuple(edge[4:]) == ("phy.water_balance.constraint", "y_hat")
        else list(edge) for edge in operation["added_connections"]
    ]
    operation["added_connections"].sort()
    operation["constraint_function"] = constraint["config"]["constraint_name"]
    operation["constraint_source_hash"] = constraint.get("source_hash")
    operation["outlet_contract"] = {"physical_unit": "mm/day", "time_scale": port["time_scale"],
                                    "tensor_layout": port["tensor_layout"], "mass_domain": "water"}
    digest = hashlib.sha256(json.dumps(operation, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"interface_edit_key": digest, "interface_edit": operation,
            "interface_evidence": {"exported_output": output, "producer_role": producer["role"],
                                   "prediction_port": port, "constraint_config": constraint["config"],
                                   "conversion": "LegacyPhysicsConstraintNode._physical_target; inverse NH train scaler only for standardized inputs"},
            "interface_boundary": "Same outlet water-balance proxy penalty insertion; parent graph, basin, training service and effect remain distinct. No unique physical attribution."}
