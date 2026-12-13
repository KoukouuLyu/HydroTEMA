"""Deterministic NH runtime packages for validated HydroGraph candidates."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from ruamel.yaml import YAML

from hydroautoscientist.domain.mechanism_graph import (
    CandidateGraph,
    ExecutablePlan,
    GraphPreflightReport,
)
from hydroautoscientist.experimentation.mechanism_graph.compiler import (
    HydroGraphCompiler,
)
from hydroautoscientist.experimentation.mechanism_graph.validator import GraphValidator


def write_hydrograph_runtime_package(
    *,
    candidate: CandidateGraph,
    validator: GraphValidator,
    preflight: GraphPreflightReport,
    output_dir: Path,
    schedule_id: str,
    shared_parent_id: str,
    parent_architecture: Mapping[str, Any],
    parent_training_config: Mapping[str, Any] | None = None,
    depth: int,
) -> dict[str, Any]:
    """Freeze graph, plan, wrapper identity, and formal HAS architecture."""

    if candidate.preflight_status != "passed" or not candidate.preflight_evidence_ref:
        raise PermissionError("runtime package requires a passed G4/G5 candidate")
    if not preflight.passed:
        raise PermissionError("runtime package requires a passed preflight report")
    graph_hash = candidate.graph.canonical_graph_hash
    if preflight.canonical_graph_hash != graph_hash:
        raise ValueError("preflight graph hash differs from CandidateGraph")
    if not dict(parent_training_config or {}):
        raise ValueError(
            "runtime package requires the exact Parent training config snapshot"
        )
    plan = HydroGraphCompiler(validator=validator).compile_canonical(candidate.graph)
    if plan.canonical_graph_hash != graph_hash:
        raise ValueError("compiled plan graph hash differs from CandidateGraph")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    graph_path = output_dir / "canonical_graph_ir.json"
    plan_path = output_dir / "executable_plan.json"
    preflight_path = output_dir / "g4_g5_preflight.json"
    graph_path.write_text(candidate.graph.model_dump_json(indent=2), encoding="utf-8")
    plan_path.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    preflight_path.write_text(preflight.model_dump_json(indent=2), encoding="utf-8")

    class_name = "HASGraphModel_" + graph_hash[:12]
    model_name = "has_graph_" + graph_hash[:16]
    wrapper_code = render_hydrograph_model_wrapper(plan=plan, class_name=class_name)
    wrapper_path = output_dir / "model_wrapper.py"
    wrapper_path.write_text(wrapper_code, encoding="utf-8")

    architecture = deepcopy(dict(parent_architecture or {}))
    if isinstance(architecture.get("architecture"), dict):
        body = dict(architecture["architecture"])
        architecture = {**architecture, "architecture": body}
    else:
        body = architecture
    body["architecture_type"] = "hybrid"
    body["model_name"] = model_name
    body["requires_custom_model"] = True
    body["canonical_graph_hash"] = graph_hash
    module_plan = dict(body.get("module_plan") or {})
    module_plan.update(
        {
            "generation_mode": "hydrograph_compiled",
            "assembly_capability": "hydrograph_compiled",
            "selected_module_ids": list(candidate.implementation_module_ids),
            "missing_module_ids": [],
        }
    )
    body["module_plan"] = module_plan
    execution = {
        "schema_version": 1,
        "schedule_id": str(schedule_id),
        "shared_parent_id": str(shared_parent_id),
        "candidate_graph_id": candidate.candidate_graph_id,
        "parent_graph_hash": candidate.parent_graph_hash,
        "canonical_graph_hash": graph_hash,
        "mutation_id": candidate.mutation_id,
        "action_family": candidate.action_family,
        "depth": int(depth),
        "model_name": model_name,
        "class_name": class_name,
        "canonical_graph_ir": candidate.graph.model_dump(mode="json"),
        "executable_plan": plan.model_dump(mode="json"),
        "g4_g5_preflight": preflight.model_dump(mode="json"),
        "parent_training_config": deepcopy(dict(parent_training_config or {})),
        "runtime_package_dir": str(output_dir),
        "wrapper_path": str(wrapper_path),
        "fresh_training_required": True,
        "test_access": "forbidden",
    }
    body["hydrograph_execution"] = execution
    architecture["model_name"] = model_name
    architecture["requires_custom_model"] = True
    architecture["canonical_graph_hash"] = graph_hash
    architecture["hydrograph_execution"] = execution
    architecture["module_plan"] = module_plan

    manifest = {
        "schema_version": 1,
        "status": "ready_for_g6_or_full_training",
        "candidate_graph_id": candidate.candidate_graph_id,
        "canonical_graph_hash": graph_hash,
        "parent_graph_hash": candidate.parent_graph_hash,
        "schedule_id": schedule_id,
        "shared_parent_id": shared_parent_id,
        "depth": int(depth),
        "model_name": model_name,
        "class_name": class_name,
        "graph_path": str(graph_path),
        "plan_path": str(plan_path),
        "preflight_path": str(preflight_path),
        "wrapper_path": str(wrapper_path),
        "training_run": 0,
        "new_epochs": 0,
        "test_access": "forbidden",
    }
    (output_dir / "runtime_package_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    yaml = YAML()
    yaml.default_flow_style = False
    with (output_dir / "architecture.yaml").open("w", encoding="utf-8") as handle:
        yaml.dump(architecture, handle)
    return {"architecture": architecture, "manifest": manifest}


def render_hydrograph_model_wrapper(
    *,
    plan: ExecutablePlan,
    class_name: str,
) -> str:
    """Embed one immutable plan so concurrent tasks never share a path/env var."""

    if not class_name.isidentifier():
        raise ValueError(f"Invalid HydroGraph class name {class_name!r}")
    encoded = json.dumps(
        plan.model_dump(mode="json"),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f'''from __future__ import annotations

from hydroautoscientist.domain.mechanism_graph import ExecutablePlan
from hydroautoscientist.experimentation.mechanism_graph.executor import CompositeHydroModel


_PLAN = ExecutablePlan.model_validate_json({encoded!r})


class {class_name}(CompositeHydroModel):
    module_parts = ["graph_executor"]

    def __init__(self, cfg):
        super().__init__(cfg=cfg, plan=_PLAN)

    def forward(self, data):
        return super().forward(data)
'''


def hydrograph_publication_report(execution: Mapping[str, Any]) -> dict[str, Any]:
    """Translate graph preflight evidence to ModelRegistrar's publication schema."""

    preflight = dict(execution.get("g4_g5_preflight") or {})
    graph_hash = str(execution.get("canonical_graph_hash") or "")
    if preflight.get("status") != "passed":
        raise PermissionError("HydroGraph wrapper publication requires passed G4/G5")
    if str(preflight.get("canonical_graph_hash") or "") != graph_hash:
        raise ValueError("HydroGraph publication preflight hash mismatch")
    return {
        "status": "passed",
        "issues": [],
        "blueprint": None,
        "hydrograph": {
            "canonical_graph_hash": graph_hash,
            "candidate_graph_id": execution.get("candidate_graph_id"),
            "schedule_id": execution.get("schedule_id"),
        },
        "preflight": {
            "status": "passed",
            "issues": [],
            "gate_scope": ["G0", "G1", "G2", "G3", "G4", "G5"],
            "canonical_graph_hash": graph_hash,
            "output_shapes": dict(preflight.get("output_shapes") or {}),
            "gradient_norms": dict(preflight.get("gradient_norms") or {}),
        },
    }


def patch_hydrograph_training_config(
    config_path: Path,
    *,
    execution: Mapping[str, Any],
    forbidden_test_basin_file: Path,
) -> dict[str, Any]:
    """Pin model, regularization, fresh training, and fail-closed test access."""

    yaml = YAML(typ="safe")
    path = Path(config_path)
    config = yaml.load(path.read_text(encoding="utf-8")) or {}
    plan = ExecutablePlan.model_validate(execution.get("executable_plan") or {})
    expected_hash = str(execution.get("canonical_graph_hash") or "")
    if plan.canonical_graph_hash != expected_hash:
        raise ValueError("HydroGraph config plan hash mismatch")
    config["model"] = str(execution.get("model_name") or "")
    config["checkpoint_path"] = None
    config["test_basin_file"] = str(Path(forbidden_test_basin_file))
    regularization = [
        {
            "name": "physics_term",
            "output_key": term.output_key,
            "weight": float(term.weight),
        }
        for term in plan.loss_terms
    ]
    if execution.get("training_policy") == "architecture_adaptive":
        from hydroautoscientist.experimentation.nh_physics_regularization import _parse_regularization_item

        parsed = [_parse_regularization_item(item) for item in config.get("regularization") or []]
        aggregate = next((value for name, value in parsed if name == "physics_penalty"), execution.get("default_physics_weight"))
        per_output = {value["output_key"]: value.get("weight", 1.0) for name, value in parsed
                      if name == "physics_term" and isinstance(value, dict)}
        for entry, term in zip(regularization, plan.loss_terms):
            if term.output_key in per_output:
                entry["weight"] = deepcopy(per_output[term.output_key])
            elif aggregate is not None:
                weight = deepcopy(aggregate)
                if isinstance(weight, dict):
                    weight["initial_weight"] = float(weight.get("initial_weight", 0.1)) * float(term.weight)
                else:
                    weight = float(weight) * float(term.weight)
                    if term.adaptive:
                        weight = {"mode": "adaptive", "initial_weight": weight}
                entry["weight"] = weight
            elif term.adaptive:
                entry["weight"] = {"mode": "adaptive", "initial_weight": float(term.weight)}
        # Keep unrelated regularizers; avoid counting both aggregate and terms.
        regularization.extend([[name, value] for name, value in parsed
                               if name not in {"physics_penalty", "physics_term"}])
    if regularization:
        config["regularization"] = regularization
    else:
        config.pop("regularization", None)
    writer = YAML()
    writer.default_flow_style = False
    with path.open("w", encoding="utf-8") as handle:
        writer.dump(config, handle)
    return {
        "canonical_graph_hash": expected_hash,
        "model_name": config["model"],
        "checkpoint_path": None,
        "regularization": regularization,
        "test_basin_file": config["test_basin_file"],
        "test_access": "forbidden_fail_closed",
    }
