"""Prepare ordinary graph training using the resolved architecture's NH config."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.experimentation.mechanism_graph.compiler import HydroGraphCompiler
from hydroautoscientist.experimentation.mechanism_graph.gates import build_strict_graph_validator
from hydroautoscientist.experimentation.mechanism_graph.mutations import graph_from_canonical
from hydroautoscientist.experimentation.mechanism_graph.online_preflight import build_preflight_context
from hydroautoscientist.experimentation.mechanism_graph.preflight import GraphPreflight
from hydroautoscientist.experimentation.mechanism_graph.runtime import HydroGraphRuntimeFactory
from hydroautoscientist.experimentation.mechanism_graph.search_space import validate_graph_identity
from hydroautoscientist.experimentation.module_library import get_module_registry
from hydroautoscientist.experimentation.physical_target_scaler import physical_target_scaler_scope
from hydroautoscientist.search.contracts import DataActionContext


def is_adaptive_graph(execution: Mapping[str, Any] | None) -> bool:
    return (execution or {}).get("training_policy") == "architecture_adaptive"


def prepare_native_graph_training(
    *, architecture: dict[str, Any], training_config: dict[str, Any],
    options: Mapping[str, Any], output_dir: Path,
) -> dict[str, Any]:
    """Compile current registered assets and check real configured dimensions.

    This is execution evidence, not evidence of predictive or physical benefit.
    No Parent configuration is copied and no tuning parameters are prescribed.
    """
    from hydroautoscientist.experimentation.comparison_limits import graph_within_limits
    if not graph_within_limits(architecture, options.get("comparison_graph_limits") or {}):
        raise ValueError("Graph exceeds declared comparison limits")
    graph = validate_graph_identity(architecture)
    settings = get_settings()
    modules = get_module_registry()
    validator = build_strict_graph_validator(
        module_registry=modules,
        manifest_path=settings.resolve_project_path(options.get("mechanism_manifest") or "workspace/analysis/mechanism_library/m3/stage_a_candidate_manifest.yaml"),
        contracts_path=settings.resolve_project_path(options.get("mechanism_contracts") or "workspace/analysis/mechanism_library/m3/mechanism_contracts.yaml"),
    )
    validator.require_valid(graph_from_canonical(graph))
    plan = HydroGraphCompiler(validator).compile_canonical(graph)
    cfg, batches = build_preflight_context(
        data_context=DataActionContext(
            dynamic_inputs=training_config["dynamic_inputs"],
            static_attributes=training_config.get("static_attributes") or [],
            target_variables=training_config["target_variables"],
        ),
        hidden_size=int(training_config.get("hidden_size") or 64),
        training_config=training_config,
    )
    targets = list(cfg.target_variables)
    with physical_target_scaler_scope(targets, [0.0] * len(targets), [1.0] * len(targets),
                                     source="native_graph_search_cpu_preflight"):
        report = GraphPreflight(node_factory=HydroGraphRuntimeFactory(cfg, modules)).run_scenarios(plan, batches)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "canonical_graph_ir.json").write_text(graph.model_dump_json(indent=2), encoding="utf-8")
    (output_dir / "executable_plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    (output_dir / "preflight.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    if not report.passed:
        raise ValueError("Native graph preflight failed: " + "; ".join(issue.message for issue in report.issues))
    execution = dict(architecture["hydrograph_execution"])
    execution.update({"executable_plan": plan.model_dump(mode="json"),
                      "g4_g5_preflight": report.model_dump(mode="json"),
                      "preflight_config": training_config,
                      "runtime_package_dir": str(output_dir)})
    architecture["hydrograph_execution"] = execution
    return execution
