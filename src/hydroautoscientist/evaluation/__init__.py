"""Evaluator-side value estimation utilities."""

from hydroautoscientist.evaluation.defect_context import (
    DefectContextAssembler,
    HypothesisProposal,
)
from hydroautoscientist.evaluation.metric_registry import (
    MetricRegistry,
    get_default_metric_registry,
)
from hydroautoscientist.evaluation.temporal_attribution import (
    HORIZON_NAMES,
    SCENARIOS,
    TemporalAttributionResult,
    TemporalShapResult,
    TemporalModelAdapter,
    aggregate_scenario_features,
    aggregate_temporal_shap_results,
    attribute_temporal_inputs,
    classify_flow_scenario,
    grouped_permutation_shap,
    normalize_scenario,
)
from hydroautoscientist.evaluation.coupled_diagnosis import (
    ACTION_FAMILIES as COUPLED_DIAGNOSTIC_ACTION_FAMILIES,
    diagnose_coupled_shap_report,
)

__all__ = [
    "DefectContextAssembler",
    "HypothesisProposal",
    "MetricRegistry",
    "get_default_metric_registry",
    "HORIZON_NAMES",
    "SCENARIOS",
    "TemporalAttributionResult",
    "TemporalShapResult",
    "TemporalModelAdapter",
    "aggregate_scenario_features",
    "aggregate_temporal_shap_results",
    "attribute_temporal_inputs",
    "classify_flow_scenario",
    "grouped_permutation_shap",
    "normalize_scenario",
    "COUPLED_DIAGNOSTIC_ACTION_FAMILIES",
    "diagnose_coupled_shap_report",
]
