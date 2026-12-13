"""Deterministic temporal input attribution for computation-graph models.

This module deliberately does *not* call the SHAP package.  It implements a
small, model-agnostic temporal occlusion method (leave-one-cell-out relative
to a baseline).  The result is useful as an Assessment feature, but it is not
strict Shapley attribution: interactions are not allocated and the cell-wise
values do not generally sum to the prediction difference.

The model boundary is intentionally narrow.  An adapter receives a mapping
from variable name to an oldest-to-newest sequence and returns a scalar, a
sequence, or a mapping containing the selected output.  A caller can use the
adapter to convert these plain Python values to the tensors/layout expected by
an existing PyTorch/NeuralHydrology graph without making this package depend
on either framework.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from typing import Any, Dict, List, Optional, Protocol, Union


SCENARIOS = ("peak", "recession", "normal", "low_flow")
HORIZON_NAMES = (
    "recent_1_3d",
    "medium_4_30d",
    "long_31_180d",
    "beyond_180d",
)
SCENARIO_ALIASES = {
    "peak": "peak",
    "peak_flow": "peak",
    "flood_peak": "peak",
    "洪峰": "peak",
    "recession": "recession",
    "falling": "recession",
    "退水": "recession",
    "normal": "normal",
    "常态": "normal",
    "正常": "normal",
    "low_flow": "low_flow",
    "low": "low_flow",
    "drought": "low_flow",
    "低流量": "low_flow",
}


class TemporalModelAdapter(Protocol):
    """Protocol for adapting an existing graph model to this module.

    Inputs use plain lists in oldest-to-newest order.  The adapter may convert
    them to ``x_d``/``x_s`` tensors, invoke ``forward(data)``, and return the
    model's output.  Returning a mapping is supported for graph outputs such
    as ``{"y_hat": tensor}``.
    """

    def predict(self, inputs: Mapping[str, Sequence[float]]) -> Any:
        """Return the output to attribute, or a mapping containing it."""


Predictor = Union[TemporalModelAdapter, Callable[[Mapping[str, Sequence[float]]], Any]]
Baseline = Union[Real, Mapping[str, Union[Real, Sequence[Real]]]]


@dataclass(frozen=True)
class TemporalAttributionResult:
    """Serializable output of :func:`attribute_temporal_inputs`.

    ``cells`` keeps one record per variable-time cell.  ``by_variable`` and
    ``by_horizon`` are pre-aggregated features for downstream Assessment.
    """

    schema_version: str
    method: str
    strict_shap: bool
    scenario: str
    model_output: float
    baseline_output: float
    prediction_delta: float
    cells: List[Dict[str, Any]]
    by_variable: Dict[str, Dict[str, Any]]
    by_horizon: Dict[str, Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible copy, without NumPy/PyTorch objects."""

        return {
            "schema_version": self.schema_version,
            "method": self.method,
            "strict_shap": self.strict_shap,
            "scenario": self.scenario,
            "model_output": self.model_output,
            "baseline_output": self.baseline_output,
            "prediction_delta": self.prediction_delta,
            "cells": [dict(cell) for cell in self.cells],
            "by_variable": {
                variable: {
                    "attribution_sum": values["attribution_sum"],
                    "mean": values["mean"],
                    "abs_sum": values["abs_sum"],
                    "cell_count": values["cell_count"],
                    "abs_share": values["abs_share"],
                    "by_horizon": {
                        name: dict(summary)
                        for name, summary in values["by_horizon"].items()
                    },
                }
                for variable, values in self.by_variable.items()
            },
            "by_horizon": {
                name: dict(summary) for name, summary in self.by_horizon.items()
            },
        }


@dataclass(frozen=True)
class TemporalShapResult:
    """Grouped Monte Carlo Shapley attribution for one input window.

    A player is one ``variable x non-overlapping lag band`` group.  The game
    uses a fixed reference sequence, so this is an interventional,
    fixed-reference SHAP approximation rather than conditional SHAP.  Each
    sampled permutation telescopes from the reference prediction to the full
    prediction; ``additivity_residual`` therefore provides a direct runtime
    correctness check.
    """

    schema_version: str
    method: str
    strict_shap: bool
    shap_scope: str
    scenario: str
    model_output: float
    baseline_output: float
    prediction_delta: float
    permutations: int
    random_seed: int
    additivity_residual: float
    groups: List[Dict[str, Any]]
    by_variable: Dict[str, Dict[str, Any]]
    by_horizon: Dict[str, Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible representation."""

        return {
            "schema_version": self.schema_version,
            "method": self.method,
            "strict_shap": self.strict_shap,
            "shap_scope": self.shap_scope,
            "scenario": self.scenario,
            "model_output": self.model_output,
            "baseline_output": self.baseline_output,
            "prediction_delta": self.prediction_delta,
            "permutations": self.permutations,
            "random_seed": self.random_seed,
            "additivity_residual": self.additivity_residual,
            "groups": [dict(group) for group in self.groups],
            "by_variable": {
                key: dict(value) for key, value in self.by_variable.items()
            },
            "by_horizon": {
                key: dict(value) for key, value in self.by_horizon.items()
            },
        }


def normalize_scenario(scenario: str) -> str:
    """Normalize English/Chinese scenario labels to a stable schema key."""

    if not isinstance(scenario, str) or not scenario.strip():
        raise ValueError("scenario must be a non-empty string")
    key = scenario.strip().lower()
    normalized = SCENARIO_ALIASES.get(key)
    if normalized is None:
        raise ValueError(
            f"unknown scenario {scenario!r}; expected one of {', '.join(SCENARIOS)}"
        )
    return normalized


def classify_flow_scenario(flow: Sequence[Real]) -> str:
    """Classify the final flow value into a coarse hydrologic scenario.

    The rule is intentionally transparent and deterministic: the final value
    at or below the empirical 10th percentile is ``low_flow``; at or above the
    90th percentile it is ``peak``; otherwise a falling final step is
    ``recession`` and the remainder is ``normal``.  This is metadata, not a
    learned classifier.  At least one finite value is required.
    """

    values = _coerce_sequence(flow, name="flow")
    current = values[-1]
    low_threshold = _quantile(values, 0.10)
    high_threshold = _quantile(values, 0.90)
    if low_threshold == high_threshold:
        return "normal"
    if current <= low_threshold:
        return "low_flow"
    if current >= high_threshold:
        return "peak"
    if len(values) > 1 and current < values[-2]:
        return "recession"
    return "normal"


def attribute_temporal_inputs(
    predictor: Predictor,
    inputs: Mapping[str, Sequence[Real]],
    *,
    baseline: Optional[Baseline] = None,
    output_key: Optional[str] = None,
    scenario: Optional[str] = None,
    flow: Optional[Sequence[Real]] = None,
) -> TemporalAttributionResult:
    """Compute deterministic temporal occlusion attribution.

    ``inputs`` must contain equally long oldest-to-newest daily sequences.
    A lag of zero means the most recent day (one-day age).  Sequence outputs
    are reduced to their arithmetic mean (or select ``output_key`` first).
    For every cell,
    the method computes ``f(x) - f(x with cell replaced by baseline)``.  The
    default baseline is the temporal mean of each variable; a scalar baseline
    or per-variable scalar/sequence can be supplied explicitly.

    Horizon boundaries are non-overlapping: ages 1--3 days are recent, 4--30
    medium, and 31--180 long.  Older cells
    are retained under ``beyond_180d`` instead of being silently discarded.
    """

    normalized_inputs = _normalize_inputs(inputs)
    variables = sorted(normalized_inputs)
    lengths = {len(normalized_inputs[name]) for name in variables}
    if len(lengths) != 1:
        raise ValueError("all input variables must have the same sequence length")
    length = next(iter(lengths))
    baseline_inputs = _build_baseline(normalized_inputs, baseline)
    selected_scenario = (
        normalize_scenario(scenario)
        if scenario is not None
        else classify_flow_scenario(flow)
        if flow is not None
        else "normal"
    )

    model_output = _prediction_scalar(_invoke_predictor(predictor, normalized_inputs), output_key)
    baseline_output = _prediction_scalar(
        _invoke_predictor(predictor, baseline_inputs), output_key
    )

    cells: List[Dict[str, Any]] = []
    for variable in variables:
        for time_index, _ in enumerate(normalized_inputs[variable]):
            masked = {name: list(values) for name, values in normalized_inputs.items()}
            masked[variable][time_index] = baseline_inputs[variable][time_index]
            masked_output = _prediction_scalar(
                _invoke_predictor(predictor, masked), output_key
            )
            attribution = model_output - masked_output
            lag_days = length - 1 - time_index
            age_days = lag_days + 1
            cells.append(
                {
                    "variable": variable,
                    "time_index": time_index,
                    "lag_days": lag_days,
                    "age_days": age_days,
                    "horizon": _horizon_name(age_days),
                    "attribution": _finite_float(attribution, "attribution"),
                }
            )

    by_horizon = _aggregate(cells, key="horizon", keys=HORIZON_NAMES)
    by_variable = _aggregate(cells, key="variable", keys=variables)
    _add_variable_horizons(by_variable, cells)
    _add_abs_shares(by_horizon, cells, key="horizon")
    _add_abs_shares(by_variable, cells, key="variable")

    return TemporalAttributionResult(
        schema_version="temporal_attribution.v1",
        method="temporal_occlusion_v1",
        strict_shap=False,
        scenario=selected_scenario,
        model_output=_finite_float(model_output, "model output"),
        baseline_output=_finite_float(baseline_output, "baseline output"),
        prediction_delta=_finite_float(model_output - baseline_output, "prediction delta"),
        cells=cells,
        by_variable=by_variable,
        by_horizon=by_horizon,
    )


def grouped_permutation_shap(
    predictor: Predictor,
    inputs: Mapping[str, Sequence[Real]],
    *,
    baseline: Optional[Baseline] = 0.0,
    output_key: Optional[str] = None,
    scenario: Optional[str] = None,
    flow: Optional[Sequence[Real]] = None,
    permutations: int = 32,
    random_seed: int = 0,
) -> TemporalShapResult:
    """Estimate grouped temporal SHAP values with sampled permutations.

    The input game contains one player for every variable and lag band.  A
    coalition starts from ``baseline`` and restores the observed values for
    groups in the sampled order.  The returned value for a group is its mean
    marginal contribution across permutations; ``std_error`` reports Monte
    Carlo uncertainty.

    ``baseline=0.0`` is appropriate for standardized NH inputs because zero
    denotes the training mean.  Callers using raw inputs must pass an explicit
    reference.  The estimator does not model feature dependence and must not
    be described as conditional SHAP.
    """

    if isinstance(permutations, bool) or not isinstance(permutations, int):
        raise ValueError("permutations must be a positive integer")
    if permutations <= 0:
        raise ValueError("permutations must be a positive integer")
    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise ValueError("random_seed must be an integer")

    normalized_inputs = _normalize_inputs(inputs)
    variables = sorted(normalized_inputs)
    lengths = {len(normalized_inputs[name]) for name in variables}
    if len(lengths) != 1:
        raise ValueError("all input variables must have the same sequence length")
    length = next(iter(lengths))
    baseline_inputs = _build_baseline(normalized_inputs, baseline)
    selected_scenario = (
        normalize_scenario(scenario)
        if scenario is not None
        else classify_flow_scenario(flow)
        if flow is not None
        else "normal"
    )
    model_output = _prediction_scalar(
        _invoke_predictor(predictor, normalized_inputs), output_key
    )
    baseline_output = _prediction_scalar(
        _invoke_predictor(predictor, baseline_inputs), output_key
    )

    players: List[Dict[str, Any]] = []
    for variable in variables:
        horizon_indices: Dict[str, List[int]] = {name: [] for name in HORIZON_NAMES}
        for time_index in range(length):
            age_days = length - time_index
            horizon_indices[_horizon_name(age_days)].append(time_index)
        for horizon in HORIZON_NAMES:
            indices = horizon_indices[horizon]
            if indices:
                players.append(
                    {
                        "variable": variable,
                        "horizon": horizon,
                        "indices": indices,
                    }
                )

    samples: List[List[float]] = [[] for _ in players]
    rng = random.Random(random_seed)
    for _ in range(permutations):
        order = list(range(len(players)))
        rng.shuffle(order)
        coalition = {name: list(values) for name, values in baseline_inputs.items()}
        previous = baseline_output
        for player_index in order:
            player = players[player_index]
            variable = player["variable"]
            for time_index in player["indices"]:
                coalition[variable][time_index] = normalized_inputs[variable][time_index]
            current = _prediction_scalar(
                _invoke_predictor(predictor, coalition), output_key
            )
            samples[player_index].append(current - previous)
            previous = current

    groups: List[Dict[str, Any]] = []
    for player, values in zip(players, samples):
        attribution = sum(values) / len(values)
        groups.append(
            {
                "variable": player["variable"],
                "horizon": player["horizon"],
                "cell_count": len(player["indices"]),
                "attribution": _finite_float(attribution, "attribution"),
                "abs_attribution": abs(attribution),
                "std_error": _standard_error(values),
                "abs_share": 0.0,
            }
        )
    total_abs = sum(group["abs_attribution"] for group in groups)
    for group in groups:
        group["abs_share"] = (
            group["abs_attribution"] / total_abs if total_abs else 0.0
        )

    by_variable = _aggregate_shap_groups(groups, "variable", variables)
    by_horizon = _aggregate_shap_groups(groups, "horizon", HORIZON_NAMES)
    prediction_delta = model_output - baseline_output
    additivity_residual = sum(group["attribution"] for group in groups) - prediction_delta
    return TemporalShapResult(
        schema_version="temporal_grouped_shap.v1",
        method="grouped_permutation_shap_v1",
        strict_shap=True,
        shap_scope="interventional_fixed_reference_grouped",
        scenario=selected_scenario,
        model_output=_finite_float(model_output, "model output"),
        baseline_output=_finite_float(baseline_output, "baseline output"),
        prediction_delta=_finite_float(prediction_delta, "prediction delta"),
        permutations=permutations,
        random_seed=random_seed,
        additivity_residual=_finite_float(
            additivity_residual, "additivity residual"
        ),
        groups=groups,
        by_variable=by_variable,
        by_horizon=by_horizon,
    )


def aggregate_temporal_shap_results(
    results: Iterable[TemporalShapResult],
) -> Dict[str, Any]:
    """Aggregate window-level SHAP values into stable scenario features."""

    grouped: Dict[str, List[TemporalShapResult]] = {name: [] for name in SCENARIOS}
    for result in results:
        if not isinstance(result, TemporalShapResult):
            raise TypeError("results must contain TemporalShapResult values")
        grouped[normalize_scenario(result.scenario)].append(result)

    output: Dict[str, Any] = {
        "schema_version": "temporal_grouped_shap_scenarios.v1",
        "method": "grouped_permutation_shap_v1",
        "strict_shap": True,
        "shap_scope": "interventional_fixed_reference_grouped",
        "scenarios": {},
    }
    for scenario in SCENARIOS:
        scenario_results = grouped[scenario]
        keys = sorted(
            {
                (group["variable"], group["horizon"])
                for result in scenario_results
                for group in result.groups
            }
        )
        summaries: List[Dict[str, Any]] = []
        for variable, horizon in keys:
            values = [
                group["attribution"]
                for result in scenario_results
                for group in result.groups
                if group["variable"] == variable and group["horizon"] == horizon
            ]
            summaries.append(
                {
                    "variable": variable,
                    "horizon": horizon,
                    "mean_attribution": sum(values) / len(values),
                    "mean_abs_attribution": sum(abs(value) for value in values)
                    / len(values),
                    "window_standard_error": _standard_error(values),
                    "window_count": len(values),
                }
            )
        output["scenarios"][scenario] = {
            "sample_count": len(scenario_results),
            "groups": summaries,
            "max_abs_additivity_residual": max(
                (abs(result.additivity_residual) for result in scenario_results),
                default=0.0,
            ),
        }
    return output


def aggregate_scenario_features(
    results: Iterable[TemporalAttributionResult],
) -> Dict[str, Any]:
    """Aggregate multiple windows into Assessment-ready scenario features.

    All four scenario keys are emitted, including those with no observations,
    so downstream schemas remain stable.  Aggregates are means over cells in
    the corresponding scenario and horizon, not a second attribution method.
    """

    grouped: Dict[str, List[TemporalAttributionResult]] = {name: [] for name in SCENARIOS}
    for result in results:
        if not isinstance(result, TemporalAttributionResult):
            raise TypeError("results must contain TemporalAttributionResult values")
        grouped[normalize_scenario(result.scenario)].append(result)

    output: Dict[str, Any] = {
        "schema_version": "temporal_scenario_features.v1",
        "method": "temporal_occlusion_v1",
        "strict_shap": False,
        "scenarios": {},
    }
    for scenario in SCENARIOS:
        scenario_results = grouped[scenario]
        cells = [cell for result in scenario_results for cell in result.cells]
        horizons = _aggregate(cells, key="horizon", keys=HORIZON_NAMES)
        variables = sorted({cell["variable"] for cell in cells})
        by_variable = _aggregate(cells, key="variable", keys=variables)
        _add_variable_horizons(by_variable, cells)
        _add_abs_shares(horizons, cells, key="horizon")
        _add_abs_shares(by_variable, cells, key="variable")
        output["scenarios"][scenario] = {
            "sample_count": len(scenario_results),
            "by_horizon": horizons,
            "by_variable": by_variable,
        }
    return output


def _normalize_inputs(inputs: Mapping[str, Sequence[Real]]) -> Dict[str, List[float]]:
    if not isinstance(inputs, Mapping) or not inputs:
        raise ValueError("inputs must be a non-empty mapping of variable sequences")
    normalized: Dict[str, List[float]] = {}
    for raw_name, values in inputs.items():
        name = str(raw_name).strip()
        if not name:
            raise ValueError("input variable names must be non-empty")
        if name in normalized:
            raise ValueError(f"duplicate input variable name after normalization: {name!r}")
        normalized[name] = _coerce_sequence(values, name=f"inputs[{name!r}]")
    if any(not values for values in normalized.values()):
        raise ValueError("input sequences must not be empty")
    return normalized


def _coerce_sequence(values: Any, *, name: str) -> List[float]:
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a one-dimensional sequence of finite numbers")
    result: List[float] = []
    for value in values:
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            raise ValueError(f"{name} must be one-dimensional")
        result.append(_finite_float(value, name))
    if not result:
        raise ValueError(f"{name} must not be empty")
    return result


def _finite_float(value: Any, name: str) -> float:
    if hasattr(value, "item") and not isinstance(value, Real):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must contain finite numeric values")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must contain finite numeric values")
    return converted


def _build_baseline(
    inputs: Mapping[str, Sequence[float]], baseline: Optional[Baseline]
) -> Dict[str, List[float]]:
    if baseline is None:
        return {
            name: [sum(values) / len(values)] * len(values)
            for name, values in inputs.items()
        }
    if isinstance(baseline, Real) and not isinstance(baseline, bool):
        value = _finite_float(baseline, "baseline")
        return {name: [value] * len(values) for name, values in inputs.items()}
    if not isinstance(baseline, Mapping):
        raise ValueError("baseline must be a scalar, mapping, or None")
    result: Dict[str, List[float]] = {}
    for name, values in inputs.items():
        if name not in baseline:
            raise ValueError(f"baseline is missing variable {name!r}")
        raw = baseline[name]
        if isinstance(raw, Real) and not isinstance(raw, bool):
            value = _finite_float(raw, f"baseline[{name!r}]")
            result[name] = [value] * len(values)
        else:
            sequence = _coerce_sequence(raw, name=f"baseline[{name!r}]")
            if len(sequence) != len(values):
                raise ValueError(f"baseline[{name!r}] must match input sequence length")
            result[name] = sequence
    extra = set(baseline) - set(inputs)
    if extra:
        raise ValueError(f"baseline contains unknown variables: {sorted(extra)!r}")
    return result


def _invoke_predictor(predictor: Predictor, inputs: Mapping[str, Sequence[float]]) -> Any:
    if hasattr(predictor, "predict"):
        return predictor.predict(inputs)  # type: ignore[union-attr]
    if callable(predictor):
        return predictor(inputs)
    raise TypeError("predictor must be callable or provide predict(inputs)")


def _prediction_scalar(value: Any, output_key: Optional[str]) -> float:
    if isinstance(value, Mapping):
        if output_key is not None:
            if output_key not in value:
                raise ValueError(f"prediction mapping has no output key {output_key!r}")
            return _prediction_scalar(value[output_key], None)
        if "y_hat" in value:
            return _prediction_scalar(value["y_hat"], None)
        if len(value) == 1:
            return _prediction_scalar(next(iter(value.values())), None)
        raise ValueError("output_key is required when prediction has multiple outputs")
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        flat = list(_flatten(value))
        if not flat:
            raise ValueError("prediction sequence must not be empty")
        return sum(flat) / len(flat)
    return _finite_float(value, "prediction")


def _flatten(values: Iterable[Any]) -> Iterable[float]:
    for value in values:
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            yield from _flatten(value)
        else:
            yield _finite_float(value, "prediction")


def _horizon_name(age_days: int) -> str:
    if age_days <= 3:
        return HORIZON_NAMES[0]
    if age_days <= 30:
        return HORIZON_NAMES[1]
    if age_days <= 180:
        return HORIZON_NAMES[2]
    return HORIZON_NAMES[3]


def _aggregate(
    cells: Sequence[Mapping[str, Any]], *, key: str, keys: Sequence[str]
) -> Dict[str, Dict[str, Any]]:
    output: Dict[str, Dict[str, Any]] = {}
    for group in keys:
        values = [float(cell["attribution"]) for cell in cells if cell[key] == group]
        output[group] = {
            "attribution_sum": sum(values),
            "mean": sum(values) / len(values) if values else 0.0,
            "abs_sum": sum(abs(value) for value in values),
            "cell_count": len(values),
            "abs_share": 0.0,
        }
    return output


def _aggregate_shap_groups(
    groups: Sequence[Mapping[str, Any]], key: str, keys: Sequence[str]
) -> Dict[str, Dict[str, Any]]:
    output: Dict[str, Dict[str, Any]] = {}
    total_abs = sum(abs(float(group["attribution"])) for group in groups)
    for group_key in keys:
        selected = [group for group in groups if group[key] == group_key]
        attribution = sum(float(group["attribution"]) for group in selected)
        abs_attribution = sum(abs(float(group["attribution"])) for group in selected)
        output[group_key] = {
            "attribution": attribution,
            "abs_attribution": abs_attribution,
            "abs_share": abs_attribution / total_abs if total_abs else 0.0,
            "group_count": len(selected),
            "cell_count": sum(int(group["cell_count"]) for group in selected),
        }
    return output


def _standard_error(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance / len(values))


def _add_abs_shares(
    aggregate: Dict[str, Dict[str, Any]], cells: Sequence[Mapping[str, Any]], *, key: str
) -> None:
    total = sum(abs(float(cell["attribution"])) for cell in cells)
    for group, values in aggregate.items():
        # ``abs_share`` is always finite and sums to one when any attribution
        # is non-zero; all-zero models intentionally produce all-zero shares.
        values["abs_share"] = values["abs_sum"] / total if total else 0.0


def _add_variable_horizons(
    aggregate: Dict[str, Dict[str, Any]], cells: Sequence[Mapping[str, Any]]
) -> None:
    for variable, values in aggregate.items():
        values["by_horizon"] = _aggregate(
            [cell for cell in cells if cell["variable"] == variable],
            key="horizon",
            keys=HORIZON_NAMES,
        )


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


__all__ = [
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
]
