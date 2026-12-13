"""Versioned hydrologic diagnostic metrics with reliability and unit metadata."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, Iterable, Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field


MetricDirection = Literal["higher_is_better", "lower_is_better", "target"]
MetricSource = Literal["flow_pair", "direct_endpoint"]
ReliabilityState = Literal["reliable", "limited_support", "unavailable"]


class MetricDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_id: str
    family: str
    direction: MetricDirection
    unit: str
    required_inputs: tuple[str, ...]
    minimum_support: int = Field(default=1, ge=1)
    diagnostic_targets: tuple[str, ...] = ()
    cross_basin_comparable: bool = False
    source: MetricSource = "flow_pair"
    target_value: Optional[float] = None
    description: str = ""


class MetricObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_id: str
    value: Optional[float] = None
    reliability: ReliabilityState
    sample_count: int = Field(default=0, ge=0)
    support_count: int = Field(default=0, ge=0)
    unavailable_reason: Optional[str] = None
    direction: MetricDirection
    unit: str
    cross_basin_comparable: bool
    diagnostic_targets: tuple[str, ...] = ()


class MetricReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    pair_sample_count: int = Field(default=0, ge=0)
    dropped_pair_count: int = Field(default=0, ge=0)
    observations: Dict[str, MetricObservation] = Field(default_factory=dict)


class MetricRegistry:
    """Compute registered observations; definitions never name architecture modules."""

    def __init__(self, definitions: Iterable[MetricDefinition] = ()):
        self._definitions: dict[str, MetricDefinition] = {}
        for definition in definitions:
            self.register(definition)

    def register(self, definition: MetricDefinition) -> None:
        if definition.metric_id in self._definitions:
            raise ValueError(f"Duplicate metric definition {definition.metric_id!r}")
        self._definitions[definition.metric_id] = definition

    def get(self, metric_id: str) -> Optional[MetricDefinition]:
        return self._definitions.get(str(metric_id).strip())

    def require(self, metric_id: str) -> MetricDefinition:
        definition = self.get(metric_id)
        if definition is None:
            raise KeyError(f"Unknown registered metric {metric_id!r}")
        return definition

    def list_definitions(self) -> list[MetricDefinition]:
        return [self._definitions[key] for key in sorted(self._definitions)]

    def evaluate(
        self,
        observed: Iterable[Any],
        predicted: Iterable[Any],
        *,
        direct_endpoints: Optional[Mapping[str, Any]] = None,
    ) -> MetricReport:
        obs, pred, dropped = _paired_finite_series(observed, predicted)
        computed = _compute_flow_metrics(obs, pred)
        endpoint_values = dict(direct_endpoints or {})
        observations: dict[str, MetricObservation] = {}
        for definition in self.list_definitions():
            if definition.source == "direct_endpoint":
                observation = self._direct_observation(
                    definition,
                    endpoint_values.get(definition.metric_id),
                )
            else:
                value, support_count, reason = computed.get(
                    definition.metric_id,
                    (None, 0, "metric_not_computed"),
                )
                if value is None:
                    reliability: ReliabilityState = "unavailable"
                elif support_count < definition.minimum_support:
                    reliability = "limited_support"
                else:
                    reliability = "reliable"
                observation = MetricObservation(
                    metric_id=definition.metric_id,
                    value=_finite_or_none(value),
                    reliability=reliability,
                    sample_count=len(obs),
                    support_count=int(support_count),
                    unavailable_reason=(
                        reason
                        if reliability == "unavailable"
                        else (
                            f"support_below_minimum:{support_count}<{definition.minimum_support}"
                            if reliability == "limited_support"
                            else None
                        )
                    ),
                    direction=definition.direction,
                    unit=definition.unit,
                    cross_basin_comparable=definition.cross_basin_comparable,
                    diagnostic_targets=definition.diagnostic_targets,
                )
            observations[definition.metric_id] = observation
        return MetricReport(
            pair_sample_count=len(obs),
            dropped_pair_count=dropped,
            observations=observations,
        )

    def aggregate(self, reports: Iterable[MetricReport | Mapping[str, Any]]) -> MetricReport:
        """Aggregate only dimensionless/comparable metrics across basins."""

        normalized = [
            item if isinstance(item, MetricReport) else MetricReport.model_validate(item)
            for item in reports
        ]
        if not normalized:
            return MetricReport()
        if len(normalized) == 1:
            return normalized[0].model_copy(deep=True)
        observations: dict[str, MetricObservation] = {}
        for definition in self.list_definitions():
            items = [
                report.observations[definition.metric_id]
                for report in normalized
                if definition.metric_id in report.observations
            ]
            available = [item for item in items if item.value is not None]
            sample_count = sum(item.sample_count for item in items)
            support_count = sum(item.support_count for item in items)
            if not definition.cross_basin_comparable:
                value = None
                reliability: ReliabilityState = "unavailable"
                reason = "not_aggregated_across_basins_due_to_units_or_time_scale"
            elif not available:
                value = None
                reliability = "unavailable"
                reason = "no_available_basin_values"
            else:
                value = _mean([float(item.value) for item in available])
                reliable_count = sum(item.reliability == "reliable" for item in available)
                reliability = (
                    "reliable" if reliable_count == len(normalized) else "limited_support"
                )
                reason = (
                    None
                    if reliability == "reliable"
                    else f"reliable_basins:{reliable_count}/{len(normalized)}"
                )
            observations[definition.metric_id] = MetricObservation(
                metric_id=definition.metric_id,
                value=value,
                reliability=reliability,
                sample_count=sample_count,
                support_count=support_count,
                unavailable_reason=reason,
                direction=definition.direction,
                unit=definition.unit,
                cross_basin_comparable=definition.cross_basin_comparable,
                diagnostic_targets=definition.diagnostic_targets,
            )
        return MetricReport(
            pair_sample_count=sum(report.pair_sample_count for report in normalized),
            dropped_pair_count=sum(report.dropped_pair_count for report in normalized),
            observations=observations,
        )

    @staticmethod
    def _direct_observation(
        definition: MetricDefinition,
        raw: Any,
    ) -> MetricObservation:
        if raw is None:
            return MetricObservation(
                metric_id=definition.metric_id,
                reliability="unavailable",
                unavailable_reason="direct_endpoint_not_provided",
                direction=definition.direction,
                unit=definition.unit,
                cross_basin_comparable=definition.cross_basin_comparable,
                diagnostic_targets=definition.diagnostic_targets,
            )
        payload = dict(raw) if isinstance(raw, Mapping) else {"value": raw}
        value = _finite_or_none(payload.get("value"))
        sample_count = max(0, int(payload.get("sample_count") or 0))
        support_count = max(0, int(payload.get("support_count") or sample_count))
        declared_status = str(payload.get("status") or "").strip().lower()
        if value is None or declared_status == "unavailable":
            reliability: ReliabilityState = "unavailable"
        elif payload.get("reliable") is False or support_count < definition.minimum_support:
            reliability = "limited_support"
        else:
            reliability = "reliable"
        return MetricObservation(
            metric_id=definition.metric_id,
            value=value,
            reliability=reliability,
            sample_count=sample_count,
            support_count=support_count,
            unavailable_reason=(
                str(payload.get("unavailable_reason") or "direct_endpoint_unavailable")
                if reliability == "unavailable"
                else (
                    str(payload.get("reason") or "direct_endpoint_limited_support")
                    if reliability == "limited_support"
                    else None
                )
            ),
            direction=definition.direction,
            unit=definition.unit,
            cross_basin_comparable=definition.cross_basin_comparable,
            diagnostic_targets=definition.diagnostic_targets,
        )


def _definition(
    metric_id: str,
    family: str,
    direction: MetricDirection,
    unit: str,
    *,
    minimum_support: int = 20,
    diagnostic_targets: tuple[str, ...] = (),
    cross_basin_comparable: bool = False,
    source: MetricSource = "flow_pair",
    target_value: Optional[float] = None,
    description: str = "",
) -> MetricDefinition:
    inputs = (
        (metric_id,)
        if source == "direct_endpoint"
        else ("observed_discharge", "predicted_discharge")
    )
    return MetricDefinition(
        metric_id=metric_id,
        family=family,
        direction=direction,
        unit=unit,
        required_inputs=inputs,
        minimum_support=minimum_support,
        diagnostic_targets=diagnostic_targets,
        cross_basin_comparable=cross_basin_comparable,
        source=source,
        target_value=target_value,
        description=description,
    )


@lru_cache(maxsize=1)
def get_default_metric_registry() -> MetricRegistry:
    definitions = [
        _definition("nse", "general", "higher_is_better", "1", cross_basin_comparable=True),
        _definition("kge", "general", "higher_is_better", "1", cross_basin_comparable=True),
        _definition("alpha_nse", "general", "target", "1", target_value=1.0, cross_basin_comparable=True),
        _definition("beta_nse", "general", "target", "1", target_value=0.0, cross_basin_comparable=True),
        _definition("mse", "general", "lower_is_better", "discharge^2"),
        _definition("rmse", "general", "lower_is_better", "discharge"),
        _definition("mae", "general", "lower_is_better", "discharge"),
        _definition("nrmse_std", "general", "lower_is_better", "1", cross_basin_comparable=True),
        _definition("pbias", "general", "target", "%", target_value=0.0, cross_basin_comparable=True),
        _definition("log1p_mse", "general", "lower_is_better", "log(discharge+1)^2"),
        _definition("log1p_mae", "general", "lower_is_better", "log(discharge+1)"),
        _definition("sqrt_mae", "general", "lower_is_better", "sqrt(discharge)"),
        _definition("low_flow_nrmse", "flow_regime", "lower_is_better", "1", minimum_support=5, diagnostic_targets=("weak_low_flow_response",), cross_basin_comparable=True),
        _definition("mid_flow_nrmse", "flow_regime", "lower_is_better", "1", minimum_support=10, cross_basin_comparable=True),
        _definition("high_flow_nrmse", "flow_regime", "lower_is_better", "1", minimum_support=3, diagnostic_targets=("weak_peak_flow_response",), cross_basin_comparable=True),
        _definition("fhv", "flow_regime", "target", "%", minimum_support=3, diagnostic_targets=("weak_peak_flow_response",), cross_basin_comparable=True, target_value=0.0),
        _definition("low_flow_volume_bias", "flow_regime", "target", "%", minimum_support=5, diagnostic_targets=("weak_low_flow_response",), cross_basin_comparable=True, target_value=0.0),
        _definition("zero_flow_frequency_error", "flow_regime", "target", "fraction", minimum_support=5, diagnostic_targets=("intermittency_mismatch",), cross_basin_comparable=True, target_value=0.0),
        _definition("zero_flow_precision", "flow_regime", "higher_is_better", "1", minimum_support=1, diagnostic_targets=("intermittency_mismatch",), cross_basin_comparable=True),
        _definition("zero_flow_recall", "flow_regime", "higher_is_better", "1", minimum_support=1, diagnostic_targets=("intermittency_mismatch",), cross_basin_comparable=True),
        _definition("peak_timing_abs_error", "dynamics", "lower_is_better", "time_step", minimum_support=2, diagnostic_targets=("routing_timing_mismatch",), cross_basin_comparable=False),
        _definition("recession_slope_mae", "dynamics", "lower_is_better", "1/time_step", minimum_support=5, diagnostic_targets=("recession_response_mismatch",), cross_basin_comparable=False),
        _definition("lag1_autocorrelation_error", "dynamics", "lower_is_better", "1", minimum_support=20, diagnostic_targets=("storage_memory_mismatch",), cross_basin_comparable=True),
        _definition("water_balance_residual", "direct_mechanism", "lower_is_better", "declared_by_module", minimum_support=1, diagnostic_targets=("mass_conservation_mismatch",), source="direct_endpoint"),
        _definition("window_mean_water_partition_residual_rmse", "direct_mechanism", "lower_is_better", "physical_target_unit_per_time_step", minimum_support=1, diagnostic_targets=("mass_conservation_mismatch",), source="direct_endpoint"),
        _definition("water_balance_residual_rmse", "direct_mechanism", "lower_is_better", "physical_target_unit_per_time_step", minimum_support=1, diagnostic_targets=("mass_conservation_mismatch",), source="direct_endpoint"),
        _definition("baseflow_recession_residual", "direct_mechanism", "lower_is_better", "declared_by_module", minimum_support=1, diagnostic_targets=("recession_response_mismatch",), source="direct_endpoint"),
        _definition("baseflow_recession_residual_rmse", "direct_mechanism", "lower_is_better", "physical_target_unit_per_time_step", minimum_support=1, diagnostic_targets=("recession_response_mismatch",), source="direct_endpoint"),
        _definition("mechanism_gradient_norm", "direct_mechanism", "higher_is_better", "1", minimum_support=1, diagnostic_targets=("mechanism_participation",), source="direct_endpoint"),
        _definition("parameter_boundary_hit_rate", "direct_mechanism", "lower_is_better", "fraction", minimum_support=1, diagnostic_targets=("parameter_saturation",), source="direct_endpoint", cross_basin_comparable=True),
    ]
    return MetricRegistry(definitions)


def _paired_finite_series(
    observed: Iterable[Any],
    predicted: Iterable[Any],
) -> tuple[list[float], list[float], int]:
    obs_values = list([] if observed is None else observed)
    pred_values = list([] if predicted is None else predicted)
    pair_count = min(len(obs_values), len(pred_values))
    obs: list[float] = []
    pred: list[float] = []
    dropped = abs(len(obs_values) - len(pred_values))
    for left, right in zip(obs_values[:pair_count], pred_values[:pair_count]):
        try:
            left_value = float(left)
            right_value = float(right)
        except (TypeError, ValueError):
            dropped += 1
            continue
        if not (math.isfinite(left_value) and math.isfinite(right_value)):
            dropped += 1
            continue
        obs.append(left_value)
        pred.append(right_value)
    return obs, pred, dropped


def _finite_or_none(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _std(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((item - mean) ** 2 for item in values) / len(values))


def _quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = max(0.0, min(1.0, fraction)) * (len(ordered) - 1)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _correlation(left: list[float], right: list[float]) -> Optional[float]:
    left_std = _std(left)
    right_std = _std(right)
    if left_std <= 1e-12 or right_std <= 1e-12:
        return None
    left_mean = _mean(left)
    right_mean = _mean(right)
    covariance = _mean(
        [(x - left_mean) * (y - right_mean) for x, y in zip(left, right)]
    )
    return covariance / (left_std * right_std)


def _compute_flow_metrics(
    obs: list[float],
    pred: list[float],
) -> dict[str, tuple[Optional[float], int, Optional[str]]]:
    if not obs:
        return {}
    count = len(obs)
    eps = 1e-12
    errors = [right - left for left, right in zip(obs, pred)]
    squared = [value * value for value in errors]
    absolute = [abs(value) for value in errors]
    mse = _mean(squared)
    rmse = math.sqrt(mse)
    obs_mean = _mean(obs)
    pred_mean = _mean(pred)
    obs_std = _std(obs)
    pred_std = _std(pred)
    sum_obs = sum(obs)
    corr = _correlation(obs, pred)
    nse_denom = sum((value - obs_mean) ** 2 for value in obs)
    nse = None if nse_denom <= eps else 1.0 - sum(squared) / nse_denom
    alpha = None if obs_std <= eps else pred_std / obs_std
    beta_ratio = None if abs(obs_mean) <= eps else pred_mean / obs_mean
    beta_nse = None if obs_std <= eps else (pred_mean - obs_mean) / obs_std
    kge = (
        None
        if corr is None or alpha is None or beta_ratio is None
        else 1.0 - math.sqrt((corr - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta_ratio - 1.0) ** 2)
    )
    pbias = None if abs(sum_obs) <= eps else 100.0 * sum(errors) / sum_obs
    nrmse = None if obs_std <= eps else rmse / obs_std
    log_errors = [
        math.log1p(max(0.0, right)) - math.log1p(max(0.0, left))
        for left, right in zip(obs, pred)
    ]
    sqrt_errors = [
        abs(math.sqrt(max(0.0, right)) - math.sqrt(max(0.0, left)))
        for left, right in zip(obs, pred)
    ]
    results: dict[str, tuple[Optional[float], int, Optional[str]]] = {
        "nse": (nse, count, "zero_observed_variance" if nse is None else None),
        "kge": (kge, count, "undefined_correlation_or_scale" if kge is None else None),
        "alpha_nse": (alpha, count, "zero_observed_variance" if alpha is None else None),
        "beta_nse": (
            beta_nse,
            count,
            "zero_observed_variance" if beta_nse is None else None,
        ),
        "mse": (mse, count, None),
        "rmse": (rmse, count, None),
        "mae": (_mean(absolute), count, None),
        "nrmse_std": (nrmse, count, "zero_observed_variance" if nrmse is None else None),
        "pbias": (pbias, count, "zero_observed_volume" if pbias is None else None),
        "log1p_mse": (_mean([value * value for value in log_errors]), count, None),
        "log1p_mae": (_mean([abs(value) for value in log_errors]), count, None),
        "sqrt_mae": (_mean(sqrt_errors), count, None),
    }

    low_threshold = _quantile(obs, 0.20)
    mid_threshold = _quantile(obs, 0.70)
    high_threshold = _quantile(obs, 0.95)
    masks = {
        "low_flow_nrmse": [value <= low_threshold for value in obs],
        "mid_flow_nrmse": [low_threshold < value <= mid_threshold for value in obs],
        "high_flow_nrmse": [value >= high_threshold for value in obs],
    }
    for metric_id, mask in masks.items():
        subset = [error for error, selected in zip(errors, mask) if selected]
        support = len(subset)
        value = None if obs_std <= eps or not subset else math.sqrt(_mean([x * x for x in subset])) / obs_std
        results[metric_id] = (
            value,
            support,
            "zero_observed_variance_or_empty_regime" if value is None else None,
        )

    high_pairs = [(left, right) for left, right in zip(obs, pred) if left >= high_threshold]
    low_pairs = [(left, right) for left, right in zip(obs, pred) if left <= low_threshold]
    high_obs_volume = sum(left for left, _ in high_pairs)
    low_obs_volume = sum(left for left, _ in low_pairs)
    results["fhv"] = (
        None if abs(high_obs_volume) <= eps else 100.0 * sum(right - left for left, right in high_pairs) / high_obs_volume,
        len(high_pairs),
        "zero_high_flow_volume" if abs(high_obs_volume) <= eps else None,
    )
    results["low_flow_volume_bias"] = (
        None if abs(low_obs_volume) <= eps else 100.0 * sum(right - left for left, right in low_pairs) / low_obs_volume,
        len(low_pairs),
        "zero_low_flow_volume" if abs(low_obs_volume) <= eps else None,
    )

    zero_threshold = max(1e-6, abs(obs_mean) * 1e-6)
    obs_zero = [value <= zero_threshold for value in obs]
    pred_zero = [value <= zero_threshold for value in pred]
    true_positive = sum(left and right for left, right in zip(obs_zero, pred_zero))
    predicted_positive = sum(pred_zero)
    observed_positive = sum(obs_zero)
    results["zero_flow_frequency_error"] = (
        sum(pred_zero) / count - sum(obs_zero) / count,
        count,
        None,
    )
    results["zero_flow_precision"] = (
        None if predicted_positive == 0 else true_positive / predicted_positive,
        predicted_positive,
        "no_predicted_zero_flow" if predicted_positive == 0 else None,
    )
    results["zero_flow_recall"] = (
        None if observed_positive == 0 else true_positive / observed_positive,
        observed_positive,
        "no_observed_zero_flow" if observed_positive == 0 else None,
    )

    peak_error, peak_support = _peak_timing_abs_error(obs, pred)
    results["peak_timing_abs_error"] = (
        peak_error,
        peak_support,
        "insufficient_peak_events" if peak_error is None else None,
    )
    recession_errors = []
    for index in range(1, count):
        if obs[index - 1] > obs[index] > eps:
            obs_slope = math.log(obs[index] + eps) - math.log(obs[index - 1] + eps)
            pred_slope = math.log(max(pred[index], 0.0) + eps) - math.log(
                max(pred[index - 1], 0.0) + eps
            )
            recession_errors.append(abs(pred_slope - obs_slope))
    results["recession_slope_mae"] = (
        _mean(recession_errors) if recession_errors else None,
        len(recession_errors),
        "no_positive_recession_steps" if not recession_errors else None,
    )
    obs_lag = _correlation(obs[:-1], obs[1:]) if count > 2 else None
    pred_lag = _correlation(pred[:-1], pred[1:]) if count > 2 else None
    lag_error = None if obs_lag is None or pred_lag is None else abs(pred_lag - obs_lag)
    results["lag1_autocorrelation_error"] = (
        lag_error,
        max(0, count - 1),
        "undefined_lag1_autocorrelation" if lag_error is None else None,
    )
    return results


def _peak_timing_abs_error(obs: list[float], pred: list[float]) -> tuple[Optional[float], int]:
    if len(obs) < 10:
        return None, 0
    threshold = _quantile(obs, 0.95)
    separation = max(3, len(obs) // 20)
    events: list[int] = []
    index = 0
    while index < len(obs):
        if obs[index] >= threshold:
            end = min(len(obs), index + separation)
            peak = max(range(index, end), key=lambda item: obs[item])
            events.append(peak)
            index = peak + separation
        else:
            index += 1
    if len(events) < 2:
        return None, len(events)
    window = max(2, separation // 2)
    errors = []
    for event in events:
        start = max(0, event - window)
        end = min(len(pred), event + window + 1)
        predicted_peak = max(range(start, end), key=lambda item: pred[item])
        errors.append(abs(predicted_peak - event))
    return _mean([float(value) for value in errors]), len(errors)
