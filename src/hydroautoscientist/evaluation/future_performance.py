"""Rule-based full-budget performance estimation from progressive evidence."""

from typing import Any, Dict, List, Optional


class FuturePerformanceEstimator:
    """Estimate plausible full-budget NSE from progressive early evidence."""

    def estimate(
        self,
        *,
        evidence: Dict[str, Any],
        historical_best_nse: Optional[float] = None,
        calibration_records: Optional[List[Dict[str, Any]]] = None,
        previous_stage_evidence: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        series = _merged_nse_series(previous_stage_evidence or {}, evidence)
        metric_nse = _optional_float((evidence.get("metric_snapshot") or {}).get("NSE"))
        observed_nse = metric_nse if metric_nse is not None else _last_float(series, 0.0)
        target_epochs = max(1, int(evidence.get("target_full_epochs") or len(series) or 1))
        observed_epochs = max(1, int(evidence.get("observed_epochs") or len(series) or 1))
        series_slope = max(0.0, _recent_slope(series))
        reported_slope = max(
            0.0,
            _float((evidence.get("curve_features") or {}).get("nse_slope"), 0.0),
        )
        recent_slope = max(series_slope, reported_slope)
        reported_slope_used = reported_slope > series_slope
        remaining_epochs = max(0, target_epochs - observed_epochs)
        status = str((evidence.get("curve_features") or {}).get("convergence_status") or "unknown").lower()
        gain_factor = {
            "still_improving": 1.0,
            "undertrained": 0.9,
            "stable": 0.5,
            "plateau": 0.15,
            "overfitting": 0.0,
            "degrading": 0.0,
        }.get(status, 0.5)
        projected_gain = min(0.50, recent_slope * min(remaining_epochs, 15) * 0.65 * gain_factor)
        current_stage = str(evidence.get("budget_stage") or "")
        errors = _prediction_errors(calibration_records or [], current_stage)
        calibration_sample_count = len(errors)
        calibration_bias = sum(errors) / len(errors) if errors else 0.0
        width = _interval_width(series, status=status, errors=errors)
        if calibration_sample_count:
            predicted = _clamp_nse(observed_nse + projected_gain + calibration_bias)
            lower = _clamp_nse(predicted - width)
            upper = _clamp_nse(predicted + width)
            estimation_method = "rule_extrapolation_with_historical_calibration"
        else:
            predicted = _clamp_nse(observed_nse)
            lower = _clamp_nse(observed_nse - width)
            upper = _clamp_nse(observed_nse + projected_gain + width)
            estimation_method = "uncalibrated_observed_baseline_with_trend_bound"
        confidence = _confidence(series, errors)
        return {
            "observed_nse": round(observed_nse, 6),
            "predicted_full_nse": round(predicted, 6),
            "prediction_interval": [round(lower, 6), round(upper, 6)],
            "prediction_confidence": round(confidence, 6),
            "estimation_method": estimation_method,
            "calibration_sample_count": calibration_sample_count,
            "calibration_fallback_reason": (
                None if calibration_sample_count else "insufficient_matching_proxy_full_pairs"
            ),
            "calibration": {"sample_count": calibration_sample_count, "bias": round(calibration_bias, 6)},
            "estimation_reasons": _reasons(
                status=status,
                has_history=bool(errors),
                sparse=len(series) < 3,
                reported_slope_used=reported_slope_used,
            ),
        }


def _merged_nse_series(previous: Dict[str, Any], current: Dict[str, Any]) -> List[float]:
    previous_values = _numeric_values(((previous.get("curve_series") or {}).get("val_nse") or []))
    current_values = _numeric_values(((current.get("curve_series") or {}).get("val_nse") or []))
    if not previous_values:
        return current_values
    if len(current_values) >= len(previous_values) and current_values[:len(previous_values)] == previous_values:
        return current_values
    return [*previous_values, *current_values]


def _recent_slope(values: List[Any]) -> float:
    numeric = _numeric_values(values[-4:])
    if len(numeric) < 2:
        return 0.0
    return (numeric[-1] - numeric[0]) / (len(numeric) - 1)


def _interval_width(values: List[Any], *, status: str, errors: List[float]) -> float:
    if len(values) < 3:
        return 0.22
    if not errors:
        return 0.16 if status not in {"overfitting", "degrading"} else 0.12
    mean_error = sum(errors) / len(errors)
    spread = sum(abs(error - mean_error) for error in errors) / len(errors)
    return max(0.08, min(0.25, spread + 0.05))


def _confidence(values: List[Any], errors: List[float]) -> float:
    curve_confidence = min(0.65, 0.25 + 0.08 * len(values))
    history_confidence = min(0.20, 0.04 * len(errors))
    return min(0.90, curve_confidence + history_confidence)


def _reasons(*, status: str, has_history: bool, sparse: bool, reported_slope_used: bool = False) -> List[str]:
    reasons = [f"curve_status={status}"]
    reasons.append("historical_calibration_available" if has_history else "historical_calibration_sparse")
    if sparse:
        reasons.append("curve_points_insufficient_for_confident_pruning")
    if reported_slope_used:
        reasons.append("reported_nse_slope_used")
    return reasons


def _prediction_errors(records: List[Dict[str, Any]], current_stage: str) -> List[float]:
    errors = []
    for item in records:
        record_stage = str(item.get("proxy_stage") or "")
        if record_stage and current_stage and record_stage != current_stage:
            continue
        value = _optional_float(item.get("prediction_error"))
        if value is not None:
            errors.append(value)
    return errors


def _numeric_values(values: List[Any]) -> List[float]:
    numeric = []
    for value in values:
        parsed = _optional_float(value)
        if parsed is not None:
            numeric.append(parsed)
    return numeric


def _clamp_nse(value: Any) -> float:
    return max(-1.0, min(1.0, _float(value, 0.0)))


def _last_float(values: List[Any], default: Any) -> float:
    return _float(values[-1], _float(default, 0.0)) if values else _float(default, 0.0)


def _optional_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _float(value: Any, default: float) -> float:
    parsed = _optional_float(value)
    return default if parsed is None else parsed
