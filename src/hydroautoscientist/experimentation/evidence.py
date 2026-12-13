"""Evidence package helpers for value-guided search."""

from typing import Any, Dict, Iterable, Optional


def build_evidence_package(
    *,
    task_id: str,
    path_id: str,
    iteration: int,
    action_id: str,
    run_level: str,
    experiment_output: Dict[str, Any],
    state_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the Experimenter evidence package from an experiment result dict."""
    curve_summary = experiment_output.get("training_curve_summary") or {}
    static_check = experiment_output.get("static_check") or {}
    duplicate_source = experiment_output.get("duplicate_experiment") or static_check.get("duplicate_experiment") or {}
    metrics = experiment_output.get("metrics") or duplicate_source.get("metrics") or duplicate_source.get("source_metrics") or {}
    classification = classify_experiment_failure(experiment_output, static_check)
    failure = classification["failure"]
    budget_stage = experiment_output.get("budget_stage")
    normalized_run_level = normalize_evidence_run_level(run_level, budget_stage)
    curve_features = _duplicate_curve_features(classification, curve_summary)
    physics_diagnostics = extract_physics_diagnostics(experiment_output)
    failure_observations = build_failure_observations(
        metrics=metrics,
        curve_features=curve_features,
        physics_diagnostics=physics_diagnostics,
        failure=failure,
        static_check=static_check,
    )
    return {
        "evidence_id": experiment_output.get("evidence_id") or f"ev_{task_id}_{path_id}_iter_{iteration:03d}",
        "source_evidence_id": experiment_output.get("source_evidence_id"),
        "execution_mode": experiment_output.get("execution_mode") or "unknown",
        "independent_sample": experiment_output.get("independent_sample"),
        "effective_config_hash": experiment_output.get("effective_config_hash"),
        "source_effective_config_hash": experiment_output.get("source_effective_config_hash"),
        "state_id": state_id or f"{task_id}_{path_id}_iter_{iteration:03d}",
        "path_id": path_id,
        "iteration": iteration,
        "search_round": (
            experiment_output.get("search_round")
            if experiment_output.get("search_round") is not None
            else experiment_output.get("search_step")
        ),
        "training_run": experiment_output.get("training_run"),
        "new_search_candidate": experiment_output.get("new_search_candidate"),
        "action_id": action_id,
        "run_level": normalized_run_level,
        "evidence_role": classification["evidence_role"],
        "failure_classification": {
            key: value for key, value in classification.items()
            if key not in {"failure", "duplicate_experiment"}
        },
        "budget_stage": budget_stage,
        "budget_label": experiment_output.get("budget_label"),
        "target_full_epochs": experiment_output.get("target_full_epochs"),
        "max_epochs": experiment_output.get("max_epochs"),
        "budget_source": experiment_output.get("budget_source"),
        "budget_rationale": experiment_output.get("budget_rationale"),
        "adaptive_scale_band": experiment_output.get("adaptive_scale_band"),
        "estimated_train_windows": experiment_output.get("estimated_train_windows"),
        "observed_epochs": experiment_output.get("observed_epochs") or curve_summary.get("final_epoch"),
        "early_stopped": experiment_output.get("early_stopped") is True,
        "early_stopping_floor_epochs": experiment_output.get(
            "early_stopping_floor_epochs"
        ),
        "selected_checkpoint_epoch": experiment_output.get(
            "selected_checkpoint_epoch"
        ),
        "selected_checkpoint_source": experiment_output.get(
            "selected_checkpoint_source"
        ),
        "checkpoint_reused": experiment_output.get("checkpoint_reused"),
        "checkpoint_reuse_error": experiment_output.get("checkpoint_reuse_error"),
        "run_dir": experiment_output.get("run_dir"),
        "metric_split": experiment_output.get("metric_split") or experiment_output.get("evaluation_period"),
        "metric_snapshot": metrics,
        "curve_series": experiment_output.get("curve_series") or curve_summary.get("curve_series") or {},
        "curve_features": curve_features,
        "physics_diagnostics": physics_diagnostics,
        "direct_mechanism_endpoints": experiment_output.get(
            "direct_mechanism_endpoints"
        )
        or {},
        "mechanism_participation": experiment_output.get(
            "mechanism_participation"
        )
        or {},
        "failure_observations": failure_observations,
        "failure_attribution": experiment_output.get("failure_attribution") or {},
        "runtime_cost": experiment_output.get("runtime_cost") or {},
        "failure": failure,
        "duplicate_experiment": classification.get("duplicate_experiment") or {},
        "source_path_id": (classification.get("duplicate_experiment") or {}).get("path_id"),
        "source_iteration": (classification.get("duplicate_experiment") or {}).get("iteration"),
        "static_check": static_check,
        "artifacts": {
            key: str(value)
            for key, value in {
                "config_path": experiment_output.get("config_path"),
                "run_dir": experiment_output.get("run_dir"),
                "log_path": experiment_output.get("training_log_path"),
                "metrics_path": experiment_output.get("metrics_path"),
                "model_path": experiment_output.get("model_path"),
            }.items()
            if value
        },
    }


def build_failure_observations(
    *,
    metrics: Dict[str, Any],
    curve_features: Dict[str, Any],
    physics_diagnostics: Dict[str, Any],
    failure: Optional[Dict[str, Any]],
    static_check: Dict[str, Any],
) -> Dict[str, Any]:
    """Collect observable failure symptoms without assigning causal meaning."""
    observations = []

    def add(kind: str, severity: str, source: str, **evidence: Any) -> None:
        observations.append(
            {
                "type": kind,
                "severity": severity,
                "source": source,
                "evidence": {key: value for key, value in evidence.items() if value is not None},
            }
        )

    nse = _finite_float(_first_metric(metrics or {}, ("NSE", "nse")))
    kge = _finite_float(_first_metric(metrics or {}, ("KGE", "kge")))
    bias = _finite_float(_first_metric(metrics or {}, ("Bias", "Beta-NSE", "bias", "beta_nse")))
    if metrics and nse is None:
        add("metric_missing_or_nan", "high", "metrics", metric="NSE", value=(metrics or {}).get("NSE"))
    elif nse is not None and nse < 0.30:
        add("low_nse", "high" if nse < 0.10 else "medium", "metrics", metric="NSE", value=nse)
    if metrics and kge is None:
        add("metric_missing_or_nan", "medium", "metrics", metric="KGE", value=(metrics or {}).get("KGE"))
    elif kge is not None and kge < 0.25:
        add("low_kge", "high" if kge < 0.0 else "medium", "metrics", metric="KGE", value=kge)
    if bias is not None and abs(bias) > 0.20:
        add("high_bias", "high" if abs(bias) > 0.35 else "medium", "metrics", metric="Bias", value=bias)

    curve_status = str((curve_features or {}).get("convergence_status") or "").strip().lower()
    if curve_status in {"still_improving", "undertrained"}:
        add(
            "curve_still_improving",
            "medium",
            "curve_features",
            convergence_status=curve_status,
            nse_slope=_finite_float((curve_features or {}).get("nse_slope")),
            val_loss_slope=_finite_float((curve_features or {}).get("val_loss_slope")),
        )
    elif curve_status in {"overfitting", "degrading", "plateau"}:
        add(
            f"curve_{curve_status}",
            "high" if curve_status in {"overfitting", "degrading"} else "medium",
            "curve_features",
            convergence_status=curve_status,
            generalization_gap=_finite_float((curve_features or {}).get("generalization_gap")),
        )

    if _physics_available(physics_diagnostics):
        thresholds = {
            "water_balance_error": 0.25,
            "peak_flow_bias": 0.25,
            "low_flow_bias": 0.25,
            "seasonal_bias": 0.25,
        }
        for key, threshold in thresholds.items():
            value = _finite_float((physics_diagnostics or {}).get(key))
            if value is not None and abs(value) >= threshold:
                add(key, "high" if abs(value) >= threshold * 1.5 else "medium", "physics_diagnostics", value=value)
        flow = (physics_diagnostics or {}).get("flow_diagnostics")
        if not isinstance(flow, dict):
            flow = (physics_diagnostics or {}).get("dryland_diagnostics")
        flow = flow if isinstance(flow, dict) else physics_diagnostics or {}
        zero_obs = _finite_float(flow.get("zero_flow_frequency_obs"))
        zero_pred = _finite_float(flow.get("zero_flow_frequency_pred"))
        if zero_obs is not None and zero_pred is not None and abs(zero_obs - zero_pred) >= 0.15:
            add(
                "zero_flow_frequency_mismatch",
                "high" if abs(zero_obs - zero_pred) >= 0.35 else "medium",
                "physics_diagnostics",
                observed=zero_obs,
                predicted=zero_pred,
                gap=round(zero_obs - zero_pred, 6),
            )
        # ---- peak timing bias observation ----
        timing = flow.get("peak_timing_bias")
        if isinstance(timing, dict) and timing.get("status") == "available":
            mean_timing = _finite_float(timing.get("mean_timing_bias"))
            if mean_timing is not None and abs(mean_timing) >= 0.10:
                add(
                    "peak_timing_bias",
                    "high" if abs(mean_timing) >= 0.25 else "medium",
                    "physics_diagnostics",
                    value=mean_timing,
                    direction="delayed" if mean_timing > 0 else "advanced",
                )
        elif isinstance(timing, (int, float)):
            # plain scalar fallback (e.g., from aggregated diagnostics without structured timing dict)
            scalar_timing = _finite_float(timing)
            if scalar_timing is not None and abs(scalar_timing) >= 0.10:
                add(
                    "peak_timing_bias",
                    "high" if abs(scalar_timing) >= 0.25 else "medium",
                    "physics_diagnostics",
                    value=scalar_timing,
                    direction="delayed" if scalar_timing > 0 else "advanced",
                )

    if isinstance(failure, dict) and failure:
        category = str(failure.get("failure_category") or failure.get("failure_type") or "unknown")
        add(
            "experiment_failure",
            "high",
            "failure",
            failure_type=failure.get("failure_type"),
            failure_category=category,
            message=failure.get("message"),
        )
    if isinstance(static_check, dict) and static_check.get("failure"):
        failure_payload = static_check.get("failure") if isinstance(static_check.get("failure"), dict) else {}
        failed_checks = list(static_check.get("failed_checks") or failure_payload.get("failed_checks") or [])
        observation_type = (
            "data_support_gap"
            if any("data" in str(check).lower() or "static" in str(check).lower() for check in failed_checks)
            else "static_validation_failure"
        )
        add(
            observation_type,
            "high",
            "static_check",
            failed_checks=failed_checks,
            message=failure_payload.get("message") or static_check.get("message"),
        )

    return {
        "schema_version": 1,
        "observations": observations,
        "summary_tags": list(dict.fromkeys(item["type"] for item in observations)),
    }


def normalize_evidence_run_level(run_level: Any, budget_stage: Any) -> str:
    """Keep evidence run_level consistent with progressive budget stage labels."""
    level = str(run_level or "").strip().lower()
    stage = str(budget_stage or "").strip().lower()
    if stage in {"proxy_5", "extended_proxy_15"}:
        return "proxy_run"
    if stage == "static_check":
        return "static_check"
    if stage == "full_run":
        return "full_run"
    if level in {"static_check", "proxy_run", "full_run"}:
        return level
    return "full_run"


def classify_experiment_failure(
    experiment_output: Dict[str, Any],
    static_check: Dict[str, Any],
) -> Dict[str, Any]:
    """Normalize engineering/scientific/duplicate/static failure semantics."""
    direct_duplicate = experiment_output.get("duplicate_experiment") or {}
    static_duplicate = static_check.get("duplicate_experiment") or {}
    duplicate = direct_duplicate or static_duplicate
    status = str(experiment_output.get("experiment_status") or experiment_output.get("status") or "").strip().lower()
    if (
        direct_duplicate
        or (isinstance(static_duplicate, dict) and static_duplicate.get("duplicate") is True)
        or status in {"skipped_duplicate", "duplicate"}
    ):
        duplicate_metrics = (
            experiment_output.get("metrics")
            or duplicate.get("metrics")
            or duplicate.get("source_metrics")
            or {}
        )
        missing_metrics = not bool(duplicate_metrics)
        return {
            "failure": None,
            "failure_type": "duplicate_experiment_missing_metrics" if missing_metrics else "duplicate_experiment",
            "failure_category": "duplicate_reference",
            "is_engineering_failure": False,
            "is_scientific_failure": False,
            "evidence_role": (
                "historical_duplicate_reference_missing_metrics"
                if missing_metrics
                else "historical_duplicate_reference"
            ),
            "duplicate_experiment": duplicate,
        }

    if experiment_output.get("error") or experiment_output.get("failure"):
        failure_type = str(
            experiment_output.get("failure_type")
            or experiment_output.get("failure_category")
            or "runtime_error"
        )
        failure_category = str(experiment_output.get("failure_category") or _default_failure_category(failure_type))
        return {
            "failure": {
                "failure_type": failure_type,
                "failure_category": failure_category,
                "message": experiment_output.get("error") or experiment_output.get("failure"),
                "is_engineering_failure": failure_category == "engineering_failure",
                "is_scientific_failure": failure_category == "scientific_failure",
            },
            "failure_type": failure_type,
            "failure_category": failure_category,
            "is_engineering_failure": failure_category == "engineering_failure",
            "is_scientific_failure": failure_category == "scientific_failure",
            "evidence_role": (
                "failed_scientific_hypothesis"
                if failure_category == "scientific_failure"
                else "failed_execution"
            ),
        }

    if static_check.get("failure"):
        failure = dict(static_check.get("failure") or {})
        failure_type = str(failure.get("failure_type") or "static_check_failed")
        failure_category = str(failure.get("failure_category") or "engineering_failure")
        failure["failure_type"] = failure_type
        failure["failure_category"] = failure_category
        failure["is_engineering_failure"] = failure_category == "engineering_failure"
        failure["is_scientific_failure"] = failure_category == "scientific_failure"
        return {
            "failure": failure,
            "failure_type": failure_type,
            "failure_category": failure_category,
            "is_engineering_failure": failure["is_engineering_failure"],
            "is_scientific_failure": failure["is_scientific_failure"],
            "evidence_role": "failed_static_check",
        }

    return {
        "failure": None,
        "failure_type": None,
        "failure_category": None,
        "is_engineering_failure": False,
        "is_scientific_failure": False,
        "evidence_role": "new_runtime_evidence",
    }


def extract_curve_features_from_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize existing training curve summaries into value evidence fields."""
    return {
        "train_loss_slope": _optional_float(summary.get("train_loss_slope")),
        "val_loss_slope": _optional_float(summary.get("val_loss_slope")),
        "nse_slope": _optional_float(summary.get("nse_slope")),
        "generalization_gap": _optional_float(summary.get("generalization_gap")),
        "oscillation_score": _optional_float(summary.get("oscillation_score")),
        "convergence_status": summary.get("convergence_status") or summary.get("diagnosis") or "unknown",
    }


def _duplicate_curve_features(classification: Dict[str, Any], summary: Dict[str, Any]) -> Dict[str, Any]:
    if summary:
        return extract_curve_features_from_summary(summary)
    if str(classification.get("failure_type") or "").startswith("duplicate_experiment"):
        return {
            "train_loss_slope": None,
            "val_loss_slope": None,
            "nse_slope": None,
            "generalization_gap": None,
            "oscillation_score": None,
            "convergence_status": "unknown",
            "status": "unavailable",
            "unavailable_reason": "historical_duplicate_reference",
        }
    return extract_curve_features_from_summary(summary)


def extract_curve_features(train_losses: Iterable[float], val_losses: Iterable[float]) -> Dict[str, Any]:
    """Extract simple slope and gap features from loss curves."""
    train = [float(value) for value in train_losses or []]
    val = [float(value) for value in val_losses or []]
    train_slope = _estimate_slope(train)
    val_slope = _estimate_slope(val)
    gap = (val[-1] - train[-1]) if train and val else None
    status = "unknown"
    if val_slope is not None:
        if val_slope < -0.001:
            status = "still_improving"
        elif val_slope > 0.001:
            status = "degrading"
        else:
            status = "plateau"
    return {
        "train_loss_slope": train_slope,
        "val_loss_slope": val_slope,
        "generalization_gap": gap,
        "oscillation_score": _oscillation_score(val),
        "convergence_status": status,
    }


def extract_physics_diagnostics(experiment_output: Dict[str, Any]) -> Dict[str, Any]:
    """Collect and normalize physical diagnostics already present in Experimenter output."""
    diagnostics = dict(experiment_output.get("physics_diagnostics") or {})
    direct_endpoints = experiment_output.get("direct_mechanism_endpoints")
    if isinstance(direct_endpoints, dict) and direct_endpoints:
        diagnostics["direct_mechanism_endpoints"] = direct_endpoints
    mechanism_participation = experiment_output.get("mechanism_participation")
    if isinstance(mechanism_participation, dict) and mechanism_participation:
        diagnostics["mechanism_participation"] = mechanism_participation
    metrics = experiment_output.get("metrics") or {}
    if "Bias" in metrics and "water_balance_error" not in diagnostics:
        diagnostics["water_balance_error"] = abs(_optional_float(metrics.get("Bias")) or 0.0)
    aliases = {
        "peak_flow_bias": ("peak_flow_bias", "PeakFlowBias", "peak_bias", "FHV"),
        "low_flow_bias": ("low_flow_bias", "LowFlowBias", "low_bias", "FLV"),
        "seasonal_bias": ("seasonal_bias", "SeasonalBias"),
        "hydrograph_shape_score": ("hydrograph_shape_score", "HydrographShapeScore", "shape_score"),
    }
    for target, source_keys in aliases.items():
        if target in diagnostics:
            continue
        value = _first_metric(metrics, source_keys)
        if value is not None:
            diagnostics[target] = value
    return _normalize_physics_diagnostics(diagnostics)


def _normalize_physics_diagnostics(diagnostics: Dict[str, Any]) -> Dict[str, Any]:
    normalized = dict(diagnostics or {})
    core_keys = ("water_balance_error", "peak_flow_bias", "low_flow_bias", "seasonal_bias")
    for key in core_keys:
        normalized.setdefault(key, None)
    available = [key for key in core_keys if normalized.get(key) is not None]
    direct = normalized.get("direct_mechanism_endpoints")
    direct_available = (
        isinstance(direct, dict)
        and str(direct.get("status") or "").strip().lower()
        in {"available", "partial"}
    )
    participation = normalized.get("mechanism_participation")
    participation_available = (
        isinstance(participation, dict)
        and str(participation.get("status") or "").strip().lower()
        in {"demonstrated", "forward_only"}
    )
    normalized["schema_version"] = int(normalized.get("schema_version") or 1)
    if not available and not direct_available and not participation_available:
        normalized["status"] = "unavailable"
        normalized["reliable"] = False
        normalized["unavailable_reason"] = (
            normalized.get("unavailable_reason") or "no_physics_diagnostics_available"
        )
        return normalized
    normalized["status"] = (
        "available"
        if len(available) == len(core_keys) or direct_available
        else "partial"
    )
    normalized["reliable"] = bool(normalized.get("reliable", True))
    normalized["unavailable_reason"] = normalized.get("unavailable_reason")
    return normalized


def _estimate_slope(values: list[float]) -> Optional[float]:
    if len(values) < 2:
        return None
    return round((values[-1] - values[0]) / (len(values) - 1), 6)


def _oscillation_score(values: list[float]) -> Optional[float]:
    if len(values) < 3:
        return None
    turns = 0
    previous = values[1] - values[0]
    for index in range(2, len(values)):
        current = values[index] - values[index - 1]
        if current and previous and (current > 0) != (previous > 0):
            turns += 1
        previous = current
    return round(turns / max(1, len(values) - 2), 4)


def _optional_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first_metric(metrics: Dict[str, Any], keys: Iterable[str]) -> Optional[float]:
    for key in keys:
        if key in metrics:
            return _optional_float(metrics.get(key))
    return None


def _finite_float(value: Any) -> Optional[float]:
    parsed = _optional_float(value)
    if parsed is None or parsed != parsed or parsed in {float("inf"), float("-inf")}:
        return None
    return parsed


def _physics_available(physics_diagnostics: Dict[str, Any]) -> bool:
    if not isinstance(physics_diagnostics, dict) or not physics_diagnostics:
        return False
    if str(physics_diagnostics.get("status") or "").strip().lower() == "unavailable":
        return False
    if physics_diagnostics.get("reliable") is False:
        return False
    return True


def _default_failure_category(failure_type: str) -> str:
    if str(failure_type or "").strip().lower() in {"scientific_failure", "low_value_scientific_path"}:
        return "scientific_failure"
    return "engineering_failure"
