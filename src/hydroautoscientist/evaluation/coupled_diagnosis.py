"""Conservative defect hypotheses for an already coupled model.

The temporal SHAP estimator explains *which observed input windows* influence
the current prediction.  It cannot, by itself, identify a unique additional
mechanism or prove that adding one will improve validation NSE.  This module
therefore stops at an auditable ``defect -> action-family`` hypothesis.  The
returned action families must still be passed through the graph enumerator and
validated with a paired Parent--Child training experiment.

The optional branch-ablation records produced by
``run_nh_temporal_attribution.py`` are used only to report whether the current
conceptual and neural sides of a fixed fusion boundary are being used.  They
are non-additive diagnostics, not branch-level SHAP values.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence


SCENARIOS = ("peak", "recession", "normal", "low_flow")

# These are intentionally action families rather than concrete modules.  A
# family can map to several legal implementations depending on the Parent
# graph, data contract, and process-chain requirements.
ACTION_FAMILIES: dict[str, tuple[str, ...]] = {
    "weak_peak_flow_response": (
        "adjust_routing_lag",
        "represent_snow_accumulation_melt",
        "modify_runoff_partition_storage",
    ),
    "weak_low_flow_response": (
        "strengthen_slow_flow_representation",
        "modify_runoff_partition_storage",
    ),
    "recession_response_mismatch": (
        "strengthen_slow_flow_representation",
        "modify_runoff_partition_storage",
    ),
    "evapotranspiration_mismatch": (
        "strengthen_evapotranspiration_representation",
        "modify_runoff_partition_storage",
    ),
    "mechanism_participation": (
        "dynamically_parameterize_process",
        "modify_runoff_partition_storage",
    ),
}

_PRECIP_TOKENS = ("precip", "rain", "prcp")
_SNOW_TOKENS = ("snow", "swe", "snow_depth")
_ET_TOKENS = (
    "evap",
    "pet",
    "solar",
    "srad",
    "temperature",
    "tmax",
    "tmin",
    "dewpoint",
    "vapor",
    "vp(",
)


def diagnose_coupled_shap_report(
    report: Mapping[str, Any],
    *,
    min_windows: int = 4,
    error_threshold: float = 0.10,
    shap_share_threshold: float = 0.20,
    branch_effect_threshold: float = 0.05,
) -> dict[str, Any]:
    """Return conservative, JSON-compatible hypotheses for one SHAP report.

    ``observation_standardized`` and ``model_output`` are compared in the
    same NH-standardized target space.  The thresholds are explicit in the
    output so a later audit can reproduce exactly why a hypothesis was emitted.
    A hypothesis is labelled ``exploratory_candidate`` only when its scenario
    has at least ``min_windows`` and a consistent error direction; otherwise
    it is retained as ``unknown`` context rather than silently promoted.
    """

    _validate_report(report)
    windows = list(report.get("windows") or [])
    if min_windows <= 0:
        raise ValueError("min_windows must be positive")
    if error_threshold <= 0 or shap_share_threshold <= 0 or branch_effect_threshold <= 0:
        raise ValueError("diagnostic thresholds must be positive")

    scenario_rows: dict[str, list[dict[str, Any]]] = {
        scenario: [] for scenario in SCENARIOS
    }
    branch_enabled = bool((report.get("branch_ablation") or {}).get("enabled"))
    for window in windows:
        scenario = str(window.get("scenario") or "").strip()
        if scenario not in scenario_rows:
            raise ValueError(f"unknown window scenario: {scenario!r}")
        attribution = window.get("attribution")
        if not isinstance(attribution, Mapping):
            raise ValueError("each window requires an attribution mapping")
        prediction = _finite(attribution.get("model_output"), "model_output")
        observation = _finite(
            window.get("observation_standardized"), "observation_standardized"
        )
        groups = attribution.get("groups") or []
        if not isinstance(groups, Sequence):
            raise ValueError("attribution.groups must be a sequence")
        branch = window.get("branch_effect")
        if branch_enabled and not isinstance(branch, Mapping):
            raise ValueError("branch ablation is enabled but a window has no branch_effect")
        scenario_rows[scenario].append(
            {
                "sample_index": window.get("sample_index"),
                "error": prediction - observation,
                "prediction": prediction,
                "observation": observation,
                "groups": list(groups),
                "branch": dict(branch) if isinstance(branch, Mapping) else None,
            }
        )

    scenario_summaries = {
        scenario: _summarize_scenario(rows)
        for scenario, rows in scenario_rows.items()
    }
    branch_summary = _summarize_branch_effects(
        windows, enabled=branch_enabled, relative_threshold=branch_effect_threshold
    )

    hypotheses: list[dict[str, Any]] = []
    for scenario in ("peak", "low_flow", "recession"):
        summary = scenario_summaries[scenario]
        if summary["window_count"] == 0:
            continue
        error = summary["mean_error"]
        top = summary["top_shap_groups"]
        category_shares = summary["category_abs_share"]
        if scenario == "peak" and error <= -error_threshold:
            if category_shares.get("snow", 0.0) >= shap_share_threshold:
                _append_hypothesis(
                    hypotheses,
                    "weak_peak_flow_response",
                    scenario,
                    summary,
                    top,
                    ACTION_FAMILIES["weak_peak_flow_response"],
                    reason="peak windows are under-predicted and snow-related inputs carry a large SHAP share",
                    min_windows=min_windows,
                )
            else:
                _append_hypothesis(
                    hypotheses,
                    "weak_peak_flow_response",
                    scenario,
                    summary,
                    top,
                    ACTION_FAMILIES["weak_peak_flow_response"],
                    reason="peak windows are under-predicted; temporal SHAP separates the rainfall/temperature timing signal from the existing coupled branch",
                    min_windows=min_windows,
                )

        if scenario == "low_flow" and error >= error_threshold:
            _append_hypothesis(
                hypotheses,
                "weak_low_flow_response",
                scenario,
                summary,
                top,
                ACTION_FAMILIES["weak_low_flow_response"],
                reason="low-flow windows are over-predicted, indicating that the current model does not fall far enough during dry conditions",
                min_windows=min_windows,
            )

        if scenario == "recession" and error >= error_threshold:
            _append_hypothesis(
                hypotheses,
                "recession_response_mismatch",
                scenario,
                summary,
                top,
                ACTION_FAMILIES["recession_response_mismatch"],
                reason="recession windows are over-predicted; the stored response is too persistent relative to the observed falling limb",
                min_windows=min_windows,
            )

        if (
            scenario in {"low_flow", "recession"}
            and error >= error_threshold
            and category_shares.get("et", 0.0) >= shap_share_threshold
        ):
            _append_hypothesis(
                hypotheses,
                "evapotranspiration_mismatch",
                scenario,
                summary,
                top,
                ACTION_FAMILIES["evapotranspiration_mismatch"],
                reason="dry/recession errors coincide with a large PET, radiation, temperature, or humidity SHAP share",
                min_windows=min_windows,
            )

    if branch_enabled and branch_summary["window_count"] >= min_windows:
        if branch_summary["conceptual_relative_effect_mean"] < branch_effect_threshold:
            hypotheses.append(
                {
                    "defect_tag": "mechanism_participation",
                    "scenario": "all",
                    "status": (
                        "exploratory_candidate"
                        if branch_summary["consistent_low_use"]
                        else "unknown"
                    ),
                    "confidence": 0.45 if branch_summary["consistent_low_use"] else 0.25,
                    "candidate_action_families": list(
                        ACTION_FAMILIES["mechanism_participation"]
                    ),
                    "reason": "zeroing the current conceptual projection changes the coupled output only weakly across the sampled windows",
                    "evidence": {
                        "branch_summary": branch_summary,
                        "threshold": branch_effect_threshold,
                    },
                    "limitations": [
                        "A weak ablation effect can also reflect a saturated or poorly scaled fusion head; it is not proof that the conceptual equations are wrong.",
                        "A concrete replacement or additional module still requires a legal graph candidate and paired Child training.",
                    ],
                }
            )

    return {
        "schema_version": "coupled_temporal_shap_diagnosis.v1",
        "status": "completed",
        "source": {
            "run_dir": str(report.get("run_dir") or ""),
            "basin": str(report.get("basin") or ""),
            "model": str(report.get("model") or ""),
            "period": str(report.get("period") or ""),
            "inference_only": bool(report.get("inference_only")),
            "test_access": str(report.get("test_access") or ""),
        },
        "thresholds": {
            "min_windows_per_scenario": min_windows,
            "error_threshold_standardized": error_threshold,
            "shap_share_threshold": shap_share_threshold,
            "branch_effect_threshold": branch_effect_threshold,
        },
        "scenario_summaries": scenario_summaries,
        "branch_summary": branch_summary,
        "hypotheses": hypotheses,
        "decision_boundary": {
            "role": "diagnostic_shortlist_only",
            "next_step": "pass action families through the Parent-specific graph enumerator, then run a paired validation-only Child experiment",
            "automatic_apply": False,
            "formal_memory_write": False,
        },
    }


def _validate_report(report: Mapping[str, Any]) -> None:
    if not isinstance(report, Mapping):
        raise ValueError("report must be a mapping")
    if report.get("status") != "completed":
        raise ValueError("only completed SHAP reports can be diagnosed")
    if report.get("inference_only") is not True:
        raise ValueError("coupled diagnosis requires an inference_only report")
    if report.get("training_started") is not False:
        raise ValueError("coupled diagnosis requires training_started=false")
    if report.get("period") != "validation":
        raise ValueError("coupled diagnosis is restricted to validation reports")
    if "forbidden" not in str(report.get("test_access") or "").lower():
        raise ValueError("report does not carry a forbidden test-access marker")
    if not isinstance(report.get("windows"), Sequence) or not report.get("windows"):
        raise ValueError("report must contain non-empty windows")


def _summarize_scenario(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    errors = [_finite(row.get("error"), "error") for row in rows]
    abs_errors = [abs(value) for value in errors]
    positive = sum(value > 0 for value in errors)
    negative = sum(value < 0 for value in errors)

    abs_by_group: dict[tuple[str, str], float] = defaultdict(float)
    signed_by_group: dict[tuple[str, str], list[float]] = defaultdict(list)
    abs_by_category: dict[str, float] = defaultdict(float)
    for row in rows:
        for raw_group in row.get("groups") or []:
            if not isinstance(raw_group, Mapping):
                continue
            variable = str(raw_group.get("variable") or "")
            horizon = str(raw_group.get("horizon") or "")
            attribution = _finite(raw_group.get("attribution"), "group attribution")
            key = (variable, horizon)
            abs_by_group[key] += abs(attribution)
            signed_by_group[key].append(attribution)
            abs_by_category[_feature_category(variable)] += abs(attribution)

    total_abs = sum(abs_by_group.values())
    top_groups = []
    for (variable, horizon), value in sorted(
        abs_by_group.items(), key=lambda item: (-item[1], item[0])
    )[:8]:
        signed = signed_by_group[(variable, horizon)]
        top_groups.append(
            {
                "variable": variable,
                "horizon": horizon,
                "mean_attribution": sum(signed) / len(signed),
                "mean_abs_attribution": value / len(rows),
                "abs_share": value / total_abs if total_abs else 0.0,
            }
        )
    category_total = sum(abs_by_category.values())
    category_share = {
        key: value / category_total if category_total else 0.0
        for key, value in sorted(abs_by_category.items())
    }
    consistency = max(positive, negative) / len(errors) if errors else 0.0
    return {
        "window_count": len(rows),
        "mean_error": sum(errors) / len(errors) if errors else 0.0,
        "mean_abs_error": sum(abs_errors) / len(abs_errors) if abs_errors else 0.0,
        "positive_error_rate": positive / len(errors) if errors else 0.0,
        "negative_error_rate": negative / len(errors) if errors else 0.0,
        "error_direction_consistency": consistency,
        "top_shap_groups": top_groups,
        "category_abs_share": category_share,
    }


def _summarize_branch_effects(
    windows: Iterable[Mapping[str, Any]],
    *,
    enabled: bool,
    relative_threshold: float,
) -> dict[str, Any]:
    records = [window.get("branch_effect") for window in windows]
    records = [record for record in records if isinstance(record, Mapping)]
    if not enabled:
        return {
            "enabled": False,
            "window_count": 0,
            "conceptual_relative_effect_mean": None,
            "data_relative_effect_mean": None,
            "non_additivity_mean": None,
            "consistent_low_use": False,
        }

    conceptual_abs: list[float] = []
    data_abs: list[float] = []
    relative_conceptual: list[float] = []
    relative_data: list[float] = []
    non_additivity: list[float] = []
    for record in records:
        full = _finite(record.get("full_output"), "full_output")
        data_only = _finite(record.get("data_only_output"), "data_only_output")
        conceptual_only = _finite(
            record.get("conceptual_only_output"), "conceptual_only_output"
        )
        conceptual_delta = _finite(
            record.get("conceptual_ablation_delta"), "conceptual_ablation_delta"
        )
        data_delta = _finite(record.get("data_ablation_delta"), "data_ablation_delta")
        conceptual_abs.append(abs(conceptual_delta))
        data_abs.append(abs(data_delta))
        scale = max(abs(full), abs(data_only), abs(conceptual_only), 1.0)
        relative_conceptual.append(abs(conceptual_delta) / scale)
        relative_data.append(abs(data_delta) / scale)
        non_additivity.append(
            _finite(record.get("non_additivity"), "non_additivity")
        )

    conceptual_mean = _mean(relative_conceptual)
    data_mean = _mean(relative_data)
    return {
        "enabled": True,
        "window_count": len(records),
        "conceptual_abs_effect_mean": _mean(conceptual_abs),
        "data_abs_effect_mean": _mean(data_abs),
        "conceptual_relative_effect_mean": conceptual_mean,
        "data_relative_effect_mean": data_mean,
        "non_additivity_mean": _mean(non_additivity),
        "conceptual_low_use_rate": sum(
            value < relative_threshold for value in relative_conceptual
        )
        / len(relative_conceptual),
        "consistent_low_use": bool(
            relative_conceptual
            and sum(value < relative_threshold for value in relative_conceptual)
            / len(relative_conceptual)
            >= 0.75
        ),
    }


def _append_hypothesis(
    output: list[dict[str, Any]],
    defect_tag: str,
    scenario: str,
    summary: Mapping[str, Any],
    top_groups: Sequence[Mapping[str, Any]],
    action_families: Sequence[str],
    *,
    reason: str,
    min_windows: int,
) -> None:
    count = int(summary.get("window_count") or 0)
    consistency = float(summary.get("error_direction_consistency") or 0.0)
    eligible = count >= min_windows and consistency >= 0.75
    confidence = min(
        0.55,
        0.20 + 0.20 * min(1.0, count / max(min_windows, 1)) + 0.20 * consistency,
    )
    output.append(
        {
            "defect_tag": defect_tag,
            "scenario": scenario,
            "status": "exploratory_candidate" if eligible else "unknown",
            "confidence": confidence,
            "candidate_action_families": list(action_families),
            "reason": reason,
            "evidence": {
                "window_count": count,
                "mean_error": summary.get("mean_error"),
                "mean_abs_error": summary.get("mean_abs_error"),
                "error_direction_consistency": consistency,
                "category_abs_share": summary.get("category_abs_share", {}),
                "top_shap_groups": list(top_groups),
            },
            "limitations": [
                "Temporal SHAP identifies influential input windows, not a unique physical cause.",
                "The action family is only a candidate shortlist; module compatibility and Parent-specific graph enumeration remain mandatory.",
                "A paired Child training result is required before calling the candidate effective.",
            ],
        }
    )


def _feature_category(variable: str) -> str:
    lowered = variable.lower()
    if any(token in lowered for token in _SNOW_TOKENS):
        return "snow"
    if any(token in lowered for token in _PRECIP_TOKENS):
        return "precipitation"
    if any(token in lowered for token in _ET_TOKENS):
        return "et"
    return "other"


def _finite(value: Any, name: str) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


__all__ = ["ACTION_FAMILIES", "SCENARIOS", "diagnose_coupled_shap_report"]
