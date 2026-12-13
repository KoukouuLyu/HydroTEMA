"""Extract validation-only mechanism endpoints from NeuralHydrology logs.

The physics regularization hook reports unweighted, per-output mean squared
penalties on every validation epoch.  This module turns those logged values
into an explicit, checkpoint-aligned evidence contract.  It deliberately does
not rename the water-partition proxy as a full catchment water balance: the
current constraint uses an evapotranspiration proxy and overlapping windows.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Optional


_VALIDATION_LINE = re.compile(
    r"Epoch\s+(?P<epoch>\d+)\s+average validation loss:[^\r\n]*",
    re.IGNORECASE,
)
_PENALTY = re.compile(
    r"avg_physics_penalty(?P<suffix>__[A-Za-z0-9_]+)?:\s*"
    r"(?P<value>[-+0-9.eE]+)",
    re.IGNORECASE,
)


_KNOWN_ENDPOINTS: dict[str, dict[str, str]] = {
    "phy_water_balance_constraint": {
        "endpoint_id": "window_mean_water_partition_residual_rmse",
        "mechanism_family": "water_balance",
        "implementation": "precipitation_minus_evapotranspiration_proxy_minus_runoff",
        "unit": "physical_target_unit_per_time_step",
    },
    "phy_water_balance_residual_storage_conservation": {
        "endpoint_id": "water_balance_residual_rmse",
        "mechanism_family": "water_balance",
        "implementation": "storage_change_minus_net_inflow_residual",
        "unit": "physical_target_unit_per_time_step",
    },
    "phy_baseflow_separation_constraint": {
        "endpoint_id": "baseflow_recession_residual_rmse",
        "mechanism_family": "baseflow_recession",
        "implementation": "dry_weighted_baseflow_recession_residual",
        "unit": "physical_target_unit_per_time_step",
    },
    "phy_momentum_conservation_constraint": {
        "endpoint_id": "momentum_proxy_residual_rmse",
        "mechanism_family": "routing_momentum",
        "implementation": "kinematic_wave_momentum_proxy_residual",
        "unit": "constraint_specific_physical_unit",
    },
}


def _finite(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _endpoint_definition(penalty_key: str) -> dict[str, str]:
    known = _KNOWN_ENDPOINTS.get(penalty_key)
    if known is not None:
        return dict(known)
    endpoint_suffix = penalty_key or "aggregate"
    return {
        "endpoint_id": f"physics_penalty_rmse__{endpoint_suffix}",
        "mechanism_family": "unknown_physics_constraint",
        "implementation": "declared_model_physics_penalty",
        "unit": "constraint_specific_physical_unit",
    }


def parse_validation_physics_penalties(log_text: str) -> dict[str, list[dict[str, Any]]]:
    """Return per-constraint validation penalty series keyed by output suffix."""

    by_key: dict[str, list[dict[str, Any]]] = {}
    for match in _VALIDATION_LINE.finditer(log_text or ""):
        epoch = int(match.group("epoch"))
        line = match.group(0)
        parsed: list[tuple[str, float]] = []
        for penalty in _PENALTY.finditer(line):
            value = _finite(penalty.group("value"))
            if value is None or value < 0.0:
                continue
            suffix = str(penalty.group("suffix") or "").removeprefix("__")
            parsed.append((suffix or "aggregate", value))

        # Per-output values are scientifically attributable.  Drop the total
        # aggregate when both are present so it is not counted as a mechanism.
        if any(key != "aggregate" for key, _value in parsed):
            parsed = [(key, value) for key, value in parsed if key != "aggregate"]
        for key, value in parsed:
            by_key.setdefault(key, []).append(
                {
                    "epoch": epoch,
                    "mean_squared_penalty": value,
                    "residual_rmse": math.sqrt(value),
                }
            )
    return by_key


def collect_direct_mechanism_endpoints(
    log_text: str,
    *,
    selected_checkpoint_epoch: Optional[int],
    metric_split: str = "validation",
) -> dict[str, Any]:
    """Build a fail-closed, checkpoint-aligned direct-endpoint summary."""

    series_by_key = parse_validation_physics_penalties(log_text)
    if not series_by_key:
        return {
            "schema_version": 1,
            "status": "unavailable",
            "source": "neuralhydrology_output_log",
            "metric_split": "validation",
            "selected_checkpoint_epoch": selected_checkpoint_epoch,
            "requested_metric_split": str(metric_split),
            "unavailable_reason": "no_validation_physics_penalty",
            "endpoints": {},
        }

    available_epochs = sorted(
        {int(row["epoch"]) for series in series_by_key.values() for row in series}
    )
    if selected_checkpoint_epoch is None:
        selected_epoch = max(available_epochs)
        epoch_selection = "latest_available_without_checkpoint_epoch"
    else:
        selected_epoch = int(selected_checkpoint_epoch)
        epoch_selection = "selected_checkpoint_epoch"

    endpoints: dict[str, dict[str, Any]] = {}
    missing_at_selected: list[str] = []
    for penalty_key, series in sorted(series_by_key.items()):
        definition = _endpoint_definition(penalty_key)
        selected = next(
            (row for row in series if int(row["epoch"]) == selected_epoch),
            None,
        )
        endpoint_id = definition.pop("endpoint_id")
        if selected is None:
            missing_at_selected.append(endpoint_id)
            endpoints[endpoint_id] = {
                "status": "unavailable",
                "penalty_output_key": penalty_key,
                "unavailable_reason": "selected_checkpoint_epoch_not_logged",
                "available_epochs": [int(row["epoch"]) for row in series],
                **definition,
            }
            continue
        endpoints[endpoint_id] = {
            "status": "available",
            "direction": "lower_is_better",
            "value": float(selected["residual_rmse"]),
            "raw_mean_squared_penalty": float(selected["mean_squared_penalty"]),
            "penalty_output_key": penalty_key,
            "aggregation": "sqrt(mean validation physics penalty)",
            "selected_epoch": selected_epoch,
            "available_epoch_count": len(series),
            "first_epoch_value": float(series[0]["residual_rmse"]),
            "last_epoch_value": float(series[-1]["residual_rmse"]),
            **definition,
        }

    available_count = sum(
        endpoint.get("status") == "available" for endpoint in endpoints.values()
    )
    return {
        "schema_version": 1,
        "status": (
            "available"
            if available_count == len(endpoints)
            else "partial"
            if available_count
            else "unavailable"
        ),
        "source": "neuralhydrology_validation_log",
        "metric_split": "validation",
        "requested_metric_split": str(metric_split),
        "selected_checkpoint_epoch": selected_epoch,
        "epoch_selection": epoch_selection,
        "scientific_boundary": (
            "Internal validation-loss endpoints; water partition uses the current "
            "evapotranspiration proxy and is not a full observed P-ET-Q closure."
        ),
        "available_endpoint_count": available_count,
        "missing_at_selected_checkpoint": missing_at_selected,
        "endpoints": endpoints,
    }


def endpoint_values(payload: Mapping[str, Any]) -> dict[str, float]:
    """Return finite available endpoint values for metric/evidence adapters."""

    endpoints = payload.get("endpoints") if isinstance(payload, Mapping) else None
    if not isinstance(endpoints, Mapping):
        return {}
    values: dict[str, float] = {}
    for endpoint_id, row in endpoints.items():
        if not isinstance(row, Mapping) or row.get("status") != "available":
            continue
        value = _finite(row.get("value"))
        if value is not None:
            values[str(endpoint_id)] = value
    return values
