"""Profile-conditioned data requirements for basin regimes."""

from __future__ import annotations

from typing import Any, Dict, List


BASE_DYNAMIC_INPUTS = ["prcp(mm/day)", "tmax(C)", "tmin(C)", "srad(W/m2)", "vp(Pa)"]
BASE_STATIC_ATTRIBUTES = ["elev_mean", "slope_mean", "area_gages2"]
BASE_STATIC_FEATURES = ["elev_mean", "slope_mean", "area"]


def regime_data_requirements(profile: Dict[str, Any]) -> Dict[str, List[str]]:
    """Return recommended dynamic and static inputs for a basin regime profile."""

    label = str(profile.get("regime_label") or "unknown")
    summary = profile.get("attribute_summary") or {}
    dynamic = list(BASE_DYNAMIC_INPUTS)
    static = list(BASE_STATIC_ATTRIBUTES)
    static_features = list(BASE_STATIC_FEATURES)

    if label in {"arid", "semi_humid", "flashy"}:
        dynamic.append("pet(mm/day)")
        static.extend(["aridity", "pet_mean", "p_mean", "soil_porosity", "soil_conductivity"])
        static_features.extend(["aridity", "pet_mean", "p_mean", "soil_water_capacity", "soil_texture"])

    if label == "snow" or _as_float(summary.get("frac_snow_mean")) >= 0.2:
        dynamic.extend(["swe(mm)", "snow_depth_water_equivalent_mean"])
        static.extend(["frac_snow", "elev_mean"])
        static_features.extend(["frac_snow", "elev_mean"])

    if label == "humid":
        dynamic.append("pet(mm/day)")
        static.extend(["p_mean", "runoff_ratio", "soil_porosity"])
        static_features.extend(["p_mean", "runoff_ratio", "soil_water_capacity"])

    if label == "flashy":
        static.extend(["area_gages2", "slope_mean", "high_prec_freq"])
        static_features.extend(["area", "slope_mean", "high_prec_freq"])

    return {
        "dynamic_inputs": _dedupe(dynamic),
        "static_attributes": _dedupe(static),
        "static_features": _dedupe(static_features),
    }


def diagnostic_features(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Expose compact regime diagnostics for memory and downstream prompts."""

    summary = profile.get("attribute_summary") or {}
    coverage = profile.get("attribute_coverage") or {}
    return {
        "aridity_mean": summary.get("aridity_mean"),
        "frac_snow_mean": summary.get("frac_snow_mean"),
        "high_prec_freq_mean": summary.get("high_prec_freq_mean"),
        "area_mean": summary.get("area_mean"),
        "runoff_ratio_mean": summary.get("runoff_ratio_mean"),
        "usable_attribute_coverage": max(
            _as_float(coverage.get("aridity")),
            _as_float(coverage.get("frac_snow")),
            _as_float(coverage.get("high_prec_freq")),
        ),
    }


def _dedupe(values: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for value in values:
        if value not in seen:
            out.append(value)
            seen.add(value)
    return out


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
