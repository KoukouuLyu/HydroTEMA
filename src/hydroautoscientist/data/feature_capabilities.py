"""Semantic feature capability resolution for dataset attributes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional


STATIC_FEATURE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class FeatureRule:
    feature: str
    aliases: tuple[str, ...]
    support_level: str = "alias"
    proxy: bool = False
    require_all: bool = False


STATIC_FEATURE_RULES: tuple[FeatureRule, ...] = (
    FeatureRule("aridity", ("aridity", "aridity_fao_pm", "aridity_era5_land", "ari_ix_sav")),
    FeatureRule("pet_mean", ("pet_mean", "pet_mean_fao_pm", "pet_mean_era5_land", "pet_mm_syr")),
    FeatureRule("p_mean", ("p_mean", "pre_mm_syr")),
    FeatureRule("frac_snow", ("frac_snow", "snw_pc_syr")),
    FeatureRule("slope_mean", ("slope_mean", "slope", "slp_dg_sav")),
    FeatureRule("area", ("area", "area_gages2", "area_fraction_used_for_aggregation")),
    FeatureRule("area_gages2", ("area_gages2", "area", "area_fraction_used_for_aggregation")),
    FeatureRule("elev_mean", ("elev_mean", "ele_mt_sav")),
    FeatureRule("runoff_ratio", ("runoff_ratio", "run_mm_syr", "runoff_mm_syr")),
    FeatureRule("high_prec_freq", ("high_prec_freq",)),
    FeatureRule("soil_water_capacity", ("soil_water_capacity", "soil_porosity", "porosity", "swc_pc_syr"), "proxy", True),
    FeatureRule(
        "soil_water_capacity",
        tuple(f"swc_pc_s{idx:02d}" for idx in range(1, 13)),
        "proxy",
        True,
    ),
    FeatureRule(
        "soil_texture",
        ("cly_pc_sav", "slt_pc_sav", "snd_pc_sav"),
        "proxy",
        True,
    ),
    FeatureRule("soil_conductivity_proxy", ("soil_conductivity", "ksat", "ero_kh_sav"), "proxy", True),
)


class FeatureCapabilityResolver:
    """Resolve dataset-native static attributes into hydrologic feature semantics."""

    schema_version = STATIC_FEATURE_SCHEMA_VERSION

    def resolve_static_features(
        self,
        *,
        dataset: str,
        static_attributes: Iterable[Any],
    ) -> Dict[str, Dict[str, Any]]:
        del dataset  # Reserved for future dataset-specific rule overrides.
        original_by_norm: Dict[str, List[str]] = {}
        for attribute in static_attributes or []:
            text = str(attribute or "").strip()
            if not text:
                continue
            original_by_norm.setdefault(_normalize(text), []).append(text)

        capabilities: Dict[str, Dict[str, Any]] = {}
        for rule in STATIC_FEATURE_RULES:
            source_fields: List[str] = []
            for alias in rule.aliases:
                source_fields.extend(original_by_norm.get(_normalize(alias), []))
            source_fields = _dedupe(source_fields)
            if not source_fields:
                continue
            existing = capabilities.get(rule.feature)
            support_level = _support_level(rule, source_fields)
            payload = {
                "feature": rule.feature,
                "source_fields": source_fields,
                "support_level": support_level,
                "usable_for_training": True,
                "usable_for_capability": True,
                "is_proxy": bool(rule.proxy or support_level == "proxy"),
            }
            if existing is None:
                capabilities[rule.feature] = payload
                continue
            existing["source_fields"] = _dedupe(list(existing.get("source_fields") or []) + source_fields)
            existing["is_proxy"] = bool(existing.get("is_proxy")) or bool(payload["is_proxy"])
            if _support_rank(payload["support_level"]) < _support_rank(str(existing.get("support_level") or "")):
                existing["support_level"] = payload["support_level"]
        return capabilities

    def resolve_requested_static_features(
        self,
        requested_features: Iterable[Any],
        capabilities: Mapping[str, Mapping[str, Any]],
    ) -> Dict[str, Any]:
        resolved: Dict[str, Dict[str, Any]] = {}
        unresolved: List[str] = []
        source_attributes: List[str] = []
        for feature in requested_features or []:
            name = _canonical_feature(feature)
            if not name:
                continue
            capability = capabilities.get(name)
            if not capability:
                unresolved.append(name)
                continue
            payload = dict(capability)
            payload["source_fields"] = list(capability.get("source_fields") or [])
            resolved[name] = payload
            source_attributes.extend(payload["source_fields"])
        return {
            "requested_static_features": _dedupe(_canonical_feature(item) for item in requested_features or []),
            "resolved_static_features": resolved,
            "resolved_static_attributes": _dedupe(source_attributes),
            "unresolved_static_features": _dedupe(unresolved),
        }


def resolve_static_feature_capabilities(
    *,
    dataset: str,
    static_attributes: Iterable[Any],
) -> Dict[str, Dict[str, Any]]:
    return FeatureCapabilityResolver().resolve_static_features(
        dataset=dataset,
        static_attributes=static_attributes,
    )


def canonical_static_feature_name(value: Any) -> str:
    return _canonical_feature(value)


def _support_level(rule: FeatureRule, source_fields: List[str]) -> str:
    if rule.proxy:
        return "proxy"
    canonical = _normalize(rule.feature)
    return "native" if any(_normalize(field) == canonical for field in source_fields) else rule.support_level


def _support_rank(level: str) -> int:
    return {"native": 0, "alias": 1, "proxy": 2}.get(str(level or "").strip().lower(), 9)


def _canonical_feature(value: Any) -> str:
    normalized = _normalize(value)
    if not normalized:
        return ""
    for rule in STATIC_FEATURE_RULES:
        if normalized == _normalize(rule.feature) or normalized in {_normalize(alias) for alias in rule.aliases}:
            return rule.feature
    return normalized


def _normalize(value: Any) -> str:
    return str(value or "").strip().lower()


def _dedupe(values: Iterable[Any]) -> List[str]:
    seen = set()
    out: List[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in seen:
            out.append(text)
            seen.add(text)
    return out
