"""Rule-based similarity for experience replay."""

import math
from typing import Any, Dict, Optional


def compute_experience_similarity(query: Dict[str, Any], item: Dict[str, Any]) -> float:
    """Compute a simple weighted similarity between query and one experience."""
    task_similarity = compare_mapping(query.get("task_profile") or {}, item.get("task_profile") or {})
    architecture_similarity = compare_mapping(query.get("architecture") or {}, item.get("architecture") or {})
    data_similarity = compare_mapping(query.get("data_conditions") or {}, item.get("data_conditions") or {})
    curve_similarity = compare_mapping(query.get("curve_features") or {}, item.get("curve_features") or {})
    return round(
        0.30 * task_similarity
        + 0.30 * architecture_similarity
        + 0.20 * data_similarity
        + 0.20 * curve_similarity,
        6,
    )


def compare_mapping(query: Optional[Dict[str, Any]], item: Optional[Dict[str, Any]]) -> float:
    """Return exact-match ratio over keys present in the query mapping."""
    query = query or {}
    item = item or {}
    if not query:
        return 0.5
    matches = 0
    total = 0
    for key, value in query.items():
        if value in (None, "", [], {}):
            continue
        total += 1
        if _normalize(value) == _normalize(item.get(key)):
            matches += 1
    if total == 0:
        return 0.5
    return matches / total


def _normalize(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_")


def compute_hybrid_memory_similarity(query: Dict[str, Any], item: Dict[str, Any]) -> Dict[str, Any]:
    """Compute auditable available-feature normalized scientific memory similarity."""
    components = {
        "basin_attribute_similarity": _component(
            _basin_attribute_similarity(query, item),
            available=_has_attribute_summary(query) and _has_attribute_summary(item),
            weight=0.30,
        ),
        "regime_similarity": _component(
            _regime_similarity(query, item),
            available=_regime_label(query) != "unknown" and _regime_label(item) != "unknown",
            weight=0.15,
        ),
        "architecture_similarity": _component(
            _architecture_tuple_similarity(query, item),
            available=bool(_architecture_signature(query)) and bool(_architecture_signature(item)),
            weight=0.20,
        ),
        "optional_physics_constraint_similarity": _component(
            _physics_constraint_similarity(query, item),
            available=_physics_applicable(query, item),
            weight=0.15,
        ),
        "evidence_stage_quality": _component(
            _stage_quality(item.get("evidence_stage")),
            available=bool(item.get("evidence_stage")),
            weight=0.10,
        ),
        "optional_curve_or_physics_diagnostic_similarity": _component(
            compare_mapping(query.get("curve_features") or {}, item.get("curve_features") or {}),
            available=bool(query.get("curve_features")) and bool(item.get("curve_features")),
            weight=0.10,
        ),
    }
    denominator = sum(part["weight"] for part in components.values() if part["available"])
    numerator = sum(part["weight"] * part["score"] for part in components.values() if part["available"])
    score = numerator / denominator if denominator > 0 else 0.0
    return {
        "score": round(score, 6),
        "normalization_denominator": round(denominator, 6),
        "components": components,
    }


def _component(score: float, *, available: bool, weight: float) -> Dict[str, Any]:
    return {"score": round(float(score), 6), "available": bool(available), "weight": weight}


def _basin_attribute_similarity(query: Dict[str, Any], item: Dict[str, Any]) -> float:
    left = _attribute_summary(query)
    right = _attribute_summary(item)
    keys = sorted(set(left) & set(right))
    if not keys:
        return 0.0
    distances = []
    for key in keys:
        if not key.endswith("_mean"):
            continue
        try:
            a = float(left[key])
            b = float(right[key])
        except (TypeError, ValueError):
            continue
        scale = max(abs(a), abs(b), 1.0)
        distances.append(abs(a - b) / scale)
    if not distances:
        return 0.0
    return math.exp(-(sum(distances) / len(distances)))


def _regime_similarity(query: Dict[str, Any], item: Dict[str, Any]) -> float:
    left = _regime_label(query)
    right = _regime_label(item)
    if left == right:
        return 1.0
    adjacent = {("semi_humid", "humid"), ("semi_humid", "arid"), ("snow", "humid"), ("flashy", "humid")}
    if (left, right) in adjacent or (right, left) in adjacent:
        return 0.6
    if "mixed" in {left, right}:
        return 0.45
    return 0.2


def _architecture_tuple_similarity(query: Dict[str, Any], item: Dict[str, Any]) -> float:
    left = _architecture_signature(query)
    right = _architecture_signature(item)
    fields = ("architecture_family", "data_driven_backbone", "conceptual_module", "coupling_strategy")
    matches = 0
    total = 0
    for field in fields:
        left_value = _normalize(left.get(field))
        right_value = _normalize(right.get(field))
        if left_value in {"", "none"} and right_value in {"", "none"}:
            continue
        total += 1
        if left_value == right_value:
            matches += 1
    return matches / total if total else 0.0


def _physics_constraint_similarity(query: Dict[str, Any], item: Dict[str, Any]) -> float:
    left = _architecture_signature(query)
    right = _architecture_signature(item)
    left_physics = _normalize(left.get("physics_module_type") or left.get("physics_module"))
    right_physics = _normalize(right.get("physics_module_type") or right.get("physics_module"))
    left_constraint = _normalize(left.get("constraint_type") or left.get("coupling_constraint_type"))
    right_constraint = _normalize(right.get("constraint_type") or right.get("coupling_constraint_type"))
    left_has = left_physics not in {"", "none"} or left_constraint not in {"", "none"}
    right_has = right_physics not in {"", "none"} or right_constraint not in {"", "none"}
    if not left_has and not right_has:
        return 0.0
    if left_physics == right_physics and left_constraint == right_constraint:
        return 1.0
    if left_physics == right_physics or left_constraint == right_constraint:
        return 0.55
    return 0.2


def _stage_quality(stage: Any) -> float:
    return {
        "full_run": 1.0,
        "full_evaluated": 1.0,
        "fine_tuned": 1.0,
        "extended_proxy": 0.75,
        "extended_proxy_15": 0.75,
        "proxy_run": 0.55,
        "proxy_5": 0.55,
        "static_check": 0.25,
        "failed_schema_only": 0.05,
    }.get(_normalize(stage), 0.3)


def _physics_applicable(query: Dict[str, Any], item: Dict[str, Any]) -> bool:
    for source in (_architecture_signature(query), _architecture_signature(item)):
        physics = _normalize(source.get("physics_module_type") or source.get("physics_module"))
        constraint = _normalize(source.get("constraint_type") or source.get("coupling_constraint_type"))
        if physics not in {"", "none"} or constraint not in {"", "none"}:
            return True
    return False


def _attribute_summary(payload: Dict[str, Any]) -> Dict[str, Any]:
    profile = payload.get("basin_regime_profile") if isinstance(payload.get("basin_regime_profile"), dict) else {}
    summary = profile.get("attribute_summary") if isinstance(profile.get("attribute_summary"), dict) else {}
    return summary


def _has_attribute_summary(payload: Dict[str, Any]) -> bool:
    return bool(_attribute_summary(payload))


def _regime_label(payload: Dict[str, Any]) -> str:
    profile = payload.get("basin_regime_profile") if isinstance(payload.get("basin_regime_profile"), dict) else {}
    return _normalize(profile.get("regime_label") or "unknown")


def _architecture_signature(payload: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(payload.get("architecture_signature"), dict):
        return payload.get("architecture_signature") or {}
    if isinstance(payload.get("architecture"), dict):
        return payload.get("architecture") or {}
    return {}
