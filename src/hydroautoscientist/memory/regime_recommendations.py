"""Regime-conditioned recommendations derived from historical memory."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

from hydroautoscientist.domain.architecture_semantics import canonical_component_token, physics_formula_token


FULL_STAGES = {"full_run", "full_evaluated", "fine_tuned"}
PROXY_STAGES = {"proxy_5", "proxy_run", "extended_proxy_15", "extended_proxy"}
MIN_RECOMMENDED_PROXY_NSE = 0.2
MIN_RECOMMENDED_PROXY_SAMPLES = 2


def build_regime_recommendations(
    regime_label: Optional[str],
    experiences: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate historical records into Planner-consumable regime advice."""

    regime = _norm(regime_label or "unknown")
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    evidence_counts = {"full_run": 0, "proxy": 0, "total": 0}

    for experience in experiences or []:
        if _experience_regime(experience) != regime:
            continue
        architecture = _architecture_signature(experience)
        architecture_key = _architecture_key(architecture)
        stage = _budget_stage(experience)
        nse = _metric_nse(experience, stage)
        if nse is None:
            continue
        evidence_counts["total"] += 1
        if stage == "full_run":
            evidence_counts["full_run"] += 1
        elif stage == "proxy":
            evidence_counts["proxy"] += 1
        groups[architecture_key].append(
            {
                "experience_id": experience.get("experience_id"),
                "stage": stage,
                "nse": nse,
                "architecture": architecture,
            }
        )

    recommended: List[Dict[str, Any]] = []
    downweight: List[Dict[str, Any]] = []
    for architecture_key, records in groups.items():
        full_records = [record for record in records if record["stage"] == "full_run"]
        proxy_records = [record for record in records if record["stage"] == "proxy"]
        scoring_records = full_records or proxy_records
        if not scoring_records:
            continue
        nse_values = [float(record["nse"]) for record in scoring_records]
        mean_nse = round(sum(nse_values) / len(nse_values), 6)
        best_nse = round(max(nse_values), 6)
        sample_count = len(scoring_records)
        supporting_ids = [
            str(record["experience_id"])
            for record in scoring_records
            if record.get("experience_id")
        ]
        representative = scoring_records[0]["architecture"]
        module = representative.get("conceptual_module", "none")
        summary = {
            "conceptual_module": module,
            "architecture_signature": architecture_key,
            "architecture_family": representative.get("architecture_family", "none"),
            "data_driven_backbone": representative.get("data_driven_backbone", "none"),
            "coupling_strategy": representative.get("coupling_strategy", "none"),
            "physics_formula": representative.get("physics_formula", "none"),
            "coupling_level": representative.get("coupling_level", "none"),
            "coupling_object": representative.get("coupling_object", "none"),
            "coupling_constraint_type": representative.get("coupling_constraint_type", "none"),
            "mean_full_nse": mean_nse if full_records else None,
            "best_full_nse": best_nse if full_records else None,
            "mean_proxy_nse": mean_nse if not full_records else None,
            "sample_count": sample_count,
            "supporting_experience_ids": supporting_ids,
            "confidence": _confidence(sample_count, bool(full_records), mean_nse),
            "reason": _recommend_reason(regime, module, mean_nse, bool(full_records)),
        }
        has_full_records = bool(full_records)
        if has_full_records and mean_nse < 0.0:
            downweight.append(
                {
                    "module": module,
                    "architecture_signature": architecture_key,
                    "mean_full_nse": mean_nse,
                    "sample_count": sample_count,
                    "supporting_experience_ids": supporting_ids,
                    "reason": f"Historical {regime} full-run NSE is below zero for this architecture pattern.",
                }
            )
        elif (not has_full_records) and (
            mean_nse < MIN_RECOMMENDED_PROXY_NSE
            or sample_count < MIN_RECOMMENDED_PROXY_SAMPLES
        ):
            downweight.append(
                {
                    "module": module,
                    "architecture_signature": architecture_key,
                    "evidence_stage": "proxy",
                    "mean_proxy_nse": mean_nse,
                    "sample_count": sample_count,
                    "supporting_experience_ids": supporting_ids,
                    "reason": (
                        f"Historical {regime} proxy NSE is too weak for a positive recommendation "
                        f"(mean={mean_nse}, samples={sample_count})."
                    ),
                }
            )
        else:
            recommended.append(summary)

    return {
        "regime_label": regime,
        "recommended_hypotheses": sorted(
            recommended,
            key=lambda item: (
                -(item.get("best_full_nse") if item.get("best_full_nse") is not None else item.get("mean_proxy_nse") or -999.0),
                item.get("architecture_signature", ""),
            ),
        ),
        "avoid_or_downweight": sorted(
            downweight,
            key=lambda item: (
                item.get("mean_full_nse")
                if item.get("mean_full_nse") is not None
                else item.get("mean_proxy_nse", 0.0),
                item.get("architecture_signature", item["module"]),
            ),
        ),
        "evidence_counts": evidence_counts,
    }


def _experience_regime(experience: Dict[str, Any]) -> str:
    profile = experience.get("basin_regime_profile") if isinstance(experience.get("basin_regime_profile"), dict) else {}
    return _norm(profile.get("regime_label") or "unknown")


def _architecture_signature(experience: Dict[str, Any]) -> Dict[str, str]:
    source = experience.get("architecture_signature")
    if not isinstance(source, dict):
        source = experience.get("architecture") if isinstance(experience.get("architecture"), dict) else {}
    body = source.get("architecture") if isinstance(source.get("architecture"), dict) else source
    coupling = body.get("coupling") if isinstance(body.get("coupling"), dict) else {}
    data_driven = body.get("data_driven_model") if isinstance(body.get("data_driven_model"), dict) else {}
    conceptual = body.get("conceptual_model") if isinstance(body.get("conceptual_model"), dict) else {}
    physics = body.get("physics_module") if isinstance(body.get("physics_module"), dict) else {}
    physics_value = body.get("physics_module_type")
    if not physics_value and physics and physics.get("enabled") is not False:
        physics_value = physics.get("module_type") or physics.get("model_type")
    if not physics_value and not isinstance(body.get("physics_module"), dict):
        physics_value = body.get("physics_module")
    coupling_object = body.get("coupling_object") or coupling.get("object")
    coupling_constraint = body.get("coupling_constraint_type") or body.get("constraint_type") or coupling.get("constraint_type")
    return {
        "architecture_family": _component_norm(body.get("architecture_family") or body.get("architecture_type") or body.get("type") or "none"),
        "data_driven_backbone": _component_norm(body.get("data_driven_backbone") or data_driven.get("model_type") or "none"),
        "conceptual_module": _component_norm(body.get("conceptual_module") or conceptual.get("model_type") or "none"),
        "physics_formula": _component_norm(
            body.get("physics_formula")
            or physics_formula_token(physics_value, coupling_object, coupling_constraint)
            or "none"
        ),
        "coupling_strategy": _component_norm(body.get("coupling_strategy") or coupling.get("strategy") or "none"),
        "coupling_level": _component_norm(body.get("coupling_level") or coupling.get("level") or "none"),
        "coupling_object": _component_norm(coupling_object or "none"),
        "coupling_constraint_type": _component_norm(coupling_constraint or "none"),
    }


def _architecture_key(architecture: Dict[str, str]) -> str:
    return "|".join(
        architecture.get(key, "none")
        for key in (
            "architecture_family",
            "data_driven_backbone",
            "conceptual_module",
            "physics_formula",
            "coupling_strategy",
        )
    )


def _budget_stage(experience: Dict[str, Any]) -> str:
    stage = _norm(experience.get("budget_stage") or experience.get("evidence_stage") or experience.get("run_level"))
    if stage in FULL_STAGES:
        return "full_run"
    if stage in PROXY_STAGES:
        return "proxy"
    return stage or "unknown"


def _metric_nse(experience: Dict[str, Any], stage: str) -> Optional[float]:
    if stage == "full_run":
        metrics = (
            experience.get("metrics")
            or experience.get("final_outcome")
            or (experience.get("evaluation") or {}).get("metrics")
            or {}
        )
    else:
        metrics = experience.get("metrics") or experience.get("early_evidence") or experience.get("metric_snapshot") or {}
    value = metrics.get("NSE") if isinstance(metrics, dict) else None
    if value is None and isinstance(metrics, dict):
        value = metrics.get("nse")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _confidence(sample_count: int, has_full_run: bool, mean_nse: float) -> str:
    if sample_count >= 3 and has_full_run and mean_nse > 0.0:
        return "high"
    if sample_count >= 1 and has_full_run:
        return "medium"
    if sample_count >= 2:
        return "low"
    return "very_low"


def _recommend_reason(regime: str, module: str, mean_nse: float, has_full_run: bool) -> str:
    stage = "full-run" if has_full_run else "proxy"
    return f"Historical {regime} {stage} evidence for {module} has mean NSE {mean_nse}."


def _norm(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    return text or "none"


def _component_norm(value: Any) -> str:
    return canonical_component_token(value) or "none"
