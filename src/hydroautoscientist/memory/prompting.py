"""Prompt formatting helpers for Memory evidence packets."""

from typing import Any, Dict, List


def summarize_memory_evidence_for_prompt(packet: Dict[str, Any], *, max_priors: int = 3, max_gaps: int = 3) -> str:
    """Return a compact prompt section for Memory evidence."""
    if not isinstance(packet, dict) or not packet:
        return ""
    profile = packet.get("basin_regime_profile") if isinstance(packet.get("basin_regime_profile"), dict) else {}
    current = packet.get("current_node_evidence") if isinstance(packet.get("current_node_evidence"), dict) else {}
    meta_prior = packet.get("meta_prior") if isinstance(packet.get("meta_prior"), dict) else {}
    priors = meta_prior.get("architecture_prior") if isinstance(meta_prior.get("architecture_prior"), list) else []
    prototypes = packet.get("top_prototypes") if isinstance(packet.get("top_prototypes"), list) else []
    gaps = packet.get("evidence_gaps") if isinstance(packet.get("evidence_gaps"), list) else []
    requirements = packet.get("regime_data_requirements") if isinstance(packet.get("regime_data_requirements"), dict) else {}
    recommendations = packet.get("regime_recommendations") if isinstance(packet.get("regime_recommendations"), dict) else {}
    candidate_guidance = (
        packet.get("candidate_memory_guidance")
        if isinstance(packet.get("candidate_memory_guidance"), dict)
        else {}
    )
    historical_memory_mode = str(packet.get("historical_memory_mode") or "enforced").strip().lower()
    if historical_memory_mode == "disabled":
        return ""
    advisory_memory = historical_memory_mode == "advisory"
    label_blind_memory = historical_memory_mode == "label_blind"
    positive_label = "historical_positive" if advisory_memory else "recommend"
    negative_label = "historical_negative" if advisory_memory else "downweight"

    lines: List[str] = ["## Memory Evidence"]
    if label_blind_memory:
        lines.append(
            "- historical_memory_mode=label_blind; categorical basin labels were withheld; "
            f"retrieval_scope={packet.get('retrieval_scope', 'continuous_similarity')}."
        )
    else:
        lines.append(
            f"- regime={profile.get('regime_label', 'unknown')} "
            f"secondary={profile.get('secondary_regimes') or []} "
            f"confidence={profile.get('regime_confidence', '-')}"
        )
    lines.append(
        f"- method={meta_prior.get('method', '-')} "
        f"neural_model={meta_prior.get('neural_model', False)} "
        f"evidence_quality={meta_prior.get('evidence_quality', '-')}"
    )
    if advisory_memory:
        lines.append(
            "- historical_memory_mode=advisory; cross-task positive and negative evidence is context only."
        )
    if current:
        metrics = current.get("metrics") if isinstance(current.get("metrics"), dict) else {}
        lines.append(
            f"- current_evidence={current.get('evidence_stage', '-')} "
            f"NSE={metrics.get('NSE', metrics.get('nse', '-'))}"
        )
    if requirements:
        lines.append(
            "- regime_data_requirements "
            f"dynamic=[{', '.join(requirements.get('dynamic_inputs') or [])}] "
            f"static=[{', '.join(requirements.get('static_attributes') or [])}] "
            f"static_features=[{', '.join(requirements.get('static_features') or [])}]"
        )
    for item in (recommendations.get("recommended_hypotheses") or [])[:max_priors]:
        if not isinstance(item, dict):
            continue
        module = item.get("conceptual_module") or item.get("module") or "-"
        lines.append(
            "- regime_recommendation "
            f"{positive_label}={module} "
            f"mean_full_nse={item.get('mean_full_nse', '-')} "
            f"confidence={item.get('confidence', '-')} "
            f"reason={item.get('reason', '-')}"
        )
    for item in (recommendations.get("avoid_or_downweight") or [])[:max_priors]:
        if not isinstance(item, dict):
            continue
        metric_name = "mean_proxy_nse" if item.get("mean_proxy_nse") is not None else "mean_full_nse"
        lines.append(
            "- regime_recommendation "
            f"{negative_label}={item.get('module', '-')} "
            f"{metric_name}={item.get(metric_name, '-')} "
            f"reason={item.get('reason', '-')}"
        )
    for prototype in prototypes[:max_priors]:
        lines.append(
            "- prototype="
            f"{prototype.get('prototype_id', '-')} "
            f"support={prototype.get('support_count', 0)} "
            f"full={prototype.get('full_run_count', 0)} "
            f"uncertainty={prototype.get('uncertainty', '-')}"
        )
    for prior in priors[:max_priors]:
        architecture = prior.get("architecture") if isinstance(prior.get("architecture"), dict) else {}
        lines.append(
            "- prior="
            f"{_architecture_label(architecture)} "
            f"score={prior.get('prior_score', '-')} "
            f"uncertainty={prior.get('uncertainty', '-')} "
            f"support={prior.get('support_count', 0)}"
        )
    for item in (candidate_guidance.get("blocked") or [])[:max_priors]:
        if isinstance(item, dict):
            lines.append(
                "- avoided_candidate="
                f"{item.get('candidate_id', '-')} "
                f"status=blocked "
                f"reason={item.get('selection_guidance', '-')}"
            )
    for item in (candidate_guidance.get("downweighted") or [])[:max_priors]:
        if isinstance(item, dict):
            lines.append(
                "- avoided_candidate="
                f"{item.get('candidate_id', '-')} "
                f"status=downweighted "
                f"reason={item.get('selection_guidance', '-')}"
            )
    for item in (candidate_guidance.get("novel_applicable") or [])[:max_priors]:
        if isinstance(item, dict):
            lines.append(
                "- new_candidate="
                f"{item.get('candidate_id', '-')} "
                f"status=novel_applicable "
                f"reason={item.get('selection_guidance', '-')}"
            )
    for gap in gaps[:max_gaps]:
        if not isinstance(gap, dict):
            continue
        lines.append(
            f"- gap={gap.get('type', 'unknown')} "
            f"hint={gap.get('information_gain_hint', '-')} "
            f"scope={gap.get('scope', '-')}"
        )
    lines.append(
        "Use Memory Evidence as scientific context only; Planner/Evaluator must still make their own documented judgment."
    )
    if advisory_memory:
        lines.append(
            "Planner instruction: cross-task regime recommendations are advisory legacy evidence; "
            "do not treat historical positive or negative signals as selection commands."
        )
        lines.append(
            "LLM boundary: current-task failures, duplicates, executability, data support, and Evaluator diagnosis "
            "remain enforceable; legacy history does not require memory_override_reason."
        )
    else:
        lines.append(
            "Planner instruction: regime_recommendations are memory evidence, not hard-coded rules; "
            "each architecture_hypotheses rationale should state whether it follows memory advice, "
            "and use memory_override_reason when rejecting high-confidence memory advice."
        )
        lines.append(
            "LLM boundary: deterministic code classifies candidate memory status; the Planner LLM must interpret "
            "module applicability, data support, and scientific rationale, and must not pick blocked/downweighted "
            "candidates without memory_override_reason."
        )
    return "\n".join(lines)


def summarize_memory_evidence_for_planner(
    packet: Dict[str, Any],
    *,
    max_priors: int = 2,
    max_gaps: int = 2,
    max_blockers: int = 2,
) -> str:
    """Return a short Planner-facing memory brief without provenance noise."""
    if not isinstance(packet, dict) or not packet:
        return ""
    profile = packet.get("basin_regime_profile") if isinstance(packet.get("basin_regime_profile"), dict) else {}
    meta_prior = packet.get("meta_prior") if isinstance(packet.get("meta_prior"), dict) else {}
    priors = meta_prior.get("architecture_prior") if isinstance(meta_prior.get("architecture_prior"), list) else []
    prototypes = packet.get("top_prototypes") if isinstance(packet.get("top_prototypes"), list) else []
    recommendations = packet.get("regime_recommendations") if isinstance(packet.get("regime_recommendations"), dict) else {}
    candidate_guidance = (
        packet.get("candidate_memory_guidance")
        if isinstance(packet.get("candidate_memory_guidance"), dict)
        else {}
    )
    historical_memory_mode = str(packet.get("historical_memory_mode") or "enforced").strip().lower()
    if historical_memory_mode == "disabled":
        return ""
    advisory_memory = historical_memory_mode == "advisory"
    label_blind_memory = historical_memory_mode == "label_blind"
    positive_label = "historical_positive" if advisory_memory else "recommend"
    negative_label = "historical_negative" if advisory_memory else "downweight"
    gaps = packet.get("evidence_gaps") if isinstance(packet.get("evidence_gaps"), list) else []

    lines: List[str] = ["## Memory Brief"]
    if label_blind_memory:
        lines.append(
            "- historical_memory_mode=label_blind; categorical basin labels were withheld; "
            f"retrieval_scope={packet.get('retrieval_scope', 'continuous_similarity')}."
        )
    else:
        lines.append(
            f"- regime={profile.get('regime_label', 'unknown')} "
            f"secondary={profile.get('secondary_regimes') or []} "
            f"confidence={profile.get('regime_confidence', '-')}"
        )
    if advisory_memory:
        lines.append(
            "- historical_memory_mode=advisory; cross-task positive and negative evidence is context only."
        )

    evidence_quality = str(meta_prior.get("evidence_quality") or "").strip().lower()
    if evidence_quality in {"low", "poor", "insufficient"}:
        lines.append(f"- evidence_quality={evidence_quality}")

    if label_blind_memory:
        for prototype in prototypes[:max_priors]:
            if not isinstance(prototype, dict):
                continue
            lines.append(
                "- label_blind_prototype "
                f"support={prototype.get('support_count', 0)} "
                f"full={prototype.get('full_run_count', 0)} "
                f"best_nse={prototype.get('best_nse', '-')} "
                f"uncertainty={prototype.get('uncertainty', '-')}"
            )
        for prior in priors[:max_priors]:
            if not isinstance(prior, dict):
                continue
            architecture = prior.get("architecture") if isinstance(prior.get("architecture"), dict) else {}
            lines.append(
                "- bounded_architecture_prior="
                f"{_architecture_label(architecture)} "
                f"score={prior.get('prior_score', '-')} "
                f"uncertainty={prior.get('uncertainty', '-')} "
                f"support={prior.get('support_count', 0)} max_ranking_bonus=0.15"
            )

    for item in (recommendations.get("recommended_hypotheses") or [])[:max_priors]:
        if not isinstance(item, dict):
            continue
        module = item.get("conceptual_module") or item.get("module") or "-"
        lines.append(
            "- regime_recommendation "
            f"{positive_label}={module} "
            f"mean_full_nse={item.get('mean_full_nse', '-')} "
            f"confidence={item.get('confidence', '-')} "
            f"reason={item.get('reason', '-')}"
        )
    for item in (recommendations.get("avoid_or_downweight") or [])[:max_priors]:
        if not isinstance(item, dict):
            continue
        metric_name = "mean_proxy_nse" if item.get("mean_proxy_nse") is not None else "mean_full_nse"
        lines.append(
            "- regime_recommendation "
            f"{negative_label}={item.get('module', '-')} "
            f"{metric_name}={item.get(metric_name, '-')} "
            f"reason={item.get('reason', '-')}"
        )

    if candidate_guidance:
        counts = [
            f"{status}={len(list(candidate_guidance.get(status) or []))}"
            for status in ("blocked", "downweighted", "recommended", "novel_applicable", "neutral")
            if candidate_guidance.get(status)
        ]
        if counts:
            lines.append("- candidate_status_counts: " + ", ".join(counts))
        rendered_blockers = 0
        for status in ("blocked", "downweighted"):
            for item in list(candidate_guidance.get(status) or []):
                if not isinstance(item, dict):
                    continue
                if rendered_blockers >= max_blockers:
                    break
                lines.append(
                    "- blocker="
                    f"{item.get('candidate_id', '-')} "
                    f"status={status} "
                    f"reason={item.get('selection_guidance', '-')}"
                )
                rendered_blockers += 1
            if rendered_blockers >= max_blockers:
                break
        rendered_priors = 0
        for item in list(candidate_guidance.get("neutral") or []):
            if not isinstance(item, dict) or not item.get("bounded_prior_score"):
                continue
            lines.append(
                f"- bounded_candidate_prior={item.get('candidate_id', '-')} "
                f"bonus={item.get('bounded_prior_score')} status=neutral"
            )
            rendered_priors += 1
            if rendered_priors >= max_priors:
                break

    for gap in gaps[:max_gaps]:
        if not isinstance(gap, dict):
            continue
        lines.append(
            f"- gap={gap.get('type', 'unknown')} "
            f"hint={gap.get('information_gain_hint', '-')} "
            f"scope={gap.get('scope', '-')}"
        )

    if advisory_memory:
        lines.append(
            "Use cross-task memory as advisory context only; legacy positive and negative evidence does not require an override."
        )
    else:
        lines.append(
            "Use memory as evidence, not a hard rule; provide memory_override_reason when selecting blocked or downweighted candidates."
        )
    return "\n".join(lines)


def _architecture_label(architecture: Dict[str, Any]) -> str:
    return "-".join(
        str(architecture.get(key) or "none").strip().lower()
        for key in (
            "architecture_family",
            "data_driven_backbone",
            "conceptual_module",
            "coupling_strategy",
        )
    )
