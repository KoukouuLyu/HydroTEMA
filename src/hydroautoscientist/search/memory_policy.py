"""Deterministic memory guidance for architecture search candidates."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Optional, Sequence

from hydroautoscientist.domain.architecture_semantics import (
    canonical_component_token,
    physics_formula_token,
)
from hydroautoscientist.memory.experience_memory import (
    DEFICIT_TO_METRIC,
    derive_mechanism_arm,
)


SIGNATURE_KEYS = (
    "architecture_family",
    "data_driven_backbone",
    "conceptual_module",
    "physics_formula",
    "coupling_strategy",
    "physics_module",
    "coupling_level",
    "coupling_object",
    "coupling_constraint_type",
)
LEGACY_SIGNATURE_KEYS = (
    "architecture_family",
    "data_driven_backbone",
    "conceptual_module",
    "physics_module",
    "coupling_strategy",
    "coupling_constraint_type",
)

HISTORICAL_MEMORY_MODES = {"disabled", "label_blind", "advisory", "enforced"}
MAX_LABEL_BLIND_PRIOR_BONUS = 0.15
RESPONSE_POSITIVE_SHORTLIST_POLICY = "response_positive_shortlist"
_POSITIVE_SHORTLIST_SIGNALS = frozenset(
    {
        "response_positive",
        "prototype_positive",
        "mechanism_analogical_vector_positive",
        "mechanism_verified_same_basin",
        "mechanism_verified_group",
    }
)


def reorder_immutable_memory_shortlist(
    candidates: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 3,
    policy_name: str = RESPONSE_POSITIVE_SHORTLIST_POLICY,
) -> tuple[list[Dict[str, Any]], Dict[str, Any]]:
    """Reorder only inside an explicitly ranked baseline shortlist.

    The function is deliberately fail-closed.  It does not infer a baseline
    rank from list order: callers must provide a unique positive integer
    ``baseline_rank`` for every candidate.  Missing or duplicated ranks return
    the original candidate order and an audit record explaining why the policy
    was not applied.  This keeps the policy offline-testable before wiring it
    into Planner's layer frontier.
    """

    original = [dict(candidate) for candidate in candidates if isinstance(candidate, Mapping)]
    audit: Dict[str, Any] = {
        "policy_name": str(policy_name or ""),
        "top_k": int(top_k) if isinstance(top_k, int) else top_k,
        "applied": False,
        "status": "not_applied",
        "baseline_shortlist_immutable": policy_name == RESPONSE_POSITIVE_SHORTLIST_POLICY,
        "baseline_candidate_ids": [],
        "selected_candidate_ids": [str(item.get("candidate_id") or "") for item in original],
        "moved_candidate_ids": [],
    }
    if policy_name != RESPONSE_POSITIVE_SHORTLIST_POLICY:
        audit["status"] = "policy_not_selected"
        return original, audit
    if not isinstance(top_k, int) or top_k <= 0:
        audit["status"] = "invalid_top_k"
        return original, audit

    ranked: list[tuple[int, str, Dict[str, Any]]] = []
    seen_ranks: set[int] = set()
    invalid_reason = ""
    for candidate in original:
        candidate_id = str(candidate.get("candidate_id") or "")
        raw_rank = candidate.get("baseline_rank")
        try:
            rank = int(raw_rank)
        except (TypeError, ValueError):
            invalid_reason = f"missing_or_non_integer_baseline_rank:{candidate_id}"
            break
        if rank <= 0 or rank in seen_ranks:
            invalid_reason = f"non_positive_or_duplicate_baseline_rank:{candidate_id}"
            break
        seen_ranks.add(rank)
        ranked.append((rank, candidate_id, candidate))
    if invalid_reason or len(seen_ranks) != len(original):
        audit["status"] = "invalid_baseline_rank"
        audit["reason"] = invalid_reason or "baseline_rank_count_mismatch"
        return original, audit

    baseline = [item[2] for item in sorted(ranked, key=lambda item: (item[0], item[1]))]
    shortlist = baseline[:top_k]
    outside = baseline[top_k:]
    audit["baseline_candidate_ids"] = [str(item.get("candidate_id") or "") for item in shortlist]

    def memory_score(candidate: Mapping[str, Any]) -> float:
        guidance = candidate.get("memory_guidance")
        if not isinstance(guidance, Mapping):
            return 0.0
        signal = str(guidance.get("historical_signal") or "").strip().lower()
        if signal not in _POSITIVE_SHORTLIST_SIGNALS:
            return 0.0
        try:
            value = float(guidance.get("bounded_prior_score") or 0.0)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(MAX_LABEL_BLIND_PRIOR_BONUS, value))

    ranked_shortlist = sorted(
        shortlist,
        key=lambda item: (
            -memory_score(item),
            int(item.get("baseline_rank") or 0),
            str(item.get("candidate_id") or ""),
        ),
    )
    result = ranked_shortlist + outside
    before = [str(item.get("candidate_id") or "") for item in baseline]
    after = [str(item.get("candidate_id") or "") for item in result]
    audit.update(
        {
            "applied": True,
            "status": "applied",
            "selected_candidate_ids": after,
            "moved_candidate_ids": [
                candidate_id
                for candidate_id, before_id in zip(after, before)
                if candidate_id != before_id
            ],
            "outside_shortlist_unchanged": after[top_k:] == before[top_k:],
        }
    )
    return result, audit


def normalize_historical_memory_mode(value: Any, *, default: str = "advisory") -> str:
    """Normalize how cross-task historical evidence affects candidate status."""
    normalized_default = str(default or "advisory").strip().lower()
    if normalized_default not in HISTORICAL_MEMORY_MODES:
        normalized_default = "advisory"
    mode = str(value or normalized_default).strip().lower()
    return mode if mode in HISTORICAL_MEMORY_MODES else normalized_default


def annotate_search_space_with_memory_policy(
    search_space: Dict[str, Any],
    memory_packet: Optional[Dict[str, Any]] = None,
    search_tree: Optional[Dict[str, Any]] = None,
    *,
    historical_memory_mode: str = "enforced",
) -> Dict[str, Any]:
    """Return *search_space* with deterministic memory guidance per candidate.

    This layer does not decide the final architecture. It separates clearly bad
    or repeated memory paths from scientifically plausible novel paths so the
    Planner LLM can reason over them with explicit evidence.
    """
    if not isinstance(search_space, dict):
        return {}
    annotated = copy.deepcopy(search_space)
    packet = memory_packet if isinstance(memory_packet, dict) else {}
    tree = search_tree if isinstance(search_tree, dict) else {}
    memory_mode = normalize_historical_memory_mode(
        historical_memory_mode,
        default="enforced",
    )
    runtime_policy = packet.get("runtime_policy")
    if not isinstance(runtime_policy, Mapping):
        mechanism_evidence = packet.get("mechanism_evidence")
        mechanism_evidence = (
            mechanism_evidence if isinstance(mechanism_evidence, Mapping) else {}
        )
        runtime_policy = mechanism_evidence.get("runtime_policy")
    if isinstance(runtime_policy, Mapping):
        policy_name = str(runtime_policy.get("name") or "").strip()
        if policy_name:
            annotated["memory_policy_name"] = policy_name
            try:
                annotated["memory_policy_top_k"] = int(runtime_policy.get("top_k") or 3)
            except (TypeError, ValueError):
                annotated["memory_policy_top_k"] = 3
            annotated["memory_policy_contract"] = {
                "baseline_shortlist_immutable": bool(
                    runtime_policy.get("baseline_shortlist_immutable")
                ),
                "unknown_candidates_preserved": bool(
                    runtime_policy.get("unknown_candidates_preserved", True)
                ),
            }
    summaries = {
        "blocked": [],
        "downweighted": [],
        "recommended": [],
        "novel_applicable": [],
        "neutral": [],
    }
    candidates: List[Dict[str, Any]] = []
    for candidate in list(annotated.get("available_candidates") or []):
        if not isinstance(candidate, dict):
            continue
        candidate = copy.deepcopy(candidate)
        existing_guidance = candidate.get("memory_guidance") if isinstance(candidate.get("memory_guidance"), dict) else {}
        if _should_preserve_existing_override_guidance(candidate, existing_guidance):
            guidance = _preserve_existing_override_guidance(candidate, existing_guidance)
        else:
            guidance = build_candidate_memory_guidance(
                candidate,
                packet,
                tree,
                historical_memory_mode=memory_mode,
            )
        candidate["memory_guidance"] = guidance
        status = str(guidance.get("memory_status") or "neutral")
        if status not in summaries:
            status = "neutral"
        summaries[status].append(_summary_item(candidate, guidance))
        candidates.append(candidate)
    annotated["available_candidates"] = candidates
    annotated["candidate_memory_guidance"] = {
        key: value for key, value in summaries.items() if value
    }
    annotated["historical_memory_mode"] = memory_mode
    return annotated


def _should_preserve_existing_override_guidance(
    candidate: Dict[str, Any],
    existing_guidance: Dict[str, Any],
) -> bool:
    if not existing_guidance.get("requires_memory_override"):
        return False
    history_status = str(candidate.get("history_status") or "").strip().lower()
    if history_status in {"failed_in_task", "data_excluded_failed_in_task"}:
        return True
    guidance_text = str(existing_guidance.get("selection_guidance") or "").strip().lower()
    return guidance_text.startswith("task-local candidate failed previously")


def _preserve_existing_override_guidance(
    candidate: Dict[str, Any],
    existing_guidance: Dict[str, Any],
) -> Dict[str, Any]:
    guidance = copy.deepcopy(existing_guidance)
    guidance.setdefault("memory_status", "blocked")
    guidance.setdefault("requires_memory_override", True)
    guidance["historical_memory_mode"] = "task_local_enforced"
    guidance["historical_signal"] = "task_local_failure"
    guidance.setdefault(
        "selection_guidance",
        "Existing task-local memory guidance requires an explicit override before selecting this candidate.",
    )
    guidance.setdefault("candidate_signature", _candidate_signature(candidate))
    guidance.setdefault("negative_evidence", [])
    guidance.setdefault("positive_evidence", [])
    guidance.setdefault(
        "applicability_evidence",
        candidate.get("applicability") if isinstance(candidate.get("applicability"), dict) else {},
    )
    guidance.setdefault(
        "data_support_evidence",
        candidate.get("data_support") if isinstance(candidate.get("data_support"), dict) else {},
    )
    return guidance


def _mechanism_verdict_for_arm(
    memory_packet: Dict[str, Any],
    arm: str,
    deficits: Optional[Sequence[str]] = None,
    parent_architecture_key: str = "",
    primary_dynamic_input_contract_key: str = "",
) -> Dict[str, Any]:
    """Aggregate mechanism ledger evidence for one arm.

    Same-basin verification is the strongest signal; response-cluster group
    verification is the fallback for basins without their own seed repeats.
    ``excluded`` requires at least 2/3 of the diagnosable metrics to be
    excluded before it counts against a candidate. Unknown arms stay
    ``candidate`` so missing evidence is never treated as verified.

    When ``deficits`` is provided, only ledger rows whose metric matches the
    deficit signature (对症) participate; off-target verification is ignored.
    """
    if not arm:
        return {"aggregate": "candidate", "same_basin": [], "group": []}
    mechanism = memory_packet.get("mechanism_evidence") or {}
    mechanism = mechanism if isinstance(mechanism, dict) else {}
    pairings = mechanism.get("pairings") or {}
    group_pairings = mechanism.get("group_pairings") or {}
    vector_pairings = mechanism.get("vector_pairings") or []
    deficit_metrics = {
        DEFICIT_TO_METRIC[str(deficit)]
        for deficit in (deficits or ())
        if str(deficit) in DEFICIT_TO_METRIC
        and DEFICIT_TO_METRIC[str(deficit)] is not None
    }
    same_basin = [
        value
        for value in pairings.values()
        if isinstance(value, dict)
        and str(value.get("arm") or "") == arm
        and (
            not value.get("parent_architecture_key")
            or not parent_architecture_key
            or str(value.get("parent_architecture_key") or "") == parent_architecture_key
        )
        and (
            not value.get("primary_dynamic_input_contract_key")
            or not primary_dynamic_input_contract_key
            or str(value.get("primary_dynamic_input_contract_key") or "")
            == primary_dynamic_input_contract_key
        )
        and (
            not deficit_metrics
            or str(value.get("metric") or "") in deficit_metrics
        )
    ]
    groups = [
        value
        for value in group_pairings.values()
        if isinstance(value, dict)
        and str(value.get("arm") or "") == arm
        and (
            not deficit_metrics
            or str(value.get("metric") or "") in deficit_metrics
        )
    ]
    analogical = [
        value
        for value in vector_pairings
        if isinstance(value, dict)
        and str(value.get("arm") or "") == arm
        and (
            not value.get("parent_architecture_key")
            or not parent_architecture_key
            or str(value.get("parent_architecture_key") or "") == parent_architecture_key
        )
        and (
            not value.get("primary_dynamic_input_contract_key")
            or not primary_dynamic_input_contract_key
            or str(value.get("primary_dynamic_input_contract_key") or "")
            == primary_dynamic_input_contract_key
        )
        and (
            not deficit_metrics
            or str(value.get("metric") or "") in deficit_metrics
        )
    ]
    same_verified = [
        value
        for value in same_basin
        if str(value.get("mapping_status") or "").strip().lower() == "verified"
    ]
    same_excluded = [
        value
        for value in same_basin
        if str(value.get("mapping_status") or "").strip().lower() == "excluded"
    ]
    if same_verified:
        return {
            "aggregate": "verified_same_basin",
            "same_basin": same_basin,
            "group": groups,
        }
    if same_basin and len(same_excluded) * 3 >= len(same_basin) * 2:
        return {
            "aggregate": "excluded_same_basin",
            "same_basin": same_basin,
            "group": groups,
        }
    group_verified = [
        value
        for value in groups
        if str(value.get("mapping_status") or "").strip().lower() == "verified"
    ]
    group_excluded = [
        value
        for value in groups
        if str(value.get("mapping_status") or "").strip().lower() == "excluded"
    ]
    if group_verified:
        return {
            "aggregate": "verified_group",
            "same_basin": same_basin,
            "group": groups,
        }
    if groups and len(group_excluded) * 3 >= len(groups) * 2:
        return {
            "aggregate": "excluded_group",
            "same_basin": same_basin,
            "group": groups,
        }
    analogical_positive = [
        value
        for value in analogical
        if str(value.get("mapping_status") or "").strip().lower()
        == "analogical_positive"
    ]
    analogical_negative = [
        value
        for value in analogical
        if str(value.get("mapping_status") or "").strip().lower()
        == "analogical_negative"
    ]
    if analogical_positive:
        return {
            "aggregate": "analogical_positive",
            "same_basin": same_basin,
            "group": groups,
            "analogical": analogical,
        }
    if analogical_negative:
        return {
            "aggregate": "analogical_negative",
            "same_basin": same_basin,
            "group": groups,
            "analogical": analogical,
        }
    return {
        "aggregate": "candidate",
        "same_basin": same_basin,
        "group": groups,
        "analogical": analogical,
    }


def build_candidate_memory_guidance(
    candidate: Dict[str, Any],
    memory_packet: Dict[str, Any],
    search_tree: Optional[Dict[str, Any]] = None,
    *,
    historical_memory_mode: str = "enforced",
) -> Dict[str, Any]:
    """Build deterministic memory guidance for one architecture candidate."""
    signature = _candidate_signature(candidate)
    mechanism_arm = derive_mechanism_arm(candidate)
    mechanism_evidence = memory_packet.get("mechanism_evidence") or {}
    deficit_signatures = (
        list(mechanism_evidence.get("deficit_signatures") or [])
        if isinstance(mechanism_evidence, dict)
        else []
    )
    mechanism_verdict = _mechanism_verdict_for_arm(
        memory_packet,
        mechanism_arm,
        deficits=deficit_signatures,
        parent_architecture_key=_candidate_parent_architecture_key(candidate),
        primary_dynamic_input_contract_key=_current_primary_dynamic_input_contract_key(
            memory_packet
        ),
    )
    avoid_items = _avoid_items(memory_packet)
    exact_negatives = [
        item for item in avoid_items
        if _matches_avoid_item(signature, item, exact=True)
    ]
    family_negatives = [
        item for item in avoid_items
        if _matches_avoid_item(signature, item, exact=False)
    ]
    recommended_items = [
        item for item in _recommended_items(memory_packet)
        if _matches_recommendation(signature, item)
    ]

    memory_mode = normalize_historical_memory_mode(
        historical_memory_mode,
        default="enforced",
    )
    if memory_mode == "disabled":
        return _guidance(
            "neutral",
            "Historical memory is disabled; use current-task evidence, module "
            "applicability, and data support.",
            signature=signature,
            requires_override=False,
            candidate=candidate,
            historical_memory_mode=memory_mode,
            historical_signal="disabled",
        )
    prototype_prior_items = (
        [item for item in _prototype_prior_items(memory_packet) if _prototype_prior_matches(signature, item)]
        if memory_mode == "label_blind"
        else []
    )
    bounded_prior_score = _bounded_prototype_prior_score(prototype_prior_items)

    if memory_mode == "advisory":
        negative_evidence = _evidence_excerpt([*exact_negatives, *family_negatives])
        positive_evidence = _evidence_excerpt([*recommended_items, *prototype_prior_items])
        if positive_evidence and negative_evidence:
            historical_signal = "conflicting"
            guidance_text = (
                "Cross-task historical evidence is conflicting and is retained for Planner context only; "
                "current-task evidence, Evaluator diagnosis, applicability, and data support decide selection."
            )
        elif negative_evidence:
            historical_signal = "negative"
            guidance_text = (
                "Cross-task negative evidence is untrusted legacy context and does not downweight this candidate; "
                "current-task failures still remain enforceable."
            )
        elif positive_evidence:
            historical_signal = "positive"
            guidance_text = (
                "Cross-task positive evidence is advisory and does not directly recommend this candidate; "
                "compare it using current-task evidence and executable alternatives."
            )
        else:
            historical_signal = "none"
            guidance_text = (
                "No trusted cross-task status is enforced; use current-task evidence, module applicability, "
                "data support, and Evaluator diagnosis."
            )
        status = (
            "novel_applicable"
            if _is_novel_applicable(candidate, memory_packet, search_tree or {})
            else "neutral"
        )
        return _guidance(
            status,
            guidance_text,
            signature=signature,
            negative_evidence=negative_evidence,
            positive_evidence=positive_evidence,
            requires_override=False,
            candidate=candidate,
            historical_memory_mode=memory_mode,
            historical_signal=historical_signal,
        )

    ledger_status = str(mechanism_verdict.get("aggregate") or "candidate")
    ledger_evidence = _ledger_evidence_excerpt(mechanism_verdict)
    if ledger_status == "verified_same_basin":
        return _guidance(
            "recommended",
            "Verified same-basin mechanism evidence supports this arm from repeated full-run physical diagnostics.",
            signature=signature,
            positive_evidence=ledger_evidence,
            requires_override=False,
            candidate=candidate,
            historical_memory_mode=memory_mode,
            historical_signal="mechanism_verified_same_basin",
            bounded_prior_score=_ledger_bounded_prior_score(mechanism_verdict),
        )
    if ledger_status == "verified_group":
        return _guidance(
            "recommended",
            "Verified response-cluster mechanism evidence supports this arm across similar basins.",
            signature=signature,
            positive_evidence=ledger_evidence,
            requires_override=False,
            candidate=candidate,
            historical_memory_mode=memory_mode,
            historical_signal="mechanism_verified_group",
            bounded_prior_score=_ledger_bounded_prior_score(mechanism_verdict),
        )
    if ledger_status == "analogical_positive":
        return _guidance(
            "neutral",
            "Vector-nearest controlled evidence is analogically positive for this mechanism and deficit. "
            "It supplies only a bounded ranking prior; current-task evidence and unexplored candidates remain decisive.",
            signature=signature,
            positive_evidence=_ledger_evidence_excerpt(mechanism_verdict),
            requires_override=False,
            candidate=candidate,
            historical_memory_mode=memory_mode,
            historical_signal="mechanism_analogical_vector_positive",
            bounded_prior_score=_ledger_bounded_prior_score(mechanism_verdict),
        )
    if ledger_status == "analogical_negative":
        return _guidance(
            "neutral",
            "Vector-nearest controlled evidence was negative in analogous basins, but cross-basin negatives do not block this candidate. "
            "Use it as a cautionary context and preserve exploration.",
            signature=signature,
            negative_evidence=_ledger_evidence_excerpt(mechanism_verdict),
            requires_override=False,
            candidate=candidate,
            historical_memory_mode=memory_mode,
            historical_signal="mechanism_analogical_vector_negative",
        )
    if ledger_status == "excluded_same_basin":
        return _guidance(
            "blocked",
            "Excluded same-basin mechanism evidence blocks this arm from repeated full-run physical diagnostics.",
            signature=signature,
            negative_evidence=ledger_evidence,
            requires_override=True,
            candidate=candidate,
            historical_memory_mode=memory_mode,
            historical_signal="mechanism_excluded_same_basin",
        )
    if ledger_status == "excluded_group":
        return _guidance(
            "downweighted",
            "Excluded response-cluster mechanism evidence downweights this arm across similar basins.",
            signature=signature,
            negative_evidence=ledger_evidence,
            requires_override=True,
            candidate=candidate,
            historical_memory_mode=memory_mode,
            historical_signal="mechanism_excluded_group",
        )

    exact_full_failures = [
        item for item in exact_negatives
        if _numeric(item.get("mean_full_nse")) is not None
        and (_numeric(item.get("mean_full_nse")) or 0.0) < 0.25
    ]
    if exact_full_failures:
        evidence = _evidence_excerpt(exact_full_failures)
        return _guidance(
            "blocked",
            "Exact candidate has weak or negative full-run memory in the current regime; select a different path unless the data/model assumptions changed.",
            signature=signature,
            negative_evidence=evidence,
            requires_override=True,
            candidate=candidate,
            historical_memory_mode=memory_mode,
        )

    exact_proxy_failures = [
        item for item in exact_negatives
        if _proxy_is_repeated_weak(item)
    ]
    if exact_proxy_failures:
        return _guidance(
            "downweighted",
            "Exact candidate has repeated weak proxy memory; Planner must justify why this retry is scientifically different.",
            signature=signature,
            negative_evidence=_evidence_excerpt(exact_proxy_failures),
            requires_override=True,
            candidate=candidate,
            historical_memory_mode=memory_mode,
        )

    family_full_failures = [
        item for item in family_negatives
        if item not in exact_negatives
        and _numeric(item.get("mean_full_nse")) is not None
        and (_numeric(item.get("mean_full_nse")) or 0.0) < 0.25
    ]
    if family_full_failures:
        return _guidance(
            "downweighted",
            "same conceptual family has weak or negative full-run memory; prefer a different family or provide memory_override_reason.",
            signature=signature,
            negative_evidence=_evidence_excerpt(family_full_failures),
            requires_override=True,
            candidate=candidate,
            historical_memory_mode=memory_mode,
        )

    family_proxy_failures = [
        item for item in family_negatives
        if item not in exact_negatives and _proxy_is_repeated_weak(item)
    ]
    if family_proxy_failures:
        return _guidance(
            "downweighted",
            "same conceptual family has repeated weak proxy metrics; prefer a different family or provide memory_override_reason.",
            signature=signature,
            negative_evidence=_evidence_excerpt(family_proxy_failures),
            requires_override=True,
            candidate=candidate,
            historical_memory_mode=memory_mode,
        )

    if memory_mode == "label_blind" and prototype_prior_items:
        return _guidance(
            "neutral",
            "Label-blind prototype evidence provides a bounded ranking prior only; "
            "it cannot block candidates or override current-task evidence and applicability.",
            signature=signature,
            positive_evidence=_evidence_excerpt(prototype_prior_items),
            requires_override=False,
            candidate=candidate,
            historical_memory_mode=memory_mode,
            historical_signal="prototype_positive",
            bounded_prior_score=bounded_prior_score,
        )

    if recommended_items:
        return _guidance(
            "recommended",
            "Positive memory supports this candidate family; still compare against data capability and unexplored alternatives.",
            signature=signature,
            positive_evidence=_evidence_excerpt(recommended_items),
            requires_override=False,
            candidate=candidate,
            historical_memory_mode=memory_mode,
        )

    if _is_novel_applicable(candidate, memory_packet, search_tree or {}):
        return _guidance(
            "novel_applicable",
            "No conflicting memory found; module applicability and data support make this a justified new path for LLM reasoning.",
            signature=signature,
            requires_override=False,
            candidate=candidate,
            historical_memory_mode=memory_mode,
        )

    return _guidance(
        "neutral",
        "No strong positive or negative memory signal; LLM should justify selection from task conditions and module applicability.",
        signature=signature,
        requires_override=False,
        candidate=candidate,
        historical_memory_mode=memory_mode,
    )


def candidate_requires_memory_override(candidate: Dict[str, Any]) -> bool:
    guidance = candidate.get("memory_guidance") if isinstance(candidate.get("memory_guidance"), dict) else {}
    return bool(guidance.get("requires_memory_override"))


def candidate_memory_status(candidate: Dict[str, Any]) -> str:
    guidance = candidate.get("memory_guidance") if isinstance(candidate.get("memory_guidance"), dict) else {}
    return str(guidance.get("memory_status") or "neutral")


def candidate_bounded_memory_prior(candidate: Dict[str, Any]) -> float:
    guidance = candidate.get("memory_guidance") if isinstance(candidate.get("memory_guidance"), dict) else {}
    try:
        value = float(guidance.get("bounded_prior_score") or 0.0)
    except (TypeError, ValueError):
        value = 0.0
    return round(max(0.0, min(MAX_LABEL_BLIND_PRIOR_BONUS, value)), 6)


def _guidance(
    status: str,
    selection_guidance: str,
    *,
    signature: Dict[str, str],
    candidate: Dict[str, Any],
    negative_evidence: Optional[List[Dict[str, Any]]] = None,
    positive_evidence: Optional[List[Dict[str, Any]]] = None,
    requires_override: bool = False,
    historical_memory_mode: str = "enforced",
    historical_signal: Optional[str] = None,
    bounded_prior_score: float = 0.0,
) -> Dict[str, Any]:
    guidance = {
        "memory_status": status,
        "requires_memory_override": bool(requires_override),
        "selection_guidance": selection_guidance,
        "historical_memory_mode": historical_memory_mode,
        "candidate_signature": signature,
        "negative_evidence": negative_evidence or [],
        "positive_evidence": positive_evidence or [],
        "applicability_evidence": candidate.get("applicability") if isinstance(candidate.get("applicability"), dict) else {},
        "bounded_prior_score": round(max(0.0, min(MAX_LABEL_BLIND_PRIOR_BONUS, float(bounded_prior_score or 0.0))), 6),
        "data_support_evidence": candidate.get("data_support") if isinstance(candidate.get("data_support"), dict) else {},
    }
    if historical_signal:
        guidance["historical_signal"] = historical_signal
    return guidance


def _summary_item(candidate: Dict[str, Any], guidance: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "candidate_id": candidate.get("candidate_id"),
        "memory_status": guidance.get("memory_status"),
        "historical_memory_mode": guidance.get("historical_memory_mode"),
        "historical_signal": guidance.get("historical_signal"),
        "requires_memory_override": guidance.get("requires_memory_override", False),
        "selection_guidance": guidance.get("selection_guidance"),
        "bounded_prior_score": guidance.get("bounded_prior_score", 0.0),
        "negative_evidence": guidance.get("negative_evidence") or [],
        "positive_evidence": guidance.get("positive_evidence") or [],
    }


def _candidate_signature(candidate: Dict[str, Any]) -> Dict[str, str]:
    return _normalize_signature_fields(candidate)


def _candidate_parent_architecture_key(candidate: Dict[str, Any]) -> str:
    """Return the pure data-driven parent identity for an intervention arm."""

    signature = _candidate_signature(candidate)
    family = signature.get("architecture_family") or ""
    backbone = signature.get("data_driven_backbone") or ""
    return f"pure_data_driven|{backbone}" if family and backbone else ""


def _current_primary_dynamic_input_contract_key(memory_packet: Dict[str, Any]) -> str:
    """Read the current task's semantic neural-input contract from evidence."""

    context = memory_packet.get("task_memory_context")
    context = context if isinstance(context, dict) else {}
    values = context.get("primary_dynamic_input_contract")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        return ""
    normalized = [str(value).strip() for value in values if str(value).strip()]
    return "|".join(normalized)


def _avoid_items(memory_packet: Dict[str, Any]) -> List[Dict[str, Any]]:
    recommendations = memory_packet.get("regime_recommendations")
    if not isinstance(recommendations, dict):
        return []
    return [item for item in recommendations.get("avoid_or_downweight") or [] if isinstance(item, dict)]


def _recommended_items(memory_packet: Dict[str, Any]) -> List[Dict[str, Any]]:
    recommendations = memory_packet.get("regime_recommendations")
    if not isinstance(recommendations, dict):
        return []
    return [item for item in recommendations.get("recommended_hypotheses") or [] if isinstance(item, dict)]


def _prototype_prior_items(memory_packet: Dict[str, Any]) -> List[Dict[str, Any]]:
    meta_prior = memory_packet.get("meta_prior")
    if not isinstance(meta_prior, dict):
        return []
    items: List[Dict[str, Any]] = []
    for prior in list(meta_prior.get("architecture_prior") or [])[:3]:
        if not isinstance(prior, dict) or not isinstance(prior.get("architecture"), dict):
            continue
        if prior.get("regime_negative_overlap"):
            continue
        items.append(
            {
                "architecture_signature": dict(prior["architecture"]),
                "mean_full_nse": prior.get("predicted_full_nse"),
                "sample_count": prior.get("support_count"),
                "prior_score": prior.get("prior_score"),
                "uncertainty": prior.get("uncertainty"),
                "reason": "nearest label-blind prototype architecture prior",
                "evidence_source": "label_blind_prototype_prior",
            }
        )
    return items


def _bounded_prototype_prior_score(items: Sequence[Dict[str, Any]]) -> float:
    raw_scores = [
        value
        for value in (_numeric(item.get("prior_score")) for item in items)
        if value is not None and value > 0.0
    ]
    if not raw_scores:
        return 0.0
    return round(
        min(MAX_LABEL_BLIND_PRIOR_BONUS, max(raw_scores) * MAX_LABEL_BLIND_PRIOR_BONUS),
        6,
    )


def candidate_prototype_prior(candidate: Dict[str, Any], memory_packet: Dict[str, Any]) -> Dict[str, Any]:
    """Expose the existing coarse prototype prior without changing memory policy.

    This is the original mechanism-axis match, not a learned graph similarity
    or a claim that different couplings have the same performance.
    """
    signature = _candidate_signature(candidate)
    items = [item for item in _prototype_prior_items(memory_packet)
             if _prototype_prior_matches(signature, item)]
    return {"score": _bounded_prototype_prior_score(items),
            "evidence": _evidence_excerpt(items), "match_scope": "legacy_mechanism_axis"}


def _ledger_bounded_prior_score(verdict: Dict[str, Any]) -> float:
    """Bound the same-basin/group verified ledger evidence into a ranking bonus.

    The strongest improved ratio across the verdict rows is scaled by the
    label-blind prior cap so verified mechanism evidence contributes a small,
    bounded numeric prior to candidate ordering.
    """
    ratios: List[float] = []
    for row in list(verdict.get("same_basin") or []) + list(verdict.get("group") or []):
        if not isinstance(row, dict):
            continue
        try:
            seeds = int(row.get("seeds") or row.get("basin_count") or 0)
            improved = int(row.get("improved_seeds") or row.get("improved_basins") or 0)
        except (TypeError, ValueError):
            seeds, improved = 0, 0
        if seeds > 0:
            ratios.append(improved / seeds)
    analogical_scores = [
        _numeric(row.get("bounded_prior_score"))
        for row in list(verdict.get("analogical") or [])
        if isinstance(row, dict)
    ]
    analogical_scores = [value for value in analogical_scores if value is not None]
    if analogical_scores:
        return round(
            min(MAX_LABEL_BLIND_PRIOR_BONUS, max(0.0, max(analogical_scores))),
            6,
        )
    if not ratios:
        return 0.0
    return round(
        min(MAX_LABEL_BLIND_PRIOR_BONUS, max(ratios) * MAX_LABEL_BLIND_PRIOR_BONUS),
        6,
    )


def _prototype_prior_matches(signature: Dict[str, str], item: Dict[str, Any]) -> bool:
    """Match a label-blind prototype prior at the mechanism axis.

    Prototype priors are sparse (a handful of hybrid architecture priors), so
    requiring full 9-field equality leaves every differently-coupled candidate
    without a prior. Matching the mechanism module (conceptual or physics) is
    the intended bounded ranking granularity; backbone and coupling differences
    remain for the LLM to justify from current-task evidence.
    """
    item_signature = _item_signature(item)
    candidate_modules = {
        signature.get("conceptual_module") or "",
        signature.get("physics_module") or "",
    }
    candidate_modules.discard("")
    if not candidate_modules:
        return False
    prototype_modules = {
        item_signature.get("conceptual_module") or "",
        item_signature.get("physics_module") or "",
    }
    prototype_modules.discard("")
    if not prototype_modules:
        module = _component(item.get("conceptual_module") or item.get("module") or item.get("physics_module"))
        prototype_modules = {module} if module else set()
    return bool(prototype_modules.intersection(candidate_modules))


def _matches_avoid_item(signature: Dict[str, str], item: Dict[str, Any], *, exact: bool) -> bool:
    item_signature = _item_signature(item)
    module = _component(item.get("conceptual_module") or item.get("module") or item.get("physics_module"))
    candidate_module = signature.get("conceptual_module") or signature.get("physics_module")
    if exact and item_signature:
        return all(signature.get(key, "") == item_signature.get(key, "") for key in item_signature)
    if exact:
        return False
    if module and module == candidate_module:
        return True
    if item_signature:
        return (
            signature.get("architecture_family") == item_signature.get("architecture_family")
            and signature.get("conceptual_module") == item_signature.get("conceptual_module")
            and bool(signature.get("conceptual_module"))
        )
    return False


def _matches_recommendation(signature: Dict[str, str], item: Dict[str, Any]) -> bool:
    module = _component(item.get("conceptual_module") or item.get("module") or item.get("physics_module"))
    if module and module not in {signature.get("conceptual_module"), signature.get("physics_module")}:
        return False
    item_signature = _item_signature(item)
    if not item_signature:
        return bool(module)
    return all(signature.get(key, "") == item_signature.get(key, "") for key in item_signature)


def _item_signature(item: Dict[str, Any]) -> Dict[str, str]:
    raw = item.get("architecture_signature") or item.get("candidate_signature")
    if isinstance(raw, dict):
        return _normalize_signature_fields(raw)
    if isinstance(raw, str) and raw.strip():
        parts = [_component(part) for part in raw.replace(":", "|").split("|")]
        if len(parts) >= len(SIGNATURE_KEYS):
            return _normalize_signature_fields(dict(zip(SIGNATURE_KEYS, parts[: len(SIGNATURE_KEYS)])))
        if len(parts) >= 6:
            return _normalize_signature_fields(dict(zip(LEGACY_SIGNATURE_KEYS, parts[:6])))
        if len(parts) == 5:
            keys = (
                "architecture_family",
                "data_driven_backbone",
                "conceptual_module",
                "physics_module",
                "coupling_strategy",
            )
            return _normalize_signature_fields(dict(zip(keys, parts)))
        if len(parts) == 4:
            keys = ("architecture_family", "data_driven_backbone", "conceptual_module", "coupling_strategy")
            return _normalize_signature_fields(dict(zip(keys, parts)))
    extracted = {
        key: _component(item.get(key))
        for key in SIGNATURE_KEYS
        if item.get(key) is not None
    }
    return _normalize_signature_fields(extracted)


def _proxy_is_repeated_weak(item: Dict[str, Any]) -> bool:
    proxy_nse = _numeric(item.get("mean_proxy_nse"))
    if proxy_nse is None:
        return False
    try:
        count = int(item.get("sample_count") or item.get("proxy_count") or 0)
    except (TypeError, ValueError):
        count = 0
    return count >= 2 and proxy_nse < 0.2


def _is_novel_applicable(
    candidate: Dict[str, Any],
    memory_packet: Dict[str, Any],
    search_tree: Dict[str, Any],
) -> bool:
    if _candidate_seen_in_tree(candidate, search_tree):
        return False
    support = candidate.get("data_support") if isinstance(candidate.get("data_support"), dict) else {}
    if support.get("issues"):
        return False
    tags = _applicability_tags(candidate)
    if not tags:
        return False
    profile = memory_packet.get("basin_regime_profile") if isinstance(memory_packet.get("basin_regime_profile"), dict) else {}
    regimes = {_component(profile.get("regime_label"))}
    regimes.update(_component(item) for item in profile.get("secondary_regimes") or [])
    regimes.discard("")
    return bool(tags.intersection(regimes)) if regimes else False


def _candidate_seen_in_tree(candidate: Dict[str, Any], search_tree: Dict[str, Any]) -> bool:
    nodes = search_tree.get("nodes") if isinstance(search_tree.get("nodes"), dict) else {}
    candidate_signature = _candidate_signature(candidate)
    for node in nodes.values():
        if not isinstance(node, dict):
            continue
        architecture = node.get("architecture") if isinstance(node.get("architecture"), dict) else {}
        node_signature = _architecture_signature(architecture)
        if node_signature and all(
            candidate_signature.get(key, "") == node_signature.get(key, "")
            for key in SIGNATURE_KEYS
            if candidate_signature.get(key, "") or node_signature.get(key, "")
        ):
            return True
    return False


def _architecture_signature(architecture: Dict[str, Any]) -> Dict[str, str]:
    module_plan = architecture.get("module_plan") if isinstance(architecture.get("module_plan"), dict) else {}
    if isinstance(module_plan.get("candidate_signature"), dict):
        return _normalize_signature_fields(module_plan["candidate_signature"])
    coupling = architecture.get("coupling") if isinstance(architecture.get("coupling"), dict) else {}
    return _normalize_signature_fields(
        {
            "architecture_family": architecture.get("architecture_family") or architecture.get("architecture_type"),
            "data_driven_backbone": (
                (architecture.get("data_driven_model") or {}).get("model_type")
                if isinstance(architecture.get("data_driven_model"), dict)
                else None
            ),
            "conceptual_module": (
                (architecture.get("conceptual_model") or {}).get("model_type")
                if isinstance(architecture.get("conceptual_model"), dict)
                else None
            ),
            "physics_module": (
                (architecture.get("physics_module") or {}).get("module_type")
                if isinstance(architecture.get("physics_module"), dict)
                else architecture.get("physics_module")
            ),
            "physics_formula": architecture.get("physics_formula"),
            "coupling_strategy": coupling.get("strategy"),
            "coupling_level": coupling.get("level"),
            "coupling_object": coupling.get("object"),
            "coupling_constraint_type": coupling.get("constraint_type"),
        }
    )


def _applicability_tags(candidate: Dict[str, Any]) -> set[str]:
    applicability = candidate.get("applicability") if isinstance(candidate.get("applicability"), dict) else {}
    return {_component(tag) for tag in applicability.get("regime_tags") or [] if _component(tag)}


def _ledger_evidence_excerpt(verdict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Format mechanism-ledger evidence rows for Planner excerpts."""
    excerpt: List[Dict[str, Any]] = []
    for row in list(verdict.get("same_basin") or [])[:3]:
        excerpt.append(
            {
                "evidence_source": "mechanism_ledger_same_basin",
                "arm": row.get("arm"),
                "metric": row.get("metric"),
                "mapping_status": row.get("mapping_status"),
                "seeds": row.get("seeds"),
                "improved_seeds": row.get("improved_seeds"),
                "basin_id": row.get("basin_id"),
            }
        )
    for row in list(verdict.get("group") or [])[:3]:
        excerpt.append(
            {
                "evidence_source": "mechanism_ledger_group",
                "arm": row.get("arm"),
                "metric": row.get("metric"),
                "mapping_status": row.get("mapping_status"),
                "basin_count": row.get("basin_count"),
                "improved_basins": row.get("improved_basins"),
                "response_cluster": row.get("response_cluster"),
            }
        )
    for row in list(verdict.get("analogical") or [])[:3]:
        excerpt.append(
            {
                "evidence_source": "controlled_intervention_vector_analogical",
                "arm": row.get("arm"),
                "metric": row.get("metric"),
                "effect_role": row.get("effect_role"),
                "mapping_status": row.get("mapping_status"),
                "source_basin_count": row.get("source_basin_count"),
                "positive_source_basin_count": row.get("positive_source_basin_count"),
                "negative_source_basin_count": row.get("negative_source_basin_count"),
                "bounded_prior_score": row.get("bounded_prior_score"),
            }
        )
    return excerpt


def _evidence_excerpt(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    excerpt: List[Dict[str, Any]] = []
    for item in list(items)[:3]:
        signature = _item_signature(item)
        excerpt.append(
            {
                "module": item.get("module") or item.get("conceptual_module") or item.get("physics_module"),
                "architecture_signature": _signature_text(signature) or item.get("architecture_signature"),
                "mean_full_nse": item.get("mean_full_nse"),
                "mean_proxy_nse": item.get("mean_proxy_nse"),
                "sample_count": item.get("sample_count"),
                "prior_score": item.get("prior_score"),
                "bounded_prior_cap": MAX_LABEL_BLIND_PRIOR_BONUS,
                "uncertainty": item.get("uncertainty"),
                "evidence_source": item.get("evidence_source"),
                "reason": item.get("reason"),
            }
        )
    return excerpt


def _normalize_signature_fields(fields: Dict[str, Any]) -> Dict[str, str]:
    architecture_family = _component(fields.get("architecture_family"))
    data_driven = _component(fields.get("data_driven_backbone"))
    conceptual = _component(fields.get("conceptual_module"))
    physics = _component(fields.get("physics_module"))
    strategy = _component(fields.get("coupling_strategy"))
    level = _component(fields.get("coupling_level"))
    obj = _component(fields.get("coupling_object"))
    constraint = _component(fields.get("coupling_constraint_type"))
    formula = _component(fields.get("physics_formula"))

    if strategy == "physics_constraint_loss":
        if not constraint:
            if obj == "pde_residual" or physics in {
                "water_balance_residual",
                "water_balance_pde_residual",
                "storage_conservation_residual",
            }:
                constraint = "pde_residual"
            else:
                constraint = "conservation"
        if not obj:
            if constraint == "pde_residual":
                obj = "pde_residual"
            elif physics in {
                "baseflow_separation",
                "momentum_conservation",
                "peak_flow_weighted",
            }:
                obj = physics
            else:
                obj = "water_balance"
        if physics in {
            "",
            "physics_constraint",
            "physics_constraint_loss",
            "constraint",
            "constraint_loss",
            "regularization",
        }:
            physics = obj if obj != "pde_residual" else physics
        elif physics in {"water_balance_conservation", "water_balance_constraint"}:
            physics = "water_balance"
        elif physics == "baseflow_separation_conservation":
            physics = "baseflow_separation"
    if not formula:
        formula = physics_formula_token(physics, obj, constraint)

    signature = {
        "architecture_family": architecture_family,
        "data_driven_backbone": data_driven,
        "conceptual_module": conceptual,
        "physics_formula": _component(formula),
        "coupling_strategy": strategy,
        "physics_module": physics,
        "coupling_level": level,
        "coupling_object": obj,
        "coupling_constraint_type": constraint,
    }
    return {key: value for key, value in signature.items() if value}


def _signature_text(signature: Dict[str, str]) -> str:
    values = [
        signature.get("architecture_family"),
        signature.get("data_driven_backbone"),
        signature.get("conceptual_module") or "none",
        signature.get("physics_formula") or signature.get("physics_module") or "none",
        signature.get("coupling_strategy") or "none",
    ]
    return "|".join(str(value) for value in values if value)


def _component(value: Any) -> str:
    text = str(value or "").strip()
    if text.lower() in {"", "none", "null", "-"}:
        return ""
    return canonical_component_token(text)


def _numeric(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
