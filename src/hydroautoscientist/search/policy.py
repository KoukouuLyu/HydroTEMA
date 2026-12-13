"""Rule helpers for Planner policy priors."""

from typing import Any, Dict, List, Optional

from hydroautoscientist.domain.architecture_semantics import canonical_component_token

TRAINING_ACTIONS = {"fine_tune", "adjust_training_budget", "diagnostic_only"}
STRUCTURE_ACTIONS = {
    "local_redesign",
    "global_redesign",
    "add_physics_constraint",
    "replace_coupling",
    "replace_backbone",
    "replace_conceptual_module",
}
TERMINAL_ACTIONS = {"prune", "stop"}


def compute_policy_prior(
    knowledge_match: float,
    historical_success_rate: float,
    evaluator_feedback_match: float,
    novelty_score: float,
) -> float:
    """Compute the first-rule policy prior from normalized feature scores."""
    score = (
        0.40 * _clamp01(knowledge_match)
        + 0.30 * _clamp01(historical_success_rate)
        + 0.20 * _clamp01(evaluator_feedback_match)
        + 0.10 * _clamp01(novelty_score)
    )
    return round(max(0.0, min(1.0, score)), 4)


def classify_action_tree_effect(action_type: Any) -> Dict[str, str]:
    """Map a Planner action type to the search-tree change it represents."""
    normalized = str(action_type or "").strip().lower()
    if normalized in TRAINING_ACTIONS:
        return {"action_family": "training", "tree_effect": "update_current_node"}
    if normalized in STRUCTURE_ACTIONS:
        return {"action_family": "structure", "tree_effect": "create_child_node"}
    if normalized in TERMINAL_ACTIONS:
        return {"action_family": "terminal", "tree_effect": "terminal"}
    return {"action_family": "unknown", "tree_effect": "unknown"}


def annotate_candidate_action(action: Dict[str, Any]) -> Dict[str, Any]:
    """Return an action with explicit tree semantics."""
    item = dict(action or {})
    item.update(classify_action_tree_effect(item.get("action_type")))
    return item


def build_default_candidate_actions(
    *,
    architecture: Dict[str, Any],
    evaluator_feedback: Optional[Dict[str, Any]] = None,
    historical_success_rates: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Build conservative candidate actions compatible with the current architecture."""
    historical_success_rates = historical_success_rates or {}
    evaluator_feedback = evaluator_feedback or {}
    decision = str(evaluator_feedback.get("decision") or evaluator_feedback.get("effective_decision") or "").strip()
    redesign_target = evaluator_feedback.get("redesign_target") or {}
    source = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
    coupling = source.get("coupling") or {}

    candidates = [
        {
            "action_id": "a1",
            "action_type": "fine_tune",
            "description": "adjust bounded training hyperparameters for the current architecture",
            "target_component": "training_config",
            "expected_effect": "improve convergence stability without changing model semantics",
            "risk": "longer_runtime",
            "rationale": "fine-tuning is the least disruptive next action for a valid architecture",
            "constraints": {
                "keep_architecture_family": True,
                "allowed_fields_to_change": [
                    "learning_rate",
                    "epochs",
                    "hidden_size",
                    "batch_size",
                    "seq_length",
                    "output_dropout",
                ],
            },
        },
        {
            "action_id": "a2",
            "action_type": "local_redesign",
            "description": "change one architecture component named by evaluator feedback",
            "target_component": redesign_target.get("change_type") or "coupling_strategy",
            "expected_effect": "address localized structural weakness while preserving stable components",
            "risk": "interface_mismatch",
            "rationale": "local redesign is appropriate when metrics or guardrails indicate branch weakness",
            "constraints": {
                "avoid": list(redesign_target.get("avoid") or []),
                "prefer": list(redesign_target.get("prefer") or []),
            },
        },
        {
            "action_id": "a3",
            "action_type": "adjust_training_budget",
            "description": "change progressive training budget or checkpoint reuse for the current architecture",
            "target_component": "experiment_budget",
            "expected_effect": "collect stronger evidence without changing model structure",
            "risk": "longer_runtime",
            "rationale": "budget adjustment is a training action when proxy evidence is promising but uncertain",
            "constraints": {
                "keep_architecture_family": True,
                "allowed_fields_to_change": ["epochs", "budget_stage", "resume_run_dir"],
            },
        },
        {
            "action_id": "a4",
            "action_type": "replace_backbone",
            "description": "replace the data-driven backbone while preserving task and data interface",
            "target_component": "data_driven_backbone",
            "expected_effect": "test whether a different sequence learner fits the basin dynamics better",
            "risk": "interface_mismatch",
            "rationale": "backbone replacement is an explicit structural branch action",
            "constraints": {"keep_data_interface": True},
        },
        {
            "action_id": "a5",
            "action_type": "replace_coupling",
            "description": "replace the coupling strategy between model components",
            "target_component": "coupling_strategy",
            "expected_effect": "test an alternative physics/data interaction pattern",
            "risk": "semantic_mismatch",
            "rationale": "coupling replacement is an explicit structural branch action",
            "constraints": {
                "avoid": list(redesign_target.get("avoid") or []),
                "prefer": list(redesign_target.get("prefer") or []),
            },
        },
    ]
    if source.get("conceptual_model") or source.get("conceptual_module") or source.get("architecture_type") == "hybrid":
        candidates.append(
            {
                "action_id": "a6",
                "action_type": "replace_conceptual_module",
                "description": "replace the conceptual hydrologic module",
                "target_component": "conceptual_module",
                "expected_effect": "test whether a different conceptual store/flux structure improves consistency",
                "risk": "parameter_semantics_shift",
                "rationale": "conceptual module replacement is an explicit structural branch action",
                "constraints": {"keep_data_driven_backbone": True},
            }
        )
    if coupling or source.get("physics_module"):
        candidates.append(
            {
                "action_id": "a7",
                "action_type": "add_physics_constraint",
                "description": "strengthen physical consistency diagnostics or constraint weighting",
                "target_component": "physics_module",
                "expected_effect": "reduce water balance or bias inconsistency",
                "risk": "may trade off pure NSE optimization",
                "rationale": "hybrid or physics-guided paths can benefit from explicit physical evidence",
                "constraints": {"keep_data_driven_backbone": True},
            }
        )

    for item in candidates:
        action_type = item["action_type"]
        feedback_match = 0.8 if _decision_matches_action(decision, action_type) else 0.45
        novelty = 0.65 if action_type != "fine_tune" else 0.35
        item["policy_prior"] = compute_policy_prior(
            knowledge_match=0.75,
            historical_success_rate=historical_success_rates.get(action_type, 0.5),
            evaluator_feedback_match=feedback_match,
            novelty_score=novelty,
        )
    return [annotate_candidate_action(item) for item in candidates]


def filter_candidate_actions_for_search_space(
    candidate_actions: List[Dict[str, Any]],
    *,
    architecture: Dict[str, Any],
    search_space: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Drop replacement actions when the task search space has no executable target."""
    available = list((search_space or {}).get("available_candidates") or [])
    if not available:
        return list(candidate_actions or [])

    source = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
    data_driven = source.get("data_driven_model") if isinstance(source.get("data_driven_model"), dict) else {}
    coupling = source.get("coupling") if isinstance(source.get("coupling"), dict) else {}
    current_backbone = canonical_component_token(
        data_driven.get("model_type") or source.get("data_driven_backbone")
    )
    current_coupling = canonical_component_token(
        coupling.get("strategy") or source.get("coupling_strategy")
    )
    conceptual = source.get("conceptual_model") if isinstance(source.get("conceptual_model"), dict) else {}
    current_conceptual = canonical_component_token(
        conceptual.get("model_type") or source.get("conceptual_module")
    )
    has_alternative_backbone = any(
        canonical_component_token(candidate.get("data_driven_backbone"))
        and canonical_component_token(candidate.get("data_driven_backbone")) != current_backbone
        for candidate in available
    )
    has_alternative_coupling = any(
        canonical_component_token(candidate.get("coupling_strategy"))
        and canonical_component_token(candidate.get("coupling_strategy")) != current_coupling
        for candidate in available
    )
    has_alternative_conceptual = any(
        canonical_component_token(candidate.get("conceptual_module"))
        and canonical_component_token(candidate.get("conceptual_module")) != current_conceptual
        for candidate in available
    )

    filtered = []
    for action in candidate_actions or []:
        action_type = str(action.get("action_type") or "").strip().lower()
        if action_type == "replace_backbone" and not has_alternative_backbone:
            continue
        if action_type == "replace_coupling" and not has_alternative_coupling:
            continue
        if action_type == "replace_conceptual_module" and not has_alternative_conceptual:
            continue
        filtered.append(action)
    return filtered


def _decision_matches_action(decision: str, action_type: str) -> bool:
    if not decision:
        return action_type == "fine_tune"
    if decision in {"fine_tune", "continue_fine_tune"}:
        return action_type in {"fine_tune", "adjust_training_budget"}
    if decision in {"redesign", "local_redesign", "global_redesign"}:
        return action_type in STRUCTURE_ACTIONS
    if decision == "add_physics_constraint":
        return action_type == "add_physics_constraint"
    return False


def _clamp01(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, numeric))
