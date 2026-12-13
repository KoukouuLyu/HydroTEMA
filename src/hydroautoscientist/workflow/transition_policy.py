"""Centralized workflow transition policy for Navigator decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class WorkflowTransition:
    """Normalized next-step decision used by Navigator routing and logs."""

    next_action: str
    effective_decision: str
    reason_code: str
    log_markers: Tuple[str, ...] = ()
    original_decision: str = ""
    message: str = ""
    recommended_next_action: str = ""


class WorkflowTransitionPolicy:
    """Resolve evaluator and duplicate-skip facts into one Navigator action."""

    CONTINUE_TO_PLANNER = "continue_to_planner"
    CONTINUE_TO_EXPERIMENTER = "continue_to_experimenter"
    COMPLETE_FAILED = "complete_failed"
    MAX_ITERATIONS = "max_iterations"

    @classmethod
    def from_evaluation(
        cls,
        eval_result: Dict[str, Any],
        *,
        current_iteration: int,
        max_iterations: Optional[int],
        value_guided_output: Optional[Dict[str, Any]] = None,
    ) -> WorkflowTransition:
        original_decision = str((eval_result or {}).get("decision") or "unknown").strip().lower()
        effective_decision = str(
            (eval_result or {}).get("effective_decision")
            or (eval_result or {}).get("decision")
            or ""
        ).strip().lower()
        planner_allowed = (eval_result or {}).get("planner_allowed")
        reason_code = str(
            (eval_result or {}).get("reason_code")
            or (eval_result or {}).get("transition_reason_code")
            or ""
        ).strip().lower()
        path_context = (eval_result or {}).get("path_context") or {}
        fine_tune_space_exhausted = bool(
            (eval_result or {}).get("fine_tune_space_exhausted")
            or path_context.get("fine_tune_space_exhausted")
        )
        should_stop_finetune = bool(path_context.get("should_stop_finetune"))

        # Unified path_value from PathValueEstimator is the single source of truth.
        # When path_value >= 0.55, the value model recommends continuation — do not abort.
        value_output = value_guided_output or {}
        path_value = float(value_output.get("path_value") or 0.5)
        value_confidence = float(value_output.get("value_confidence") or 0.0)
        value_decision = str(value_output.get("decision") or "").strip().lower()

        if max_iterations is not None and current_iteration >= max_iterations:
            if cls._allows_max_iteration_promotion(value_output, value_decision=value_decision):
                return WorkflowTransition(
                    next_action=cls.MAX_ITERATIONS,
                    effective_decision="stop",
                    reason_code="max_iterations_pending_promotion",
                    log_markers=("max_iterations", "pending_promotion"),
                    original_decision=original_decision,
                    message=(
                        "Maximum iterations reached with an unresolved promotion. "
                        "The hard cap is preserved; reserve closeout_iterations to run it before the limit."
                    ),
                    recommended_next_action="promote_budget",
                )
            existing_recommendation = str(
                (eval_result or {}).get("recommended_next_action") or ""
            ).strip().lower()
            structural_value_decisions = {
                "local_redesign",
                "global_redesign",
                "add_physics_constraint",
            }
            recommended_next_action = (
                (effective_decision if effective_decision != "stop" else "")
                or (value_decision if value_decision in structural_value_decisions else "")
                or (original_decision if original_decision != "stop" else "")
                or (existing_recommendation if existing_recommendation != "stop" else "")
                or value_decision
                or "unknown"
            )
            return WorkflowTransition(
                next_action=cls.MAX_ITERATIONS,
                effective_decision="stop",
                reason_code="max_iterations",
                log_markers=("max_iterations",),
                original_decision=original_decision,
                message="Maximum iterations reached.",
                recommended_next_action=recommended_next_action,
            )

        diagnosis = value_output.get("diagnosis") if isinstance(value_output.get("diagnosis"), dict) else {}
        attribution_gate = (
            diagnosis.get("failure_attribution_gate")
            if isinstance(diagnosis.get("failure_attribution_gate"), dict)
            else {}
        )
        if attribution_gate.get("active"):
            return cls._to_planner(
                original_decision=original_decision,
                reason_code=str(attribution_gate.get("reason") or "locked_structural_failure"),
                message="Locked structural failure evidence overrides additional budget promotion.",
            )

        if fine_tune_space_exhausted:
            return cls._to_planner(
                original_decision=original_decision,
                reason_code=reason_code or "fine_tune_space_exhausted",
                message="Fine-tune candidate space is exhausted; requesting architecture redesign.",
            )

        if should_stop_finetune:
            return cls._to_planner(
                original_decision=original_decision,
                reason_code="should_stop_finetune",
                message="Recent fine-tune attempts stopped improving; requesting architecture redesign.",
            )

        if value_decision:
            if value_decision == "promote_budget":
                return WorkflowTransition(
                    next_action=cls.CONTINUE_TO_EXPERIMENTER,
                    effective_decision="promote_budget",
                    reason_code="value_promote_budget",
                    log_markers=("value_promote_budget",),
                    original_decision=original_decision,
                    message="Path value promotes the current path to the next evaluation budget.",
                )
            if value_decision == "prune":
                prune_reason = str(value_output.get("prune_reason") or "value_prune")
                return WorkflowTransition(
                    next_action=cls.CONTINUE_TO_PLANNER,
                    effective_decision="prune",
                    reason_code=prune_reason,
                    log_markers=("value_prune", prune_reason),
                    original_decision=original_decision,
                    message="Path value pruned the current path; select another architecture path.",
                )
            if value_decision in {"continue_fine_tune", "request_diagnostic", "fix_engineering_failure"}:
                return WorkflowTransition(
                    next_action=cls.CONTINUE_TO_EXPERIMENTER,
                    effective_decision=value_decision,
                    reason_code=f"value_{value_decision}",
                    log_markers=(f"value_{value_decision}",),
                    original_decision=original_decision,
                    message="Path value keeps the current path active.",
                )
            if value_decision in {"local_redesign", "global_redesign", "add_physics_constraint"}:
                return cls._to_planner(
                    original_decision=original_decision,
                    reason_code=f"value_{value_decision}",
                    message="Path value requests a structural intervention based on evaluated evidence.",
                )
            if value_decision == "stop":
                return WorkflowTransition(
                    next_action=cls.MAX_ITERATIONS,
                    effective_decision="stop",
                    reason_code="value_stop",
                    log_markers=("value_stop",),
                    original_decision=original_decision,
                    message="Path value requested final reporting.",
                )

        if effective_decision:
            if effective_decision == "abort":
                # Path_value safety net: if value_model still sees promise, override abort.
                if path_value >= 0.55:
                    return cls._to_planner(
                        original_decision=original_decision,
                        reason_code="abort_overridden_by_path_value",
                        message=f"Evaluator requested abort but path_value={path_value:.3f}≥0.55; redirecting to Planner redesign instead.",
                    )
                # Only truly abort when path_value is low with confidence.
                if path_value < 0.30 and value_confidence >= 0.70:
                    return WorkflowTransition(
                        next_action=cls.COMPLETE_FAILED,
                        effective_decision="abort",
                        reason_code=reason_code or "abort",
                        log_markers=("abort",),
                        original_decision=original_decision,
                        message="Evaluator requested workflow abort with low path_value and high confidence.",
                    )
                return cls._to_planner(
                    original_decision=original_decision,
                    reason_code="abort_downgraded_to_redesign",
                    message=f"Evaluator requested abort but path_value={path_value:.3f}; downgrading to redesign.",
                )
            if effective_decision == "redesign" and planner_allowed is not False:
                return cls._to_planner(
                    original_decision=original_decision,
                    reason_code=reason_code or "redesign",
                    message="Evaluator authorized architecture redesign.",
                )
            if effective_decision == "fine_tune":
                marker = reason_code or "fine_tune"
                return WorkflowTransition(
                    next_action=cls.CONTINUE_TO_EXPERIMENTER,
                    effective_decision="fine_tune",
                    reason_code=marker,
                    log_markers=(marker,),
                    original_decision=original_decision,
                    message="Evaluator selected current-path fine-tuning.",
                )

        if original_decision == "abort":
            if path_value >= 0.55:
                return cls._to_planner(
                    original_decision=original_decision,
                    reason_code="abort_overridden_by_path_value",
                    message=f"Evaluator requested abort but path_value={path_value:.3f}≥0.55; redirecting to Planner redesign instead.",
                )
            if path_value < 0.30 and value_confidence >= 0.70:
                return WorkflowTransition(
                    next_action=cls.COMPLETE_FAILED,
                    effective_decision="abort",
                    reason_code="abort",
                    log_markers=("abort",),
                    original_decision=original_decision,
                    message="Evaluator requested workflow abort with low path_value and high confidence.",
                )
            return cls._to_planner(
                original_decision=original_decision,
                reason_code="abort_downgraded_to_redesign",
                message=f"Evaluator requested abort but path_value={path_value:.3f}; downgrading to redesign.",
            )

        if original_decision == "redesign":
            return cls._to_planner(
                original_decision=original_decision,
                reason_code=reason_code or "redesign",
                message="Evaluator selected architecture redesign.",
            )

        if original_decision == "fine_tune":
            return WorkflowTransition(
                next_action=cls.CONTINUE_TO_EXPERIMENTER,
                effective_decision="fine_tune",
                reason_code="fine_tune",
                log_markers=("fine_tune",),
                original_decision=original_decision,
                message="Continuing current path fine-tuning.",
            )

        return WorkflowTransition(
            next_action=cls.CONTINUE_TO_EXPERIMENTER,
            effective_decision="fine_tune",
            reason_code="unknown_decision_defaults_to_finetune",
            log_markers=("unknown_decision_defaults_to_finetune",),
            original_decision=original_decision,
            message="Unknown evaluator decision; defaulting to another fine-tune attempt.",
        )

    @classmethod
    def _allows_max_iteration_promotion(
        cls,
        value_output: Dict[str, Any],
        *,
        value_decision: str,
    ) -> bool:
        if not bool((value_output or {}).get("allow_max_iteration_promotion")):
            return False
        if value_decision == "promote_budget":
            return True
        promotion = (value_output or {}).get("promotion")
        if not isinstance(promotion, dict):
            return False
        action = str(promotion.get("action") or "").strip().lower()
        original_action = str(promotion.get("original_action") or "").strip().lower()
        promotable_actions = {"promote", "promote_budget", "exploration_promotion"}
        return action == "suppressed_by_proxy_quality_gate" and original_action in promotable_actions

    @classmethod
    def from_repeat_skip(
        cls,
        exp_result: Dict[str, Any],
        *,
        latest_effective_decision: str,
    ) -> WorkflowTransition:
        tuning_metadata = (exp_result or {}).get("tuning_metadata") or {}
        fine_tune_space_exhausted = bool(
            (exp_result or {}).get("fine_tune_space_exhausted")
            or tuning_metadata.get("fine_tune_space_exhausted")
        )
        latest_effective_decision = str(latest_effective_decision or "").strip().lower()

        if fine_tune_space_exhausted:
            return cls._to_planner(
                original_decision=latest_effective_decision,
                reason_code="fine_tune_space_exhausted",
                message="Fine-tune candidate space is exhausted; requesting Planner redesign.",
            )

        if latest_effective_decision == "fine_tune":
            return WorkflowTransition(
                next_action=cls.CONTINUE_TO_EXPERIMENTER,
                effective_decision="fine_tune",
                reason_code="duplicate_candidate_skipped",
                log_markers=("duplicate_candidate_skipped",),
                original_decision=latest_effective_decision,
                message="Duplicate fine-tune candidate skipped; continuing current fine-tune path.",
            )

        return WorkflowTransition(
            next_action=cls.CONTINUE_TO_PLANNER,
            effective_decision="redesign",
            reason_code="duplicate_experiment_blocked",
            log_markers=("duplicate_experiment_blocked",),
            original_decision=latest_effective_decision,
            message="Duplicate experiment configuration blocked; requesting a non-equivalent Planner design.",
        )

    @classmethod
    def _to_planner(
        cls,
        *,
        original_decision: str,
        reason_code: str,
        message: str,
    ) -> WorkflowTransition:
        markers = (reason_code,)
        if reason_code in {"fine_tune_space_exhausted", "should_stop_finetune"}:
            markers = (reason_code, "redesign_after_tuning_exhausted")
        return WorkflowTransition(
            next_action=cls.CONTINUE_TO_PLANNER,
            effective_decision="redesign",
            reason_code=reason_code,
            log_markers=markers,
            original_decision=original_decision,
            message=message,
        )
