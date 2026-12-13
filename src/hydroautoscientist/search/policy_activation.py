"""Evidence gate for activating conditional functional-action policy modes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field


class ConditionalPolicyActivationDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    retrospective_set_ranking_supported: bool
    target_context_value_supported: bool
    unique_action_target_supported: bool
    independent_confirmation_ready: bool
    shadow_mode_allowed: bool
    automatic_apply_allowed: bool
    runtime_memory_write_allowed: bool
    allowed_decision_roles: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)
    next_action: str
    evidence_boundary: str
    cost: dict[str, Any] = Field(default_factory=dict)


class ConditionalPolicyActivationGate:
    """Combine frozen audits without upgrading retrospective evidence."""

    def assess(
        self,
        *,
        set_lobo_summary: Mapping[str, Any],
        set_lobo_decision: Mapping[str, Any],
        set_lobo_manifest: Mapping[str, Any],
        target_context_decision: Mapping[str, Any],
        target_context_manifest: Mapping[str, Any],
        equifinality_decision: Mapping[str, Any],
        independent_feasibility: Mapping[str, Any],
    ) -> ConditionalPolicyActivationDecision:
        self._require_no_new_training(set_lobo_manifest, "set_lobo")
        self._require_no_new_training(target_context_manifest, "target_context")
        retrospective = bool(
            set_lobo_decision.get("conditioned_set_value_supported")
        )
        target_supported = bool(
            target_context_decision.get("target_context_value_supported")
        )
        set_target_supported = bool(
            equifinality_decision.get("set_valued_target_supported")
        )
        unique_supported = bool(
            equifinality_decision.get("unique_arm_target_supported")
        )
        independent_ready = bool(
            independent_feasibility.get("zero_training_confirmation_panel_ready")
        )
        shadow_allowed = retrospective and target_supported and set_target_supported
        # Feasibility is not a positive independent result. Even if a panel is
        # ready, automatic application requires a later confirmation artifact,
        # which is intentionally absent from this gate's inputs.
        automatic_apply = False
        reasons: list[str] = []
        if retrospective:
            reasons.append("retrospective_conditioned_set_ranking_supported")
        else:
            reasons.append("retrospective_set_ranking_gate_failed")
        if target_supported:
            reasons.append("target_context_contribution_supported")
        else:
            reasons.append("target_context_contribution_not_supported")
        if not unique_supported and set_target_supported:
            reasons.append("equifinality_requires_set_valued_action_target")
        if not independent_ready:
            reasons.append("independent_panel_missing_protocol_compatible_parents")
        reasons.extend(
            [
                "retrospective_evidence_not_transfer_validation",
                "automatic_apply_requires_independent_confirmation",
            ]
        )
        cost = dict(set_lobo_summary.get("cost") or {})
        return ConditionalPolicyActivationDecision(
            retrospective_set_ranking_supported=retrospective,
            target_context_value_supported=target_supported,
            unique_action_target_supported=unique_supported,
            independent_confirmation_ready=independent_ready,
            shadow_mode_allowed=shadow_allowed,
            automatic_apply_allowed=automatic_apply,
            runtime_memory_write_allowed=False,
            allowed_decision_roles=(
                ["comparator", "exploration", "deferred", "rejected"]
                if shadow_allowed
                else ["comparator", "deferred", "rejected"]
            ),
            reason_codes=reasons,
            next_action=(
                "integrate_non_authoritative_navigator_shadow_and_prepare_parent_only_screen"
                if shadow_allowed
                else "keep_conditional_policy_off_and_revisit_identifiability"
            ),
            evidence_boundary=(
                "validation_only_retrospective_set_ranking_not_independent_confirmation"
            ),
            cost={
                "search_round": int(cost.get("search_round") or 0),
                "training_run": int(cost.get("training_run") or 0),
                "new_epochs": int(cost.get("new_epochs") or 0),
                "gpu_training_cost": float(cost.get("gpu_training_cost") or 0.0),
                "sealed_test_used": False,
            },
        )

    @staticmethod
    def write(decision: ConditionalPolicyActivationDecision, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(decision.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _require_no_new_training(manifest: Mapping[str, Any], label: str) -> None:
        if int(manifest.get("new_training_runs") or 0) != 0:
            raise ValueError(f"{label} is not a no-new-training audit")
        if bool(manifest.get("sealed_test_used")):
            raise ValueError(f"{label} used sealed test evidence")
