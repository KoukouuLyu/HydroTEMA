"""Deterministic deployment/research decisions for functional action families."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Literal

from hydroautoscientist.search.contracts import (
    ActionContext,
    ActionDecisionPacket,
    ConditionalActionDecision,
    FunctionalActionCandidate,
)


class ConditionalActionPolicy:
    """Separate safe deployment from evidence-building exploration."""

    def __init__(self, *, mode: Literal["shadow", "active"] = "shadow"):
        if mode not in {"shadow", "active"}:
            raise ValueError(f"Unsupported conditional action policy mode {mode!r}")
        self.mode = mode

    def decide(
        self,
        action_context: ActionContext,
        candidates: Iterable[FunctionalActionCandidate],
        *,
        active_authorized: bool = False,
        include_parent: bool = True,
    ) -> ActionDecisionPacket:
        if self.mode == "active" and not active_authorized:
            raise PermissionError(
                "Active ConditionalActionPolicy requires explicit workflow authorization"
            )
        by_family: dict[str, FunctionalActionCandidate] = {}
        for candidate in candidates:
            if candidate.action_family in by_family:
                raise ValueError(
                    f"Duplicate functional action family {candidate.action_family!r}"
                )
            by_family[candidate.action_family] = candidate

        decisions = [
            self._decide_candidate(action_context, by_family[key])
            for key in sorted(by_family)
        ]
        if include_parent:
            decisions.insert(0, self._parent_decision(action_context))
        return ActionDecisionPacket(
            policy_mode=self.mode,
            authoritative=self.mode == "active" and active_authorized,
            action_context=action_context,
            decisions=decisions,
        )

    @staticmethod
    def write_packet(packet: ActionDecisionPacket, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(packet.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _parent_decision(context: ActionContext) -> ConditionalActionDecision:
        return ConditionalActionDecision(
            action_family="retain_parent",
            deployment_decision="apply",
            research_decision="defer",
            decision_role="comparator",
            reason_codes=["explicit_zero_action", "parent_always_retained_as_comparator"],
            evidence_state="supported",
            parent_architecture_signature=context.parent_context.architecture_signature,
        )

    def _decide_candidate(
        self,
        context: ActionContext,
        candidate: FunctionalActionCandidate,
    ) -> ConditionalActionDecision:
        evidence = candidate.evidence
        feasibility = candidate.feasibility
        reasons: list[str] = []
        parent_matches = evidence.parent_scope in {
            "*",
            "any",
            context.parent_context.architecture_signature,
        }
        if not feasibility.leakage_safe:
            reasons.extend(["leakage_risk", *feasibility.failure_reasons])
            return self._decision(context, candidate, "reject", "defer", "rejected", reasons)
        if not feasibility.implementation_verified:
            reasons.extend(["implementation_not_verified", *feasibility.failure_reasons])
            return self._decision(context, candidate, "reject", "defer", "rejected", reasons)
        if not feasibility.data_supported:
            reasons.extend(["required_data_not_supported", *feasibility.failure_reasons])
            return self._decision(context, candidate, "reject", "defer", "rejected", reasons)
        if not feasibility.candidate_graph_ids:
            reasons.extend(["no_valid_candidate_graph", *feasibility.failure_reasons])
            return self._decision(context, candidate, "reject", "defer", "rejected", reasons)
        if evidence.evidence_state == "contraindicated":
            reasons.append("controlled_evidence_contraindicates_action")
            return self._decision(context, candidate, "reject", "defer", "rejected", reasons)

        deployment_supported = (
            evidence.evidence_state == "supported"
            and parent_matches
            and evidence.transfer_validated
            and evidence.risk_controlled
        )
        if deployment_supported:
            reasons.append("supported_transferable_risk_controlled_evidence")
            research = "test" if candidate.information_value == "high" else "defer"
            if research == "test":
                reasons.append("additional_confirmation_has_high_information_value")
            return self._decision(
                context,
                candidate,
                "apply",
                research,
                "application",
                reasons,
            )

        if evidence.evidence_state == "supported" and not parent_matches:
            reasons.append("evidence_parent_scope_mismatch")
        elif evidence.evidence_state == "supported" and not evidence.transfer_validated:
            reasons.append("positive_source_evidence_not_transfer_validated")
        elif evidence.evidence_state == "supported" and not evidence.risk_controlled:
            reasons.append("negative_transfer_risk_not_controlled")
        elif evidence.evidence_state == "insufficient":
            reasons.append("evidence_insufficient_for_deployment")
        else:
            reasons.append("action_unseen_in_eligible_evidence")

        exploration_worthy = (
            candidate.scientifically_plausible
            and candidate.information_value in {"high", "medium"}
        )
        if exploration_worthy:
            reasons.extend(
                [
                    "scientifically_plausible",
                    "bounded_exploration_has_information_value",
                ]
            )
            return self._decision(
                context,
                candidate,
                "abstain",
                "test",
                "exploration",
                reasons,
            )
        reasons.append("exploration_information_value_too_low_or_unknown")
        return self._decision(
            context,
            candidate,
            "abstain",
            "defer",
            "deferred",
            reasons,
        )

    @staticmethod
    def _decision(
        context: ActionContext,
        candidate: FunctionalActionCandidate,
        deployment: str,
        research: str,
        role: str,
        reasons: list[str],
    ) -> ConditionalActionDecision:
        return ConditionalActionDecision(
            action_family=candidate.action_family,
            deployment_decision=deployment,
            research_decision=research,
            decision_role=role,
            reason_codes=list(dict.fromkeys(str(item) for item in reasons if str(item))),
            evidence_state=candidate.evidence.evidence_state,
            candidate_graph_ids=list(candidate.feasibility.candidate_graph_ids),
            evidence_references=list(candidate.evidence.evidence_references),
            parent_architecture_signature=context.parent_context.architecture_signature,
        )
