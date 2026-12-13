"""Bound Planner output to policy-approved, strictly validated graph candidates."""

from __future__ import annotations

from typing import Iterable

from hydroautoscientist.domain.mechanism_graph import FunctionalActionGraphSet
from hydroautoscientist.search.contracts import (
    ActionDecisionPacket,
    PlannerGraphCandidate,
    PlannerGraphFrontier,
    PlannerPolicyOutput,
)


class FunctionalActionPlannerGate:
    """Prevent Planner prose or candidate IDs from bypassing graph validation."""

    def build_frontier(
        self,
        planner_output: PlannerPolicyOutput,
        decision_packet: ActionDecisionPacket,
        graph_sets: Iterable[FunctionalActionGraphSet],
    ) -> PlannerGraphFrontier:
        action_by_family = {}
        for action in planner_output.candidate_actions:
            family = str(action.action_family or "").strip()
            if not family:
                continue
            if family in action_by_family:
                raise ValueError(f"Planner emitted duplicate action family {family!r}")
            action_by_family[family] = action

        decisions = {
            item.action_family: item
            for item in decision_packet.decisions
            if item.action_family != "retain_parent"
        }
        graph_set_list = list(graph_sets)
        sets = {item.action_family: item for item in graph_set_list}
        if len(sets) != len(graph_set_list):
            raise ValueError("Duplicate functional action graph sets are not allowed")
        parent_hashes = {item.parent_graph_hash for item in sets.values()}
        context_hash = decision_packet.action_context.parent_context.canonical_graph_hash
        if context_hash:
            parent_hashes.add(context_hash)
        if len(parent_hashes) > 1:
            raise ValueError("Planner frontier inputs do not share one Parent graph hash")
        parent_hash = next(iter(parent_hashes), context_hash or "")
        for graph_set in sets.values():
            mismatched = [
                item.candidate_graph_id
                for item in graph_set.candidates
                if item.parent_graph_hash != graph_set.parent_graph_hash
            ]
            if mismatched:
                raise ValueError(
                    "CandidateGraph Parent hash differs from its graph set: "
                    + ", ".join(sorted(mismatched))
                )

        candidates: list[PlannerGraphCandidate] = []
        omitted: dict[str, list[str]] = {}
        for family in sorted(action_by_family):
            action = action_by_family[family]
            decision = decisions.get(family)
            graph_set = sets.get(family)
            reasons: list[str] = []
            if decision is None:
                reasons.append("no_conditional_action_decision")
            if graph_set is None:
                reasons.append("no_functional_action_graph_set")
            if reasons:
                omitted[family] = reasons
                continue
            assert decision is not None and graph_set is not None
            if decision.decision_role not in {"application", "exploration"}:
                omitted[family] = [
                    f"decision_role_{decision.decision_role}",
                    *decision.reason_codes,
                ]
                continue
            graph_by_id = {
                item.candidate_graph_id: item for item in graph_set.candidates
            }
            unknown_ids = set(decision.candidate_graph_ids) - set(graph_by_id)
            if unknown_ids:
                raise ValueError(
                    "Conditional action decision references non-enumerated graph IDs: "
                    + ", ".join(sorted(unknown_ids))
                )
            passed_graphs = {
                candidate_id: candidate
                for candidate_id, candidate in graph_by_id.items()
                if candidate.preflight_status == "passed"
                and bool(candidate.preflight_evidence_ref)
            }
            for candidate_id in decision.candidate_graph_ids:
                candidate = passed_graphs.get(candidate_id)
                if candidate is None:
                    continue
                candidates.append(
                    PlannerGraphCandidate(
                        candidate_graph_id=candidate_id,
                        source_action_id=action.action_id,
                        action_family=family,
                        decision_role=decision.decision_role,
                        policy_prior=action.policy_prior,
                        candidate=candidate,
                    )
                )
            if not any(item.action_family == family for item in candidates):
                omitted[family] = [
                    "no_g4_g5_preflight_passed_candidate",
                    *decision.reason_codes,
                ]
        candidates.sort(
            key=lambda item: (
                0 if item.decision_role == "application" else 1,
                -item.policy_prior,
                item.action_family,
                item.candidate_graph_id,
            )
        )
        return PlannerGraphFrontier(
            planner_output_id=planner_output.planner_output_id,
            parent_graph_hash=parent_hash,
            authoritative=decision_packet.authoritative,
            candidates=candidates,
            omitted_action_families=omitted,
        )
