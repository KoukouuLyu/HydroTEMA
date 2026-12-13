"""End-to-end, non-authoritative functional-action graph shadow pipeline."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from hydroautoscientist.domain.mechanism_graph import (
    CanonicalGraphIR,
    FunctionalActionGraphSet,
    HydroGraph,
)
from hydroautoscientist.experimentation.mechanism_graph.action_mapping import (
    FunctionalActionGraphEnumerator,
)
from hydroautoscientist.experimentation.mechanism_graph.canonical import (
    canonicalize_graph,
)
from hydroautoscientist.experimentation.mechanism_graph.mutations import (
    graph_from_canonical,
)
from hydroautoscientist.search.action_feasibility import (
    build_functional_action_candidate,
)
from hydroautoscientist.search.conditional_action_policy import ConditionalActionPolicy
from hydroautoscientist.search.contracts import (
    ActionContext,
    ActionDecisionPacket,
    ActionEvidence,
    PlannerGraphFrontier,
    PlannerPolicyOutput,
)
from hydroautoscientist.search.functional_action_frontier import (
    FunctionalActionPlannerGate,
)


@dataclass(frozen=True)
class FunctionalActionShadowResult:
    action_context: ActionContext
    graph_sets: tuple[FunctionalActionGraphSet, ...]
    decision_packet: ActionDecisionPacket
    planner_frontier: PlannerGraphFrontier


class FunctionalActionShadowPipeline:
    """Generate graph sets, dual decisions and Planner frontier without execution."""

    def __init__(self, enumerator: FunctionalActionGraphEnumerator):
        self.enumerator = enumerator
        self.policy = ConditionalActionPolicy(mode="shadow")
        self.planner_gate = FunctionalActionPlannerGate()

    def run(
        self,
        *,
        parent_graph: HydroGraph | CanonicalGraphIR,
        action_context: ActionContext,
        planner_output: PlannerPolicyOutput,
        evidence_by_action_family: Optional[Mapping[str, ActionEvidence]] = None,
        action_metadata: Optional[Mapping[str, Mapping[str, Any]]] = None,
        dataset_capabilities: Optional[Mapping[str, Any]] = None,
    ) -> FunctionalActionShadowResult:
        parent_dsl = (
            graph_from_canonical(parent_graph)
            if isinstance(parent_graph, CanonicalGraphIR)
            else parent_graph.model_copy(deep=True)
        )
        parent_hash = canonicalize_graph(parent_dsl).canonical_graph_hash
        context = action_context.model_copy(deep=True)
        declared_hash = context.parent_context.canonical_graph_hash
        if declared_hash and declared_hash != parent_hash:
            raise ValueError("ActionContext Parent graph hash does not match parent_graph")
        context.parent_context.canonical_graph_hash = parent_hash

        capabilities = dict(dataset_capabilities or {})
        expected_dynamic = list(context.data_context.dynamic_inputs)
        expected_static = list(context.data_context.static_attributes)
        supplied_dynamic = capabilities.get("dynamic_inputs", expected_dynamic)
        supplied_static = capabilities.get("static_attributes", expected_static)
        if sorted(set(supplied_dynamic)) != sorted(set(expected_dynamic)):
            raise ValueError("Dataset capabilities dynamic_inputs differ from ActionContext")
        if sorted(set(supplied_static)) != sorted(set(expected_static)):
            raise ValueError("Dataset capabilities static_attributes differ from ActionContext")
        capabilities["dynamic_inputs"] = expected_dynamic
        capabilities["static_attributes"] = expected_static
        capabilities.setdefault("target_variables", context.data_context.target_variables)

        targets = sorted(set(context.defect_context.functional_targets))
        evidence_by_action_family = dict(evidence_by_action_family or {})
        unknown_evidence = set(evidence_by_action_family) - set(targets)
        if unknown_evidence:
            raise ValueError(
                "Evidence was supplied for action families outside DefectContext: "
                + ", ".join(sorted(unknown_evidence))
            )
        metadata = dict(action_metadata or {})
        # Single standard enumeration entry: per-family add/replace sets plus
        # the deep-stack removal set whenever the Parent carries removable
        # components.  Removal candidates are never applied from ``unseen``
        # evidence, only considered for exploration, and entering the
        # frontier is still gated on G4/G5.
        graph_sets = self.enumerator.enumerate_decision_set(
            parent_dsl, targets, capabilities
        )
        policy_candidates = []
        for graph_set in graph_sets:
            family = graph_set.action_family
            evidence = evidence_by_action_family.get(
                family,
                ActionEvidence(
                    action_family=family,
                    evidence_state="unseen",
                    parent_scope=context.parent_context.architecture_signature,
                    evidence_scope="no_eligible_evidence_supplied",
                ),
            )
            family_metadata = dict(metadata.get(family) or {})
            policy_candidates.append(
                build_functional_action_candidate(
                    graph_set,
                    evidence,
                    scientifically_plausible=bool(
                        family_metadata.get("scientifically_plausible", False)
                    ),
                    information_value=str(
                        family_metadata.get("information_value") or "unknown"
                    ),
                    experiment_cost=str(
                        family_metadata.get("experiment_cost") or "unknown"
                    ),
                    leakage_safe=bool(family_metadata.get("leakage_safe", True)),
                    parent_graph=parent_dsl,
                )
            )
        packet = self.policy.decide(context, policy_candidates)
        frontier = self.planner_gate.build_frontier(
            planner_output,
            packet,
            graph_sets,
        )
        return FunctionalActionShadowResult(
            action_context=context,
            graph_sets=tuple(graph_sets),
            decision_packet=packet,
            planner_frontier=frontier,
        )

    @staticmethod
    def write_artifacts(result: FunctionalActionShadowResult, output_dir: Path) -> None:
        output_dir = Path(output_dir)
        graph_dir = output_dir / "functional_action_graph_sets"
        graph_dir.mkdir(parents=True, exist_ok=True)
        for graph_set in result.graph_sets:
            safe_family = re.sub(r"[^a-zA-Z0-9_.-]+", "_", graph_set.action_family)
            (graph_dir / f"{safe_family}.json").write_text(
                json.dumps(
                    graph_set.model_dump(mode="json"),
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        payloads = {
            "action_decision_packet.json": result.decision_packet.model_dump(mode="json"),
            "planner_graph_frontier.json": result.planner_frontier.model_dump(mode="json"),
        }
        for filename, payload in payloads.items():
            (output_dir / filename).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
