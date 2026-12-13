"""Versioned graph-composition exclusions backed by current implementation evidence."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Optional

from hydroautoscientist.domain.mechanism_graph import HydroGraph, ValidationIssue


@dataclass(frozen=True)
class GraphCompositionRule:
    """One narrow, removable exclusion for a proven implementation boundary."""

    rule_id: str
    required_module_ids: frozenset[str]
    template_ids: frozenset[str]
    reason_code: str
    message: str
    evidence_gate: str = "E5"

    def matches(self, graph: HydroGraph) -> bool:
        module_ids = {node.module_id for node in graph.nodes}
        return (
            graph.template_id in self.template_ids
            and self.required_module_ids.issubset(module_ids)
        )


class GraphCompositionRegistry:
    """Evaluate only explicit rules; no inferred or LLM-authored exclusions."""

    def __init__(self, rules: Iterable[GraphCompositionRule] = ()):
        self._rules: dict[str, GraphCompositionRule] = {}
        for rule in rules:
            self.register(rule)

    def register(self, rule: GraphCompositionRule) -> None:
        if rule.rule_id in self._rules:
            raise ValueError(f"Duplicate graph composition rule {rule.rule_id!r}")
        if not rule.required_module_ids or not rule.template_ids:
            raise ValueError("Composition rules require module IDs and template IDs")
        self._rules[rule.rule_id] = rule

    def get(self, rule_id: str) -> Optional[GraphCompositionRule]:
        return self._rules.get(str(rule_id).strip())

    def list_rules(self) -> list[GraphCompositionRule]:
        return [self._rules[key] for key in sorted(self._rules)]

    def issues(self, graph: HydroGraph) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        for rule in self.list_rules():
            if not rule.matches(graph):
                continue
            issues.append(
                ValidationIssue(
                    gate="G0",
                    code="graph_combination_excluded",
                    message=(
                        f"{rule.rule_id} ({rule.evidence_gate}/{rule.reason_code}): "
                        f"{rule.message}"
                    ),
                )
            )
        return issues


@lru_cache(maxsize=1)
def get_default_graph_composition_registry() -> GraphCompositionRegistry:
    """Frozen v1 exclusions found by the 2026-08-25 three-scenario E5 audit."""

    return GraphCompositionRegistry(
        [
            GraphCompositionRule(
                rule_id="exclude_ealstm_without_reusable_graph_branch_v1",
                required_module_ids=frozenset({"dd.ealstm.reference"}),
                template_ids=frozenset({"T1"}),
                reason_code="reusable_branch_adapter_missing",
                message=(
                    "EA-LSTM is registered as a complete NH model but does not expose "
                    "the reusable sequence-feature branch required by T1."
                ),
            ),
            GraphCompositionRule(
                rule_id="exclude_mclstm_without_reusable_graph_branch_v1",
                required_module_ids=frozenset({"dd.mclstm.reference"}),
                template_ids=frozenset({"T1"}),
                reason_code="reusable_branch_adapter_missing",
                message=(
                    "MC-LSTM is registered as a complete NH model but does not expose "
                    "the reusable sequence-feature branch required by T1."
                ),
            ),
            GraphCompositionRule(
                rule_id="exclude_dryp_focused_recharge_from_prediction_only_v1",
                required_module_ids=frozenset({"cm.dryp_lumped_composite.reference"}),
                template_ids=frozenset({"T3a", "T4"}),
                reason_code="trainable_parameter_not_in_objective",
                message=(
                    "focused_recharge_fraction_raw has no gradient in parallel-fusion "
                    "or residual-correction prediction paths across the frozen wet, "
                    "snow and recession scenarios."
                ),
            ),
            GraphCompositionRule(
                rule_id="exclude_xaj_routing_parameters_from_state_only_v1",
                required_module_ids=frozenset({"cm.xaj.reference"}),
                template_ids=frozenset({"T2b", "T3b"}),
                reason_code="trainable_parameter_not_in_objective",
                message=(
                    "CS_raw and L_raw have no gradient in the legacy state-only serial "
                    "or differentiable-embedding paths across the frozen wet, snow "
                    "and recession scenarios."
                ),
            ),
        ]
    )
