"""Bridge strictly enumerated graph sets into the conditional action policy."""

from __future__ import annotations

from hydroautoscientist.domain.mechanism_graph import (
    FunctionalActionGraphSet,
    HydroGraph,
)
from hydroautoscientist.experimentation.mechanism_graph.action_mapping import (
    classify_mutation_kind,
)
from hydroautoscientist.search.contracts import (
    ActionEvidence,
    ActionFeasibility,
    FunctionalActionCandidate,
)


_IMPLEMENTATION_FAILURES = frozenset(
    {
        "module_not_registered",
        "module_type_mismatch",
        "module_not_active_for_new_experiments",
        "module_gate_failed",
    }
)
_DATA_FAILURES = frozenset(
    {"dataset_capabilities_missing", "module_data_not_supported"}
)


def build_functional_action_candidate(
    graph_set: FunctionalActionGraphSet,
    evidence: ActionEvidence,
    *,
    scientifically_plausible: bool,
    information_value: str = "unknown",
    experiment_cost: str = "unknown",
    leakage_safe: bool = True,
    parent_graph: HydroGraph | None = None,
) -> FunctionalActionCandidate:
    """Create policy input without allowing prose to override graph gates.

    ``parent_graph`` enables structural mutation-kind classification
    (add/replace/remove); without it removals are still classified by their
    registered family but slot replacements fall back to ``add``.
    """

    if evidence.action_family != graph_set.action_family:
        raise ValueError("Evidence action family does not match the enumerated graph set")
    reason_codes = [item.reason_code for item in graph_set.exclusions]
    failure_reasons = list(
        dict.fromkeys(
            f"{item.reason_code}: {item.message}" for item in graph_set.exclusions
        )
    )
    has_candidate = bool(graph_set.candidates)
    implementation_verified = has_candidate or (
        bool(graph_set.exclusions)
        and not any(code in _IMPLEMENTATION_FAILURES for code in reason_codes)
        and "action_family_not_registered" not in reason_codes
    )
    data_supported = has_candidate or (
        bool(graph_set.exclusions)
        and not any(code in _DATA_FAILURES for code in reason_codes)
        and "action_family_not_registered" not in reason_codes
    )
    return FunctionalActionCandidate(
        action_family=graph_set.action_family,
        evidence=evidence,
        feasibility=ActionFeasibility(
            action_family=graph_set.action_family,
            implementation_verified=implementation_verified,
            data_supported=data_supported,
            leakage_safe=leakage_safe,
            candidate_graph_ids=[
                candidate.candidate_graph_id for candidate in graph_set.candidates
            ],
            mutation_kinds=sorted(
                {
                    (
                        classify_mutation_kind(parent_graph, candidate)
                        if parent_graph is not None
                        else _family_fallback_kind(candidate.action_family)
                    )
                    for candidate in graph_set.candidates
                }
            ),
            failure_reasons=failure_reasons,
        ),
        scientifically_plausible=scientifically_plausible,
        information_value=information_value,
        experiment_cost=experiment_cost,
    )


def _family_fallback_kind(action_family: str) -> str:
    from hydroautoscientist.experimentation.mechanism_graph.graph_removal import (
        REMOVE_ACTION_FAMILY,
    )

    return "remove" if action_family == REMOVE_ACTION_FAMILY else "add"
