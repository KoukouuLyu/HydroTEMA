"""Deterministic enumeration of registered, validated graph mutations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

from hydroautoscientist.domain.mechanism_graph import (
    CandidateGraph,
    CanonicalGraphIR,
    HydroGraph,
)
from hydroautoscientist.experimentation.mechanism_graph.canonical import canonicalize_graph
from hydroautoscientist.experimentation.mechanism_graph.validator import GraphValidator


MutationFunction = Callable[[HydroGraph, Mapping[str, Any]], Iterable[HydroGraph]]


@dataclass(frozen=True)
class RegisteredGraphMutation:
    mutation_id: str
    action_family: str
    apply: MutationFunction


def graph_from_canonical(graph: CanonicalGraphIR) -> HydroGraph:
    """Recover a DSL graph for a new registered mutation step."""

    return HydroGraph(
        schema_version=graph.schema_version,
        template_id=graph.template_id,
        template_version=graph.template_version,
        origin=graph.origin,
        legacy_semantics_version=graph.legacy_semantics_version,
        nodes=[node.model_copy(deep=True) for node in graph.nodes],
        edges=list(graph.edges),
        outputs=list(graph.outputs),
        loss_terms=list(graph.loss_terms),
        process_chain_registrations=list(graph.process_chain_registrations),
    )


class GraphMutationEnumerator:
    """Expose only candidates produced by registered deterministic functions."""

    def __init__(
        self,
        mutations: Sequence[RegisteredGraphMutation],
        *,
        validator: GraphValidator | None = None,
    ):
        identifiers = [mutation.mutation_id for mutation in mutations]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Registered graph mutation IDs must be unique")
        self._mutations = tuple(sorted(mutations, key=lambda item: item.mutation_id))
        self._validator = validator or GraphValidator()

    def enumerate(
        self,
        parent_graph: HydroGraph | CanonicalGraphIR,
        functional_action_family: str,
        dataset_capabilities: Mapping[str, Any],
    ) -> list[CandidateGraph]:
        parent = (
            parent_graph
            if isinstance(parent_graph, CanonicalGraphIR)
            else canonicalize_graph(self._validator.require_valid(parent_graph).graph)
        )
        parent_dsl = graph_from_canonical(parent)
        deduplicated: dict[str, CandidateGraph] = {}
        for mutation in self._mutations:
            if mutation.action_family != functional_action_family:
                continue
            generated = list(
                mutation.apply(parent_dsl.model_copy(deep=True), dataset_capabilities)
            )
            for candidate in generated:
                report = self._validator.validate(candidate)
                if not report.passed:
                    continue
                canonical = canonicalize_graph(candidate)
                if canonical.canonical_graph_hash == parent.canonical_graph_hash:
                    continue
                candidate_id = f"graph_{canonical.canonical_graph_hash[:16]}"
                deduplicated.setdefault(
                    canonical.canonical_graph_hash,
                    CandidateGraph(
                        candidate_graph_id=candidate_id,
                        parent_graph_hash=parent.canonical_graph_hash,
                        action_family=functional_action_family,
                        mutation_id=mutation.mutation_id,
                        graph=canonical,
                    ),
                )
        return sorted(
            deduplicated.values(),
            key=lambda candidate: (
                candidate.mutation_id,
                candidate.graph.canonical_graph_hash,
            ),
        )
