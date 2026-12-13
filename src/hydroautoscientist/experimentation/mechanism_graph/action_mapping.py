"""Finite functional-action to HydroGraph candidate expansion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from ruamel.yaml import YAML

from hydroautoscientist.config.settings import get_settings
from hydroautoscientist.domain.mechanism_graph import (
    CandidateGraph,
    CandidateGraphExclusion,
    CanonicalGraphIR,
    FunctionalActionGraphSet,
    HydroGraph,
)
from hydroautoscientist.experimentation.mechanism_graph.canonical import (
    canonicalize_graph,
)
from hydroautoscientist.experimentation.mechanism_graph.gates import (
    build_strict_graph_validator,
)
from hydroautoscientist.experimentation.mechanism_graph.legacy import (
    LegacyArchitectureToHydroGraph,
)
from hydroautoscientist.experimentation.mechanism_graph.formula_constraints import (
    FormulaConstraintGraphAugmenter,
)
from hydroautoscientist.experimentation.mechanism_graph.mutations import (
    graph_from_canonical,
)
from hydroautoscientist.experimentation.mechanism_graph.process_chains import (
    ProcessChainGraphBuilder,
)
from hydroautoscientist.experimentation.mechanism_graph.validator import GraphValidator
from hydroautoscientist.experimentation.module_library import ModuleRegistry


SUPPORTED_ACTION_COUPLINGS = frozenset(
    {
        "physics_constraint_loss",
        "dynamic_parameterization",
        "serial_cascade",
        "parallel_fusion",
        "differentiable_embedding",
    }
)
TEMPLATE_TO_COUPLING = {
    "T1": "physics_constraint_loss",
    "T2a": "dynamic_parameterization",
    "T2b": "serial_cascade",
    "T3a": "parallel_fusion",
    "T3b": "differentiable_embedding",
}


@dataclass(frozen=True)
class FunctionalActionImplementation:
    implementation_id: str
    action_family: str
    module_id: str
    module_type: str
    coupling_strategies: tuple[str, ...]
    target_module_ids: tuple[str, ...]


class FunctionalActionRegistry:
    """Load a versioned, reviewable action registry with no LLM-authored entries."""

    def __init__(self, path: Optional[Path] = None):
        settings = get_settings()
        self.path = Path(path or settings.resolve_project_path("config/functional_action_registry.yaml"))
        payload = YAML(typ="safe").load(self.path.read_text(encoding="utf-8")) or {}
        self.schema_version = int(payload.get("schema_version") or 0)
        self.registry_version = str(payload.get("registry_version") or "").strip()
        if self.schema_version != 1 or not self.registry_version:
            raise ValueError("Functional action registry requires schema_version=1 and registry_version")
        implementations: list[FunctionalActionImplementation] = []
        seen: set[str] = set()
        for raw in payload.get("implementations", []) or []:
            item = FunctionalActionImplementation(
                implementation_id=str(raw.get("implementation_id") or "").strip(),
                action_family=str(raw.get("action_family") or "").strip(),
                module_id=str(raw.get("module_id") or "").strip(),
                module_type=str(raw.get("module_type") or "").strip(),
                coupling_strategies=tuple(
                    str(value).strip() for value in raw.get("coupling_strategies", []) or []
                ),
                target_module_ids=tuple(
                    str(value).strip()
                    for value in (
                        raw.get("target_module_ids") or [raw.get("module_id")]
                    )
                    if str(value or "").strip()
                ),
            )
            if not all((item.implementation_id, item.action_family, item.module_id)):
                raise ValueError("Functional action implementations require IDs, family and module")
            if not item.target_module_ids:
                raise ValueError(
                    "Functional action implementations require at least one target module"
                )
            if item.implementation_id in seen:
                raise ValueError(f"Duplicate functional action implementation {item.implementation_id!r}")
            if item.module_type not in {"conceptual", "physics"}:
                raise ValueError(f"Unsupported action module type {item.module_type!r}")
            unsupported = set(item.coupling_strategies) - SUPPORTED_ACTION_COUPLINGS
            if not item.coupling_strategies or unsupported:
                raise ValueError(
                    f"Implementation {item.implementation_id!r} has unsupported couplings {sorted(unsupported)}"
                )
            seen.add(item.implementation_id)
            implementations.append(item)
        self._implementations = tuple(
            sorted(implementations, key=lambda item: item.implementation_id)
        )

    def list_action_families(self) -> list[str]:
        return sorted({item.action_family for item in self._implementations})

    def implementations_for(self, action_family: str) -> list[FunctionalActionImplementation]:
        return [
            item for item in self._implementations if item.action_family == action_family
        ]

    def implementation_by_id(
        self, implementation_id: str
    ) -> Optional[FunctionalActionImplementation]:
        return next(
            (
                item
                for item in self._implementations
                if item.implementation_id == implementation_id
            ),
            None,
        )


class FunctionalActionGraphEnumerator:
    """Expand one functional action into deterministic, gated graph candidates."""

    def __init__(
        self,
        *,
        action_registry: Optional[FunctionalActionRegistry] = None,
        module_registry: Optional[ModuleRegistry] = None,
        validator: GraphValidator,
        composed_process_edits: bool = False,
    ):
        if not validator.module_gate_configured:
            raise ValueError(
                "Functional action enumeration requires a strict implementation-lineage gate"
            )
        self.actions = action_registry or FunctionalActionRegistry()
        self.modules = module_registry or ModuleRegistry()
        self.validator = validator
        self.translator = LegacyArchitectureToHydroGraph(self.modules)
        self.formula_constraints = FormulaConstraintGraphAugmenter(self.modules)
        self.process_chains = ProcessChainGraphBuilder(self.modules)
        self.composed_process_edits = composed_process_edits

    def enumerate(
        self,
        parent_graph: HydroGraph | CanonicalGraphIR,
        functional_action_family: str,
        dataset_capabilities: Mapping[str, Any],
        *,
        completed_graph_hashes: Iterable[str] = (),
    ) -> FunctionalActionGraphSet:
        parent_dsl = (
            graph_from_canonical(parent_graph)
            if isinstance(parent_graph, CanonicalGraphIR)
            else parent_graph.model_copy(deep=True)
        )
        parent_report = self.validator.validate(parent_dsl)
        if not parent_report.passed:
            detail = "; ".join(
                f"{issue.code}: {issue.message}" for issue in parent_report.issues
            )
            raise ValueError(f"Parent graph did not pass the strict gate: {detail}")
        parent = canonicalize_graph(parent_dsl)
        implementations = self.actions.implementations_for(functional_action_family)
        exclusions: list[CandidateGraphExclusion] = []
        if not implementations:
            exclusions.append(
                self._exclusion(
                    functional_action_family,
                    "unregistered_action_family",
                    "",
                    None,
                    "action_family_not_registered",
                    "No deterministic implementation is registered for this action family.",
                )
            )
        completed = {str(value) for value in completed_graph_hashes if str(value)}
        completed.update(
            str(value)
            for value in dataset_capabilities.get("completed_graph_hashes", []) or []
            if str(value)
        )
        deduplicated: dict[str, CandidateGraph] = {}
        for implementation in implementations:
            module = self.modules.get_module(implementation.module_id)
            if module is None:
                exclusions.append(
                    self._from_implementation(
                        implementation,
                        None,
                        "module_not_registered",
                        "The implementation module is absent from ModuleRegistry.",
                    )
                )
                continue
            if module.module_type != implementation.module_type:
                exclusions.append(
                    self._from_implementation(
                        implementation,
                        None,
                        "module_type_mismatch",
                        f"Registry declares module_type={module.module_type!r}.",
                    )
                )
                continue
            lifecycle_issue = self.modules.module_new_experiment_issue(module)
            if lifecycle_issue:
                exclusions.append(
                    self._from_implementation(
                        implementation,
                        None,
                        "module_not_active_for_new_experiments",
                        lifecycle_issue,
                    )
                )
                continue
            if not self._has_data_contract(dataset_capabilities):
                exclusions.append(
                    self._from_implementation(
                        implementation,
                        None,
                        "dataset_capabilities_missing",
                        "dynamic_inputs and static_attributes must be explicitly supplied.",
                    )
                )
                continue
            data_issue = self.modules.module_data_support_issue(
                module,
                dynamic_inputs=dataset_capabilities.get("dynamic_inputs", []),
                static_attributes=dataset_capabilities.get("static_attributes", []),
                static_feature_capabilities=dataset_capabilities.get(
                    "static_feature_capabilities"
                ),
            )
            if data_issue:
                exclusions.append(
                    self._from_implementation(
                        implementation,
                        None,
                        "module_data_not_supported",
                        data_issue,
                    )
                )
                continue
            for coupling in implementation.coupling_strategies:
                try:
                    graph = self._build_graph(
                        parent_dsl,
                        implementation,
                        coupling,
                        dataset_capabilities,
                    )
                except ValueError as exc:
                    exclusions.append(
                        self._from_implementation(
                            implementation,
                            coupling,
                            "parent_topology_not_supported",
                            str(exc),
                        )
                    )
                    continue
                report = self.validator.validate(graph)
                if not report.passed:
                    for issue in report.issues:
                        exclusions.append(
                            self._from_implementation(
                                implementation,
                                coupling,
                                issue.code,
                                f"{issue.gate}: {issue.message}",
                            )
                        )
                    continue
                canonical = canonicalize_graph(graph)
                if canonical.canonical_graph_hash == parent.canonical_graph_hash:
                    exclusions.append(
                        self._from_implementation(
                            implementation,
                            coupling,
                            "candidate_matches_parent",
                            "The generated graph is identical to the Parent graph.",
                        )
                    )
                    continue
                if canonical.canonical_graph_hash in completed:
                    exclusions.append(
                        self._from_implementation(
                            implementation,
                            coupling,
                            "candidate_already_completed",
                            "The canonical graph hash is already present in completed experiments.",
                        )
                    )
                    continue
                implementation_module_ids = [implementation.module_id]
                for registration in graph.process_chain_registrations:
                    implementation_module_ids.extend(registration.ordered_module_ids)
                implementation_module_ids = list(
                    dict.fromkeys(implementation_module_ids)
                )
                unknown_targets = sorted(
                    set(implementation.target_module_ids)
                    - set(implementation_module_ids)
                )
                if unknown_targets:
                    exclusions.append(
                        self._from_implementation(
                            implementation,
                            coupling,
                            "target_module_not_in_candidate",
                            "Registered target modules are absent from the generated graph: "
                            + ", ".join(unknown_targets),
                        )
                    )
                    continue
                deduplicated.setdefault(
                    canonical.canonical_graph_hash,
                    CandidateGraph(
                        candidate_graph_id=f"graph_{canonical.canonical_graph_hash[:16]}",
                        parent_graph_hash=parent.canonical_graph_hash,
                        action_family=functional_action_family,
                        mutation_id=(
                            f"{self.actions.registry_version}:"
                            f"{implementation.implementation_id}:{coupling}"
                        ),
                        implementation_module_ids=implementation_module_ids,
                        coupling_strategy=coupling,
                        graph=canonical,
                    ),
                )
        candidates = sorted(
            deduplicated.values(),
            key=lambda item: (item.mutation_id, item.graph.canonical_graph_hash),
        )
        exclusions = sorted(
            exclusions,
            key=lambda item: (
                item.implementation_id,
                item.coupling_strategy or "",
                item.reason_code,
                item.message,
            ),
        )
        return FunctionalActionGraphSet(
            registry_version=self.actions.registry_version,
            action_family=functional_action_family,
            parent_graph_hash=parent.canonical_graph_hash,
            candidates=candidates,
            exclusions=exclusions,
        )

    def enumerate_removals(
        self,
        parent_graph: HydroGraph | CanonicalGraphIR,
        *,
        completed_graph_hashes: Iterable[str] = (),
    ) -> FunctionalActionGraphSet:
        """Enumerate deterministic single-component removals on the Parent.

        This is the deep-stack inversion operator: for every removable node
        (constraint, conceptual core, process module) it materializes the
        collapsed graph, runs the strict gate, and deduplicates against the
        Parent itself and any completed hashes.  It never touches the
        data-driven branch or the prediction head.
        """

        from hydroautoscientist.experimentation.mechanism_graph.graph_removal import (
            REMOVE_ACTION_FAMILY,
            remove_component,
            removable_nodes,
        )

        parent_dsl = (
            graph_from_canonical(parent_graph)
            if isinstance(parent_graph, CanonicalGraphIR)
            else parent_graph.model_copy(deep=True)
        )
        parent_report = self.validator.validate(parent_dsl)
        if not parent_report.passed:
            detail = "; ".join(
                f"{issue.code}: {issue.message}" for issue in parent_report.issues
            )
            raise ValueError(f"Parent graph did not pass the strict gate: {detail}")
        parent = canonicalize_graph(parent_dsl)
        completed = {str(value) for value in completed_graph_hashes if str(value)}
        completed.update(
            str(value)
            for value in parent_dsl.metadata.get("completed_graph_hashes", []) or []
            if str(value)
        )
        deduplicated: dict[str, CandidateGraph] = {}
        exclusions: list[CandidateGraphExclusion] = []
        for row in removable_nodes(parent_dsl):
            module_id = str(row["module_id"])
            role = str(row["role"])
            try:
                result = remove_component(
                    parent_dsl, module_id=module_id, role=role
                )
            except ValueError as exc:
                exclusions.append(
                    self._exclusion(
                        REMOVE_ACTION_FAMILY,
                        f"remove_{role}_{module_id}",
                        module_id,
                        None,
                        "parent_topology_not_supported",
                        str(exc),
                    )
                )
                continue
            report = self.validator.validate(result.graph)
            if not report.passed:
                for issue in report.issues:
                    exclusions.append(
                        self._exclusion(
                            REMOVE_ACTION_FAMILY,
                            f"remove_{role}_{module_id}",
                            module_id,
                            None,
                            issue.code,
                            f"{issue.gate}: {issue.message}",
                        )
                    )
                continue
            canonical = canonicalize_graph(result.graph)
            if canonical.canonical_graph_hash == parent.canonical_graph_hash:
                exclusions.append(
                    self._exclusion(
                        REMOVE_ACTION_FAMILY,
                        f"remove_{role}_{module_id}",
                        module_id,
                        None,
                        "candidate_matches_parent",
                        "Removal produced a graph identical to the Parent.",
                    )
                )
                continue
            if canonical.canonical_graph_hash in completed:
                exclusions.append(
                    self._exclusion(
                        REMOVE_ACTION_FAMILY,
                        f"remove_{role}_{module_id}",
                        module_id,
                        None,
                        "candidate_already_completed",
                        "The canonical graph hash is already present in completed experiments.",
                    )
                )
                continue
            deduplicated.setdefault(
                canonical.canonical_graph_hash,
                CandidateGraph(
                    candidate_graph_id=f"graph_{canonical.canonical_graph_hash[:16]}",
                    parent_graph_hash=parent.canonical_graph_hash,
                    action_family=REMOVE_ACTION_FAMILY,
                    mutation_id=(
                        f"{REMOVE_ACTION_FAMILY}:{module_id}:{role}"
                    ),
                    implementation_module_ids=[module_id],
                    coupling_strategy=None,
                    graph=canonical,
                ),
            )
        candidates = sorted(
            deduplicated.values(),
            key=lambda item: (item.mutation_id, item.graph.canonical_graph_hash),
        )
        exclusions = sorted(
            exclusions,
            key=lambda item: (
                item.implementation_id,
                item.coupling_strategy or "",
                item.reason_code,
                item.message,
            ),
        )
        return FunctionalActionGraphSet(
            registry_version=self.actions.registry_version,
            action_family=REMOVE_ACTION_FAMILY,
            parent_graph_hash=parent.canonical_graph_hash,
            candidates=candidates,
            exclusions=exclusions,
        )

    def enumerate_decision_set(
        self,
        parent_graph: HydroGraph | CanonicalGraphIR,
        functional_action_families: Iterable[str],
        dataset_capabilities: Mapping[str, Any],
        *,
        completed_graph_hashes: Iterable[str] = (),
    ) -> list[FunctionalActionGraphSet]:
        """Standard enumeration entry: adds for each family plus removals.

        Every action kind that the Parent topology admits (add, replace, and
        the deep-stack inversion) comes back from this single entry so
        downstream decision layers no longer need to know to ask for
        removals separately.
        """

        parent_dsl = (
            graph_from_canonical(parent_graph)
            if isinstance(parent_graph, CanonicalGraphIR)
            else parent_graph.model_copy(deep=True)
        )
        graph_sets: list[FunctionalActionGraphSet] = []
        for family in functional_action_families:
            graph_sets.append(
                self.enumerate(
                    parent_dsl,
                    family,
                    dataset_capabilities,
                    completed_graph_hashes=completed_graph_hashes,
                )
            )
        from hydroautoscientist.experimentation.mechanism_graph.graph_removal import (
            removable_nodes,
        )

        if removable_nodes(parent_dsl):
            graph_sets.append(
                self.enumerate_removals(
                    parent_dsl,
                    completed_graph_hashes=completed_graph_hashes,
                )
            )
        return graph_sets

    def _build_graph(
        self,
        parent: HydroGraph,
        implementation: FunctionalActionImplementation,
        coupling: str,
        dataset_capabilities: Mapping[str, Any],
    ) -> HydroGraph:
        data_node = next(
            (node for node in parent.nodes if node.role == "data_driven"), None
        )
        if data_node is None:
            raise ValueError("The Parent graph does not expose a data-driven branch.")
        architecture = {
            "architecture_type": (
                "physics_guided" if implementation.module_type == "physics" else "hybrid"
            ),
            "data_driven_model": {
                "model_type": data_node.module_id,
                "hidden_size": int(dataset_capabilities.get("hidden_size") or 64),
            },
            "coupling": {"strategy": coupling},
        }
        if implementation.module_type == "physics":
            existing = [
                node.module_id for node in parent.nodes if node.role == "constraint"
            ]
            if implementation.module_id in existing:
                raise ValueError("The requested formula constraint is already present.")
            return self.formula_constraints.add(
                parent,
                physics_module_ids=[implementation.module_id],
                hidden_size=int(dataset_capabilities.get("hidden_size") or 64),
            )

        if self.composed_process_edits:
            return self._build_composed_process_edit(
                parent, implementation, coupling, dataset_capabilities,
            )

        conceptual_nodes = [
            node for node in parent.nodes if node.role == "conceptual_core"
        ]
        if parent.template_id == "T1":
            raise ValueError(
                "T1 currently has no registered conceptual-core slot; this combination "
                "must wait for the I4 multi-mechanism template."
            )
        chain = self.process_chains.chains.find(
            composite_module_id=implementation.module_id,
            coupling_strategy=coupling,
        )
        if chain is not None:
            if parent.template_id != "T0a":
                raise ValueError(
                    "Registered process-chain expansion currently requires a T0a Parent."
                )
            return self.process_chains.build_parallel_fusion(
                chain_id=chain.chain_id,
                data_driven_module_id=data_node.module_id,
                hidden_size=int(dataset_capabilities.get("hidden_size") or 64),
            )
        if parent.template_id != "T0a":
            parent_coupling = TEMPLATE_TO_COUPLING.get(parent.template_id)
            if parent_coupling != coupling or len(conceptual_nodes) != 1:
                raise ValueError(
                    "A non-T0a Parent may only replace its existing conceptual slot while "
                    "retaining the same registered coupling topology."
                )
            if conceptual_nodes[0].module_id == implementation.module_id:
                raise ValueError("The requested conceptual implementation is already present.")
        plan = {
            "selected_data_driven_module": data_node.module_id,
            "selected_conceptual_module": implementation.module_id,
            "selected_coupling_template": f"cpl.{coupling}",
            "selected_module_ids": [
                data_node.module_id,
                implementation.module_id,
                f"cpl.{coupling}",
            ],
        }
        return self.translator.translate(architecture, module_plan=plan)

    def _build_composed_process_edit(
        self, parent: HydroGraph, implementation: FunctionalActionImplementation,
        coupling: str, dataset_capabilities: Mapping[str, Any],
    ) -> HydroGraph:
        """Add/replace a process without silently discarding side constraints.

        Existing controlled enumeration keeps its original behavior unless this
        ordinary-search option is enabled. A registered multi-process chain is
        atomic until a replacement with a compatible flux contract is defined.
        """
        data_node = next(node for node in parent.nodes if node.role == "data_driven")
        cores = [node for node in parent.nodes if node.role == "conceptual_core"]
        if parent.process_chain_registrations:
            raise ValueError("No registered partial replacement for this process chain; retain its flux dependencies")
        if cores:
            if len(cores) != 1 or TEMPLATE_TO_COUPLING.get(parent.template_id) != coupling:
                raise ValueError("Process replacement must preserve the registered coupling topology")
            if cores[0].module_id == implementation.module_id:
                raise ValueError("The requested conceptual implementation is already present")
        elif parent.template_id not in {"T0a", "T1"}:
            raise ValueError("Parent has no supported conceptual insertion slot")
        hidden_size = int(dataset_capabilities.get("hidden_size") or 64)
        chain = self.process_chains.chains.find(
            composite_module_id=implementation.module_id, coupling_strategy=coupling,
        )
        if chain is not None:
            graph = self.process_chains.build_parallel_fusion(
                chain_id=chain.chain_id, data_driven_module_id=data_node.module_id,
                hidden_size=hidden_size,
            )
        else:
            graph = self.translator.translate(
                {"architecture_type": "hybrid", "coupling": {"strategy": coupling},
                 "data_driven_model": {"model_type": data_node.module_id, "hidden_size": hidden_size}},
                module_plan={"selected_data_driven_module": data_node.module_id,
                             "selected_conceptual_module": implementation.module_id,
                             "selected_coupling_template": f"cpl.{coupling}"},
            )
        from hydroautoscientist.experimentation.mechanism_graph.forcing_processes import preserve_snow_liquid_input

        graph = preserve_snow_liquid_input(parent, graph)
        existing_constraints = [node.module_id for node in parent.nodes if node.role == "constraint"]
        if existing_constraints:
            old_terms = {term.constraint_id: term for term in parent.loss_terms}
            weights = {module_id: old_terms[module_id.replace(".", "_")].weight
                       for module_id in existing_constraints if module_id.replace(".", "_") in old_terms}
            graph = self.formula_constraints.add(
                graph, physics_module_ids=existing_constraints, weights=weights,
                hidden_size=hidden_size,
            )
            graph.loss_terms = [term.model_copy(update={"adaptive": old_terms[term.constraint_id].adaptive})
                                if term.constraint_id in old_terms else term for term in graph.loss_terms]
        return graph

    @staticmethod
    def _has_data_contract(dataset_capabilities: Mapping[str, Any]) -> bool:
        return "dynamic_inputs" in dataset_capabilities and "static_attributes" in dataset_capabilities

    @staticmethod
    def _exclusion(
        action_family: str,
        implementation_id: str,
        module_id: str,
        coupling_strategy: Optional[str],
        reason_code: str,
        message: str,
    ) -> CandidateGraphExclusion:
        return CandidateGraphExclusion(
            action_family=action_family,
            implementation_id=implementation_id,
            module_id=module_id,
            coupling_strategy=coupling_strategy,
            reason_code=reason_code,
            message=message,
        )

    @classmethod
    def _from_implementation(
        cls,
        implementation: FunctionalActionImplementation,
        coupling_strategy: Optional[str],
        reason_code: str,
        message: str,
    ) -> CandidateGraphExclusion:
        return cls._exclusion(
            implementation.action_family,
            implementation.implementation_id,
            implementation.module_id,
            coupling_strategy,
            reason_code,
            message,
        )


def classify_mutation_kind(parent_graph, candidate: CandidateGraph) -> str:
    """Classify one enumerated candidate as add, replace, or remove.

    Structural and auditable derivation that lives outside the frozen G6
    fingerprint: removals carry the registered removal family; a
    same-topology conceptual-slot swap on a non-T0a Parent is a
    replacement; everything else is additive.
    """

    from hydroautoscientist.experimentation.mechanism_graph.graph_removal import (
        REMOVE_ACTION_FAMILY,
    )

    if candidate.action_family == REMOVE_ACTION_FAMILY:
        return "remove"
    parent = (
        graph_from_canonical(parent_graph)
        if isinstance(parent_graph, CanonicalGraphIR)
        else parent_graph
    )
    if parent.template_id == "T0a":
        return "add"
    parent_conceptual = [
        node for node in parent.nodes if node.role == "conceptual_core"
    ]
    candidate_conceptual = [
        node for node in candidate.graph.nodes if node.role == "conceptual_core"
    ]
    if (
        len(parent_conceptual) == 1
        and len(candidate_conceptual) == 1
        and parent_conceptual[0].module_id != candidate_conceptual[0].module_id
        and candidate.coupling_strategy == TEMPLATE_TO_COUPLING.get(parent.template_id)
    ):
        return "replace"
    return "add"


def candidate_module_roles(
    candidate: CandidateGraph,
    *,
    action_registry: Optional[FunctionalActionRegistry] = None,
    parent_module_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Describe scientific targets without changing the executable graph contract."""

    registry = action_registry or FunctionalActionRegistry()
    prefix = f"{registry.registry_version}:"
    implementation = None
    if candidate.mutation_id.startswith(prefix):
        implementation_id = candidate.mutation_id[len(prefix) :].split(":", 1)[0]
        implementation = registry.implementation_by_id(implementation_id)
    if implementation is not None:
        targets = list(implementation.target_module_ids)
    elif len(candidate.implementation_module_ids) == 1:
        targets = list(candidate.implementation_module_ids)
    else:
        targets = list(candidate.implementation_module_ids[:1])
    unknown_targets = sorted(
        set(targets) - set(candidate.implementation_module_ids)
    )
    if unknown_targets:
        raise ValueError(
            "Candidate target modules are absent from implementation_module_ids: "
            + ", ".join(unknown_targets)
        )
    excluded_supports = {
        *targets,
        *parent_module_ids,
        *(
            registration.composite_module_id
            for registration in candidate.graph.process_chain_registrations
        ),
    }
    supports = [
        module_id
        for module_id in candidate.implementation_module_ids
        if module_id not in excluded_supports
    ]
    return {
        "target_module_ids": targets,
        "support_module_ids": supports,
        "attribution_scope": "bundle" if supports else "single_module",
    }


def build_default_functional_action_enumerator() -> FunctionalActionGraphEnumerator:
    """Build the production enumerator from the frozen local M3 evidence lineage."""

    settings = get_settings()
    registry = ModuleRegistry()
    m3_root = settings.workspace_path / "analysis" / "mechanism_library" / "m3"
    validator = build_strict_graph_validator(
        manifest_path=m3_root / "stage_a_candidate_manifest.yaml",
        contracts_path=m3_root / "mechanism_contracts.yaml",
        module_registry=registry,
    )
    return FunctionalActionGraphEnumerator(
        module_registry=registry,
        validator=validator,
    )
