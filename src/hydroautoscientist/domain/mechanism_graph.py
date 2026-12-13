"""Versioned contracts for deterministic hydrologic computation graphs."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator


GraphOrigin = Literal["native", "legacy_import"]
NodeType = Literal[
    "input",
    "data_driven",
    "conceptual",
    "process",
    "parameter_head",
    "constraint",
    "operator",
    "output",
]
PortKind = Literal[
    "mapping",
    "feature",
    "flux",
    "state",
    "parameter",
    "penalty",
    "diagnostic",
    "target",
]
NormalizationDomain = Literal["physical", "standardized", "mixed", "none"]


def architecture_graph_hash(architecture: Any) -> str:
    """Read graph identity across HAS envelopes without reducing it to legacy slots.

    This checks agreement of declared identities. Validation of the graph and
    its executable plan remains the compiler/runtime package's responsibility.
    """
    if not isinstance(architecture, Mapping):
        return ""
    envelopes = [architecture]
    if isinstance(architecture.get("architecture"), Mapping):
        envelopes.append(architecture["architecture"])
    identities = set()
    for envelope in envelopes:
        execution = envelope.get("hydrograph_execution")
        sources = [envelope]
        if isinstance(execution, Mapping):
            sources.append(execution)
        for source in sources:
            nested = [source]
            for key in ("canonical_graph_ir", "executable_plan"):
                if isinstance(source.get(key), Mapping):
                    nested.append(source[key])
            for item in nested:
                value = str(item.get("canonical_graph_hash") or "").strip()
                if value:
                    identities.add(value)
    if len(identities) > 1:
        raise ValueError("Architecture envelope and HydroGraph execution identities disagree")
    return next(iter(identities), "")


class PortSpec(BaseModel):
    """A typed, hydrologically meaningful input or output port."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    semantic_name: str = Field(min_length=1)
    kind: PortKind
    unit: str = "1"
    time_scale: str = "daily"
    normalization: NormalizationDomain = "physical"
    mass_domain: Optional[str] = None
    tensor_layout: Tuple[str, ...] = ("batch", "time", "feature")
    optional: bool = False


class GraphNode(BaseModel):
    """A registered module or fixed graph operator instance."""

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(min_length=1)
    module_id: str = Field(min_length=1)
    node_type: NodeType
    role: str = Field(min_length=1)
    slot: str = Field(min_length=1)
    inputs: Dict[str, PortSpec] = Field(default_factory=dict)
    outputs: Dict[str, PortSpec] = Field(default_factory=dict)
    config: Dict[str, Any] = Field(default_factory=dict)
    owns_processes: List[str] = Field(default_factory=list)
    replaceable_processes: List[str] = Field(default_factory=list)
    exposes_extension_ports: List[str] = Field(default_factory=list)
    source_hash: Optional[str] = None

    @model_validator(mode="after")
    def _port_keys_match_names(self) -> "GraphNode":
        for key, port in [*self.inputs.items(), *self.outputs.items()]:
            if key != port.name:
                raise ValueError(
                    f"Node {self.node_id!r} port key {key!r} does not match "
                    f"PortSpec.name {port.name!r}"
                )
        return self


class GraphEdge(BaseModel):
    """A directed binding between two typed ports."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_node: str = Field(min_length=1)
    source_port: str = Field(min_length=1)
    target_node: str = Field(min_length=1)
    target_port: str = Field(min_length=1)
    adapter_id: Optional[str] = None


class GraphOutput(BaseModel):
    """A public NH-facing output selected from a node port."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    output_key: str = Field(min_length=1)
    node_id: str = Field(min_length=1)
    port: str = Field(min_length=1)


class GraphLossTerm(BaseModel):
    """A loss/regularization term exposed by a constraint node."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    constraint_id: str = Field(min_length=1)
    output_key: str = Field(min_length=1)
    weight: float = Field(default=1.0, ge=0.0)
    adaptive: bool = False


class ProcessChainRegistration(BaseModel):
    """Evidence-bearing registration for an exact ordered process-node chain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chain_id: str = Field(min_length=1)
    registration_version: str = Field(min_length=1)
    composite_module_id: str = Field(min_length=1)
    ordered_module_ids: Tuple[str, ...] = Field(min_length=2)


class HydroGraph(BaseModel):
    """User-facing HydroGraph DSL after Pydantic parsing."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    template_id: str = Field(min_length=1)
    template_version: str = "1.0"
    origin: GraphOrigin = "native"
    legacy_semantics_version: Optional[str] = None
    nodes: List[GraphNode] = Field(default_factory=list)
    edges: List[GraphEdge] = Field(default_factory=list)
    outputs: List[GraphOutput] = Field(default_factory=list)
    loss_terms: List[GraphLossTerm] = Field(default_factory=list)
    process_chain_registrations: List[ProcessChainRegistration] = Field(
        default_factory=list
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _basic_identity_checks(self) -> "HydroGraph":
        node_ids = [node.node_id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("HydroGraph node_id values must be unique")
        output_keys = [output.output_key for output in self.outputs]
        if len(output_keys) != len(set(output_keys)):
            raise ValueError("HydroGraph output_key values must be unique")
        return self


class ValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    gate: str
    code: str
    message: str
    node_id: Optional[str] = None
    port: Optional[str] = None


class GraphValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["passed", "failed"]
    template_id: str
    issues: List[ValidationIssue] = Field(default_factory=list)
    checked_gates: List[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.status == "passed"


class GraphPreflightReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["passed", "failed"]
    canonical_graph_hash: str
    issues: List[ValidationIssue] = Field(default_factory=list)
    checked_gates: List[str] = Field(default_factory=lambda: ["G4", "G5"])
    output_shapes: Dict[str, List[int]] = Field(default_factory=dict)
    gradient_norms: Dict[str, float] = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == "passed"


class ParsedGraph(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graph: HydroGraph


class TypedGraph(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graph: HydroGraph


class ValidatedHydrologicGraph(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graph: HydroGraph
    report: GraphValidationReport

    @model_validator(mode="after")
    def _requires_passed_report(self) -> "ValidatedHydrologicGraph":
        if not self.report.passed:
            raise ValueError("ValidatedHydrologicGraph requires a passed report")
        return self


class CanonicalGraphIR(BaseModel):
    """Canonical, hash-addressed representation consumed by the compiler."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    template_id: str
    template_version: str
    origin: GraphOrigin
    legacy_semantics_version: Optional[str] = None
    nodes: List[GraphNode]
    edges: List[GraphEdge]
    outputs: List[GraphOutput]
    loss_terms: List[GraphLossTerm] = Field(default_factory=list)
    process_chain_registrations: List[ProcessChainRegistration] = Field(
        default_factory=list
    )
    canonical_graph_hash: str = Field(min_length=16)


class ExecutableBinding(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_port: str
    source_node: str
    source_port: str
    adapter_id: Optional[str] = None


class ExecutableOperation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation_index: int = Field(ge=0)
    node_id: str
    module_id: str
    node_type: NodeType
    bindings: List[ExecutableBinding] = Field(default_factory=list)
    output_ports: List[str] = Field(default_factory=list)
    config: Dict[str, Any] = Field(default_factory=dict)


class ExecutablePlan(BaseModel):
    """Deterministic execution order and bindings for CompositeHydroModel."""

    model_config = ConfigDict(extra="forbid")

    plan_version: str = "1.0"
    graph_schema_version: str
    canonical_graph_hash: str
    operations: List[ExecutableOperation]
    outputs: List[GraphOutput]
    loss_terms: List[GraphLossTerm] = Field(default_factory=list)


class CandidateGraph(BaseModel):
    """One deterministic, validated graph mutation exposed to Planner."""

    model_config = ConfigDict(extra="forbid")

    candidate_graph_id: str
    parent_graph_hash: str
    action_family: str
    mutation_id: str
    implementation_module_ids: List[str] = Field(default_factory=list)
    coupling_strategy: Optional[str] = None
    preflight_status: Literal["not_run", "passed", "failed"] = "not_run"
    preflight_evidence_ref: Optional[str] = None
    graph: CanonicalGraphIR


class CandidateGraphExclusion(BaseModel):
    """One auditable reason why a registered implementation was not emitted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action_family: str
    implementation_id: str
    module_id: str
    coupling_strategy: Optional[str] = None
    reason_code: str
    message: str


class FunctionalActionGraphSet(BaseModel):
    """Finite candidate set for one action family under one Parent/data context."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    registry_version: str
    action_family: str
    parent_graph_hash: str
    candidates: List[CandidateGraph] = Field(default_factory=list)
    exclusions: List[CandidateGraphExclusion] = Field(default_factory=list)


class LegacyParityReport(BaseModel):
    """E2 result for one frozen renderer versus its graph translation."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["passed", "failed"]
    coupling_strategy: str
    canonical_graph_hash: str
    tolerance: float
    max_abs_errors: Dict[str, float] = Field(default_factory=dict)
    gradient_max_abs_errors: Dict[str, float] = Field(default_factory=dict)
    missing_output_keys: List[str] = Field(default_factory=list)
    extra_output_keys: List[str] = Field(default_factory=list)
    missing_gradient_keys: List[str] = Field(default_factory=list)
    extra_gradient_keys: List[str] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)
