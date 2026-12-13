"""Static G0-G3 validation for deterministic HydroGraph candidates."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Callable, Iterable, Optional

from hydroautoscientist.domain.mechanism_graph import (
    GraphEdge,
    GraphValidationReport,
    HydroGraph,
    PortSpec,
    ValidatedHydrologicGraph,
    ValidationIssue,
)
from hydroautoscientist.experimentation.mechanism_graph.canonical import (
    topological_node_ids,
)
from hydroautoscientist.experimentation.mechanism_graph.composition import (
    GraphCompositionRegistry,
    get_default_graph_composition_registry,
)
from hydroautoscientist.experimentation.mechanism_graph.grammar import (
    TemplateRegistry,
    get_default_template_registry,
)


ModuleGate = Callable[[str], bool | tuple[bool, str]]


DEFAULT_ADAPTER_IDS = frozenset(
    {
        "physical_target_inverse",
        "mm_day_to_m3_s",
        "m3_s_to_mm_day",
        "declared_state_concat",
        "compatible_flux_sum",
        "bounded_fusion",
    }
)


class GraphValidator:
    """Validate graph assets, grammar, typed ports and hydrologic invariants."""

    def __init__(
        self,
        *,
        templates: Optional[TemplateRegistry] = None,
        module_gate: Optional[ModuleGate] = None,
        composition_registry: Optional[GraphCompositionRegistry] = None,
        adapter_ids: Iterable[str] = DEFAULT_ADAPTER_IDS,
    ):
        self._templates = templates or get_default_template_registry()
        self._module_gate = module_gate
        self._composition_registry = (
            composition_registry or get_default_graph_composition_registry()
        )
        self._adapter_ids = frozenset(str(item) for item in adapter_ids)

    @property
    def module_gate_configured(self) -> bool:
        """Whether G0 checks registered implementation/correctness lineage."""

        return self._module_gate is not None

    def validate(self, graph: HydroGraph) -> GraphValidationReport:
        issues: list[ValidationIssue] = []
        issues.extend(self._validate_modules(graph))
        issues.extend(self._composition_registry.issues(graph))
        issues.extend(self._validate_template(graph))
        issues.extend(self._validate_edges_and_ports(graph))
        issues.extend(self._validate_graph_invariants(graph))
        checked = ["G0", "G1", "G2", "G3"]
        return GraphValidationReport(
            status="failed" if issues else "passed",
            template_id=graph.template_id,
            issues=issues,
            checked_gates=checked,
        )

    def require_valid(self, graph: HydroGraph) -> ValidatedHydrologicGraph:
        report = self.validate(graph)
        if not report.passed:
            summary = "; ".join(f"{issue.code}: {issue.message}" for issue in report.issues)
            raise ValueError(f"HydroGraph validation failed: {summary}")
        return ValidatedHydrologicGraph(graph=graph, report=report)

    def _validate_modules(self, graph: HydroGraph) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        for node in graph.nodes:
            if node.node_type in {"input", "operator", "output"} or node.module_id.startswith(
                ("builtin.", "op.", "runtime.")
            ):
                continue
            if self._module_gate is None:
                continue
            graph_validator = getattr(self._module_gate, "validate_graph_module", None)
            result = (
                graph_validator(node.module_id, graph)
                if callable(graph_validator)
                else self._module_gate(node.module_id)
            )
            if isinstance(result, tuple):
                passed, reason = bool(result[0]), str(result[1])
            else:
                passed, reason = bool(result), "module did not pass the registered gate"
            if not passed:
                issues.append(
                    ValidationIssue(
                        gate="G0",
                        code="module_gate_failed",
                        message=f"Module {node.module_id!r}: {reason}",
                        node_id=node.node_id,
                    )
                )
        return issues

    def _validate_template(self, graph: HydroGraph) -> list[ValidationIssue]:
        template = self._templates.get(graph.template_id)
        if template is None:
            return [
                ValidationIssue(
                    gate="G1",
                    code="unsupported_topology",
                    message=f"Template {graph.template_id!r} is not registered",
                )
            ]
        issues = template.validate_nodes(graph.nodes)
        if graph.template_version != template.version:
            issues.append(
                ValidationIssue(
                    gate="G1",
                    code="template_version_mismatch",
                    message=(
                        f"Graph requests template version {graph.template_version!r}; "
                        f"registry provides {template.version!r}"
                    ),
                )
            )
        for node in graph.nodes:
            if node.role != "residual_merge":
                continue
            mode = str(node.config.get("merge_mode") or "").strip()
            if mode not in {"legacy_unbounded_addition", "bounded_addition"}:
                issues.append(
                    ValidationIssue(
                        gate="G1",
                        code="invalid_residual_merge_mode",
                        message=f"Unsupported residual merge mode {mode!r}",
                        node_id=node.node_id,
                    )
                )
            if mode == "legacy_unbounded_addition" and graph.origin != "legacy_import":
                issues.append(
                    ValidationIssue(
                        gate="G1",
                        code="legacy_residual_not_searchable",
                        message=(
                            "legacy_unbounded_addition may only be emitted by the "
                            "legacy architecture translator"
                        ),
                        node_id=node.node_id,
                    )
                )
        if graph.origin == "legacy_import" and not graph.legacy_semantics_version:
            issues.append(
                ValidationIssue(
                    gate="G1",
                    code="legacy_semantics_version_missing",
                    message="Legacy-import graphs require legacy_semantics_version",
                )
            )
        return issues

    def _validate_edges_and_ports(self, graph: HydroGraph) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        node_by_id = {node.node_id: node for node in graph.nodes}
        edge_counts = Counter(
            (
                edge.source_node,
                edge.source_port,
                edge.target_node,
                edge.target_port,
                edge.adapter_id,
            )
            for edge in graph.edges
        )
        for edge_key, count in edge_counts.items():
            if count > 1:
                issues.append(
                    ValidationIssue(
                        gate="G2",
                        code="duplicate_edge",
                        message=f"Edge {edge_key!r} appears {count} times",
                    )
                )

        bound_inputs: Counter[tuple[str, str]] = Counter()
        for edge in graph.edges:
            source = node_by_id.get(edge.source_node)
            target = node_by_id.get(edge.target_node)
            if source is None or target is None:
                issues.append(
                    ValidationIssue(
                        gate="G2",
                        code="edge_node_missing",
                        message=(
                            f"Edge {edge.source_node}.{edge.source_port} -> "
                            f"{edge.target_node}.{edge.target_port} references a missing node"
                        ),
                    )
                )
                continue
            source_port = source.outputs.get(edge.source_port)
            target_port = target.inputs.get(edge.target_port)
            if source_port is None:
                issues.append(
                    ValidationIssue(
                        gate="G2",
                        code="source_port_missing",
                        message=f"Node {source.node_id!r} has no output {edge.source_port!r}",
                        node_id=source.node_id,
                        port=edge.source_port,
                    )
                )
                continue
            if target_port is None:
                issues.append(
                    ValidationIssue(
                        gate="G2",
                        code="target_port_missing",
                        message=f"Node {target.node_id!r} has no input {edge.target_port!r}",
                        node_id=target.node_id,
                        port=edge.target_port,
                    )
                )
                continue
            bound_inputs[(target.node_id, edge.target_port)] += 1
            issues.extend(self._port_issues(edge, source_port, target_port))

        for node in graph.nodes:
            if node.node_type == "input":
                continue
            for name, port in node.inputs.items():
                count = bound_inputs[(node.node_id, name)]
                if count == 0 and not port.optional:
                    issues.append(
                        ValidationIssue(
                            gate="G2",
                            code="required_input_unbound",
                            message=f"Required input {node.node_id}.{name} is not bound",
                            node_id=node.node_id,
                            port=name,
                        )
                    )
                if count > 1:
                    issues.append(
                        ValidationIssue(
                            gate="G2",
                            code="input_has_multiple_writers",
                            message=f"Input {node.node_id}.{name} has {count} incoming edges",
                            node_id=node.node_id,
                            port=name,
                        )
                    )

        for output in graph.outputs:
            node = node_by_id.get(output.node_id)
            if node is None or output.port not in node.outputs:
                issues.append(
                    ValidationIssue(
                        gate="G2",
                        code="public_output_missing",
                        message=(
                            f"Public output {output.output_key!r} references missing "
                            f"port {output.node_id}.{output.port}"
                        ),
                    )
                )
        if not any(output.output_key == "y_hat" for output in graph.outputs):
            issues.append(
                ValidationIssue(
                    gate="G2",
                    code="y_hat_missing",
                    message="HydroGraph must expose public output 'y_hat'",
                )
            )
        return issues

    def _port_issues(
        self,
        edge: GraphEdge,
        source: PortSpec,
        target: PortSpec,
    ) -> list[ValidationIssue]:
        if edge.adapter_id:
            if edge.adapter_id not in self._adapter_ids:
                return [
                    ValidationIssue(
                        gate="G2",
                        code="adapter_not_registered",
                        message=f"Adapter {edge.adapter_id!r} is not registered",
                        node_id=edge.target_node,
                        port=edge.target_port,
                    )
                ]
            return []

        fields = (
            "semantic_name",
            "kind",
            "unit",
            "time_scale",
            "normalization",
            "mass_domain",
            "tensor_layout",
        )
        mismatches = [
            field for field in fields if getattr(source, field) != getattr(target, field)
        ]
        if not mismatches:
            return []
        return [
            ValidationIssue(
                gate="G2",
                code="port_contract_mismatch",
                message=(
                    f"Port contract mismatch on {edge.source_node}.{edge.source_port} -> "
                    f"{edge.target_node}.{edge.target_port}: {', '.join(mismatches)}"
                ),
                node_id=edge.target_node,
                port=edge.target_port,
            )
        ]

    def _validate_graph_invariants(self, graph: HydroGraph) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        try:
            topological_node_ids(graph)
        except ValueError as exc:
            issues.append(
                ValidationIssue(
                    gate="G3",
                    code="directed_cycle",
                    message=str(exc),
                )
            )

        state_writers: dict[tuple[str, Optional[str]], list[str]] = defaultdict(list)
        for node in graph.nodes:
            for port in node.outputs.values():
                if port.kind == "state":
                    state_writers[(port.semantic_name, port.mass_domain)].append(node.node_id)
        for (semantic_name, mass_domain), writers in sorted(state_writers.items()):
            if len(writers) <= 1:
                continue
            issues.append(
                ValidationIssue(
                    gate="G3",
                    code="state_has_multiple_writers",
                    message=(
                        f"State {semantic_name!r} in mass domain {mass_domain!r} is written "
                        f"by multiple nodes: {sorted(writers)}"
                    ),
                )
            )

        process_owners: dict[str, list[str]] = defaultdict(list)
        for node in graph.nodes:
            for process in node.owns_processes:
                process_owners[str(process)].append(node.node_id)
            missing_ports = set(node.exposes_extension_ports) - set(node.outputs)
            for port in sorted(missing_ports):
                issues.append(
                    ValidationIssue(
                        gate="G3",
                        code="extension_port_missing",
                        message=(
                            f"Node {node.node_id!r} declares extension port {port!r} "
                            "but has no such output"
                        ),
                        node_id=node.node_id,
                        port=port,
                    )
                )

        registration_ids: set[str] = set()
        registered_members: dict[str, str] = {}
        module_nodes: dict[str, list[str]] = defaultdict(list)
        adjacency: dict[str, set[str]] = defaultdict(set)
        for node in graph.nodes:
            module_nodes[node.module_id].append(node.node_id)
        for edge in graph.edges:
            adjacency[edge.source_node].add(edge.target_node)
        for registration in graph.process_chain_registrations:
            if registration.chain_id in registration_ids:
                issues.append(
                    ValidationIssue(
                        gate="G3",
                        code="duplicate_process_chain_registration",
                        message=f"Process chain {registration.chain_id!r} is registered twice",
                    )
                )
            registration_ids.add(registration.chain_id)
            if module_nodes.get(registration.composite_module_id):
                issues.append(
                    ValidationIssue(
                        gate="G3",
                        code="process_chain_composite_double_execution",
                        message=(
                            f"Composite {registration.composite_module_id!r} cannot execute "
                            "beside its expanded member nodes"
                        ),
                    )
                )
            ordered_node_ids: list[str] = []
            for module_id in registration.ordered_module_ids:
                nodes = module_nodes.get(module_id, [])
                if len(nodes) != 1:
                    issues.append(
                        ValidationIssue(
                            gate="G3",
                            code="process_chain_member_cardinality",
                            message=(
                                f"Registered member {module_id!r} must appear once; "
                                f"found {len(nodes)}"
                            ),
                        )
                    )
                    continue
                previous_chain = registered_members.get(module_id)
                if previous_chain and previous_chain != registration.chain_id:
                    issues.append(
                        ValidationIssue(
                            gate="G3",
                            code="process_chain_member_reused",
                            message=(
                                f"Module {module_id!r} belongs to both {previous_chain!r} "
                                f"and {registration.chain_id!r}"
                            ),
                        )
                    )
                registered_members[module_id] = registration.chain_id
                ordered_node_ids.append(nodes[0])
            if len(ordered_node_ids) == len(registration.ordered_module_ids):
                for source, target in zip(ordered_node_ids, ordered_node_ids[1:]):
                    if not self._is_reachable(source, target, adjacency):
                        issues.append(
                            ValidationIssue(
                                gate="G3",
                                code="process_chain_order_not_connected",
                                message=(
                                    f"Registered chain {registration.chain_id!r} has no directed "
                                    f"path from {source!r} to {target!r}"
                                ),
                            )
                        )
        for process, owners in sorted(process_owners.items()):
            if len(owners) > 1:
                issues.append(
                    ValidationIssue(
                        gate="G3",
                        code="process_has_multiple_owners",
                        message=f"Process {process!r} is owned by multiple nodes: {sorted(owners)}",
                    )
                )

        connected = {edge.source_node for edge in graph.edges} | {
            edge.target_node for edge in graph.edges
        }
        public_nodes = {output.node_id for output in graph.outputs}
        for node in graph.nodes:
            if node.node_id not in connected and node.node_id not in public_nodes:
                issues.append(
                    ValidationIssue(
                        gate="G3",
                        code="isolated_node",
                        message=f"Node {node.node_id!r} is isolated",
                        node_id=node.node_id,
                    )
                )
        return issues

    @staticmethod
    def _is_reachable(
        source: str,
        target: str,
        adjacency: dict[str, set[str]],
    ) -> bool:
        frontier = [source]
        visited = {source}
        while frontier:
            node = frontier.pop()
            for neighbor in adjacency.get(node, set()):
                if neighbor == target:
                    return True
                if neighbor not in visited:
                    visited.add(neighbor)
                    frontier.append(neighbor)
        return False
