"""CPU G4/G5 forward, finite-value and gradient-participation preflight."""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional, Sequence

import torch

from hydroautoscientist.domain.mechanism_graph import (
    ExecutablePlan,
    GraphPreflightReport,
    ValidationIssue,
)
from hydroautoscientist.experimentation.mechanism_graph.executor import (
    Adapter,
    GraphExecutor,
    RegisteredNodeFactory,
)


class GraphPreflight:
    """Run computation-level gates without starting a training experiment."""

    def __init__(
        self,
        *,
        node_factory: Optional[RegisteredNodeFactory] = None,
        adapters: Optional[Mapping[str, Adapter]] = None,
    ):
        self._node_factory = node_factory
        self._adapters = adapters

    def run(self, plan: ExecutablePlan, batch: Any) -> GraphPreflightReport:
        issues: list[ValidationIssue] = []
        output_shapes: dict[str, list[int]] = {}
        gradient_norms: dict[str, float] = {}
        executor = GraphExecutor(
            plan,
            node_factory=self._node_factory,
            adapters=self._adapters,
        )
        executor.train()
        executor.zero_grad(set_to_none=True)

        try:
            outputs = executor(batch)
        except Exception as exc:
            return GraphPreflightReport(
                status="failed",
                canonical_graph_hash=plan.canonical_graph_hash,
                issues=[
                    ValidationIssue(
                        gate="G4",
                        code="forward_failed",
                        message=f"{type(exc).__name__}: {exc}",
                    )
                ],
            )

        for key, value in outputs.items():
            if torch.is_tensor(value):
                output_shapes[key] = list(value.shape)
                if not torch.isfinite(value).all():
                    issues.append(
                        ValidationIssue(
                            gate="G4",
                            code="non_finite_output",
                            message=f"Output {key!r} contains non-finite values",
                        )
                    )
        y_hat = outputs.get("y_hat")
        if not torch.is_tensor(y_hat):
            issues.append(
                ValidationIssue(
                    gate="G4",
                    code="y_hat_not_tensor",
                    message="Graph output 'y_hat' must be a torch.Tensor",
                )
            )
            return GraphPreflightReport(
                status="failed",
                canonical_graph_hash=plan.canonical_graph_hash,
                issues=issues,
                output_shapes=output_shapes,
            )
        if issues:
            return GraphPreflightReport(
                status="failed",
                canonical_graph_hash=plan.canonical_graph_hash,
                issues=issues,
                output_shapes=output_shapes,
            )

        # A squared-output probe has zero derivative when a valid model starts
        # at exactly zero (common with synthetic preflight batches). Use a
        # deterministic, non-constant linear probe so G5 tests graph
        # participation rather than one accidental initialization value.
        probe = torch.linspace(
            0.5,
            1.5,
            steps=max(1, y_hat.numel()),
            device=y_hat.device,
            dtype=y_hat.dtype,
        ).reshape(y_hat.shape)
        objective = (y_hat.float() * probe.float()).mean()
        used_loss_keys: set[str] = set()
        for term in plan.loss_terms:
            if term.output_key in used_loss_keys:
                continue
            penalty = outputs.get(term.output_key)
            if not torch.is_tensor(penalty):
                issues.append(
                    ValidationIssue(
                        gate="G5",
                        code="loss_term_missing",
                        message=(
                            f"Loss term {term.constraint_id!r} requires tensor output "
                            f"{term.output_key!r}"
                        ),
                    )
                )
                continue
            objective = objective + float(term.weight) * penalty.float().mean()
            used_loss_keys.add(term.output_key)

        if issues:
            return GraphPreflightReport(
                status="failed",
                canonical_graph_hash=plan.canonical_graph_hash,
                issues=issues,
                output_shapes=output_shapes,
            )
        try:
            objective.backward()
        except Exception as exc:
            issues.append(
                ValidationIssue(
                    gate="G5",
                    code="backward_failed",
                    message=f"{type(exc).__name__}: {exc}",
                )
            )
            return GraphPreflightReport(
                status="failed",
                canonical_graph_hash=plan.canonical_graph_hash,
                issues=issues,
                output_shapes=output_shapes,
            )

        operation_by_node = {operation.node_id: operation for operation in plan.operations}
        for name, parameter in executor.nodes.named_parameters():
            if not parameter.requires_grad:
                continue
            node_id = name.split(".", 1)[0]
            operation = operation_by_node.get(node_id)
            if operation is not None and operation.config.get("gradient_required") is False:
                continue
            gradient = parameter.grad
            if gradient is None:
                issues.append(
                    ValidationIssue(
                        gate="G5",
                        code="parameter_not_in_graph",
                        message=f"Trainable parameter {name!r} has no gradient",
                        node_id=node_id,
                    )
                )
                continue
            norm = float(gradient.detach().float().norm().item())
            gradient_norms[name] = norm
            if not torch.isfinite(gradient).all():
                issues.append(
                    ValidationIssue(
                        gate="G5",
                        code="non_finite_gradient",
                        message=f"Trainable parameter {name!r} has a non-finite gradient",
                        node_id=node_id,
                    )
                )
            elif norm <= 0.0:
                issues.append(
                    ValidationIssue(
                        gate="G5",
                        code="zero_gradient",
                        message=f"Trainable parameter {name!r} has zero gradient",
                        node_id=node_id,
                    )
                )

        return GraphPreflightReport(
            status="failed" if issues else "passed",
            canonical_graph_hash=plan.canonical_graph_hash,
            issues=issues,
            output_shapes=output_shapes,
            gradient_norms=gradient_norms,
        )

    def run_scenarios(
        self,
        plan: ExecutablePlan,
        batches: Sequence[Any],
    ) -> GraphPreflightReport:
        """Require safe execution in every scenario and gradient in at least one.

        Conditional hydrologic processes may legitimately be inactive in one
        synthetic batch (for example, snowmelt during an entirely warm spell).
        Each scenario therefore gets the same deterministic initialization;
        structural/numerical failures fail immediately, while a trainable
        parameter passes participation if any declared scenario gives it a
        finite non-zero gradient.
        """

        if not batches:
            raise ValueError("GraphPreflight.run_scenarios requires at least one batch")
        reports: list[GraphPreflightReport] = []
        for batch in batches:
            with torch.random.fork_rng():
                torch.manual_seed(0)
                reports.append(self.run(plan, batch))

        participation_codes = {"parameter_not_in_graph", "zero_gradient"}
        fatal: list[ValidationIssue] = []
        participation_sets: list[dict[tuple[str, Optional[str]], ValidationIssue]] = []
        output_shapes = dict(reports[0].output_shapes)
        gradient_norms: dict[str, float] = {}
        for scenario_index, report in enumerate(reports):
            if report.output_shapes != output_shapes:
                fatal.append(
                    ValidationIssue(
                        gate="G4",
                        code="scenario_output_shape_mismatch",
                        message=(
                            f"Scenario {scenario_index} output shapes {report.output_shapes} "
                            f"do not match {output_shapes}"
                        ),
                    )
                )
            for name, norm in report.gradient_norms.items():
                gradient_norms[name] = max(gradient_norms.get(name, 0.0), float(norm))
            scenario_participation: dict[tuple[str, Optional[str]], ValidationIssue] = {}
            for issue in report.issues:
                if issue.code in participation_codes:
                    match = re.search(r"Trainable parameter '([^']+)'", issue.message)
                    parameter_name = match.group(1) if match else issue.message
                    scenario_participation[(parameter_name, issue.node_id)] = issue
                else:
                    fatal.append(
                        issue.model_copy(
                            update={
                                "message": f"Scenario {scenario_index}: {issue.message}"
                            }
                        )
                    )
            participation_sets.append(scenario_participation)

        persistent_keys = set(participation_sets[0])
        for scenario in participation_sets[1:]:
            persistent_keys.intersection_update(scenario)
        persistent = [participation_sets[0][key] for key in sorted(persistent_keys)]
        issues = fatal + persistent
        return GraphPreflightReport(
            status="failed" if issues else "passed",
            canonical_graph_hash=plan.canonical_graph_hash,
            issues=issues,
            output_shapes=output_shapes,
            gradient_norms=gradient_norms,
        )
