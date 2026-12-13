"""Finite, versioned whitelist grammar for HydroGraph topologies."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, Mapping, Optional, Tuple

from hydroautoscientist.domain.mechanism_graph import GraphNode, ValidationIssue


RoleBound = Tuple[int, Optional[int]]


@dataclass(frozen=True)
class TemplateSpec:
    """Declarative role/cardinality contract for one topology template."""

    template_id: str
    version: str
    role_bounds: Mapping[str, RoleBound]
    allowed_roles: frozenset[str] = field(default_factory=frozenset)
    description: str = ""

    def validate_nodes(self, nodes: Iterable[GraphNode]) -> list[ValidationIssue]:
        counts: Dict[str, int] = {}
        for node in nodes:
            counts[node.role] = counts.get(node.role, 0) + 1

        issues: list[ValidationIssue] = []
        allowed = set(self.allowed_roles) | set(self.role_bounds)
        for role, count in sorted(counts.items()):
            if role not in allowed:
                issues.append(
                    ValidationIssue(
                        gate="G1",
                        code="template_role_not_allowed",
                        message=(
                            f"Template {self.template_id} does not allow role {role!r}"
                        ),
                    )
                )

        for role, (minimum, maximum) in self.role_bounds.items():
            count = counts.get(role, 0)
            if count < minimum:
                issues.append(
                    ValidationIssue(
                        gate="G1",
                        code="template_role_missing",
                        message=(
                            f"Template {self.template_id} requires at least {minimum} "
                            f"node(s) with role {role!r}; found {count}"
                        ),
                    )
                )
            if maximum is not None and count > maximum:
                issues.append(
                    ValidationIssue(
                        gate="G1",
                        code="template_role_cardinality",
                        message=(
                            f"Template {self.template_id} allows at most {maximum} "
                            f"node(s) with role {role!r}; found {count}"
                        ),
                    )
                )
        return issues


class TemplateRegistry:
    """Registry that rejects unknown topology families by default."""

    def __init__(self, templates: Iterable[TemplateSpec] = ()):
        self._templates: dict[str, TemplateSpec] = {}
        for template in templates:
            self.register(template)

    def register(self, template: TemplateSpec) -> None:
        if template.template_id in self._templates:
            raise ValueError(f"Duplicate graph template {template.template_id!r}")
        self._templates[template.template_id] = template

    def get(self, template_id: str) -> Optional[TemplateSpec]:
        return self._templates.get(str(template_id).strip())

    def require(self, template_id: str) -> TemplateSpec:
        template = self.get(template_id)
        if template is None:
            raise KeyError(f"Unsupported HydroGraph template {template_id!r}")
        return template

    def list_ids(self) -> list[str]:
        return sorted(self._templates)


_COMMON_OPTIONAL_ROLES = frozenset(
    {
        "output_adapter",
        "diagnostic",
        "mechanism_participation",
        "input_adapter",
    }
)


@lru_cache(maxsize=1)
def get_default_template_registry() -> TemplateRegistry:
    """Return the frozen v1 whitelist used by the compiler and validator."""

    templates = [
        TemplateSpec(
            template_id="T2c", version="1.0",
            role_bounds={"forcing_input":(1,1),"conceptual_core":(1,1),"routing":(1,1),
                         "flow_partition":(1,1),"flow_merge":(1,1),
                         "data_driven":(0,1),"parameter_head":(0,1)},
            allowed_roles=_COMMON_OPTIONAL_ROLES,
            description="Generated water allocated to direct and routed branches; optional neural control.",
        ),
        TemplateSpec(
            template_id="T0a",
            version="1.0",
            role_bounds={"forcing_input": (1, 1), "data_driven": (1, 1)},
            allowed_roles=_COMMON_OPTIONAL_ROLES | {"prediction_head"},
            description="Pure data-driven discharge prediction.",
        ),
        TemplateSpec(
            template_id="T0b",
            version="1.0",
            role_bounds={"forcing_input": (1, 1), "conceptual_core": (1, 1)},
            allowed_roles=_COMMON_OPTIONAL_ROLES,
            description="Pure conceptual discharge prediction.",
        ),
        TemplateSpec(
            template_id="T1",
            version="1.0",
            role_bounds={
                "forcing_input": (1, 1),
                "data_driven": (1, 1),
                "constraint": (1, None),
            },
            allowed_roles=_COMMON_OPTIONAL_ROLES
            | {"prediction_head", "constraint_aggregator", "auxiliary_head"},
            description="Data-driven prediction with one or more side constraints.",
        ),
        TemplateSpec(
            template_id="T2a",
            version="1.0",
            role_bounds={
                "forcing_input": (1, 1),
                "data_driven": (1, 1),
                "parameter_head": (1, None),
                "conceptual_core": (1, 1),
            },
            allowed_roles=_COMMON_OPTIONAL_ROLES
            | {
                "process_module",
                "routing",
                "flow_partition",
                "snow_process",
                "constraint",
                "constraint_aggregator",
            },
            description="Neural controller produces parameters for a process chain.",
        ),
        TemplateSpec(
            template_id="T2b",
            version="1.0",
            role_bounds={
                "forcing_input": (1, 1),
                "conceptual_core": (1, 1),
                "state_concat": (1, 1),
                "data_driven": (1, 1),
            },
            allowed_roles=_COMMON_OPTIONAL_ROLES
            | {"prediction_head", "snow_process", "constraint", "constraint_aggregator"},
            description="Conceptual state conditions a downstream neural model.",
        ),
        TemplateSpec(
            template_id="T3a",
            version="1.0",
            role_bounds={
                "forcing_input": (1, 1),
                "data_driven": (1, 1),
                "conceptual_core": (1, 1),
                "prediction_concat": (1, 1),
                "prediction_head": (1, 1),
                "prediction_fusion": (1, 1),
            },
            allowed_roles=_COMMON_OPTIONAL_ROLES
            | {"routing", "snow_process", "constraint", "constraint_aggregator"},
            description="Parallel prediction-level fusion.",
        ),
        TemplateSpec(
            template_id="T3b",
            version="1.0",
            role_bounds={
                "forcing_input": (1, 1),
                "data_driven": (1, 1),
                "conceptual_core": (1, 1),
                "state_projection": (1, 1),
                "state_feature_concat": (1, 1),
                "prediction_head": (1, 1),
            },
            allowed_roles=_COMMON_OPTIONAL_ROLES
            | {"snow_process", "constraint", "constraint_aggregator"},
            description="Conceptual-state embedding fused with neural features.",
        ),
        TemplateSpec(
            template_id="T4",
            version="1.0",
            role_bounds={
                "forcing_input": (1, 1),
                "conceptual_core": (1, 1),
                "data_driven": (1, 1),
                "prediction_head": (1, 1),
                "residual_merge": (1, 1),
            },
            allowed_roles=_COMMON_OPTIONAL_ROLES
            | {"routing", "constraint", "constraint_aggregator"},
            description="Conceptual prediction plus registered neural residual.",
        ),
    ]
    return TemplateRegistry(templates)
