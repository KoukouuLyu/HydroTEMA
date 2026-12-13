"""
Structured blueprint for LLM-generated neuralhydrology-compatible models.
"""

from __future__ import annotations

import ast
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from hydroautoscientist.domain.architecture_semantics import (
    HYBRID_COUPLING_STRATEGIES,
    INTERNAL_COUPLING_STRATEGIES,
    canonical_component_token,
    component_identity,
    normalize_token,
    validate_coupling_constraints,
)


@dataclass
class ModelBlueprint:
    """Structured blueprint that guides custom model generation."""

    architecture_type: str
    conceptual_model_type: Optional[str]
    data_driven_model_type: Optional[str]
    physics_module_type: Optional[str] = None
    coupling: Dict[str, Any] = field(default_factory=dict)
    conceptual_branch: Dict[str, Any] = field(default_factory=dict)
    physics_branch: Dict[str, Any] = field(default_factory=dict)
    data_driven_branch: Dict[str, Any] = field(default_factory=dict)
    coupling_block: Dict[str, Any] = field(default_factory=dict)
    module_plan: Dict[str, Any] = field(default_factory=dict)
    selected_modules: Dict[str, Any] = field(default_factory=dict)
    data_requirements: Dict[str, Any] = field(default_factory=dict)
    input_mapping: Dict[str, Any] = field(default_factory=dict)
    output_contract: Dict[str, Any] = field(default_factory=dict)
    training_constraints: Dict[str, Any] = field(default_factory=dict)
    requires_custom_model: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @staticmethod
    def normalize_component_name(value: Any) -> Optional[str]:
        """Normalize component identifiers, including stringified lists/dicts from unstable LLM output."""
        text = str(value).strip() if isinstance(value, str) else ""
        if text and text[0] in "[{(" and text[-1] in "]})":
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                parsed = None
            if parsed is None:
                try:
                    parsed = json.loads(text.replace("'", '"'))
                except json.JSONDecodeError:
                    parsed = None
            if parsed is not None and parsed != value:
                return ModelBlueprint.normalize_component_name(parsed)

        if isinstance(value, dict):
            for key in ("model_type", "module_type", "type", "name", "id", "model_id"):
                raw = value.get(key)
                normalized = normalize_token(raw)
                if normalized:
                    return normalized

        normalized = component_identity(value, "model_type", "module_type", "type", "name", "id", "model_id", "module_id")
        return normalized or None

    def normalized_conceptual_model_type(self) -> Optional[str]:
        """Return a normalized conceptual model type, treating placeholders as absent."""
        return self.normalize_component_name(self.conceptual_model_type)

    def normalized_physics_module_type(self) -> Optional[str]:
        """Return normalized physics module type, treating placeholders as absent."""
        return self.normalize_component_name(self.physics_module_type)

    def normalized_data_driven_model_type(self) -> Optional[str]:
        """Return normalized data-driven model type, treating placeholders as absent."""
        return self.normalize_component_name(self.data_driven_model_type)

    def normalized_coupling_strategy(self) -> str:
        """Return the normalized coupling strategy name."""
        strategy = canonical_component_token((self.coupling or {}).get("strategy"))
        return strategy

    def validate_semantics(self) -> List[str]:
        """Validate whether the blueprint is semantically compatible with current framework assumptions."""
        issues: List[str] = []
        architecture_type = str(self.architecture_type or "").strip().lower()
        strategy = self.normalized_coupling_strategy()
        conceptual_type = self.normalized_conceptual_model_type()
        physics_type = self.normalized_physics_module_type()
        data_driven_type = self.normalized_data_driven_model_type()
        coupling_level = canonical_component_token((self.coupling or {}).get("level"))
        coupling_object = canonical_component_token((self.coupling or {}).get("object"))
        hybrid_couplings = set(HYBRID_COUPLING_STRATEGIES)
        internal_couplings = set(INTERNAL_COUPLING_STRATEGIES)

        if architecture_type == "physics_guided" and strategy in hybrid_couplings:
            issues.append(f"{strategy} is an external hybrid coupling and is not valid for physics_guided architectures")

        if architecture_type == "hybrid" and strategy in internal_couplings:
            issues.append(f"{strategy} is an internal physics-guided coupling and is not valid for hybrid architectures")

        if architecture_type == "physics_guided":
            if strategy == "physics_constraint_loss" and not physics_type:
                issues.append("physics_constraint_loss requires an explicit physics module")
            if (
                strategy == "physics_constraint_loss"
                and (
                    str((self.coupling or {}).get("constraint_type") or "").strip().lower() == "pde_residual"
                    or str((self.coupling or {}).get("object") or "").strip().lower() == "pde_residual"
                )
                and physics_type == "pde_residual"
            ):
                issues.append("pde_residual is a constraint type, not a concrete physics module; use a concrete residual module such as water_balance_residual")
            if strategy == "physics_constraint_loss" and conceptual_type:
                issues.append("physics_constraint_loss is defined over data-driven and physics branches; do not define a conceptual module")
            if not strategy:
                issues.append("physics_guided architecture requires an explicit internal coupling strategy")
            elif strategy not in internal_couplings and strategy not in hybrid_couplings:
                issues.append(f"{strategy} is not a valid physics-guided coupling strategy")

        if architecture_type == "hybrid":
            if not conceptual_type:
                issues.append("hybrid architecture requires an explicit conceptual model")
            if not strategy:
                issues.append("hybrid architecture requires an explicit external coupling strategy")
            elif strategy not in hybrid_couplings and strategy not in internal_couplings:
                issues.append(f"{strategy} is not a valid hybrid coupling strategy")
        if architecture_type == "pure_conceptual":
            if not conceptual_type:
                issues.append("pure_conceptual architecture requires an explicit conceptual model")
            if data_driven_type:
                issues.append("pure_conceptual architecture must not define a data-driven model")
            if physics_type:
                issues.append("pure_conceptual architecture must not define a physics module")
            if strategy:
                issues.append("pure_conceptual architecture must not define a coupling strategy")

        if architecture_type in {"hybrid", "physics_guided"} and not data_driven_type:
            issues.append("custom hybrid/physics-guided generation requires an explicit data-driven model")

        issues.extend(
            validate_coupling_constraints(
                architecture_type=architecture_type,
                strategy=strategy,
                data_driven_type=data_driven_type,
                conceptual_type=conceptual_type,
                physics_type=physics_type,
                level=coupling_level,
                obj=coupling_object,
            )
        )

        return list(dict.fromkeys(issues))
