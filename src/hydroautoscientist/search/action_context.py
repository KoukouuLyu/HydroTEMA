"""Deterministic construction of action context from frozen workflow facts."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

from hydroautoscientist.search.contracts import (
    ActionContext,
    BasinActionContext,
    DataActionContext,
    DefectContext,
    ParentActionContext,
)


class ActionContextBuilder:
    """Assemble context only; it does not retrieve evidence or select actions."""

    def build(
        self,
        *,
        hydrologic_vector: Iterable[float],
        static_basin_attributes: Optional[Mapping[str, Any]],
        representation_schema: Optional[str],
        defect_context: DefectContext | Mapping[str, Any],
        parent_architecture_signature: str,
        parent_graph_hash: Optional[str],
        mechanism_stack: Optional[Mapping[str, Any]],
        training_sufficiency: str,
        dynamic_inputs: Iterable[str],
        static_attributes: Iterable[str],
        target_variables: Iterable[str],
        split_signature: Optional[str] = None,
    ) -> ActionContext:
        signature = str(parent_architecture_signature or "").strip()
        if not signature:
            raise ValueError("parent_architecture_signature must be frozen and non-empty")
        defect = (
            defect_context
            if isinstance(defect_context, DefectContext)
            else DefectContext.model_validate(defect_context)
        )
        return ActionContext(
            basin_context=BasinActionContext(
                hydrologic_vector=[float(item) for item in hydrologic_vector],
                static_attributes=dict(static_basin_attributes or {}),
                representation_schema=representation_schema,
            ),
            defect_context=defect,
            parent_context=ParentActionContext(
                architecture_signature=signature,
                canonical_graph_hash=parent_graph_hash,
                mechanism_stack=dict(mechanism_stack or {}),
                training_sufficiency=str(training_sufficiency or "unknown"),
            ),
            data_context=DataActionContext(
                dynamic_inputs=sorted({str(item) for item in dynamic_inputs if str(item)}),
                static_attributes=sorted(
                    {str(item) for item in static_attributes if str(item)}
                ),
                target_variables=sorted(
                    {str(item) for item in target_variables if str(item)}
                ),
                split_signature=split_signature,
            ),
        )
