"""Deterministic bridge from Evaluator intervention targets to action families.

The Evaluator attribution layer emits abstract hydrologic intervention targets
(for example ``state_coupling``), while the functional-action pipeline only
consumes registered action families (for example ``adjust_routing_lag``).
This module holds the frozen, versioned mapping between the two vocabularies.

It is a functional bridge, not a metric-to-module claim: every family still
contains multiple deterministic implementations, and non-hydrologic targets
such as ``training_budget`` deliberately map to nothing because they are not
mechanism-graph interventions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Collection, Iterable, Mapping, Optional

BRIDGE_REGISTRY_VERSION = "intervention-functional-bridge-v1"

# Frozen v1 mapping.  ``training_budget``, ``data_support_repair``,
# ``regularization`` and ``diagnostic_data_collection`` are intentionally
# absent: they describe non-mechanism interventions and must never become
# mechanism-graph candidates through this bridge.
INTERVENTION_TARGET_TO_FUNCTIONAL_FAMILIES: Mapping[str, tuple[str, ...]] = {
    "state_coupling": ("adjust_routing_lag",),
    "differentiable_process_embedding": ("modify_runoff_partition_storage",),
    "physics_loss_constraint": ("enforce_mass_conservation",),
    "parameter_dynamic": ("dynamically_parameterize_process",),
    "output_correction": ("modify_runoff_partition_storage",),
}


@dataclass(frozen=True)
class InterventionBridgeResult:
    """Provenance-complete result of one deterministic bridge application."""

    functional_targets: tuple[str, ...] = ()
    bridged: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    unmapped_targets: tuple[str, ...] = ()
    unregistered_families: tuple[str, ...] = ()
    bridge_version: str = BRIDGE_REGISTRY_VERSION


def _clamp01(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.5
    if number != number:  # NaN
        return 0.5
    return min(1.0, max(0.0, number))


def bridge_intervention_targets(
    intervention_targets: Iterable[Any],
    *,
    registered_families: Optional[Collection[str]] = None,
) -> InterventionBridgeResult:
    """Map Evaluator intervention targets onto functional action families.

    The mapping is deterministic: the best (highest) priority of the targets
    that produced a family decides its order, ties are broken by family name,
    and repeated families are deduplicated with their maximum priority kept.
    """

    best_priority: dict[str, float] = {}
    bridged: list[Mapping[str, Any]] = []
    unmapped: list[str] = []
    unregistered: set[str] = set()
    for item in intervention_targets or ():
        priority = 0.5
        if isinstance(item, Mapping):
            target = str(item.get("target") or "").strip()
            priority = _clamp01(item.get("priority", 0.5))
        else:
            target = str(item or "").strip()
        if not target:
            continue
        families = INTERVENTION_TARGET_TO_FUNCTIONAL_FAMILIES.get(target)
        if not families:
            unmapped.append(target)
            continue
        for family in families:
            if registered_families is not None and family not in registered_families:
                unregistered.add(family)
                continue
            best_priority[family] = max(best_priority.get(family, 0.0), priority)
            bridged.append(
                {
                    "intervention_target": target,
                    "functional_action_family": family,
                    "priority": priority,
                }
            )
    ordered = sorted(
        best_priority.items(),
        key=lambda pair: (-pair[1], pair[0]),
    )
    return InterventionBridgeResult(
        functional_targets=tuple(family for family, _ in ordered),
        bridged=tuple(bridged),
        unmapped_targets=tuple(sorted(set(unmapped))),
        unregistered_families=tuple(sorted(unregistered)),
    )
