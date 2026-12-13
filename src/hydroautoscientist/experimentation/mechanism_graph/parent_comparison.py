"""Frozen incremental graph lattice for paired multi-basin Parent comparison."""

from __future__ import annotations

from dataclasses import dataclass

from hydroautoscientist.domain.mechanism_graph import HydroGraph
from hydroautoscientist.experimentation.mechanism_graph.formula_constraints import (
    FormulaConstraintGraphAugmenter,
)
from hydroautoscientist.experimentation.mechanism_graph.g6_smoke import (
    G6_PHYSICS_MODULES,
    G6_PHYSICS_WEIGHTS,
    build_g6_graph,
)


PARENT_COMPARISON_VERSION = "mechanism-graph-parent-comparison-v1"
PARENT_ARM_ID = "parent_cudalstm"
CHAIN_SINGLE_CONSTRAINT_ARM_ID = "graph_chain_plus_water_balance"
PARENT_COMPARISON_SEEDS = (88401, 88402)
PARENT_COMPARISON_EPOCHS = 30


@dataclass(frozen=True)
class ParentComparisonArm:
    arm_id: str
    graph_source_arm: str | None
    graph_kind: str
    role: str


PARENT_COMPARISON_ARMS = (
    ParentComparisonArm(
        arm_id=PARENT_ARM_ID,
        graph_source_arm=None,
        graph_kind="nh_builtin_parent",
        role="shared_parent",
    ),
    ParentComparisonArm(
        arm_id="graph_single_water_balance",
        graph_source_arm="g6_01_single_formula_constraint",
        graph_kind="single_formula_constraint",
        role="treatment",
    ),
    ParentComparisonArm(
        arm_id="graph_two_formula_constraints",
        graph_source_arm="g6_02_two_formula_constraints",
        graph_kind="two_formula_constraints",
        role="treatment",
    ),
    ParentComparisonArm(
        arm_id="graph_gr4j_muskingum_chain",
        graph_source_arm="g6_03_explicit_process_chain",
        graph_kind="explicit_process_chain",
        role="treatment",
    ),
    ParentComparisonArm(
        arm_id=CHAIN_SINGLE_CONSTRAINT_ARM_ID,
        graph_source_arm=CHAIN_SINGLE_CONSTRAINT_ARM_ID,
        graph_kind="chain_plus_single_constraint",
        role="treatment",
    ),
    ParentComparisonArm(
        arm_id="graph_chain_plus_two_constraints",
        graph_source_arm="g6_04_chain_plus_constraints",
        graph_kind="chain_plus_two_constraints",
        role="treatment",
    ),
)


PARENT_COMPARISON_CONTRASTS = (
    {
        "contrast_id": "add_water_balance_to_parent",
        "parent_arm": PARENT_ARM_ID,
        "treatment_arm": "graph_single_water_balance",
        "single_change": "add phy.water_balance.constraint",
    },
    {
        "contrast_id": "add_baseflow_to_water_balance",
        "parent_arm": "graph_single_water_balance",
        "treatment_arm": "graph_two_formula_constraints",
        "single_change": "add phy.baseflow_separation.constraint",
    },
    {
        "contrast_id": "add_registered_runoff_routing_chain",
        "parent_arm": PARENT_ARM_ID,
        "treatment_arm": "graph_gr4j_muskingum_chain",
        "single_change": "add registered GR4J-production to Muskingum process package",
    },
    {
        "contrast_id": "add_water_balance_to_chain",
        "parent_arm": "graph_gr4j_muskingum_chain",
        "treatment_arm": CHAIN_SINGLE_CONSTRAINT_ARM_ID,
        "single_change": "add phy.water_balance.constraint",
    },
    {
        "contrast_id": "add_baseflow_to_chain_water_balance",
        "parent_arm": CHAIN_SINGLE_CONSTRAINT_ARM_ID,
        "treatment_arm": "graph_chain_plus_two_constraints",
        "single_change": "add phy.baseflow_separation.constraint",
    },
)


def build_parent_comparison_graph(
    arm: ParentComparisonArm,
    *,
    hidden_size: int = 64,
) -> HydroGraph | None:
    """Build one reviewed arm; the NH built-in Parent has no synthetic graph."""

    if arm.graph_source_arm is None:
        return None
    if arm.graph_source_arm == CHAIN_SINGLE_CONSTRAINT_ARM_ID:
        chain = build_g6_graph(
            "g6_03_explicit_process_chain",
            hidden_size=hidden_size,
        )
        return FormulaConstraintGraphAugmenter().add(
            chain,
            physics_module_ids=G6_PHYSICS_MODULES[:1],
            weights=G6_PHYSICS_WEIGHTS,
            hidden_size=hidden_size,
        )
    return build_g6_graph(arm.graph_source_arm, hidden_size=hidden_size)
