"""Frozen representative panel and contracts for the HydroGraph G6 smoke."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from hydroautoscientist.domain.mechanism_graph import HydroGraph
from hydroautoscientist.experimentation.mechanism_graph.canonical import (
    canonicalize_graph,
)
from hydroautoscientist.experimentation.mechanism_graph.formula_constraints import (
    FormulaConstraintGraphAugmenter,
)
from hydroautoscientist.experimentation.mechanism_graph.multi_constraints import (
    MultiConstraintGraphBuilder,
)
from hydroautoscientist.experimentation.mechanism_graph.process_chains import (
    ProcessChainGraphBuilder,
)
from hydroautoscientist.experimentation.mechanism_graph.training_policy import (
    apply_graph_checkpoint_policy,
)


G6_PANEL_VERSION = "g6-representative-panel-v1"
G6_PROFILE_NAME = "g6_graph_smoke_v1"
G6_BASIN_ID = "camels_02077200"
G6_SEED = 84299
G6_EPOCHS_PER_RUN = 1
G6_GPU_HOUR_HARD_CAP = 0.25
G6_CHAIN_ID = "chain.gr4j_production_muskingum.v1"
G6_PHYSICS_MODULES = (
    "phy.water_balance.constraint",
    "phy.baseflow_separation.constraint",
)
G6_PHYSICS_WEIGHTS = {
    "phy.water_balance.constraint": 0.1,
    "phy.baseflow_separation.constraint": 0.05,
}


def g6_training_contract() -> dict[str, Any]:
    """Return the exact NH contract covered by the completed G6 smoke."""

    return {
        "dataset": "caravan",
        "time_scale": "daily",
        "head": "regression",
        "hidden_size": 64,
        "dynamic_inputs": [
            "total_precipitation_sum",
            "surface_net_solar_radiation_mean",
            "temperature_2m_max",
            "temperature_2m_min",
            "dewpoint_temperature_2m_mean",
        ],
        "static_attributes": [],
        "target_variables": ["streamflow"],
        "seq_length": 180,
        "predict_last_n": 1,
    }


@dataclass(frozen=True)
class G6ArmSpec:
    arm_id: str
    order: int
    graph_kind: str
    config_source_arm: str
    purpose: str


G6_ARMS = (
    G6ArmSpec(
        arm_id="g6_01_single_formula_constraint",
        order=1,
        graph_kind="single_formula_constraint",
        config_source_arm="water_balance_constraint_cudalstm",
        purpose="minimal graph-native NH registration and one-constraint baseline",
    ),
    G6ArmSpec(
        arm_id="g6_02_two_formula_constraints",
        order=2,
        graph_kind="two_formula_constraints",
        config_source_arm="water_balance_constraint_cudalstm",
        purpose="two independent formula penalties on one CudaLSTM prediction path",
    ),
    G6ArmSpec(
        arm_id="g6_03_explicit_process_chain",
        order=3,
        graph_kind="explicit_process_chain",
        config_source_arm="gr4j_muskingum_parallel_cudalstm",
        purpose="explicit GR4J production to Muskingum routing chain",
    ),
    G6ArmSpec(
        arm_id="g6_04_chain_plus_constraints",
        order=4,
        graph_kind="chain_plus_constraints",
        config_source_arm="gr4j_muskingum_parallel_cudalstm",
        purpose="highest-risk reviewed composition: process chain plus two formula penalties",
    ),
)


def get_g6_arm(arm_id: str) -> G6ArmSpec:
    matches = [item for item in G6_ARMS if item.arm_id == str(arm_id).strip()]
    if len(matches) != 1:
        raise ValueError(f"Unknown G6 arm {arm_id!r}")
    return matches[0]


def build_g6_graph(arm_id: str, *, hidden_size: int = 64) -> HydroGraph:
    """Build one reviewed graph without consulting an LLM or runtime evidence."""

    spec = get_g6_arm(arm_id)
    if spec.graph_kind in {"single_formula_constraint", "two_formula_constraints"}:
        physics_module_ids = (
            G6_PHYSICS_MODULES[:1]
            if spec.graph_kind == "single_formula_constraint"
            else G6_PHYSICS_MODULES
        )
        return MultiConstraintGraphBuilder().build(
            architecture={
                "architecture_type": "physics_guided",
                "data_driven_model": {
                    "model_type": "LSTM",
                    "hidden_size": hidden_size,
                },
                "coupling": {"strategy": "physics_constraint_loss"},
            },
            data_driven_module_id="dd.cudalstm.reference",
            physics_module_ids=physics_module_ids,
            weights=G6_PHYSICS_WEIGHTS,
        )

    chain = ProcessChainGraphBuilder().build_parallel_fusion(
        chain_id=G6_CHAIN_ID,
        data_driven_module_id="dd.cudalstm.reference",
        hidden_size=hidden_size,
    )
    if spec.graph_kind == "explicit_process_chain":
        return chain
    if spec.graph_kind == "chain_plus_constraints":
        return FormulaConstraintGraphAugmenter().add(
            chain,
            physics_module_ids=G6_PHYSICS_MODULES,
            weights=G6_PHYSICS_WEIGHTS,
            hidden_size=hidden_size,
        )
    raise AssertionError(f"Unhandled G6 graph kind {spec.graph_kind!r}")


def g6_regularization(graph: HydroGraph) -> list[dict[str, Any]]:
    """Translate graph loss terms to the NH per-output regularization syntax."""

    return [
        {
            "name": "physics_term",
            "output_key": term.output_key,
            "weight": float(term.weight),
        }
        for term in graph.loss_terms
    ]


def patch_g6_training_config(
    base_config: Mapping[str, Any],
    *,
    graph: HydroGraph,
    model_name: str,
    forbidden_test_basin_file: Path,
) -> dict[str, Any]:
    """Create a one-epoch, fresh-checkpoint, validation-only smoke config.

    NH keeps test-period fields in its config schema.  Replacing the test basin
    file with a deliberately nonexistent sentinel makes accidental test
    evaluation fail closed while leaving training and validation untouched.
    """

    graph_hash = canonicalize_graph(graph).canonical_graph_hash
    result = apply_graph_checkpoint_policy(
        base_config,
        parent_graph_hash=None,
        child_graph_hash=graph_hash,
    )
    result.update(
        {
            "model": str(model_name),
            "epochs": G6_EPOCHS_PER_RUN,
            "seed": G6_SEED,
            "save_weights_every": 1,
            "validate_every": 1,
            "test_basin_file": str(Path(forbidden_test_basin_file)),
        }
    )
    regularization = g6_regularization(graph)
    if regularization:
        result["regularization"] = regularization
    else:
        result.pop("regularization", None)

    forbidden_reuse = {
        "checkpoint_path": result.get("checkpoint_path"),
        "is_continue_training": result.get("is_continue_training"),
        "base_run_dir": result.get("base_run_dir"),
    }
    if forbidden_reuse != {
        "checkpoint_path": None,
        "is_continue_training": False,
        "base_run_dir": None,
    }:
        raise ValueError(f"G6 requires fresh architecture training: {forbidden_reuse}")
    if int(result.get("epochs") or 0) != 1:
        raise ValueError("G6 is frozen to exactly one epoch per arm")
    # These keys belong to HAS provenance, not NH's strict Config schema.
    # The graph hash is carried separately by the environment-bound plan and
    # the task summary; only the supported checkpoint_path key enters NH.
    for internal_key in (
        "canonical_graph_hash",
        "is_continue_training",
        "base_run_dir",
        "training_mode",
        "checkpoint_policy_reason",
    ):
        result.pop(internal_key, None)
    return result


def render_g6_model_wrapper(*, class_name: str) -> str:
    """Render a tiny reviewed adapter; the graph itself remains JSON data."""

    if not class_name.isidentifier():
        raise ValueError(f"Invalid Python class name {class_name!r}")
    return f'''from __future__ import annotations

import os
from pathlib import Path

from hydroautoscientist.domain.mechanism_graph import ExecutablePlan
from hydroautoscientist.experimentation.mechanism_graph.executor import CompositeHydroModel


class {class_name}(CompositeHydroModel):
    """Deterministic NH adapter for one authorization-bound G6 plan."""

    def __init__(self, cfg):
        plan_path = os.environ.get("HAS_G6_EXECUTABLE_PLAN")
        expected_hash = os.environ.get("HAS_G6_EXPECTED_GRAPH_HASH")
        if not plan_path or not expected_hash:
            raise RuntimeError("G6 graph plan and expected hash must be supplied by the launcher")
        path = Path(plan_path).resolve()
        plan = ExecutablePlan.model_validate_json(path.read_text(encoding="utf-8"))
        if plan.canonical_graph_hash != expected_hash:
            raise RuntimeError("G6 executable plan hash does not match the authorized graph")
        super().__init__(cfg=cfg, plan=plan)
'''


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
