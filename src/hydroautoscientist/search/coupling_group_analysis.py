"""Outcome-blind mechanism-group ranking and coupling sensitivity summaries.

The R0 ranking experiment treated every graph as an independent candidate.
This module is the small R2-Coupling extension: graphs that implement the same
mechanism with different legal couplings occupy one ranking slot, while their
validation outcomes remain separate for a within-mechanism sensitivity check.
It does not train models or select a coupling from Child outcomes.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any

from hydroautoscientist.search.offline_abcd_ranking import (
    NO_OP_ID,
    STATUS_RANKINGS_FROZEN,
    canonical_sha256,
)


GROUP_RANKING_STATUS = "mechanism_group_rankings_frozen_before_outcomes"
GROUP_RANKING_SCHEMA_VERSION = "has_mechanism_group_ranking.v1"
GROUP_ANALYSIS_SCHEMA_VERSION = "has_mechanism_coupling_analysis.v1"


class CouplingDesignError(ValueError):
    """The declared mechanism/coupling design is incomplete or inconsistent."""


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise CouplingDesignError(f"{label} must be finite")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise CouplingDesignError(f"{label} must be finite") from exc
    if not math.isfinite(number):
        raise CouplingDesignError(f"{label} must be finite")
    return number


def _without_hash(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: item
        for key, item in value.items()
        if key not in {"canonical_sha256", "manifest_sha256"}
    }


def validate_coupling_design(
    candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in candidates:
        if not isinstance(raw, Mapping):
            raise CouplingDesignError("candidate design rows must be mappings")
        row = dict(raw)
        candidate_id = str(row.get("candidate_graph_id") or "")
        kind = str(row.get("candidate_kind") or "")
        parent_hash = str(row.get("parent_graph_hash") or "")
        group_id = str(row.get("mechanism_group_id") or "")
        if not candidate_id or not parent_hash or not group_id:
            raise CouplingDesignError("candidate, Parent, and mechanism-group IDs are required")
        if candidate_id == NO_OP_ID:
            if (
                kind != "no_op"
                or group_id != NO_OP_ID
                or str(row.get("canonical_graph_hash") or "") != parent_hash
                or row.get("coupling_strategy") is not None
            ):
                raise CouplingDesignError("retain_parent must be a coupling-free no-op group")
        else:
            required = (
                "canonical_graph_hash",
                "action_family",
                "implementation_id",
                "mechanism_stratum",
                "coupling_strategy",
                "implementation_module_ids",
            )
            if kind != "child" or any(not row.get(key) for key in required):
                raise CouplingDesignError(
                    f"Child {candidate_id} is missing mechanism/coupling identity"
                )
            stratum = str(row["mechanism_stratum"])
            coupling = str(row["coupling_strategy"])
            if stratum == "physics_constraint" and coupling != "physics_constraint_loss":
                raise CouplingDesignError("physics constraints require physics_constraint_loss")
            if stratum == "conceptual" and coupling == "physics_constraint_loss":
                raise CouplingDesignError("conceptual mechanisms cannot use constraint-loss coupling")
            if stratum not in {"physics_constraint", "conceptual"}:
                raise CouplingDesignError(f"unknown mechanism stratum {stratum!r}")
        rows.append(row)

    ids = [str(row["candidate_graph_id"]) for row in rows]
    if not rows or len(ids) != len(set(ids)) or ids.count(NO_OP_ID) != 1:
        raise CouplingDesignError("candidate IDs must be unique with one retain_parent")
    parents = {str(row["parent_graph_hash"]) for row in rows}
    if len(parents) != 1:
        raise CouplingDesignError("one design must use one Parent graph")
    child_hashes = [
        str(row["canonical_graph_hash"])
        for row in rows
        if row["candidate_graph_id"] != NO_OP_ID
    ]
    if len(child_hashes) != len(set(child_hashes)):
        raise CouplingDesignError("Child graph hashes must be unique")

    group_identity: dict[str, tuple[Any, ...]] = {}
    group_couplings: set[tuple[str, str]] = set()
    for row in rows:
        if row["candidate_graph_id"] == NO_OP_ID:
            continue
        group_id = str(row["mechanism_group_id"])
        identity = (
            str(row["action_family"]),
            str(row["implementation_id"]),
            tuple(str(value) for value in row["implementation_module_ids"]),
            str(row["mechanism_stratum"]),
        )
        if group_id in group_identity and group_identity[group_id] != identity:
            raise CouplingDesignError(
                f"mechanism group {group_id!r} mixes different implementations"
            )
        group_identity[group_id] = identity
        pair = (group_id, str(row["coupling_strategy"]))
        if pair in group_couplings:
            raise CouplingDesignError(
                f"mechanism group {group_id!r} repeats coupling {pair[1]!r}"
            )
        group_couplings.add(pair)
    return sorted(rows, key=lambda row: str(row["candidate_graph_id"]))


def _verify_candidate_ranking_manifest(manifest: Mapping[str, Any]) -> None:
    if (
        manifest.get("status") != STATUS_RANKINGS_FROZEN
        or manifest.get("outcome_blind") is not True
        or manifest.get("child_outcomes_included") is not False
        or manifest.get("test_access") is not False
    ):
        raise CouplingDesignError("source rankings must be frozen before Child outcomes")
    expected = canonical_sha256(_without_hash(manifest))
    if (
        manifest.get("canonical_sha256") != expected
        or manifest.get("manifest_sha256") != expected
    ):
        raise CouplingDesignError("source ranking manifest hash mismatch")


def freeze_mechanism_group_rankings(
    candidate_ranking_manifest: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    common_coupling_strategy: str = "parallel_fusion",
) -> dict[str, Any]:
    """Collapse candidate rankings into one equal-weight slot per mechanism.

    The equal-weight mean is declared in advance and never chooses the
    highest-scoring coupling.  This prevents a mechanism with more legal
    couplings from occupying several Top-k positions.
    """

    _verify_candidate_ranking_manifest(candidate_ranking_manifest)
    design = validate_coupling_design(candidates)
    design_by_id = {str(row["candidate_graph_id"]): row for row in design}
    source_pool = candidate_ranking_manifest.get("candidate_pool")
    source_ids = {
        str(row.get("candidate_graph_id") or "")
        for row in source_pool
        if isinstance(row, Mapping)
    } if isinstance(source_pool, Sequence) else set()
    if source_ids != set(design_by_id):
        raise CouplingDesignError("candidate ranking and coupling design coverage differ")

    tie_epsilon = _finite(
        candidate_ranking_manifest.get("score_tie_epsilon", 0.0),
        "score_tie_epsilon",
    )
    if tie_epsilon < 0:
        raise CouplingDesignError("score_tie_epsilon must be non-negative")
    records: list[dict[str, Any]] = []
    for source in candidate_ranking_manifest.get("records") or []:
        ranking = source.get("ranking") if isinstance(source, Mapping) else None
        if not isinstance(ranking, Sequence):
            raise CouplingDesignError("source ranking record is incomplete")
        scores = {
            str(row.get("candidate_graph_id") or ""): _finite(
                row.get("score"), "candidate score"
            )
            for row in ranking
            if isinstance(row, Mapping)
        }
        if set(scores) != set(design_by_id):
            raise CouplingDesignError("source ranking record has incomplete candidates")
        grouped: dict[str, list[str]] = {}
        for candidate_id, row in design_by_id.items():
            grouped.setdefault(str(row["mechanism_group_id"]), []).append(candidate_id)
        group_rows = []
        for group_id, member_ids in grouped.items():
            member_ids = sorted(member_ids)
            member_scores = [scores[candidate_id] for candidate_id in member_ids]
            couplings = sorted(
                str(design_by_id[candidate_id]["coupling_strategy"])
                for candidate_id in member_ids
                if design_by_id[candidate_id].get("coupling_strategy") is not None
            )
            group_rows.append(
                {
                    "mechanism_group_id": group_id,
                    "score": statistics.fmean(member_scores),
                    "member_candidate_ids": member_ids,
                    "coupling_strategies": couplings,
                    "within_group_score_range": max(member_scores) - min(member_scores),
                }
            )
        ordered = sorted(
            group_rows,
            key=lambda row: (-float(row["score"]), str(row["mechanism_group_id"])),
        )
        tie_group, anchor = 0, None
        for rank, row in enumerate(ordered, 1):
            if anchor is None or abs(float(row["score"]) - anchor) > tie_epsilon:
                tie_group, anchor = tie_group + 1, float(row["score"])
            row.update({"rank": rank, "tie_group": tie_group})
        records.append(
            {
                "context_id": source.get("context_id"),
                "basin_id": source.get("basin_id"),
                "seed": source.get("seed"),
                "arm": source.get("arm"),
                "ranking": ordered,
            }
        )

    payload: dict[str, Any] = {
        "schema_version": GROUP_RANKING_SCHEMA_VERSION,
        "status": GROUP_RANKING_STATUS,
        "outcome_blind": True,
        "child_outcomes_included": False,
        "test_access": False,
        "group_score_rule": "equal_weight_mean_of_all_legal_coupling_scores",
        "best_coupling_selection_used": False,
        "common_coupling_strategy": common_coupling_strategy,
        "source_candidate_ranking_sha256": candidate_ranking_manifest[
            "canonical_sha256"
        ],
        "candidate_design": design,
        "candidate_design_sha256": canonical_sha256(design),
        "contexts": list(candidate_ranking_manifest.get("contexts") or []),
        "records": records,
    }
    digest = canonical_sha256(payload)
    payload.update({"canonical_sha256": digest, "manifest_sha256": digest})
    return payload


def _verify_group_manifest(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    if (
        manifest.get("status") != GROUP_RANKING_STATUS
        or manifest.get("outcome_blind") is not True
        or manifest.get("child_outcomes_included") is not False
        or manifest.get("test_access") is not False
        or manifest.get("group_score_rule")
        != "equal_weight_mean_of_all_legal_coupling_scores"
        or manifest.get("best_coupling_selection_used") is not False
    ):
        raise CouplingDesignError("mechanism-group rankings are not safely frozen")
    expected = canonical_sha256(_without_hash(manifest))
    if (
        manifest.get("canonical_sha256") != expected
        or manifest.get("manifest_sha256") != expected
    ):
        raise CouplingDesignError("mechanism-group ranking hash mismatch")
    design = validate_coupling_design(manifest.get("candidate_design") or [])
    if manifest.get("candidate_design_sha256") != canonical_sha256(design):
        raise CouplingDesignError("candidate design hash mismatch")
    return design


def _outcome_wrapper(value: Mapping[str, Any]) -> Mapping[str, Any]:
    if (
        not isinstance(value, Mapping)
        or value.get("status") != "completed"
        or value.get("period") not in {"validation_only", "child_evaluation_validation"}
        or value.get("test_access") is not False
        or not isinstance(value.get("outcomes"), Mapping)
    ):
        raise CouplingDesignError("Child outcomes require a completed validation-only wrapper")
    return value["outcomes"]


def _delta(value: Any, label: str, expected_hash: str) -> float:
    if isinstance(value, Mapping):
        if "delta_nse" not in value:
            raise CouplingDesignError(f"{label} is missing delta_nse")
        if (
            value.get("candidate_graph_hash") is not None
            and str(value["candidate_graph_hash"]) != expected_hash
        ):
            raise CouplingDesignError(f"{label} has the wrong graph hash")
        value = value["delta_nse"]
    return _finite(value, label)


def summarize_mechanism_coupling_outcomes(
    mechanism_group_manifest: Mapping[str, Any],
    child_results: Mapping[str, Any],
    *,
    outcome_epsilon: float = 0.0,
) -> dict[str, Any]:
    """Summarize mechanism effects first and coupling sensitivity second.

    Seeds are averaged inside each basin.  Cross-basin summaries then give
    every basin equal weight.  The best coupling is reported only as a
    secondary upper bound and never becomes the primary mechanism effect.
    """

    design = _verify_group_manifest(mechanism_group_manifest)
    epsilon = _finite(outcome_epsilon, "outcome_epsilon")
    if epsilon < 0:
        raise CouplingDesignError("outcome_epsilon must be non-negative")
    outcomes = _outcome_wrapper(child_results)
    contexts = mechanism_group_manifest.get("contexts") or []
    context_by_id = {
        str(row.get("context_id") or ""): row
        for row in contexts
        if isinstance(row, Mapping)
    }
    if not context_by_id or set(map(str, outcomes)) != set(context_by_id):
        raise CouplingDesignError("Child context coverage differs from frozen rankings")

    design_by_id = {str(row["candidate_graph_id"]): row for row in design}
    real_ids = set(design_by_id) - {NO_OP_ID}
    parsed: dict[str, dict[str, float]] = {}
    for context_id, raw in outcomes.items():
        if not isinstance(raw, Mapping):
            raise CouplingDesignError(f"outcomes for {context_id} must be a mapping")
        values = {str(key): item for key, item in raw.items()}
        if set(values) != real_ids and set(values) != set(design_by_id):
            raise CouplingDesignError(f"Child candidate coverage differs for {context_id}")
        parsed[str(context_id)] = {
            candidate_id: _delta(
                values[candidate_id],
                f"{context_id}/{candidate_id}",
                str(design_by_id[candidate_id]["canonical_graph_hash"]),
            )
            for candidate_id in real_ids
        }
        if NO_OP_ID in values:
            no_op = _delta(
                values[NO_OP_ID],
                f"{context_id}/{NO_OP_ID}",
                str(design_by_id[NO_OP_ID]["canonical_graph_hash"]),
            )
            if abs(no_op) > epsilon:
                raise CouplingDesignError("retain_parent outcome must be zero")
        parsed[str(context_id)][NO_OP_ID] = 0.0

    groups: dict[str, list[str]] = {}
    for candidate_id, row in design_by_id.items():
        groups.setdefault(str(row["mechanism_group_id"]), []).append(candidate_id)
    context_summaries: list[dict[str, Any]] = []
    for context_id, values in sorted(parsed.items()):
        context = context_by_id[context_id]
        for group_id, member_ids in sorted(groups.items()):
            deltas = [values[candidate_id] for candidate_id in sorted(member_ids)]
            coupling_count = 0 if group_id == NO_OP_ID else len(deltas)
            context_summaries.append(
                {
                    "context_id": context_id,
                    "basin_id": str(context.get("basin_id") or ""),
                    "seed": context.get("seed"),
                    "mechanism_group_id": group_id,
                    "coupling_count": coupling_count,
                    "equal_weight_mean_delta_nse": statistics.fmean(deltas),
                    "median_delta_nse": statistics.median(deltas),
                    "worst_delta_nse": min(deltas),
                    "best_delta_nse_secondary": max(deltas),
                    "coupling_variance": statistics.pvariance(deltas),
                    "coupling_range": max(deltas) - min(deltas),
                    "negative_transfer_rate": statistics.fmean(
                        float(value < -epsilon) for value in deltas
                    ),
                    "robust_positive_across_couplings": min(deltas) > epsilon,
                }
            )

    basin_values: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in context_summaries:
        basin_values.setdefault(
            (str(row["mechanism_group_id"]), str(row["basin_id"])), []
        ).append(row)
    basin_summaries = []
    for (group_id, basin_id), rows in sorted(basin_values.items()):
        basin_summaries.append(
            {
                "mechanism_group_id": group_id,
                "basin_id": basin_id,
                "seed_count": len(rows),
                "mean_delta_nse": statistics.fmean(
                    float(row["equal_weight_mean_delta_nse"]) for row in rows
                ),
                "mean_worst_delta_nse": statistics.fmean(
                    float(row["worst_delta_nse"]) for row in rows
                ),
                "mean_coupling_variance": statistics.fmean(
                    float(row["coupling_variance"]) for row in rows
                ),
                "mean_negative_transfer_rate": statistics.fmean(
                    float(row["negative_transfer_rate"]) for row in rows
                ),
            }
        )
    overall_groups: dict[str, Any] = {}
    for group_id in sorted(groups):
        rows = [
            row for row in basin_summaries if row["mechanism_group_id"] == group_id
        ]
        overall_groups[group_id] = {
            "basin_count": len(rows),
            "basin_equal_weight_mean_delta_nse": statistics.fmean(
                float(row["mean_delta_nse"]) for row in rows
            ),
            "basin_equal_weight_worst_delta_nse": min(
                float(row["mean_worst_delta_nse"]) for row in rows
            ),
            "mean_coupling_variance": statistics.fmean(
                float(row["mean_coupling_variance"]) for row in rows
            ),
            "mean_negative_transfer_rate": statistics.fmean(
                float(row["mean_negative_transfer_rate"]) for row in rows
            ),
            "coupling_sensitivity_identifiable": len(groups[group_id]) > 1,
        }

    group_effects_by_context: dict[str, dict[str, float]] = {}
    for row in context_summaries:
        group_effects_by_context.setdefault(str(row["context_id"]), {})[
            str(row["mechanism_group_id"])
        ] = float(row["equal_weight_mean_delta_nse"])
    ranking_records: list[dict[str, Any]] = []
    for record in mechanism_group_manifest.get("records") or []:
        context_id = str(record.get("context_id") or "")
        ranking = record.get("ranking")
        effects = group_effects_by_context.get(context_id)
        if not effects or not isinstance(ranking, Sequence):
            raise CouplingDesignError("mechanism-group ranking record is incomplete")
        ranked_groups = [
            str(row.get("mechanism_group_id") or "")
            for row in ranking
            if isinstance(row, Mapping)
        ]
        if len(ranked_groups) != len(groups) or set(ranked_groups) != set(groups):
            raise CouplingDesignError("mechanism-group ranking coverage is incomplete")
        best = max(effects.values())
        best_groups = sorted(
            group_id
            for group_id, value in effects.items()
            if value >= best - epsilon
        )
        top1_group = ranked_groups[0]
        top1 = effects[top1_group]
        ranking_records.append(
            {
                "context_id": context_id,
                "basin_id": str(context_by_id[context_id].get("basin_id") or ""),
                "seed": context_by_id[context_id].get("seed"),
                "arm": record.get("arm"),
                "top1_mechanism_group_id": top1_group,
                "top1_group_mean_delta_nse": top1,
                "best_group_mean_delta_nse": best,
                "best_mechanism_group_ids": best_groups,
                "top1_mechanism_group_regret": best - top1,
                "top1_positive": top1 > epsilon,
                "top1_negative_transfer": top1 < -epsilon,
                "hit_at_3": bool(set(ranked_groups[:3]).intersection(best_groups)),
                "retain_parent_reference": best <= epsilon,
                "retain_parent_correct": best <= epsilon
                and top1_group == NO_OP_ID,
            }
        )
    arm_summaries: dict[str, Any] = {}
    for arm in sorted({str(row["arm"]) for row in ranking_records}):
        arm_rows = [row for row in ranking_records if str(row["arm"]) == arm]
        basin_rows: dict[str, list[dict[str, Any]]] = {}
        for row in arm_rows:
            basin_rows.setdefault(str(row["basin_id"]), []).append(row)
        basin_aggregates = {}
        for basin_id, rows in sorted(basin_rows.items()):
            basin_aggregates[basin_id] = {
                "seed_count": len(rows),
                "mean_top1_mechanism_group_regret": statistics.fmean(
                    float(row["top1_mechanism_group_regret"]) for row in rows
                ),
                "top1_positive_rate": statistics.fmean(
                    float(row["top1_positive"]) for row in rows
                ),
                "top1_negative_transfer_rate": statistics.fmean(
                    float(row["top1_negative_transfer"]) for row in rows
                ),
                "hit_at_3_rate": statistics.fmean(
                    float(row["hit_at_3"]) for row in rows
                ),
                "retain_parent_correct_rate": statistics.fmean(
                    float(row["retain_parent_correct"]) for row in rows
                ),
            }
        basins = list(basin_aggregates.values())
        arm_summaries[arm] = {
            "context_count": len(arm_rows),
            "basin_count": len(basins),
            "basin_aggregates": basin_aggregates,
            "overall": {
                key: statistics.fmean(float(row[key]) for row in basins)
                for key in (
                    "mean_top1_mechanism_group_regret",
                    "top1_positive_rate",
                    "top1_negative_transfer_rate",
                    "hit_at_3_rate",
                    "retain_parent_correct_rate",
                )
            },
        }

    coupling_cells: list[dict[str, Any]] = []
    for candidate_id in sorted(real_ids):
        candidate = design_by_id[candidate_id]
        basin_means = []
        for basin_id in sorted({str(row.get("basin_id") or "") for row in contexts}):
            context_ids = [
                context_id
                for context_id, context in context_by_id.items()
                if str(context.get("basin_id") or "") == basin_id
            ]
            basin_means.append(
                statistics.fmean(parsed[context_id][candidate_id] for context_id in context_ids)
            )
        coupling_cells.append(
            {
                "mechanism_group_id": candidate["mechanism_group_id"],
                "coupling_strategy": candidate["coupling_strategy"],
                "candidate_graph_id": candidate_id,
                "basin_count": len(basin_means),
                "basin_equal_weight_mean_delta_nse": statistics.fmean(basin_means),
            }
        )
    within_group_ranges = {}
    for group_id, member_ids in sorted(groups.items()):
        cells = [
            row for row in coupling_cells if row["mechanism_group_id"] == group_id
        ]
        within_group_ranges[group_id] = {
            "status": "descriptive" if len(cells) > 1 else "not_identifiable_single_coupling",
            "range_of_coupling_cell_means": (
                max(float(row["basin_equal_weight_mean_delta_nse"]) for row in cells)
                - min(float(row["basin_equal_weight_mean_delta_nse"]) for row in cells)
                if len(cells) > 1
                else None
            ),
        }

    paired_coupling_contrasts: list[dict[str, Any]] = []
    for group_id, member_ids in sorted(groups.items()):
        if group_id == NO_OP_ID or len(member_ids) < 2:
            continue
        ordered_members = sorted(
            member_ids,
            key=lambda candidate_id: (
                str(design_by_id[candidate_id]["coupling_strategy"]),
                candidate_id,
            ),
        )
        for left_id, right_id in combinations(ordered_members, 2):
            basin_differences = {}
            for basin_id in sorted(
                {str(row.get("basin_id") or "") for row in contexts}
            ):
                context_ids = [
                    context_id
                    for context_id, context in context_by_id.items()
                    if str(context.get("basin_id") or "") == basin_id
                ]
                basin_differences[basin_id] = statistics.fmean(
                    parsed[context_id][right_id] - parsed[context_id][left_id]
                    for context_id in context_ids
                )
            paired_coupling_contrasts.append(
                {
                    "mechanism_group_id": group_id,
                    "left_candidate_graph_id": left_id,
                    "left_coupling_strategy": design_by_id[left_id][
                        "coupling_strategy"
                    ],
                    "right_candidate_graph_id": right_id,
                    "right_coupling_strategy": design_by_id[right_id][
                        "coupling_strategy"
                    ],
                    "contrast": "right_delta_nse_minus_left_delta_nse",
                    "basin_mean_differences": basin_differences,
                    "basin_equal_weight_mean_difference": statistics.fmean(
                        basin_differences.values()
                    ),
                }
            )

    result: dict[str, Any] = {
        "schema_version": GROUP_ANALYSIS_SCHEMA_VERSION,
        "status": "completed",
        "period": "validation_only",
        "test_access": False,
        "statistical_unit": "basin",
        "seeds_role": "repeated_measurements_within_basin",
        "primary_mechanism_effect": "equal_weight_mean_across_all_legal_couplings",
        "best_coupling_role": "secondary_upper_bound_only",
        "group_ranking_manifest_sha256": mechanism_group_manifest["canonical_sha256"],
        "outcome_epsilon": epsilon,
        "context_summaries": context_summaries,
        "basin_summaries": basin_summaries,
        "overall_mechanism_groups": overall_groups,
        "ranking_records": ranking_records,
        "ranking_arms": arm_summaries,
        "coupling_cells": coupling_cells,
        "paired_coupling_contrasts": paired_coupling_contrasts,
        "interaction_assessment": {
            "status": "descriptive_only_incomplete_factorial_design",
            "common_coupling_strategy": mechanism_group_manifest.get(
                "common_coupling_strategy"
            ),
            "within_mechanism_coupling_ranges": within_group_ranges,
            "large_interaction_interpretation": (
                "report mechanism-under-coupling, not an unconditional mechanism effect"
            ),
        },
    }
    result["canonical_sha256"] = canonical_sha256(result)
    return result


__all__ = [
    "CouplingDesignError",
    "GROUP_ANALYSIS_SCHEMA_VERSION",
    "GROUP_RANKING_SCHEMA_VERSION",
    "GROUP_RANKING_STATUS",
    "freeze_mechanism_group_rankings",
    "summarize_mechanism_coupling_outcomes",
    "validate_coupling_design",
]
