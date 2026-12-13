"""Bounded shared-Parent schedules for ``research_decision=test``.

This module only freezes an auditable schedule.  It never launches training,
changes search ranking, or treats an unvalidated graph as executable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from hydroautoscientist.domain.mechanism_graph import FunctionalActionGraphSet
from hydroautoscientist.experimentation.mechanism_graph.action_mapping import (
    FunctionalActionRegistry,
    candidate_module_roles,
)
from hydroautoscientist.memory.file_store import locked_append_jsonl_unique
from hydroautoscientist.search.contracts import (
    ActionDecisionPacket,
    PlannerPolicyOutput,
)


def build_controlled_test_schedule(
    *,
    task_id: str,
    iteration: int,
    parent_evidence: Mapping[str, Any],
    experiment_output: Mapping[str, Any],
    decision_packet: ActionDecisionPacket,
    graph_sets: Iterable[FunctionalActionGraphSet],
    planner_output: PlannerPolicyOutput,
    max_children: int = 2,
    g6_evidence_by_graph_hash: Optional[Mapping[str, str]] = None,
    basin_context: Optional[Mapping[str, Any]] = None,
    require_g4_g5_passed: bool = False,
) -> dict[str, Any]:
    """Freeze at most a few graph children around one exact metric Parent."""

    if not 1 <= int(max_children) <= 3:
        raise ValueError("controlled test max_children must be between 1 and 3")
    evidence = dict(parent_evidence or {})
    output = dict(experiment_output or {})
    graph_sets = tuple(graph_sets)
    g6_evidence = {
        str(key): str(value)
        for key, value in dict(g6_evidence_by_graph_hash or {}).items()
        if str(key) and str(value)
    }
    parent_hash = str(
        decision_packet.action_context.parent_context.canonical_graph_hash or ""
    ).strip()
    parent_reasons = _parent_gate_reasons(evidence, output, parent_hash)
    seed = _seed(output)
    contract = _comparison_contract(evidence, output, decision_packet)
    continuous_basin = dict(basin_context or {})
    shared_parent_id = "shared_parent_" + _stable_hash(
        {
            "task_id": task_id,
            "evidence_id": evidence.get("evidence_id"),
            "parent_graph_hash": parent_hash,
            "basin_id": continuous_basin.get("basin_id"),
            "seed": seed,
            "comparison_contract_hash": contract["comparison_contract_hash"],
        }
    )[:24]

    decisions = {
        item.action_family: item
        for item in decision_packet.decisions
        if item.action_family != "retain_parent"
        and item.research_decision == "test"
        and item.decision_role in {"application", "exploration"}
    }
    action_by_family = {
        str(item.action_family): item
        for item in planner_output.candidate_actions
        if str(item.action_family or "")
    }
    sets_by_family = {item.action_family: item for item in graph_sets}
    if len(sets_by_family) != len(graph_sets):
        raise ValueError("controlled test schedule received duplicate action graph sets")

    ranked: list[dict[str, Any]] = []
    omitted: list[dict[str, Any]] = []
    action_registry = FunctionalActionRegistry()
    for family in sorted(decisions):
        decision = decisions[family]
        action = action_by_family.get(family)
        graph_set = sets_by_family.get(family)
        if action is None or graph_set is None:
            omitted.append(
                {
                    "action_family": family,
                    "reason_code": (
                        "planner_action_missing" if action is None else "graph_set_missing"
                    ),
                }
            )
            continue
        if graph_set.parent_graph_hash != parent_hash:
            raise ValueError(
                f"controlled test graph set {family!r} does not share the Parent hash"
            )
        by_id = {item.candidate_graph_id: item for item in graph_set.candidates}
        unknown_ids = set(decision.candidate_graph_ids) - set(by_id)
        if unknown_ids:
            raise ValueError(
                "research_decision references non-enumerated graph IDs: "
                + ", ".join(sorted(unknown_ids))
            )
        for candidate_id in decision.candidate_graph_ids:
            candidate = by_id[candidate_id]
            if candidate.parent_graph_hash != parent_hash:
                raise ValueError(
                    f"candidate {candidate_id!r} does not share the frozen Parent hash"
                )
            graph_hash = candidate.graph.canonical_graph_hash
            g4_g5_passed = bool(
                candidate.preflight_status == "passed"
                and candidate.preflight_evidence_ref
            )
            if require_g4_g5_passed and not g4_g5_passed:
                omitted.append(
                    {
                        "candidate_graph_id": candidate.candidate_graph_id,
                        "action_family": family,
                        "reason_code": "g4_g5_preflight_not_passed",
                    }
                )
                continue
            g6_ref = g6_evidence.get(graph_hash)
            tested_hypotheses = _tested_hypotheses(
                decision_packet,
                action.tested_hypotheses,
                family,
            )
            module_roles = candidate_module_roles(
                candidate,
                action_registry=action_registry,
                parent_module_ids=list(
                    decision_packet.action_context.parent_context.mechanism_stack.get(
                        "selected_module_ids",
                        [],
                    )
                    or []
                ),
            )
            ranked.append(
                {
                    "shared_parent_id": shared_parent_id,
                    "candidate_graph_id": candidate.candidate_graph_id,
                    "canonical_graph_hash": graph_hash,
                    "parent_graph_hash": candidate.parent_graph_hash,
                    "action_family": family,
                    "source_action_id": action.action_id,
                    "decision_role": decision.decision_role,
                    "policy_prior": float(action.policy_prior),
                    "mutation_id": candidate.mutation_id,
                    "implementation_module_ids": list(
                        candidate.implementation_module_ids
                    ),
                    **module_roles,
                    "tested_hypotheses": tested_hypotheses,
                    "coupling_strategy": candidate.coupling_strategy,
                    "gate_status": {
                        "g0_g3": "passed_by_enumerator",
                        "g4_g5": "passed" if g4_g5_passed else "required",
                        "g4_g5_evidence_ref": candidate.preflight_evidence_ref,
                        "g6": "passed" if g6_ref else "required",
                        "g6_evidence_ref": g6_ref,
                    },
                    "schedule_state": (
                        "ready_for_explicit_authorization"
                        if g4_g5_passed and g6_ref
                        else "g6_required"
                        if g4_g5_passed
                        else "g4_g5_preflight_required"
                    ),
                    "training_policy": {
                        "training_mode": "fresh_architecture_training",
                        "checkpoint_path": None,
                        "checkpoint_reused": False,
                        "parent_checkpoint_role": "metric_comparator_only",
                        "seed": seed,
                        "metric_split": "validation",
                        "test_access": "forbidden",
                        "comparison_contract_hash": contract[
                            "comparison_contract_hash"
                        ],
                    },
                }
            )

    selected, bounded_out = _bounded_diverse_selection(ranked, int(max_children))
    omitted.extend(bounded_out)
    if parent_reasons:
        status = "blocked_parent_ineligible"
    elif not decisions:
        status = "not_requested"
    elif not selected:
        status = "no_legal_child"
    elif any(item["schedule_state"] == "g4_g5_preflight_required" for item in selected):
        status = "preflight_required"
    elif any(item["schedule_state"] == "g6_required" for item in selected):
        status = "engineering_admission_required"
    else:
        status = "ready_for_explicit_authorization"

    execution_allowed = False
    schedule_id = "controlled_test_" + _stable_hash(
        {
            "shared_parent_id": shared_parent_id,
            "iteration": int(iteration),
            "candidate_graph_ids": [item["candidate_graph_id"] for item in selected],
            "status": status,
        }
    )[:24]
    return _drop_none(
        {
            "schema_version": 1,
            "schedule_id": schedule_id,
            "schedule_type": "shared_parent_bounded_functional_test",
            "mode": "shadow",
            "authoritative": False,
            "execution_allowed": execution_allowed,
            "search_ranking_changed": False,
            "formal_memory_written": False,
            "status": status,
            "reason_codes": parent_reasons,
            "task_id": str(task_id),
            "iteration": int(iteration),
            "shared_parent": {
                "shared_parent_id": shared_parent_id,
                "canonical_graph_hash": parent_hash,
                "architecture_signature": (
                    decision_packet.action_context.parent_context.architecture_signature
                ),
                "evidence_id": evidence.get("evidence_id"),
                "run_dir": evidence.get("run_dir"),
                "metric_split": evidence.get("metric_split"),
                "metrics": dict(evidence.get("metric_snapshot") or {}),
                "training_setup": dict(
                    output.get("training_setup")
                    or output.get("training_config")
                    or {}
                ),
                "observed_epochs": evidence.get("observed_epochs"),
                "target_full_epochs": evidence.get("target_full_epochs"),
                "continuous_basin_representation": continuous_basin,
                "seed": seed,
                "comparison_contract_hash": contract["comparison_contract_hash"],
                "parent_effective_config_hash": evidence.get("effective_config_hash"),
                "new_parent_training_run": 0,
            },
            "budget": {
                "max_children": int(max_children),
                "selected_children": len(selected),
                "new_parent_training_runs": 0,
                "authorized_child_training_runs": 0,
                "planned_child_training_runs_after_all_gates": len(selected),
                "test_access": "forbidden",
            },
            "research_test_action_families": sorted(decisions),
            "children": selected,
            "omitted_candidates": omitted,
            "required_next_gate": _required_next_gate(status),
            "scientific_boundary": (
                "This schedule is a non-authoritative research design. It does not "
                "establish an action effect or authorize training."
            ),
        }
    )


def _tested_hypotheses(
    decision_packet: ActionDecisionPacket,
    declared: Iterable[str],
    action_family: str,
) -> list[str]:
    values = {
        str(value).strip()
        for value in declared
        if str(value or "").strip()
    }
    for hypothesis in decision_packet.action_context.defect_context.mechanism_hypotheses:
        if action_family in hypothesis.functional_targets:
            values.add(hypothesis.hypothesis)
    return sorted(values)


def write_controlled_test_schedule(schedule: Mapping[str, Any], path: Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(dict(schedule), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return target


def append_controlled_test_schedule(path: Path, schedule: Mapping[str, Any]) -> bool:
    """Persist a schedule once without making it executable or authoritative."""

    return locked_append_jsonl_unique(
        Path(path),
        dict(schedule),
        unique_fields=("schedule_id",),
    )


def _parent_gate_reasons(
    evidence: Mapping[str, Any],
    output: Mapping[str, Any],
    parent_hash: str,
) -> list[str]:
    reasons: list[str] = []
    run_level = str(evidence.get("run_level") or "").strip().lower()
    budget = str(evidence.get("budget_stage") or "").strip().lower()
    split = str(evidence.get("metric_split") or "").strip().lower()
    if not parent_hash:
        reasons.append("parent_canonical_graph_hash_missing")
    if run_level != "full_run" or (budget and budget != "full_run"):
        reasons.append("parent_full_validation_required")
    if split not in {"validation", "val"}:
        reasons.append(
            "test_split_forbidden" if split == "test" else "parent_validation_split_not_verified"
        )
    if evidence.get("independent_sample") is not True:
        reasons.append("parent_independent_sample_not_verified")
    if not evidence.get("metric_snapshot"):
        reasons.append("parent_metrics_missing")
    if evidence.get("failure") or output.get("error"):
        reasons.append("parent_experiment_failed")
    if evidence.get("duplicate_experiment"):
        reasons.append("historical_duplicate_is_not_a_shared_parent")
    if _seed(output) is None:
        reasons.append("parent_seed_missing")
    observed = _integer(evidence.get("observed_epochs"))
    target = _integer(evidence.get("target_full_epochs"))
    if observed is not None and target is not None and observed < target:
        # The adaptive ladder's full-run contract allows global-best early
        # stopping: a run that finished normally below target is complete by
        # contract, provided it reached the configured floor epochs.
        early_stopped = evidence.get("early_stopped") is True
        floor = _integer(evidence.get("early_stopping_floor_epochs"))
        if not early_stopped:
            reasons.append("parent_training_incomplete")
        elif floor is not None and observed < floor:
            reasons.append("parent_training_incomplete")
    return sorted(set(reasons))


def _comparison_contract(
    evidence: Mapping[str, Any],
    output: Mapping[str, Any],
    decision_packet: ActionDecisionPacket,
) -> dict[str, Any]:
    setup = output.get("training_setup")
    if not isinstance(setup, Mapping):
        setup = output.get("training_config")
    setup = dict(setup or {})
    excluded = {
        "architecture",
        "base_run_dir",
        "canonical_graph_hash",
        "checkpoint_path",
        "config_path",
        "custom_model",
        "is_continue_training",
        "model",
        "model_name",
        "model_path",
        "resume_run_dir",
        "run_dir",
    }
    stable_setup = {
        str(key): value
        for key, value in setup.items()
        if str(key) not in excluded and value is not None
    }
    payload = {
        "training_setup_without_architecture": stable_setup,
        "budget_stage": evidence.get("budget_stage"),
        "target_full_epochs": evidence.get("target_full_epochs"),
        "metric_split": evidence.get("metric_split"),
        "split_signature": decision_packet.action_context.data_context.split_signature,
        "dynamic_inputs": list(
            decision_packet.action_context.data_context.dynamic_inputs
        ),
        "static_attributes": list(
            decision_packet.action_context.data_context.static_attributes
        ),
        "target_variables": list(
            decision_packet.action_context.data_context.target_variables
        ),
    }
    return {
        "comparison_contract": payload,
        "comparison_contract_hash": _stable_hash(payload),
    }


def _bounded_diverse_selection(
    candidates: list[dict[str, Any]],
    limit: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ordered = sorted(
        candidates,
        key=lambda item: (
            -float(item.get("policy_prior") or 0.0),
            0 if item.get("decision_role") == "application" else 1,
            str(item.get("action_family") or ""),
            str(item.get("candidate_graph_id") or ""),
        ),
    )
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    seen_families: set[str] = set()
    for item in ordered:
        family = str(item.get("action_family") or "")
        if family in seen_families:
            continue
        selected.append(item)
        selected_ids.add(str(item["candidate_graph_id"]))
        seen_families.add(family)
        if len(selected) >= limit:
            break
    if len(selected) < limit:
        for item in ordered:
            candidate_id = str(item["candidate_graph_id"])
            if candidate_id in selected_ids:
                continue
            selected.append(item)
            selected_ids.add(candidate_id)
            if len(selected) >= limit:
                break
    omitted = [
        {
            "candidate_graph_id": item.get("candidate_graph_id"),
            "action_family": item.get("action_family"),
            "reason_code": "bounded_top_k_not_selected",
        }
        for item in ordered
        if str(item.get("candidate_graph_id") or "") not in selected_ids
    ]
    return selected, omitted


def _seed(output: Mapping[str, Any]) -> Any:
    setup = output.get("training_setup")
    if not isinstance(setup, Mapping):
        setup = output.get("training_config")
    setup = setup if isinstance(setup, Mapping) else {}
    return setup.get("seed") if setup.get("seed") is not None else output.get("seed")


def _required_next_gate(status: str) -> str:
    return {
        "blocked_parent_ineligible": "obtain_one_full_validation_parent",
        "not_requested": "wait_for_research_decision_test",
        "no_legal_child": "enumerate_one_legal_candidate_graph",
        "preflight_required": "run_g4_g5_cpu_preflight",
        "engineering_admission_required": "obtain_exact_g6_trainable_attestation",
        "ready_for_explicit_authorization": "request_bounded_training_authorization",
    }.get(status, "manual_review")


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _integer(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _drop_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _drop_none(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_drop_none(item) for item in value]
    return value
