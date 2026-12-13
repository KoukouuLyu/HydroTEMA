"""Non-authoritative Parent-to-Child experience candidates from real HAS runs.

The ledger created here is deliberately separate from ``ExperienceMemory``.
Records remain observational or unknown until an external, multi-run admission
audit promotes them into formal action evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

from hydroautoscientist.memory.file_store import locked_append_jsonl_unique
from hydroautoscientist.search.novelty import (
    architecture_graph_signature,
    canonical_architecture_graph,
)


_ARCHITECTURE_TRAINING_KEYS = {
    "architecture",
    "architecture_family",
    "architecture_type",
    "canonical_graph_hash",
    "child_graph_hash",
    "conceptual_model",
    "coupling",
    "custom_model",
    "data_driven_model",
    "model",
    "model_name",
    "module_plan",
    "parent_graph_hash",
    "physics_module",
}
_RUNTIME_TRAINING_KEYS = {
    "base_run_dir",
    "budget_label",
    "budget_rationale",
    "budget_source",
    "budget_stage",
    "checkpoint_path",
    "config_path",
    "experiment_name",
    "is_continue_training",
    "model_path",
    "resume_run_dir",
    "run_dir",
    "save_weights_every",
}


def build_candidate_experience(
    *,
    task_id: str,
    task_name: str,
    iteration: int,
    child_architecture: Mapping[str, Any],
    child_node: Optional[Mapping[str, Any]],
    parent_node: Optional[Mapping[str, Any]],
    evidence: Mapping[str, Any],
    experiment_output: Mapping[str, Any],
    selected_action: Optional[Mapping[str, Any]] = None,
    planner_policy_output: Optional[Mapping[str, Any]] = None,
    parent_evidence: Optional[Mapping[str, Any]] = None,
    basin_regime_profile: Optional[Mapping[str, Any]] = None,
    task_data_contract: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build one fail-closed shadow record for an actually evaluated run."""

    child_node = dict(child_node or {})
    parent_node = dict(parent_node or {})
    evidence = dict(evidence or {})
    experiment_output = dict(experiment_output or {})
    action = dict(selected_action or child_node.get("action_from_parent") or {})
    parent_evidence = dict(parent_evidence or {})
    basin_profile = dict(basin_regime_profile or {})

    parent_architecture = _architecture_body(parent_node.get("architecture"))
    child_architecture_body = _architecture_body(child_architecture)
    parent_legacy_hash = _fallback_graph_signature(parent_architecture) if parent_architecture else None
    child_legacy_hash = _fallback_graph_signature(child_architecture_body)
    declared_parent_graph_hash = _find_key(action, ("parent_graph_hash",))
    observed_parent_graph_hash = _first_nonempty(
        _find_key(parent_node, ("canonical_graph_hash", "child_graph_hash")),
        _find_key(parent_architecture, ("canonical_graph_hash", "child_graph_hash")),
    )
    parent_canonical_hash = observed_parent_graph_hash or declared_parent_graph_hash
    graph_lineage_consistent = (
        declared_parent_graph_hash == observed_parent_graph_hash
        if declared_parent_graph_hash and observed_parent_graph_hash
        else None
    )
    child_canonical_hash = _first_nonempty(
        _find_key(experiment_output, ("canonical_graph_hash", "child_graph_hash")),
        _find_key(child_node, ("canonical_graph_hash", "child_graph_hash")),
        _find_key(child_architecture_body, ("canonical_graph_hash", "child_graph_hash")),
    )
    graph_diff = architecture_graph_diff(parent_architecture, child_architecture_body)
    changed_axes = sorted({str(item["axis"]) for item in graph_diff})
    candidate_graph_id = _first_nonempty(
        _find_key(action, ("candidate_graph_id",)),
        _find_key(experiment_output, ("candidate_graph_id",)),
        _find_key(child_node, ("candidate_graph_id",)),
    )
    mutation_id = _first_nonempty(
        _find_key(action, ("mutation_id",)),
        _find_key(experiment_output, ("mutation_id",)),
        _find_key(child_node, ("mutation_id",)),
    )
    declared_axes = _declared_change_axes(action)
    traceable_single_mutation = bool(
        len(graph_diff) == 1
        or (
            parent_canonical_hash
            and child_canonical_hash
            and candidate_graph_id
            and mutation_id
        )
    )

    child_setup = _training_setup(experiment_output)
    child_seed = _first_nonempty(child_setup.get("seed"), experiment_output.get("seed"))
    parent_attempt = _select_parent_attempt(parent_node, seed=child_seed)
    parent_setup = dict(parent_attempt.get("training_parameters") or {})
    parent_metrics = _metrics_from_parent(parent_node, parent_attempt, parent_evidence)
    child_metrics = _numeric_mapping(evidence.get("metric_snapshot") or {})
    comparison_contract = _comparison_contract(
        parent_setup=parent_setup,
        child_setup=child_setup,
        parent_node=parent_node,
        parent_stage=parent_attempt.get("budget_stage") or parent_attempt.get("run_level"),
        evidence=evidence,
    )
    metric_deltas = _metric_deltas(parent_metrics, child_metrics)
    nse_delta = metric_deltas.get("NSE")
    negative_transfer = nse_delta is not None and nse_delta < 0.0

    classification = _classify_candidate(
        evidence=evidence,
        experiment_output=experiment_output,
        parent_architecture=parent_architecture,
        parent_metrics=parent_metrics,
        graph_diff=graph_diff,
        parent_canonical_hash=parent_canonical_hash,
        child_canonical_hash=child_canonical_hash,
        traceable_single_mutation=traceable_single_mutation,
        graph_lineage_consistent=graph_lineage_consistent,
        same_training_contract=comparison_contract["same_training_contract_precheck"],
    )
    candidate_set_ids = _candidate_set_ids(action, planner_policy_output)
    continuous_representation = basin_profile.get("continuous_basin_representation")
    if not isinstance(continuous_representation, Mapping):
        continuous_representation = {}

    identity_payload = {
        "task_id": str(task_id),
        "iteration": int(iteration),
        "search_node_id": child_node.get("node_id"),
        "parent_node_id": parent_node.get("node_id"),
        "evidence_id": evidence.get("evidence_id"),
        "experiment_fingerprint": _find_key(
            experiment_output.get("experiment_signature") or {},
            ("fingerprint",),
        ),
        "parent_graph": parent_canonical_hash or parent_legacy_hash,
        "child_graph": child_canonical_hash or child_legacy_hash,
    }
    candidate_id = "candidate_exp_" + _stable_hash(identity_payload)[:24]

    record = {
        "schema_version": 1,
        "record_type": "candidate_experience",
        "ledger_mode": "shadow",
        "authoritative": False,
        "formal_memory_written": False,
        "formal_action_evidence_eligible": False,
        "planner_ranking_changed": False,
        "candidate_experience_id": candidate_id,
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "task": {
            "task_id": str(task_id),
            "task_name": str(task_name),
            "iteration": int(iteration),
            "path_id": evidence.get("path_id"),
            "search_node_id": child_node.get("node_id"),
            "parent_node_id": parent_node.get("node_id"),
        },
        "action": {
            "action_id": action.get("action_id"),
            "action_type": action.get("action_type"),
            "action_family": _first_nonempty(
                action.get("action_family"),
                action.get("functional_action_family"),
                child_node.get("action_family"),
            ),
            "candidate_graph_id": candidate_graph_id,
            "mutation_id": mutation_id,
            "candidate_graph_ids": candidate_set_ids,
            "actual_selection": candidate_graph_id or action.get("action_id"),
            "tested_hypotheses": _string_list(action.get("tested_hypotheses")),
            "target_module_ids": _string_list(action.get("target_module_ids")),
            "support_module_ids": _string_list(action.get("support_module_ids")),
            "attribution_scope": action.get("attribution_scope"),
        },
        "graph_transition": {
            "parent_canonical_graph_hash": parent_canonical_hash,
            "declared_parent_graph_hash": declared_parent_graph_hash,
            "observed_parent_graph_hash": observed_parent_graph_hash,
            "child_canonical_graph_hash": child_canonical_hash,
            "parent_legacy_graph_signature": parent_legacy_hash,
            "child_legacy_graph_signature": child_legacy_hash,
            "graph_diff": graph_diff,
            "changed_axes": changed_axes,
            "declared_change_axes": declared_axes,
            "traceable_single_mutation": traceable_single_mutation,
            "graph_lineage_consistent": graph_lineage_consistent,
            "architecture_changed": bool(graph_diff),
        },
        "context": {
            "continuous_basin_representation": dict(continuous_representation),
            "basin_regime": basin_profile.get("response_cluster")
            or basin_profile.get("basin_regime"),
            "basin_ids": sorted(
                {
                    str(item)
                    for item in (basin_profile.get("basin_ids") or [])
                    if str(item).strip()
                }
            ),
            "task_data_contract": dict(task_data_contract or {}),
            "parent_defect_observations": dict(
                parent_evidence.get("failure_observations") or {}
            ),
            "parent_failure_attribution": dict(
                parent_evidence.get("failure_attribution")
                or parent_node.get("failure_attribution")
                or {}
            ),
        },
        "protocol": {
            "run_level": evidence.get("run_level"),
            "budget_stage": evidence.get("budget_stage"),
            "metric_split": evidence.get("metric_split"),
            "observed_epochs": evidence.get("observed_epochs"),
            "target_full_epochs": evidence.get("target_full_epochs"),
            "early_stopped": evidence.get("early_stopped"),
            "early_stopping_floor_epochs": evidence.get(
                "early_stopping_floor_epochs"
            ),
            "selected_checkpoint_epoch": evidence.get(
                "selected_checkpoint_epoch"
            ),
            "selected_checkpoint_source": evidence.get(
                "selected_checkpoint_source"
            ),
            "seed": child_seed,
            "execution_mode": evidence.get("execution_mode"),
            "independent_sample": bool(evidence.get("independent_sample", False)),
            "checkpoint_reused": evidence.get("checkpoint_reused"),
            "effective_config_hash": evidence.get("effective_config_hash"),
            "source_effective_config_hash": evidence.get("source_effective_config_hash"),
            "experiment_fingerprint": identity_payload["experiment_fingerprint"],
            **comparison_contract,
        },
        "parent_result": {
            "evidence_id": parent_evidence.get("evidence_id"),
            "experiment_fingerprint": parent_attempt.get("experiment_fingerprint"),
            "run_dir": parent_attempt.get("run_dir") or parent_node.get("latest_run_dir"),
            "metrics": parent_metrics,
        },
        "child_result": {
            "evidence_id": evidence.get("evidence_id"),
            "run_dir": evidence.get("run_dir"),
            "metrics": child_metrics,
            "metric_deltas_child_minus_parent": metric_deltas,
            "negative_transfer_nse": negative_transfer,
            "observed_outcome": _observed_outcome(
                evidence=evidence,
                experiment_output=experiment_output,
                nse_delta=nse_delta,
            ),
            "direct_mechanism_endpoints": dict(
                evidence.get("direct_mechanism_endpoints") or {}
            ),
            "mechanism_participation": dict(
                evidence.get("mechanism_participation") or {}
            ),
        },
        "admission": classification,
    }
    return _drop_none(record)


def append_candidate_experience(path: Path, record: Dict[str, Any]) -> bool:
    """Append once by deterministic candidate id; never touch formal memory."""

    return locked_append_jsonl_unique(
        Path(path),
        record,
        unique_fields=("candidate_experience_id",),
    )


def architecture_graph_diff(
    parent_architecture: Mapping[str, Any] | None,
    child_architecture: Mapping[str, Any] | None,
) -> list[Dict[str, Any]]:
    """Return a compact semantic graph diff suitable for audit, not causality."""

    if not parent_architecture:
        return []
    if _looks_like_hydrograph(parent_architecture) or _looks_like_hydrograph(child_architecture):
        return _hydrograph_diff(parent_architecture, child_architecture)
    parent = canonical_architecture_graph(parent_architecture)
    child = canonical_architecture_graph(child_architecture)
    differences: list[Dict[str, Any]] = []
    if parent.get("architecture_family") != child.get("architecture_family"):
        differences.append(
            _diff("architecture_family", parent.get("architecture_family"), child.get("architecture_family"))
        )
    parent_nodes = {item["role"]: item.get("component") for item in parent.get("nodes") or []}
    child_nodes = {item["role"]: item.get("component") for item in child.get("nodes") or []}
    for role in sorted(set(parent_nodes) | set(child_nodes)):
        if parent_nodes.get(role) != child_nodes.get(role):
            differences.append(_diff(f"node.{role}", parent_nodes.get(role), child_nodes.get(role)))
    parent_edges = parent.get("edges") or []
    child_edges = child.get("edges") or []
    if parent_edges != child_edges:
        differences.append(_diff("coupling", parent_edges, child_edges))
    if parent.get("physics_formula") != child.get("physics_formula"):
        differences.append(
            _diff("physics_formula", parent.get("physics_formula"), child.get("physics_formula"))
        )
    return differences


def _classify_candidate(
    *,
    evidence: Mapping[str, Any],
    experiment_output: Mapping[str, Any],
    parent_architecture: Mapping[str, Any],
    parent_metrics: Mapping[str, Any],
    graph_diff: list[Dict[str, Any]],
    parent_canonical_hash: Optional[str],
    child_canonical_hash: Optional[str],
    traceable_single_mutation: bool,
    graph_lineage_consistent: Optional[bool],
    same_training_contract: Optional[bool],
) -> Dict[str, Any]:
    reasons: list[str] = []
    run_level = str(evidence.get("run_level") or "").strip().lower()
    budget_stage = str(evidence.get("budget_stage") or "").strip().lower()
    metric_split = str(evidence.get("metric_split") or "").strip().lower()
    observed_epochs = _finite_int(evidence.get("observed_epochs"))
    target_epochs = _finite_int(evidence.get("target_full_epochs"))
    duplicate = bool(evidence.get("duplicate_experiment")) or str(
        evidence.get("evidence_role") or ""
    ).startswith("historical_duplicate")
    engineering_only = run_level in {"static_check", "proxy_run"} or budget_stage in {
        "static_check",
        "proxy_5",
        "extended_proxy_15",
    }
    if observed_epochs is not None and target_epochs is not None:
        short_run = observed_epochs < target_epochs
        early_stopped = evidence.get("early_stopped") is True
        floor_epochs = _finite_int(evidence.get("early_stopping_floor_epochs"))
        legal_early_stop = (
            early_stopped
            and floor_epochs is not None
            and observed_epochs >= floor_epochs
        )
        # A normally completed global-best early stop is a full-run result;
        # only unmarked, below-floor, or otherwise short runs stay engineering
        # only.  This keeps Child admission symmetric with Parent gating.
        engineering_only = engineering_only or (short_run and not legal_early_stop)
    if engineering_only:
        reasons.append("short_or_engineering_only_run")
    if not parent_architecture:
        reasons.append("exact_parent_architecture_missing")
    if not parent_metrics:
        reasons.append("exact_parent_metrics_missing")
    if not graph_diff:
        reasons.append("no_architecture_change")
    if not parent_canonical_hash or not child_canonical_hash:
        reasons.append("canonical_parent_child_hash_pair_missing")
    if graph_diff and not traceable_single_mutation:
        reasons.append("single_declared_graph_mutation_not_verified")
    if graph_lineage_consistent is False:
        reasons.append("declared_parent_graph_hash_mismatch")
    if duplicate:
        reasons.append("historical_or_duplicate_evidence")
    if evidence.get("independent_sample") is not True:
        reasons.append("independent_sample_not_verified")
    if bool(evidence.get("checkpoint_reused")) and graph_diff:
        reasons.append("checkpoint_reused_across_architecture_comparison")
    if metric_split == "test":
        reasons.append("test_split_not_allowed_for_admission")
    if same_training_contract is False:
        reasons.append("parent_child_training_contract_mismatch")
    elif same_training_contract is None:
        reasons.append("same_training_contract_not_verified")
    if experiment_output.get("error") or evidence.get("failure"):
        reasons.append("experiment_failed")

    observational_reasons = {
        "short_or_engineering_only_run",
        "exact_parent_architecture_missing",
        "exact_parent_metrics_missing",
        "no_architecture_change",
        "historical_or_duplicate_evidence",
        "independent_sample_not_verified",
        "checkpoint_reused_across_architecture_comparison",
        "declared_parent_graph_hash_mismatch",
        "test_split_not_allowed_for_admission",
        "experiment_failed",
    }
    if any(reason in observational_reasons for reason in reasons):
        status = "observational"
    else:
        status = "unknown"

    pair_candidate = not reasons
    if pair_candidate:
        precheck_status = "pair_candidate"
        reasons = ["external_multi_seed_multi_basin_admission_pending"]
    elif engineering_only:
        precheck_status = "engineering_only"
    elif status == "observational":
        precheck_status = "not_comparable"
    else:
        precheck_status = "needs_review"
    return {
        "status": status,
        "precheck_status": precheck_status,
        "reason_codes": sorted(set(reasons)),
        "automatic_admission_allowed": False,
        "required_external_gates": [
            "paired_comparability",
            "mechanism_participation",
            "direct_endpoint_correctness",
            "multi_seed",
            "multi_basin",
            "leave_one_basin_out",
            "permutation",
            "negative_transfer",
        ],
    }


def _comparison_contract(
    *,
    parent_setup: Mapping[str, Any],
    child_setup: Mapping[str, Any],
    parent_node: Mapping[str, Any],
    parent_stage: Any,
    evidence: Mapping[str, Any],
) -> Dict[str, Any]:
    parent_comparable = _strip_training_noise(parent_setup)
    child_comparable = _strip_training_noise(child_setup)
    parent_stage = str(
        parent_stage
        or parent_node.get("budget_stage")
        or parent_node.get("run_level")
        or ""
    ).strip().lower()
    child_stage = str(evidence.get("budget_stage") or evidence.get("run_level") or "").strip().lower()
    if not parent_comparable or not child_comparable:
        same: Optional[bool] = None
    else:
        same = parent_comparable == child_comparable
        if parent_stage and child_stage:
            same = bool(same and parent_stage == child_stage)
    return {
        "parent_comparison_contract_hash": _stable_hash(parent_comparable) if parent_comparable else None,
        "child_comparison_contract_hash": _stable_hash(child_comparable) if child_comparable else None,
        "same_training_contract_precheck": same,
        "comparison_contract_scope": "training_setup_without_architecture_or_runtime_fields",
    }


def _select_parent_attempt(parent_node: Mapping[str, Any], *, seed: Any) -> Dict[str, Any]:
    attempts = [
        dict(item)
        for item in parent_node.get("training_attempts") or []
        if isinstance(item, Mapping)
    ]
    expected_seed = str(seed) if seed not in (None, "") else ""
    if expected_seed:
        for attempt in reversed(attempts):
            setup = attempt.get("training_parameters") or {}
            if str((setup or {}).get("seed") or "") == expected_seed:
                return attempt
    best = parent_node.get("best_training_attempt")
    if isinstance(best, Mapping):
        return dict(best)
    return attempts[-1] if attempts else {}


def _metrics_from_parent(
    parent_node: Mapping[str, Any],
    parent_attempt: Mapping[str, Any],
    parent_evidence: Mapping[str, Any],
) -> Dict[str, float]:
    for raw in (
        parent_attempt.get("metrics"),
        parent_node.get("metric_snapshot"),
        parent_node.get("best_metric_snapshot"),
        parent_evidence.get("metric_snapshot"),
    ):
        values = _numeric_mapping(raw or {})
        if values:
            return values
    return {}


def _metric_deltas(parent: Mapping[str, Any], child: Mapping[str, Any]) -> Dict[str, float]:
    result: Dict[str, float] = {}
    for key in sorted(set(parent) & set(child)):
        left = _finite_float(parent.get(key))
        right = _finite_float(child.get(key))
        if left is not None and right is not None:
            result[str(key)] = round(right - left, 10)
    return result


def _numeric_mapping(raw: Mapping[str, Any]) -> Dict[str, float]:
    result: Dict[str, float] = {}
    if not isinstance(raw, Mapping):
        return result
    for key, value in raw.items():
        parsed = _finite_float(value)
        if parsed is not None:
            result[str(key)] = parsed
    return result


def _training_setup(experiment_output: Mapping[str, Any]) -> Dict[str, Any]:
    for key in ("training_setup", "training_config"):
        value = experiment_output.get(key)
        if isinstance(value, Mapping):
            return dict(value)
    return {}


def _strip_training_noise(raw: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        str(key): value
        for key, value in dict(raw or {}).items()
        if str(key) not in _ARCHITECTURE_TRAINING_KEYS
        and str(key) not in _RUNTIME_TRAINING_KEYS
        and value is not None
    }


def _candidate_set_ids(
    action: Mapping[str, Any],
    planner_policy_output: Optional[Mapping[str, Any]],
) -> list[str]:
    values: list[Any] = []
    values.extend(action.get("candidate_graph_ids") or [])
    if action.get("candidate_graph_id"):
        values.append(action.get("candidate_graph_id"))
    for candidate in (planner_policy_output or {}).get("candidate_actions") or []:
        if not isinstance(candidate, Mapping):
            continue
        values.extend(candidate.get("candidate_graph_ids") or [])
        if candidate.get("candidate_graph_id"):
            values.append(candidate.get("candidate_graph_id"))
    return sorted({str(value) for value in values if str(value or "").strip()})


def _declared_change_axes(action: Mapping[str, Any]) -> list[str]:
    raw: Iterable[Any] = action.get("declared_change_axes") or action.get("change_axes") or []
    if isinstance(raw, str):
        raw = [raw]
    return sorted({str(value).strip() for value in raw if str(value or "").strip()})


def _architecture_body(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    body = raw.get("architecture") if isinstance(raw.get("architecture"), Mapping) else raw
    if isinstance(body.get("graph"), Mapping):
        body = body["graph"]
    elif isinstance(body.get("canonical_graph"), Mapping):
        body = body["canonical_graph"]
    return dict(body)


def _fallback_graph_signature(architecture: Mapping[str, Any]) -> str:
    if _looks_like_hydrograph(architecture):
        return _stable_hash(_hydrograph_view(architecture))
    return architecture_graph_signature(architecture)


def _looks_like_hydrograph(raw: Mapping[str, Any] | None) -> bool:
    return bool(
        isinstance(raw, Mapping)
        and isinstance(raw.get("nodes"), list)
        and any(
            isinstance(item, Mapping) and (item.get("node_id") or item.get("module_id"))
            for item in raw.get("nodes") or []
        )
    )


def _hydrograph_view(raw: Mapping[str, Any] | None) -> Dict[str, Any]:
    source = dict(raw or {})
    nodes = []
    for item in source.get("nodes") or []:
        if not isinstance(item, Mapping):
            continue
        nodes.append(
            {
                key: item.get(key)
                for key in (
                    "node_id",
                    "module_id",
                    "node_type",
                    "role",
                    "slot",
                    "config",
                    "owns_processes",
                    "replaceable_processes",
                )
                if item.get(key) not in (None, [], {})
            }
        )
    nodes.sort(key=lambda item: (str(item.get("node_id") or ""), str(item.get("module_id") or "")))

    def stable_rows(name: str) -> list[Any]:
        rows = [dict(item) for item in source.get(name) or [] if isinstance(item, Mapping)]
        return sorted(rows, key=lambda item: json.dumps(item, ensure_ascii=True, sort_keys=True, default=str))

    return {
        "template_id": source.get("template_id"),
        "template_version": source.get("template_version"),
        "nodes": nodes,
        "edges": stable_rows("edges"),
        "outputs": stable_rows("outputs"),
        "loss_terms": stable_rows("loss_terms"),
        "process_chain_registrations": stable_rows("process_chain_registrations"),
    }


def _hydrograph_diff(
    parent_architecture: Mapping[str, Any] | None,
    child_architecture: Mapping[str, Any] | None,
) -> list[Dict[str, Any]]:
    parent = _hydrograph_view(parent_architecture)
    child = _hydrograph_view(child_architecture)
    differences: list[Dict[str, Any]] = []
    for key in ("template_id", "template_version"):
        if parent.get(key) != child.get(key):
            differences.append(_diff(f"hydrograph.{key}", parent.get(key), child.get(key)))
    parent_nodes = {str(item.get("node_id")): item for item in parent.get("nodes") or []}
    child_nodes = {str(item.get("node_id")): item for item in child.get("nodes") or []}
    for node_id in sorted(set(parent_nodes) | set(child_nodes)):
        if parent_nodes.get(node_id) != child_nodes.get(node_id):
            differences.append(
                _diff(
                    f"hydrograph.node.{node_id}",
                    parent_nodes.get(node_id),
                    child_nodes.get(node_id),
                )
            )
    for key in ("edges", "outputs", "loss_terms", "process_chain_registrations"):
        if parent.get(key) != child.get(key):
            differences.append(_diff(f"hydrograph.{key}", parent.get(key), child.get(key)))
    return differences


def _find_key(raw: Any, keys: Iterable[str]) -> Optional[str]:
    expected = set(keys)
    if isinstance(raw, Mapping):
        for key in expected:
            value = raw.get(key)
            if value not in (None, "") and not isinstance(value, (Mapping, list, tuple)):
                return str(value)
        for value in raw.values():
            found = _find_key(value, expected)
            if found:
                return found
    elif isinstance(raw, (list, tuple)):
        for value in raw:
            found = _find_key(value, expected)
            if found:
                return found
    return None


def _first_nonempty(*values: Any) -> Optional[str]:
    for value in values:
        text = str(value or "").strip()
        if text:
            return text
    return None


def _stable_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _finite_float(value: Any) -> Optional[float]:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _finite_int(value: Any) -> Optional[int]:
    parsed = _finite_float(value)
    return int(parsed) if parsed is not None else None


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple, set)):
        return []
    return list(
        dict.fromkeys(
            str(item).strip()
            for item in value
            if str(item or "").strip()
        )
    )


def _observed_outcome(
    *,
    evidence: Mapping[str, Any],
    experiment_output: Mapping[str, Any],
    nse_delta: Optional[float],
) -> str:
    if (
        evidence.get("failure")
        or experiment_output.get("failure")
        or experiment_output.get("error")
    ):
        return "engineering_failed"
    participation = evidence.get("mechanism_participation")
    participation_status = str(
        (participation or {}).get("status")
        if isinstance(participation, Mapping)
        else ""
    ).strip().lower()
    if participation_status in {"not_demonstrated", "inactive"}:
        return "mechanism_not_active"
    if nse_delta is None:
        return "inconclusive"
    if nse_delta > 0.0:
        return "positive_observation"
    if nse_delta < 0.0:
        return "negative_observation"
    return "no_observed_change"


def _diff(axis: str, before: Any, after: Any) -> Dict[str, Any]:
    return {"axis": axis, "before": before, "after": after}


def _drop_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _drop_none(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_drop_none(item) for item in value]
    return value
