"""Persistent search tree manager for value-guided workflows."""

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from hydroautoscientist.search.bandit import BanditSearchState
from hydroautoscientist.domain.mechanism_graph import architecture_graph_hash
from hydroautoscientist.search.policy import STRUCTURE_ACTIONS, TERMINAL_ACTIONS, TRAINING_ACTIONS, annotate_candidate_action
from hydroautoscientist.search.priority import compute_search_priority
from hydroautoscientist.workflow.task_identity import TaskWorkspaceOwnershipError


ACTIVE_STATUSES = {"created", "active"}
PRUNED_PARENT_STATUSES = {"hard_pruned", "pruned", "stopped", "terminal", "redesign_failed", "failed"}
EXHAUSTED_PARENT_STATUSES = {"subtree_exhausted"}
BLOCKED_PARENT_STATUSES = PRUNED_PARENT_STATUSES | EXHAUSTED_PARENT_STATUSES
ROOT_SWEEP_COMPLETE_STATUSES = {
    "proxy_evaluated",
    "history_evaluated",
    "proxy_equivalent",
    "extended_proxy_evaluated",
    "full_evaluated",
    "fine_tuned",
    "redesigned",
    "subtree_exhausted",
    "pruned",
    "hard_pruned",
    "failed",
}

EXPANDABLE_PARENT_STATUSES = {
    "proxy_evaluated",
    "history_evaluated",
    "proxy_equivalent",
    "extended_proxy_evaluated",
    "full_evaluated",
    "fine_tuned",
    "redesigned",
}
MIN_ROOT_EVIDENCE_BEFORE_DEEP_EXPANSION = 3

_EVALUATION_STAGE_RANK = {
    "static_checked": 1,
    "history_reference_missing_metrics": 1,
    "proxy_evaluated": 2,
    "history_evaluated": 2,
    "proxy_equivalent": 2,
    "subtree_exhausted": 2,
    "extended_proxy_evaluated": 3,
    "full_evaluated": 4,
    "fine_tuned": 4,
}


class SearchTreeManager:
    """Read and update task-level ``search_tree.json`` files."""

    def __init__(self, tree_path: Path, task_id: str):
        self.tree_path = Path(tree_path)
        self.task_id = task_id
        self.tree = self._load_or_create()
        self.tree.setdefault("nodes", {})
        self.tree.setdefault("best_value_node_id", self.tree.get("best_node_id"))
        self.tree.setdefault("best_metric_node_id", None)
        self._refresh_best_node_ids()

    def ensure_root(self, state_id: Optional[str] = None, architecture: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Create the root node if needed and return it."""
        root_id = self.tree.get("root_id") or "root"
        if root_id in self.tree["nodes"]:
            return self.tree["nodes"][root_id]

        now = _now()
        root = {
            "node_id": root_id,
            "node_type": "root",
            "parent_id": None,
            "path_id": "root",
            "iteration": 0,
            "created_iteration": 0,
            "state_id": state_id or f"{self.task_id}_root",
            "action_from_parent": None,
            "architecture": architecture or {},
            "policy_prior": 1.0,
            "value_score": None,
            "value_confidence": None,
            "visit_count": 0,
            "search_priority": None,
            "status": "active",
            "decision": None,
            "evidence_path": None,
            "evaluator_output_path": None,
            "pending_training_actions": [],
            "created_at": now,
            "updated_at": now,
        }
        self.tree["root_id"] = root_id
        self.tree["active_node_id"] = root_id
        self.tree["nodes"][root_id] = root
        return root

    def expand_architecture_hypotheses(
        self,
        *,
        parent_id: str,
        iteration: int,
        state_id: str,
        hypotheses: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Register root-level architecture hypotheses as first-layer search nodes."""
        self.ensure_root()
        if parent_id not in self.tree["nodes"]:
            raise ValueError(f"Unknown parent node: {parent_id}")
        self._ensure_expandable_parent(parent_id, require_child_sweep=True)

        children: List[Dict[str, Any]] = []
        total_trials = self._total_visit_count()
        for index, hypothesis in enumerate(hypotheses or [], start=1):
            hypothesis_id = str(hypothesis.get("hypothesis_id") or hypothesis.get("action_id") or f"h{index}")
            tree_hypothesis_id = str(hypothesis.get("tree_hypothesis_id") or hypothesis_id)
            path_id = str(hypothesis.get("path_id") or f"path_{_slugify(tree_hypothesis_id)}")
            node_id = str(hypothesis.get("node_id") or f"{path_id}_hypothesis")
            now = _now()
            policy_prior = _clamp01(hypothesis.get("policy_prior", 0.0))
            architecture = dict(hypothesis.get("architecture") or {})
            architecture = _normalize_conceptual_name(architecture)
            architecture_metadata = _architecture_display_metadata(architecture)
            architecture_signature = str(
                hypothesis.get("architecture_signature") or architecture_metadata.get("architecture_signature") or ""
            )
            architecture_display_name = str(
                hypothesis.get("architecture_display_name") or architecture_metadata.get("architecture_display_name") or ""
            )
            existing_node = _find_existing_architecture_node(self.tree, architecture)
            if existing_node is not None:
                _record_duplicate_architecture_hypothesis(
                    existing_node,
                    hypothesis=hypothesis,
                    iteration=iteration,
                    state_id=state_id,
                    architecture_signature=architecture_signature,
                    architecture_display_name=architecture_display_name,
                )
                continue
            node_hypothesis = dict(hypothesis)
            node_hypothesis.setdefault("tree_hypothesis_id", tree_hypothesis_id)
            node_hypothesis.setdefault("architecture_signature", architecture_signature)
            node_hypothesis.setdefault("architecture_display_name", architecture_display_name)
            node = {
                "node_id": node_id,
                "node_type": "architecture_hypothesis",
                "parent_id": parent_id,
                "path_id": path_id,
                "iteration": iteration,
                "created_iteration": iteration,
                "state_id": state_id,
                "hypothesis": node_hypothesis,
                "action_from_parent": annotate_candidate_action({
                    "action_id": hypothesis_id,
                    "action_type": "diagnostic_only",
                    "target": "proxy_run",
                    "description": str(hypothesis.get("description") or "evaluate architecture hypothesis with proxy budget"),
                    "policy_prior": policy_prior,
                    "rationale": hypothesis.get("rationale"),
                    "tree_hypothesis_id": tree_hypothesis_id,
                    "architecture_signature": architecture_signature,
                    "architecture_display_name": architecture_display_name,
                }),
                "architecture": architecture,
                "tree_hypothesis_id": tree_hypothesis_id,
                "architecture_signature": architecture_signature,
                "architecture_display_name": architecture_display_name,
                "policy_prior": policy_prior,
                "value_score": None,
                "value_confidence": None,
                "visit_count": 0,
                "search_priority": compute_search_priority(
                    value_score=0.0,
                    policy_prior=policy_prior,
                    path_trials=0,
                    total_trials=total_trials,
                ),
                "status": "created",
                "decision": None,
                "evidence_path": None,
                "evaluator_output_path": None,
                "pending_training_actions": [],
                "created_at": now,
                "updated_at": now,
            }
            self.tree["nodes"][node_id] = node
            children.append(node)

        selected = self.select_next_active_node()
        self.tree["active_node_id"] = selected["node_id"] if selected else self.tree.get("active_node_id")
        self.tree["updated_at"] = _now()
        return children

    def expand_candidate_actions(
        self,
        *,
        parent_id: str,
        path_id: str,
        iteration: int,
        state_id: str,
        architecture: Dict[str, Any],
        candidate_actions: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Register Planner candidate actions as child nodes."""
        self.ensure_root()
        if parent_id not in self.tree["nodes"]:
            raise ValueError(f"Unknown parent node: {parent_id}")
        self._ensure_expandable_parent(parent_id)

        parent_node = self.tree["nodes"][parent_id]
        children: List[Dict[str, Any]] = []
        pending_added = False
        total_trials = self._total_visit_count()
        normalized_architecture = _normalize_conceptual_name(dict(architecture or {}))
        architecture_metadata = _architecture_display_metadata(normalized_architecture)
        architecture_signature = architecture_metadata.get("architecture_signature") or ""
        architecture_display_name = architecture_metadata.get("architecture_display_name") or ""
        for index, action in enumerate(candidate_actions, start=1):
            annotated_action = annotate_candidate_action(action)
            action_id = str(annotated_action.get("action_id") or f"a{index}")
            policy_prior = _clamp01(annotated_action.get("policy_prior", 0.0))
            if annotated_action.get("tree_effect") == "update_current_node":
                pending_action = dict(annotated_action)
                pending_action["action_id"] = action_id
                pending_action["iteration"] = iteration
                pending_action["state_id"] = state_id
                pending_action.setdefault("architecture_signature", architecture_signature)
                pending_action.setdefault("architecture_display_name", architecture_display_name)
                pending_action["search_priority"] = compute_search_priority(
                    value_score=parent_node.get("value_score") or 0.0,
                    policy_prior=policy_prior,
                    path_trials=int(parent_node.get("visit_count") or 0),
                    total_trials=total_trials,
                )
                pending = [
                    item for item in list(parent_node.get("pending_training_actions") or [])
                    if not (
                        str(item.get("action_id") or "") == action_id
                        and int(item.get("iteration") or 0) == iteration
                    )
                ]
                pending.append(pending_action)
                parent_node["pending_training_actions"] = pending
                parent_node["updated_at"] = _now()
                pending_added = True
                continue
            # De-duplication note: see expand_architecture_hypotheses.
            node_id = f"{path_id}_iter_{iteration:03d}_{action_id}"
            now = _now()
            node = {
                "node_id": node_id,
                "node_type": _node_type_for_action(annotated_action),
                "parent_id": parent_id,
                "path_id": path_id,
                "iteration": iteration,
                "created_iteration": iteration,
                "state_id": state_id,
                "action_from_parent": annotated_action,
                "action_family": annotated_action.get("action_family"),
                "tree_effect": annotated_action.get("tree_effect"),
                "architecture": dict(normalized_architecture),
                "architecture_signature": architecture_signature,
                "architecture_display_name": architecture_display_name,
                "policy_prior": policy_prior,
                "value_score": None,
                "value_confidence": None,
                "visit_count": 0,
                "search_priority": compute_search_priority(
                    value_score=0.0,
                    policy_prior=policy_prior,
                    path_trials=0,
                    total_trials=total_trials,
                ),
                "status": "active",
                "decision": None,
                "evidence_path": None,
                "evaluator_output_path": None,
                "created_at": now,
                "updated_at": now,
            }
            self.tree["nodes"][node_id] = node
            children.append(node)

        selected = self.select_next_active_node()
        if selected is not None and (children or pending_added):
            self.tree["active_node_id"] = selected["node_id"]
        self.tree["updated_at"] = _now()
        return children

    def queue_training_action(self, node_id: str, action: Dict[str, Any]) -> Dict[str, Any]:
        """Attach one executable training action to an existing evaluated node."""

        if node_id not in self.tree["nodes"]:
            raise ValueError(f"Unknown search tree node: {node_id}")
        self._ensure_expandable_parent(node_id, require_sibling_sweep=False)
        node = self.tree["nodes"][node_id]
        annotated = annotate_candidate_action(dict(action or {}))
        action_id = str(annotated.get("action_id") or "pending_training")
        pending = [
            item for item in list(node.get("pending_training_actions") or [])
            if str(item.get("action_id") or "") != action_id
        ]
        pending.append(annotated)
        node["pending_training_actions"] = pending
        node["updated_at"] = _now()
        self.tree["updated_at"] = _now()
        return annotated

    def update_node_after_evaluation(
        self,
        node_id: str,
        *,
        evidence_path: Optional[str] = None,
        evaluator_output_path: Optional[str] = None,
        value_score: Optional[float] = None,
        value_confidence: Optional[float] = None,
        metric_snapshot: Optional[Dict[str, Any]] = None,
        decision: Optional[str] = None,
        status: str = "evaluated",
        run_level: Optional[str] = None,
        budget_stage: Optional[str] = None,
        observed_epochs: Optional[int] = None,
        target_full_epochs: Optional[int] = None,
        run_dir: Optional[str] = None,
        iteration: Optional[int] = None,
        failure_attribution: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Attach Experimenter/Evaluator outputs to a node and refresh ranking."""
        if node_id not in self.tree["nodes"]:
            raise ValueError(f"Unknown search tree node: {node_id}")
        node = self.tree["nodes"][node_id]
        current_rank = _status_stage_rank(node.get("status"))
        new_rank = _status_stage_rank(status)
        if current_rank > 0 and new_rank > 0 and new_rank < current_rank:
            ignored = list(node.get("ignored_stage_downgrades") or [])
            ignored.append(
                {
                    "ignored_status": status,
                    "current_status": node.get("status"),
                    "evidence_path": evidence_path,
                    "budget_stage": budget_stage,
                    "run_level": run_level,
                    "ignored_at": _now(),
                }
            )
            node["ignored_stage_downgrades"] = ignored
            node["updated_at"] = _now()
            self.tree["updated_at"] = _now()
            return node
        if evidence_path is not None:
            node["evidence_path"] = evidence_path
        if evaluator_output_path is not None:
            node["evaluator_output_path"] = evaluator_output_path
        if failure_attribution is not None:
            node["failure_attribution"] = dict(failure_attribution)
        if value_score is not None:
            normalized_value = _clamp01(value_score)
            node["last_value_score"] = normalized_value
            previous_best_value = node.get("best_value_score")
            try:
                previous_best_float = float(previous_best_value)
            except (TypeError, ValueError):
                previous_best_float = None
            node["best_value_score"] = (
                max(previous_best_float, normalized_value)
                if previous_best_float is not None
                else normalized_value
            )
            if (
                _is_full_evidence(status=status, run_level=run_level, budget_stage=budget_stage)
                and node.get("value_score") is not None
                and normalized_value < float(node.get("value_score") or 0.0)
            ):
                node["value_score_preserved_from_lower_update"] = True
            else:
                node["value_score"] = normalized_value
        if value_confidence is not None:
            node["value_confidence"] = _clamp01(value_confidence)
        if metric_snapshot is not None:
            new_metrics = dict(metric_snapshot or {})
            node["last_metric_snapshot"] = new_metrics
            current_nse = _node_nse(node)
            new_nse = _metric_nse(new_metrics)
            if (
                _is_full_evidence(status=status, run_level=run_level, budget_stage=budget_stage)
                and current_nse is not None
                and new_nse is not None
                and new_nse < current_nse
            ):
                node["metric_snapshot_preserved_from_lower_update"] = True
            else:
                node["metric_snapshot"] = new_metrics
            best_metrics = node.get("best_metric_snapshot") if isinstance(node.get("best_metric_snapshot"), dict) else {}
            best_nse = _metric_nse(best_metrics)
            if new_nse is not None and (best_nse is None or new_nse >= best_nse):
                node["best_metric_snapshot"] = new_metrics
                if iteration is not None:
                    node["best_evidence_iteration"] = int(iteration)
            if iteration is not None:
                node["last_evidence_iteration"] = int(iteration)
        if decision is not None:
            node["decision"] = decision
        node["status"] = status
        if run_level is not None:
            node["run_level"] = run_level
        if budget_stage is not None:
            node["budget_stage"] = budget_stage
        if observed_epochs is not None:
            node["observed_epochs"] = observed_epochs
        if target_full_epochs is not None:
            node["target_full_epochs"] = target_full_epochs
        if run_dir:
            node["latest_run_dir"] = str(run_dir)
            level = str(run_level or "").strip().lower()
            stage = str(budget_stage or "").strip().lower()
            if level == "full_run" or stage == "full_run" or status in {"full_evaluated", "fine_tuned"}:
                node["full_run_dir"] = str(run_dir)
            elif stage == "extended_proxy_15":
                node["extended_proxy_run_dir"] = str(run_dir)
            elif level == "proxy_run" or stage == "proxy_5":
                node["proxy_run_dir"] = str(run_dir)
        node["visit_count"] = int(node.get("visit_count") or 0) + 1
        node["search_priority"] = compute_search_priority(
            value_score=node.get("value_score") or 0.0,
            policy_prior=node.get("policy_prior") or 0.0,
            path_trials=node["visit_count"],
            total_trials=self._total_visit_count(),
        )
        node["updated_at"] = _now()
        if str(status or "").strip().lower() in PRUNED_PARENT_STATUSES:
            self._prune_descendants_of(
                node_id,
                parent_status=str(status or "").strip().lower(),
            )
        if value_score is not None:
            self._backup_value_to_parents(node, _clamp01(value_score))
        self._refresh_best_node_ids()
        self.refresh_active_priorities()
        next_active = self.select_next_active_node()
        self.tree["active_node_id"] = next_active["node_id"] if next_active else None
        self.tree["updated_at"] = _now()
        return node

    def record_training_attempt(
        self,
        node_id: str,
        *,
        experiment_fingerprint: str,
        training_parameters: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
        experiment_id: Optional[str] = None,
        iteration: Optional[int] = None,
        run_level: Optional[str] = None,
        budget_stage: Optional[str] = None,
        run_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record one executed training configuration on an architecture node."""
        if node_id not in self.tree["nodes"]:
            raise ValueError(f"Unknown search tree node: {node_id}")
        fingerprint = str(experiment_fingerprint or "").strip()
        if not fingerprint:
            raise ValueError("experiment_fingerprint is required")

        node = self.tree["nodes"][node_id]
        attempts = [item for item in list(node.get("training_attempts") or []) if isinstance(item, dict)]
        existing = next(
            (
                item
                for item in attempts
                if str(item.get("experiment_fingerprint") or "").strip() == fingerprint
            ),
            None,
        )
        if existing is not None:
            return existing

        attempt = {
            "experiment_fingerprint": fingerprint,
            "experiment_id": experiment_id,
            "iteration": int(iteration) if iteration is not None else None,
            "training_parameters": dict(training_parameters or {}),
            "metrics": dict(metrics or {}),
            "run_level": run_level,
            "budget_stage": budget_stage,
            "run_dir": str(run_dir) if run_dir else None,
            "created_at": _now(),
        }
        attempt = {key: value for key, value in attempt.items() if value not in (None, "")}
        attempts.append(attempt)
        node["training_attempts"] = attempts
        node["training_attempt_count"] = len(attempts)
        node["last_training_attempt"] = attempt

        best_attempt = node.get("best_training_attempt") if isinstance(node.get("best_training_attempt"), dict) else None
        if best_attempt is None or _training_attempt_rank(attempt) > _training_attempt_rank(best_attempt):
            node["best_training_attempt"] = attempt
            node["best_training_parameters"] = dict(attempt.get("training_parameters") or {})
            node["best_experiment_fingerprint"] = fingerprint

        node["updated_at"] = _now()
        self.tree["updated_at"] = _now()
        return attempt

    def record_blocked_training_attempt(
        self,
        node_id: str,
        *,
        experiment_fingerprint: Optional[str] = None,
        iteration: Optional[int] = None,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record a duplicate block without treating it as a tree visit."""
        if node_id not in self.tree["nodes"]:
            raise ValueError(f"Unknown search tree node: {node_id}")
        node = self.tree["nodes"][node_id]
        fingerprints = [
            str(item)
            for item in list(node.get("blocked_training_fingerprints") or [])
            if str(item or "").strip()
        ]
        fingerprint = str(experiment_fingerprint or "").strip()
        if fingerprint and fingerprint not in fingerprints:
            fingerprints.append(fingerprint)
        event = {
            "experiment_fingerprint": fingerprint or None,
            "iteration": int(iteration) if iteration is not None else None,
            "reason": reason,
            "blocked_at": _now(),
        }
        event = {key: value for key, value in event.items() if value not in (None, "")}
        node["blocked_training_attempt_count"] = int(
            node.get("blocked_training_attempt_count") or 0
        ) + 1
        node["blocked_training_fingerprints"] = fingerprints
        node["last_blocked_training_attempt"] = event
        node["updated_at"] = _now()
        self.tree["updated_at"] = _now()
        return event

    def mark_node_hard_pruned(
        self,
        node_id: str,
        *,
        prune_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Mark a node as hard-pruned by static validation or incompatibility.

        Stage downgrade protection: if the node has already been evaluated at a
        higher stage (proxy_evaluated or above), hard_pruned is NOT applied.
        Hard pruning is only meaningful for nodes that never passed static
        validation; runtime-evaluated nodes should use prune_node_and_select_next.
        """
        if node_id not in self.tree["nodes"]:
            raise ValueError(f"Unknown search tree node: {node_id}")
        node = self.tree["nodes"][node_id]
        current_rank = _status_stage_rank(node.get("status"))
        hard_pruned_rank = _status_stage_rank("hard_pruned")
        # hard_pruned has rank 0 (unlisted in _EVALUATION_STAGE_RANK).
        # Protect any node that has runtime evidence (rank ≥ 1) from being
        # downgraded to hard_pruned — runtime-evaluated nodes should use
        # prune_node_and_select_next instead.
        if current_rank > 0 and (hard_pruned_rank <= 0 or hard_pruned_rank < current_rank):
            ignored = list(node.get("ignored_stage_downgrades") or [])
            ignored.append(
                {
                    "ignored_status": "hard_pruned",
                    "current_status": node.get("status"),
                    "prune_reason": prune_reason,
                    "ignored_at": _now(),
                }
            )
            node["ignored_stage_downgrades"] = ignored
            node["updated_at"] = _now()
            self.tree["updated_at"] = _now()
            return node
        node["status"] = "hard_pruned"
        node["decision"] = node.get("decision") or "prune"
        node["prune_reason"] = prune_reason
        node["updated_at"] = _now()
        self._refresh_best_node_ids()
        selected = self.select_next_active_node()
        self.tree["active_node_id"] = selected["node_id"] if selected else None
        self.tree["updated_at"] = _now()
        return node

    def mark_node_proxy_equivalent(
        self,
        node_id: str,
        *,
        reason: str,
    ) -> Dict[str, Any]:
        """Mark a node as proxy-equivalent without pretending it has runtime evidence.

        Stage downgrade protection: if the node has already been evaluated at a
        higher stage (full_evaluated, fine_tuned), the proxy_equivalent status
        is NOT applied.  The downgrade attempt is logged for diagnostics.
        """
        if node_id not in self.tree["nodes"]:
            raise ValueError(f"Unknown search tree node: {node_id}")
        node = self.tree["nodes"][node_id]
        current_rank = _status_stage_rank(node.get("status"))
        proxy_rank = _status_stage_rank("proxy_equivalent")
        if current_rank > 0 and proxy_rank > 0 and proxy_rank < current_rank:
            ignored = list(node.get("ignored_stage_downgrades") or [])
            ignored.append(
                {
                    "ignored_status": "proxy_equivalent",
                    "current_status": node.get("status"),
                    "reason": reason,
                    "ignored_at": _now(),
                }
            )
            node["ignored_stage_downgrades"] = ignored
            node["updated_at"] = _now()
            self.tree["updated_at"] = _now()
            return node
        node["status"] = "proxy_equivalent"
        node["proxy_equivalent_reason"] = reason
        node["updated_at"] = _now()
        selected = self.select_next_active_node()
        self.tree["active_node_id"] = selected["node_id"] if selected else None
        self.tree["updated_at"] = _now()
        return node

    def mark_node_redesign_failed(
        self,
        node_id: str,
        *,
        failure_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Mark a structural redesign action as infeasible without pruning its parent path."""
        if node_id not in self.tree["nodes"]:
            raise ValueError(f"Unknown search tree node: {node_id}")
        node = self.tree["nodes"][node_id]
        node["status"] = "redesign_failed"
        action = node.get("action_from_parent") if isinstance(node.get("action_from_parent"), dict) else {}
        node["decision"] = node.get("decision") or str(action.get("action_type") or "local_redesign")
        node["failure_reason"] = failure_reason
        node["updated_at"] = _now()
        selected = self.select_next_active_node()
        self.tree["active_node_id"] = selected["node_id"] if selected else None
        self.tree["updated_at"] = _now()
        return node

    def record_failed_redesign_action(
        self,
        node_id: str,
        *,
        action: Dict[str, Any],
        failure_reason: Optional[str] = None,
        planner_error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record an infeasible virtual redesign action without failing the source node."""
        if node_id not in self.tree["nodes"]:
            raise ValueError(f"Unknown search tree node: {node_id}")
        node = self.tree["nodes"][node_id]
        failed_actions = list(node.get("failed_redesign_actions") or [])
        failed_actions.append(
            {
                "action": dict(action or {}),
                "failure_reason": failure_reason,
                "planner_error": planner_error,
                "failed_at": _now(),
            }
        )
        node["failed_redesign_actions"] = failed_actions
        node["updated_at"] = _now()
        selected = self.select_next_active_node()
        self.tree["active_node_id"] = selected["node_id"] if selected else None
        self.tree["updated_at"] = _now()
        return node

    def refresh_active_priorities(self) -> None:
        """Recompute priorities for active nodes before choosing the next action."""
        total_trials = self._total_visit_count()
        for node in self._active_non_root_nodes():
            policy_prior = float(node.get("policy_prior") or 0.0)
            pending_priors = [
                float(action.get("policy_prior") or 0.0)
                for action in node.get("pending_training_actions") or []
            ]
            if pending_priors:
                policy_prior = max(policy_prior, max(pending_priors))
            node["search_priority"] = compute_search_priority(
                value_score=node.get("value_score") or 0.0,
                policy_prior=policy_prior,
                path_trials=int(node.get("visit_count") or 0),
                total_trials=total_trials,
            )
            node["updated_at"] = _now()

    def _backup_value_to_parents(self, node: Dict[str, Any], value_score: float) -> None:
        parent_id = node.get("parent_id")
        while parent_id:
            parent = self.tree["nodes"].get(parent_id)
            if not parent:
                break
            parent["visit_count"] = int(parent.get("visit_count") or 0) + 1
            parent["backed_up_value_sum"] = round(float(parent.get("backed_up_value_sum") or 0.0) + value_score, 6)
            parent["value_score"] = round(parent["backed_up_value_sum"] / parent["visit_count"], 6)
            parent["updated_at"] = _now()
            parent_id = parent.get("parent_id")

    def prune_node_and_select_next(
        self,
        node_id: str,
        *,
        prune_reason: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Mark one node pruned and move active_node_id to the next candidate."""
        if node_id not in self.tree["nodes"]:
            raise ValueError(f"Unknown search tree node: {node_id}")
        node = self.tree["nodes"][node_id]
        node["status"] = "pruned"
        node["decision"] = node.get("decision") or "prune"
        node["prune_reason"] = prune_reason
        node["updated_at"] = _now()
        self._prune_descendants_of(node_id, parent_reason=prune_reason)
        self._refresh_best_node_ids()

        next_active = self._select_active_non_root()
        if next_active is None:
            self.tree["active_node_id"] = None
            self.tree["status"] = "exhausted"
        else:
            self.tree["active_node_id"] = next_active["node_id"]
            self.tree["status"] = "active"
        self.tree["updated_at"] = _now()
        return next_active

    def stop_node(self, node_id: str, *, stop_reason: Optional[str] = None) -> Dict[str, Any]:
        """Mark one node as the terminal search decision."""
        if node_id not in self.tree["nodes"]:
            raise ValueError(f"Unknown search tree node: {node_id}")
        node = self.tree["nodes"][node_id]
        node["status"] = "stopped"
        node["decision"] = "stop"
        node["stop_reason"] = stop_reason
        node["updated_at"] = _now()
        self._refresh_best_node_ids()
        self.tree["active_node_id"] = None
        self.tree["status"] = "stopped"
        self.tree["updated_at"] = _now()
        return node

    def mark_subtree_exhausted(
        self,
        node_id: str,
        *,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Mark a fully explored subtree as inactive without pruning evidence.

        Exhaustion means Navigator has finished comparing the node's current
        child sweep and found no worthwhile improvement. The node and its
        descendants should no longer compete with unexplored branches, but
        their proxy/full-run evidence remains intact for reports and memory.
        """
        if node_id not in self.tree["nodes"]:
            raise ValueError(f"Unknown search tree node: {node_id}")
        node = self.tree["nodes"][node_id]
        if not self._node_proxy_sweep_completed(node_id):
            raise ValueError(f"Cannot mark subtree exhausted before child proxy sweep completed: {node_id}")
        node["status"] = "subtree_exhausted"
        node["decision"] = node.get("decision") or "backtrack"
        node["exhausted_reason"] = reason
        node["pending_training_actions"] = []
        node["updated_at"] = _now()
        selected = self.select_next_active_node()
        self.tree["active_node_id"] = selected["node_id"] if selected else None
        self.tree["status"] = "active" if selected else "exhausted"
        self.tree["updated_at"] = _now()
        return node

    def select_next_active_node(self) -> Optional[Dict[str, Any]]:
        """Return the next search node while preserving recursive subtree sweeps.

        Every architecture subtree is explored in the same order: first give
        each sibling child proxy evidence, then allow promotions or deeper
        descendants.  This prevents a single promising child from hiding its
        unevaluated siblings and keeps pruning local to comparable variants.
        """
        self.refresh_active_priorities()
        proxy_sweep_node = self._select_next_incomplete_proxy_sweep_node()
        if proxy_sweep_node is not None:
            return proxy_sweep_node

        promotion_obligations = [
            node for node in self._active_non_root_nodes()
            if any(
                bool(action.get("promotion_obligation"))
                for action in node.get("pending_training_actions") or []
                if isinstance(action, dict)
            )
        ]
        if promotion_obligations:
            return max(
                promotion_obligations,
                key=lambda node: float(node.get("search_priority") or 0.0),
            )

        active = self._active_non_root_nodes()
        if not active:
            root = self.tree["nodes"].get(self.tree.get("root_id"))
            return root if root and root.get("status") in ACTIVE_STATUSES else None
        created_structural = [
            node for node in active
            if str(node.get("status") or "") in ACTIVE_STATUSES
            and int(node.get("visit_count") or 0) == 0
            and str(node.get("node_type") or "") in {"architecture_redesign", "architecture_hypothesis"}
        ]
        if created_structural:
            return max(created_structural, key=lambda node: float(node.get("search_priority") or 0.0))
        return max(active, key=lambda node: float(node.get("search_priority") or 0.0))

    def select_next_route(self) -> Optional[Dict[str, Any]]:
        """Return the single authoritative next route for the search workflow.

        The route keeps subtree ordering explicit while allowing a high-value
        root child to expand once a minimum root-layer evidence set exists.
        Navigator and Evaluator can still provide scores and action priors, but
        they must execute inside this route contract instead of bypassing it.
        """
        self.refresh_active_priorities()

        proxy_sweep_node = self._select_next_incomplete_proxy_sweep_node()
        if proxy_sweep_node is not None:
            expansion_override = self._select_structure_expansion_override(proxy_sweep_node)
            if expansion_override is not None:
                return self._route_for_node(
                    expansion_override,
                    route="planner",
                    phase="expand",
                    reason="expand_best_leaf_after_root_evidence",
                    default_action_type="local_redesign",
                )
            return self._route_for_node(
                proxy_sweep_node,
                route="experimenter",
                phase="sweep",
                reason="pending_proxy_sweep",
                default_action_type="diagnostic_only",
            )

        promotion_nodes = [
            node for node in self._active_non_root_nodes()
            if any(
                bool(action.get("promotion_obligation"))
                for action in node.get("pending_training_actions") or []
                if isinstance(action, dict)
            )
        ]
        if promotion_nodes:
            node = max(promotion_nodes, key=lambda item: float(item.get("search_priority") or 0.0))
            return self._route_for_node(
                node,
                route="experimenter",
                phase="promote",
                reason="promotion_obligation",
            )

        expandable_leaves = [
            node for node in self._active_non_root_nodes()
            if self._node_can_expand_as_subtree_root(node)
        ]
        if expandable_leaves:
            node = max(
                expandable_leaves,
                key=lambda item: (
                    float(item.get("value_score") or 0.0),
                    float(item.get("search_priority") or 0.0),
                    _node_nse(item) if _node_nse(item) is not None else float("-inf"),
                ),
            )
            return self._route_for_node(
                node,
                route="planner",
                phase="expand",
                reason="expand_best_leaf",
                default_action_type="local_redesign",
            )

        selected = self.select_next_active_node()
        if selected is None:
            return None
        if selected.get("node_id") == self.tree.get("root_id") and not selected.get("pending_training_actions"):
            return {
                "route": "stop",
                "phase": "complete",
                "reason": "search_tree_exhausted",
                "node_id": selected.get("node_id"),
                "parent_id": selected.get("parent_id"),
                "path_id": selected.get("path_id"),
                "architecture": dict(selected.get("architecture") or {}),
                "action": {"action_type": "stop", "action_id": "search_tree_exhausted"},
            }
        action = self._route_action_for_node(selected)
        action_type = str((action or {}).get("action_type") or "").strip().lower()
        if action_type in TRAINING_ACTIONS:
            route = "experimenter"
            phase = "train"
        elif action_type in STRUCTURE_ACTIONS:
            route = "planner"
            phase = "expand"
        elif action_type in TERMINAL_ACTIONS:
            route = "stop"
            phase = "terminal"
        else:
            route = "experimenter"
            phase = "train"
        return self._route_for_node(
            selected,
            route=route,
            phase=phase,
            reason="selected_active_node",
            default_action_type=action_type or None,
        )

    def select_uniform_route(self, selection_key: str) -> Optional[Dict[str, Any]]:
        """Select a legal route without using value or policy-prior rankings.

        The hash key makes selection reproducible while each eligible node or
        action has equal probability under a uniformly sampled key.
        """

        self.refresh_active_priorities()
        proxy_candidates = self._uniform_incomplete_proxy_candidates()
        if proxy_candidates:
            node = self._stable_uniform_node(
                proxy_candidates,
                selection_key,
                "proxy_sweep",
            )
            return self._uniform_route_for_node(
                node,
                selection_key=selection_key,
                route="experimenter",
                phase="sweep",
                reason="uniform_pending_proxy_sweep",
                default_action_type="diagnostic_only",
            )

        promotion_nodes = [
            node
            for node in self._active_non_root_nodes()
            if any(
                bool(action.get("promotion_obligation"))
                for action in node.get("pending_training_actions") or []
                if isinstance(action, dict)
            )
        ]
        if promotion_nodes:
            node = self._stable_uniform_node(
                promotion_nodes,
                selection_key,
                "promotion_node",
            )
            actions = [
                annotate_candidate_action(dict(action))
                for action in node.get("pending_training_actions") or []
                if isinstance(action, dict) and action.get("promotion_obligation")
            ]
            action = self._stable_uniform_action(actions, selection_key, "promotion_action")
            return self._route_for_node(
                node,
                route="experimenter",
                phase="promote",
                reason="uniform_promotion_obligation",
                action_override=action,
            )

        expandable = [
            node
            for node in self._active_non_root_nodes()
            if self._node_can_expand_as_subtree_root(node)
        ]
        if expandable:
            node = self._stable_uniform_node(expandable, selection_key, "expandable_leaf")
            return self._uniform_route_for_node(
                node,
                selection_key=selection_key,
                route="planner",
                phase="expand",
                reason="uniform_expandable_leaf",
                default_action_type="local_redesign",
            )

        active = self._active_non_root_nodes()
        if not active:
            root = self.tree["nodes"].get(self.tree.get("root_id"))
            if root is None:
                return None
            return {
                "route": "stop",
                "phase": "complete",
                "reason": "search_tree_exhausted",
                "node_id": root.get("node_id"),
                "parent_id": root.get("parent_id"),
                "path_id": root.get("path_id"),
                "architecture": dict(root.get("architecture") or {}),
                "action": {"action_type": "stop", "action_id": "search_tree_exhausted"},
            }

        node = self._stable_uniform_node(active, selection_key, "active_node")
        actions = [
            annotate_candidate_action(dict(action))
            for action in node.get("pending_training_actions") or []
            if isinstance(action, dict) and action.get("action_type")
        ]
        action = (
            self._stable_uniform_action(actions, selection_key, "active_action")
            if actions
            else annotate_candidate_action(dict(node.get("action_from_parent") or {}))
        )
        action_type = str((action or {}).get("action_type") or "").strip().lower()
        if action_type in STRUCTURE_ACTIONS:
            route, phase = "planner", "expand"
        elif action_type in TERMINAL_ACTIONS:
            route, phase = "stop", "terminal"
        else:
            route, phase = "experimenter", "train"
        return self._route_for_node(
            node,
            route=route,
            phase=phase,
            reason="uniform_active_node",
            default_action_type=action_type or "diagnostic_only",
            action_override=action,
        )

    def select_uniform_closeout_route(self, selection_key: str) -> Dict[str, Any]:
        """Uniform counterpart of the promotion-only close-out selector."""

        candidates: List[tuple[Dict[str, Any], Dict[str, Any]]] = []
        for node in self._active_non_root_nodes():
            for raw_action in node.get("pending_training_actions") or []:
                if not isinstance(raw_action, dict) or not raw_action.get("promotion_obligation"):
                    continue
                action = annotate_candidate_action(dict(raw_action))
                if str(action.get("action_type") or "").strip().lower() in TRAINING_ACTIONS:
                    candidates.append((node, action))
        if not candidates:
            if self._has_full_evaluated_candidate():
                return self.select_closeout_route()
            finalization_candidates = self._closeout_finalization_candidates()
            if not finalization_candidates:
                return self.select_closeout_route()
            node = self._stable_uniform_node(
                finalization_candidates,
                selection_key,
                "closeout_force_full_run",
            )
            return self._route_for_node(
                node,
                route="experimenter",
                phase="closeout",
                reason="uniform_closeout_force_full_run",
                action_override=self._closeout_full_run_action(node),
            )

        ordered = sorted(
            candidates,
            key=lambda item: (
                str(item[0].get("node_id") or ""),
                str(item[1].get("action_id") or ""),
            ),
        )
        index = self._uniform_index(selection_key, "closeout", len(ordered))
        node, action = ordered[index]
        return {
            "route": "experimenter",
            "phase": "closeout",
            "reason": "uniform_closeout_promotion_obligation",
            "node_id": node.get("node_id"),
            "parent_id": node.get("parent_id"),
            "path_id": node.get("path_id"),
            "node_type": node.get("node_type"),
            "architecture": dict(node.get("architecture") or {}),
            "action": action,
            "search_priority": node.get("search_priority"),
            "value_score": node.get("value_score"),
        }

    def _uniform_incomplete_proxy_candidates(self) -> List[Dict[str, Any]]:
        root_id = self.tree.get("root_id") or "root"
        candidates: List[tuple[int, Dict[str, Any]]] = []
        for parent in self.tree["nodes"].values():
            parent_id = str(parent.get("node_id") or "")
            if not parent_id or str(parent.get("status") or "") in BLOCKED_PARENT_STATUSES:
                continue
            if self._has_blocked_ancestor(parent):
                continue
            if parent_id != root_id and str(parent.get("status") or "") not in EXPANDABLE_PARENT_STATUSES:
                continue
            for child in self._children_of(parent_id):
                if str(child.get("status") or "") in ROOT_SWEEP_COMPLETE_STATUSES:
                    continue
                if not self._node_is_active_candidate(child):
                    continue
                candidates.append((self._node_depth(parent), child))
        if not candidates:
            return []
        shallowest = min(depth for depth, _ in candidates)
        return [node for depth, node in candidates if depth == shallowest]

    def _uniform_route_for_node(
        self,
        node: Dict[str, Any],
        *,
        selection_key: str,
        route: str,
        phase: str,
        reason: str,
        default_action_type: str,
    ) -> Dict[str, Any]:
        actions = [
            annotate_candidate_action(dict(action))
            for action in node.get("pending_training_actions") or []
            if isinstance(action, dict) and action.get("action_type")
        ]
        action = (
            self._stable_uniform_action(actions, selection_key, reason)
            if actions
            else None
        )
        return self._route_for_node(
            node,
            route=route,
            phase=phase,
            reason=reason,
            default_action_type=default_action_type,
            action_override=action,
        )

    def _stable_uniform_node(
        self,
        nodes: List[Dict[str, Any]],
        selection_key: str,
        label: str,
    ) -> Dict[str, Any]:
        ordered = sorted(nodes, key=lambda node: str(node.get("node_id") or ""))
        return ordered[self._uniform_index(selection_key, label, len(ordered))]

    def _stable_uniform_action(
        self,
        actions: List[Dict[str, Any]],
        selection_key: str,
        label: str,
    ) -> Dict[str, Any]:
        ordered = sorted(actions, key=lambda action: str(action.get("action_id") or ""))
        return ordered[self._uniform_index(selection_key, label, len(ordered))]

    @staticmethod
    def _uniform_index(selection_key: str, label: str, size: int) -> int:
        if size <= 0:
            raise ValueError("uniform selection requires at least one candidate")
        digest = hashlib.sha256(f"{selection_key}|{label}".encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % size

    def select_existing_graph_tuning_route(
        self, *, graph_opportunities: Dict[str, int], max_epochs: int,
        selection_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Close structural exploration while keeping budgeted parameter search open.

        Only already executed, valid, non-pruned graphs are eligible. Ranking
        reuses the ordinary value/exploration priority; no new graph is created.
        """
        candidates = [
            node for node in self.tree["nodes"].values()
            if node.get("status") not in BLOCKED_PARENT_STATUSES
            and not self._has_blocked_ancestor(node)
            and graph_opportunities.get(architecture_graph_hash(node.get("architecture") or {}), 0) > 0
            and _is_full_evidence(status=node.get("status"), run_level=node.get("run_level"),
                                  budget_stage=node.get("budget_stage"))
            and _node_nse(node) is not None
            and not node.get("fine_tune_space_exhausted")
        ]
        # Unseen siblings no longer block tuning once structural exploration
        # is closed. Refresh the same priority formula for these eligible nodes.
        for node in candidates:
            node["search_priority"] = compute_search_priority(
                value_score=node.get("value_score") or 0.0,
                policy_prior=float(node.get("policy_prior") or 0.0),
                path_trials=int(node.get("visit_count") or 0),
                total_trials=self._total_visit_count(),
            )
        if not candidates:
            return self._closeout_stop_route(
                reason="comparison_no_eligible_tuning_candidates",
                description="No executed graph has remaining valid tuning candidates",
            )
        node = (self._stable_uniform_node(candidates, selection_key, "existing_graph_tuning")
                if selection_key is not None else max(
                    candidates, key=lambda n: (float(n.get("search_priority") or 0),
                                               float(n.get("value_score") or 0), str(n["node_id"]))))
        return self._route_for_node(
            node, route="experimenter", phase="tune_existing",
            reason="structure_limit_reached_training_budget_remaining",
            action_override={"action_id": "comparison_existing_graph_tuning", "action_type": "fine_tune",
                             "constraints": {"level": "full_run", "budget_stage": "full_run",
                                             "max_epochs": max_epochs}},
        )

    def select_closeout_route(self) -> Dict[str, Any]:
        """Return a promotion/finalization route after exploration closes.

        Queued promotion obligations remain first priority. If none exist and
        no candidate has full-run evidence, close-out directly promotes the
        highest-priority evaluated candidate to full training. Structural
        expansion and unseen siblings remain disabled.
        """

        self.refresh_active_priorities()
        candidates: List[tuple[Dict[str, Any], Dict[str, Any]]] = []
        for node in self._active_non_root_nodes():
            for raw_action in node.get("pending_training_actions") or []:
                if not isinstance(raw_action, dict) or not raw_action.get("promotion_obligation"):
                    continue
                action = annotate_candidate_action(dict(raw_action))
                action_type = str(action.get("action_type") or "").strip().lower()
                if action_type not in TRAINING_ACTIONS:
                    continue
                candidates.append((node, action))

        if candidates:
            node, action = max(
                candidates,
                key=lambda item: (
                    float(item[0].get("search_priority") or 0.0),
                    float(item[1].get("search_priority") or 0.0),
                    float(item[1].get("policy_prior") or 0.0),
                    float(item[0].get("value_score") or 0.0),
                    _node_nse(item[0]) if _node_nse(item[0]) is not None else float("-inf"),
                    str(item[1].get("action_id") or ""),
                ),
            )
            return {
                "route": "experimenter",
                "phase": "closeout",
                "reason": "closeout_promotion_obligation",
                "node_id": node.get("node_id"),
                "parent_id": node.get("parent_id"),
                "path_id": node.get("path_id"),
                "node_type": node.get("node_type"),
                "architecture": dict(node.get("architecture") or {}),
                "action": action,
                "search_priority": node.get("search_priority"),
                "value_score": node.get("value_score"),
            }

        if self._has_full_evaluated_candidate():
            return self._closeout_stop_route(
                reason="closeout_full_run_available",
                description="close-out found current full-run evidence",
            )

        finalization_candidates = self._closeout_finalization_candidates()
        if finalization_candidates:
            node = max(
                finalization_candidates,
                key=lambda item: (
                    float(item.get("search_priority") or 0.0),
                    float(item.get("value_score") or 0.0),
                    _status_stage_rank(item.get("status")),
                    _node_nse(item) if _node_nse(item) is not None else float("-inf"),
                    str(item.get("node_id") or ""),
                ),
            )
            return self._route_for_node(
                node,
                route="experimenter",
                phase="closeout",
                reason="closeout_force_full_run",
                action_override=self._closeout_full_run_action(node),
            )

        return self._closeout_stop_route(
            reason="closeout_no_pending_promotions",
            description="close-out has no evaluated candidate eligible for full training",
        )

    def _has_full_evaluated_candidate(self) -> bool:
        return any(
            node.get("node_id") != self.tree.get("root_id")
            and _is_full_evidence(
                status=node.get("status"),
                run_level=node.get("run_level"),
                budget_stage=node.get("budget_stage"),
            )
            for node in self.tree["nodes"].values()
            if isinstance(node, dict)
        )

    def _closeout_finalization_candidates(self) -> List[Dict[str, Any]]:
        candidates = [
            node
            for node in self.tree["nodes"].values()
            if isinstance(node, dict)
            and node.get("node_id") != self.tree.get("root_id")
            and isinstance(node.get("architecture"), dict)
            and bool(node.get("architecture"))
            and not _is_full_evidence(
                status=node.get("status"),
                run_level=node.get("run_level"),
                budget_stage=node.get("budget_stage"),
            )
            and (
                _node_has_valid_evaluation(node)
                or _node_nse(node) is not None
                or node.get("value_score") is not None
            )
        ]
        active = [
            node for node in candidates
            if not _is_negative_node(node) and not self._has_blocked_ancestor(node)
        ]
        if active:
            return active
        unrecoverable = {"hard_pruned", "failed", "redesign_failed", "terminal", "stopped"}
        return [
            node for node in candidates
            if str(node.get("status") or "").strip().lower() not in unrecoverable
            and not self._has_blocked_ancestor(node)
        ]

    @staticmethod
    def _closeout_full_run_action(node: Dict[str, Any]) -> Dict[str, Any]:
        constraints: Dict[str, Any] = {
            "level": "full_run",
            "budget_stage": "full_run",
            "closeout_forced_full_run": True,
        }
        run_dir = str(node.get("latest_run_dir") or "").strip()
        if run_dir:
            constraints["resume_run_dir"] = run_dir
            constraints["stage_promotion_continuation"] = True
        target_epochs = node.get("target_full_epochs")
        if target_epochs is not None:
            constraints["max_epochs"] = int(target_epochs)
        return annotate_candidate_action(
            {
                "action_id": "closeout_promote_full_run",
                "action_type": "adjust_training_budget",
                "target_component": "experiment_budget",
                "description": "finalize the best evaluated candidate with full training",
                "policy_prior": 1.0,
                "tree_effect": "update_current_node",
                "promotion_obligation": True,
                "constraints": constraints,
            }
        )

    def _closeout_stop_route(self, *, reason: str, description: str) -> Dict[str, Any]:
        root = self.tree["nodes"].get(self.tree.get("root_id")) or {}
        return {
            "route": "stop",
            "phase": "closeout",
            "reason": reason,
            "node_id": root.get("node_id") or self.tree.get("root_id"),
            "parent_id": None,
            "path_id": root.get("path_id") or "root",
            "node_type": root.get("node_type") or "root",
            "architecture": dict(root.get("architecture") or {}),
            "action": {
                "action_id": reason,
                "action_type": "stop",
                "description": description,
            },
        }

    def _node_can_expand_as_subtree_root(
        self,
        node: Dict[str, Any],
        *,
        allow_incomplete_parent_sweep: bool = False,
    ) -> bool:
        node_id = str(node.get("node_id") or "")
        if not node_id or node_id == self.tree.get("root_id"):
            return False
        if str(node.get("status") or "") not in EXPANDABLE_PARENT_STATUSES:
            return False
        if self._children_of(node_id):
            return False
        parent_id = node.get("parent_id")
        if parent_id and not allow_incomplete_parent_sweep and not self._node_proxy_sweep_completed(str(parent_id)):
            return False
        if self._has_blocked_ancestor(node):
            return False
        return True

    def _select_structure_expansion_override(self, proxy_sweep_node: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        root_id = str(self.tree.get("root_id") or "root")
        parent_id = str(proxy_sweep_node.get("parent_id") or "")
        if parent_id != root_id:
            return None
        completed_root_children = [
            child
            for child in self._children_of(root_id, node_types={"architecture_hypothesis"})
            if str(child.get("status") or "") in ROOT_SWEEP_COMPLETE_STATUSES
        ]
        if len(completed_root_children) < MIN_ROOT_EVIDENCE_BEFORE_DEEP_EXPANSION:
            return None

        candidates = [
            node
            for node in self.tree["nodes"].values()
            if isinstance(node, dict)
            and node.get("node_id") != self.tree.get("root_id")
            and self._node_requests_structure_expansion(node)
            and self._node_can_expand_as_subtree_root(node, allow_incomplete_parent_sweep=True)
        ]
        if not candidates:
            return None
        return max(
            candidates,
            key=lambda item: (
                float(item.get("value_score") or 0.0),
                float(item.get("search_priority") or 0.0),
                _node_nse(item) if _node_nse(item) is not None else float("-inf"),
            ),
        )

    def _node_requests_structure_expansion(self, node: Dict[str, Any]) -> bool:
        decision = str(node.get("decision") or "").strip().lower()
        if decision in {"redesign", "local_redesign", "global_redesign", "add_physics_constraint"}:
            return True
        action = node.get("action_from_parent") if isinstance(node.get("action_from_parent"), dict) else {}
        if str((action or {}).get("action_type") or "").strip().lower() in STRUCTURE_ACTIONS:
            return True
        return any(
            str((item or {}).get("action_type") or "").strip().lower() in STRUCTURE_ACTIONS
            for item in node.get("pending_training_actions") or []
            if isinstance(item, dict)
        )

    def _route_for_node(
        self,
        node: Dict[str, Any],
        *,
        route: str,
        phase: str,
        reason: str,
        default_action_type: Optional[str] = None,
        action_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        action = (
            annotate_candidate_action(dict(action_override))
            if isinstance(action_override, dict) and action_override.get("action_type")
            else self._route_action_for_node(node, default_action_type=default_action_type)
        )
        return {
            "route": route,
            "phase": phase,
            "reason": reason,
            "node_id": node.get("node_id"),
            "parent_id": node.get("parent_id"),
            "path_id": node.get("path_id"),
            "node_type": node.get("node_type"),
            "architecture": dict(node.get("architecture") or {}),
            "action": action,
            "search_priority": node.get("search_priority"),
            "value_score": node.get("value_score"),
        }

    def _route_action_for_node(
        self,
        node: Dict[str, Any],
        *,
        default_action_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        default_type = str(default_action_type or "").strip().lower()
        pending_actions = [
            annotate_candidate_action(dict(action))
            for action in node.get("pending_training_actions") or []
            if isinstance(action, dict) and action.get("action_type")
        ]
        if pending_actions:
            return max(
                pending_actions,
                key=lambda action: (
                    float(action.get("search_priority") or 0.0),
                    float(action.get("policy_prior") or 0.0),
                    str(action.get("action_id") or ""),
                ),
            )

        action = node.get("action_from_parent")
        annotated_action = annotate_candidate_action(dict(action)) if isinstance(action, dict) and action.get("action_type") else {}
        annotated_type = str(annotated_action.get("action_type") or "").strip().lower()
        if default_type in STRUCTURE_ACTIONS and annotated_type not in STRUCTURE_ACTIONS:
            return self._default_route_action(node, default_type)
        if default_type in TERMINAL_ACTIONS and annotated_type not in TERMINAL_ACTIONS:
            return self._default_route_action(node, default_type)
        if annotated_action:
            return annotated_action
        return self._default_route_action(node, default_type or "diagnostic_only")

    def _default_route_action(self, node: Dict[str, Any], action_type: str) -> Dict[str, Any]:
        return annotate_candidate_action(
            {
                "action_id": f"{action_type}_{node.get('node_id') or 'node'}",
                "action_type": action_type,
                "policy_prior": node.get("policy_prior") or 0.0,
                "description": f"search-tree route action for {node.get('node_id') or 'node'}",
            }
        )

    def root_proxy_sweep_completed(self) -> bool:
        """Return whether every root architecture hypothesis has proxy evidence."""
        return self._node_proxy_sweep_completed(
            self.tree.get("root_id", "root"),
            node_types={"architecture_hypothesis"},
            require_all=True,
        )

    def _select_proxy_sweep_node_for_parent(
        self,
        parent_id: str,
        *,
        node_types: Optional[set[str]] = None,
        require_active_candidate: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Return the next child of *parent_id* that still needs proxy evaluation."""
        children = self._children_of(parent_id, node_types=node_types)
        if not children:
            return None
        for node in children:
            if str(node.get("status") or "") in ROOT_SWEEP_COMPLETE_STATUSES:
                continue
            if require_active_candidate and not self._node_is_active_candidate(node):
                continue
            return node
        return None

    def select_next_root_proxy_sweep_node(self) -> Optional[Dict[str, Any]]:
        """Backward-compatible wrapper — only checks architecture_hypothesis nodes."""
        return self._select_proxy_sweep_node_for_parent(
            self.tree.get("root_id", "root"),
            node_types={"architecture_hypothesis"},
        )

    def select_next_incomplete_proxy_sweep_node(self) -> Optional[Dict[str, Any]]:
        """Return the next node that must receive proxy evidence before deeper expansion."""
        return self._select_next_incomplete_proxy_sweep_node()

    def _select_next_incomplete_proxy_sweep_node(self) -> Optional[Dict[str, Any]]:
        """Return the shallowest unevaluated child from any active subtree sweep."""
        root_id = self.tree.get("root_id") or "root"
        candidates: List[tuple[int, int, float, Dict[str, Any]]] = []
        for parent in self.tree["nodes"].values():
            parent_id = str(parent.get("node_id") or "")
            if not parent_id:
                continue
            if str(parent.get("status") or "") in BLOCKED_PARENT_STATUSES:
                continue
            if self._has_blocked_ancestor(parent):
                continue
            if parent_id != root_id and str(parent.get("status") or "") not in EXPANDABLE_PARENT_STATUSES:
                continue
            next_child = self._select_proxy_sweep_node_for_parent(parent_id, require_active_candidate=True)
            if next_child is None or not self._node_is_active_candidate(next_child):
                continue
            candidates.append(
                (
                    self._node_depth(parent),
                    int(next_child.get("created_iteration") or next_child.get("iteration") or 0),
                    -float(next_child.get("search_priority") or 0.0),
                    next_child,
                )
            )
        if not candidates:
            return None
        return min(candidates, key=lambda item: (item[0], item[1], item[2], str(item[3].get("node_id") or "")))[3]

    def _node_depth(self, node: Dict[str, Any]) -> int:
        depth = 0
        parent_id = node.get("parent_id")
        seen: set[str] = set()
        while parent_id:
            parent_key = str(parent_id)
            if parent_key in seen:
                break
            seen.add(parent_key)
            parent = self.tree["nodes"].get(parent_id) or self.tree["nodes"].get(parent_key)
            if not parent:
                break
            depth += 1
            parent_id = parent.get("parent_id")
        return depth

    def _select_active_non_root(self) -> Optional[Dict[str, Any]]:
        active = self._active_non_root_nodes()
        if not active:
            return None
        return max(active, key=lambda node: float(node.get("search_priority") or 0.0))

    def _active_non_root_nodes(self) -> List[Dict[str, Any]]:
        return [
            node for node in self.tree["nodes"].values()
            if node.get("node_id") != self.tree.get("root_id") and self._node_is_active_candidate(node)
        ]

    def _node_is_active_candidate(self, node: Dict[str, Any]) -> bool:
        status = str(node.get("status") or "")
        if status in BLOCKED_PARENT_STATUSES:
            return False
        if self._has_blocked_ancestor(node):
            return False
        if status in ACTIVE_STATUSES:
            return True
        decision = str(node.get("decision") or "")
        if status in {"static_checked", "history_reference_missing_metrics"}:
            return decision in {"request_diagnostic", "request_proxy_run", "continue_fine_tune", "promote_budget"}
        if node.get("pending_training_actions"):
            return True
        if (
            node.get("node_type") == "architecture_hypothesis"
            and status in {
                "proxy_evaluated",
                "history_evaluated",
                "proxy_equivalent",
                "extended_proxy_evaluated",
                "fine_tuned",
                "redesigned",
                "full_evaluated",
            }
        ):
            parent_id = node.get("parent_id")
            if parent_id and not self._node_proxy_sweep_completed(str(parent_id)):
                return False
            node_id = str(node.get("node_id") or "")
            if node_id and self._children_of(node_id):
                return False
            return True
        return False

    def _incomplete_proxy_sweep_children(
        self,
        parent_id: str,
        *,
        node_types: Optional[set[str]] = None,
    ) -> List[Dict[str, Any]]:
        return [
            child
            for child in self._children_of(parent_id, node_types=node_types)
            if str(child.get("status") or "") not in ROOT_SWEEP_COMPLETE_STATUSES
        ]

    def _proxy_sweep_blocker_summary(self, parent_id: str) -> str:
        incomplete = self._incomplete_proxy_sweep_children(parent_id)
        if not incomplete:
            return ""
        snippets = []
        for child in incomplete[:5]:
            snippets.append(
                f"{child.get('node_id') or '-'}"
                f"(status={child.get('status') or '-'}, type={child.get('node_type') or '-'})"
            )
        remaining = len(incomplete) - len(snippets)
        suffix = f"; +{remaining} more" if remaining > 0 else ""
        return "; incomplete_siblings=" + ", ".join(snippets) + suffix

    def _ensure_expandable_parent(self, parent_id: str, *, require_sibling_sweep: bool = True, require_child_sweep: bool = False) -> None:
        parent = self.tree["nodes"].get(parent_id) or {}
        root_id = self.tree.get("root_id") or "root"
        status = str(parent.get("status") or "")
        if status in BLOCKED_PARENT_STATUSES:
            raise ValueError(f"Cannot expand pruned search node: {parent_id} (status={status})")
        if self._has_blocked_ancestor(parent):
            raise ValueError(f"Cannot expand under pruned ancestor: {parent_id}")
        if require_child_sweep and self._children_of(parent_id) and not self._node_proxy_sweep_completed(parent_id):
            raise ValueError(f"Cannot expand search node before current child proxy sweep completed: {parent_id}{self._proxy_sweep_blocker_summary(parent_id)}")
        if parent_id == root_id:
            return
        if status not in EXPANDABLE_PARENT_STATUSES:
            raise ValueError(f"Cannot expand unevaluated search node: {parent_id} (status={status})")
        sibling_parent_id = parent.get("parent_id")
        if require_sibling_sweep and sibling_parent_id and not self._node_proxy_sweep_completed(str(sibling_parent_id)):
            raise ValueError(f"Cannot expand search node before sibling proxy sweep completed: {parent_id}{self._proxy_sweep_blocker_summary(str(sibling_parent_id))}")

    def _prune_descendants_of(
        self,
        parent_id: str,
        *,
        parent_reason: Optional[str] = None,
        parent_status: str = "pruned",
    ) -> None:
        status_label = str(parent_status or "pruned").strip().lower()
        reason = f"parent_{status_label}:{parent_reason}" if parent_reason else f"parent_{status_label}"
        for node in list(self.tree["nodes"].values()):
            if not self._is_descendant_of(node, parent_id):
                continue
            status = str(node.get("status") or "")
            if status in {"stopped", "terminal", "hard_pruned", "pruned", "redesign_failed", "failed"}:
                continue
            node["status"] = "pruned"
            node["decision"] = node.get("decision") or "prune"
            node["prune_reason"] = reason
            node["updated_at"] = _now()
            node["pending_training_actions"] = []

    def _has_blocked_ancestor(self, node: Dict[str, Any]) -> bool:
        parent_id = node.get("parent_id")
        seen: set[str] = set()
        while parent_id:
            parent_key = str(parent_id)
            if parent_key in seen:
                return True
            seen.add(parent_key)
            parent = self.tree["nodes"].get(parent_id) or self.tree["nodes"].get(parent_key)
            if not parent:
                return False
            if str(parent.get("status") or "") in BLOCKED_PARENT_STATUSES:
                return True
            parent_id = parent.get("parent_id")
        return False

    def _is_descendant_of(self, node: Dict[str, Any], ancestor_id: str) -> bool:
        parent_id = node.get("parent_id")
        seen: set[str] = set()
        ancestor_key = str(ancestor_id)
        while parent_id:
            parent_key = str(parent_id)
            if parent_key in seen:
                return False
            seen.add(parent_key)
            if parent_key == ancestor_key:
                return True
            parent = self.tree["nodes"].get(parent_id) or self.tree["nodes"].get(parent_key)
            if not parent:
                return False
            parent_id = parent.get("parent_id")
        return False

    def _children_of(
        self,
        parent_id: str,
        node_types: Optional[set[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Return architecture child nodes for *parent_id*.

        Defaults to hypothesis and redesign nodes — the only types that
        participate in the proxy-sweep / UCB1 exploration cycle.
        """
        if node_types is None:
            node_types = {"architecture_hypothesis", "architecture_redesign"}
        return [
            node
            for node in self.tree["nodes"].values()
            if node.get("parent_id") == parent_id
            and str(node.get("node_type") or "") in node_types
        ]

    def _node_proxy_sweep_completed(
        self,
        parent_id: str,
        *,
        node_types: Optional[set[str]] = None,
        require_all: bool = True,
    ) -> bool:
        """Return whether children of *parent_id* have proxy or terminal evidence.

        When *require_all* is True (default), every child must have a
        sweep-complete status.  When False, a majority threshold is used
        (``min(3, len(children)//2 + 1)``), matching the CLAUDE.md spec
        for the root proxy sweep.
        """
        children = self._children_of(parent_id, node_types=node_types)
        if not children:
            return True
        sweep_complete_count = sum(
            1 for child in children
            if str(child.get("status") or "") in ROOT_SWEEP_COMPLETE_STATUSES
        )
        if require_all:
            return sweep_complete_count == len(children)
        # Majority threshold: at least min(3, ceil(N/2)) children must have
        # proxy or terminal evidence before deeper expansion is permitted.
        threshold = min(3, len(children) // 2 + 1)
        return sweep_complete_count >= threshold

    def _root_architecture_hypothesis_nodes(self) -> List[Dict[str, Any]]:
        return self._children_of(self.tree.get("root_id", "root"), node_types={"architecture_hypothesis"})

    def save(self) -> Path:
        """Persist the current tree."""
        self.tree["root_proxy_sweep_completed"] = self.root_proxy_sweep_completed()
        self.tree_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.tree_path.with_suffix(self.tree_path.suffix + ".tmp")
        temp_path.write_text(json.dumps(self.tree, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_path.replace(self.tree_path)
        return self.tree_path

    def to_bandit_state(self) -> BanditSearchState:
        """Convert non-root search nodes into a lightweight bandit state."""
        bandit = BanditSearchState()
        for node in self.tree["nodes"].values():
            node_id = node.get("node_id")
            if not node_id or node_id == self.tree.get("root_id"):
                continue
            status = str(node.get("status") or "").strip().lower()
            if status in EXHAUSTED_PARENT_STATUSES or _is_negative_node(node) or self._has_blocked_ancestor(node):
                continue
            metadata = {
                "node_id": node_id,
                "path_id": node.get("path_id"),
                "iteration": node.get("iteration"),
                "action": node.get("action_from_parent") or {},
            }
            value_score = node.get("value_score")
            visit_count = int(node.get("visit_count") or 0)
            if value_score is None or visit_count <= 0:
                bandit.register_arm(str(node_id), metadata=metadata)
                continue
            for _ in range(visit_count):
                bandit.update_arm(str(node_id), reward=float(value_score), metadata=metadata)
        return bandit

    def _load_or_create(self) -> Dict[str, Any]:
        if self.tree_path.exists():
            tree = json.loads(self.tree_path.read_text(encoding="utf-8"))
            owner = tree.get("task_id")
            if owner and owner != self.task_id:
                raise TaskWorkspaceOwnershipError(
                    f"Search tree belongs to {owner}, not {self.task_id}: {self.tree_path}"
                )
            return tree
        now = _now()
        return {
            "schema_version": 1,
            "task_id": self.task_id,
            "root_id": "root",
            "active_node_id": None,
            "best_node_id": None,
            "best_metric_node_id": None,
            "best_value_node_id": None,
            "nodes": {},
            "created_at": now,
            "updated_at": now,
        }

    def _total_visit_count(self) -> int:
        return sum(int(node.get("visit_count") or 0) for node in self.tree["nodes"].values())

    def _best_node_id(self) -> Optional[str]:
        return self._best_metric_node_id() or self._best_value_node_id() or self.tree.get("best_node_id")

    def _best_value_node_id(self) -> Optional[str]:
        evaluated = [
            node for node in self.tree["nodes"].values()
            if node.get("value_score") is not None
            and node.get("node_id") != self.tree.get("root_id")
            and not _is_negative_node(node)
            and _node_has_valid_evaluation(node)
            and _node_nse(node) is not None
        ]
        if not evaluated:
            return self._existing_positive_node_id(
                "best_value_node_id",
                "best_node_id",
                require_value=True,
                require_metric=True,
            )
        # Prefer full-evaluated nodes over proxy-level nodes when value
        # scores are close.  Proxy nodes can have inflated value_scores
        # because their training curves are still improving and physics
        # defaults to neutral, while a full_run node with better NSE may
        # have a lower composite score due to a recognised plateau.
        def _ranking_key(node: Dict[str, Any]) -> tuple[int, float]:
            stage_rank = _status_stage_rank(node.get("status"))
            value = float(node.get("value_score") or 0.0)
            # Primary sort: stage rank (higher = more evidence)
            # Secondary sort: value score within the same stage
            return (stage_rank, value)
        return max(evaluated, key=_ranking_key)["node_id"]

    def _best_metric_node_id(self) -> Optional[str]:
        full_candidates = [
            node for node in self.tree["nodes"].values()
            if node.get("node_id") != self.tree.get("root_id")
            and not _is_negative_node(node)
            and _node_has_valid_evaluation(node)
            and _is_full_evidence(
                status=node.get("status"),
                run_level=node.get("run_level"),
                budget_stage=node.get("budget_stage"),
            )
            and _node_nse(node) is not None
        ]
        if full_candidates:
            return max(
                full_candidates,
                key=lambda node: (
                    _node_nse(node) if _node_nse(node) is not None else float("-inf"),
                    float(node.get("value_score") or 0.0),
                ),
            )["node_id"]
        metric_candidates = [
            node for node in self.tree["nodes"].values()
            if node.get("node_id") != self.tree.get("root_id")
            and not _is_negative_node(node)
            and _node_has_valid_evaluation(node)
            and _node_nse(node) is not None
        ]
        if not metric_candidates:
            return self._existing_positive_node_id("best_metric_node_id", "best_node_id", require_metric=True)
        return max(
            metric_candidates,
            key=lambda node: (
                _node_nse(node) if _node_nse(node) is not None else float("-inf"),
                _status_stage_rank(node.get("status")),
                float(node.get("value_score") or 0.0),
            ),
        )["node_id"]

    def _refresh_best_node_ids(self) -> None:
        best_value = self._best_value_node_id()
        best_metric = self._best_metric_node_id()
        self.tree["best_value_node_id"] = best_value
        self.tree["best_metric_node_id"] = best_metric
        self.tree["best_node_id"] = (
            best_metric
            or best_value
            or self._existing_positive_node_id("best_node_id", require_metric=True)
        )

    def _existing_positive_node_id(
        self,
        *keys: str,
        require_value: bool = False,
        require_metric: bool = False,
    ) -> Optional[str]:
        nodes = self.tree.get("nodes") or {}
        for key in keys:
            node_id = self.tree.get(key)
            node = nodes.get(node_id)
            if not isinstance(node, dict) or _is_negative_node(node):
                continue
            if node.get("node_id") == self.tree.get("root_id"):
                continue
            if require_value and node.get("value_score") is None:
                continue
            if require_metric and _node_nse(node) is None:
                continue
            if require_metric and not _node_has_valid_evaluation(node):
                continue
            return str(node_id)
        return None


def _now() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def _status_stage_rank(status: Any) -> int:
    return int(_EVALUATION_STAGE_RANK.get(str(status or "").strip(), 0))


def _is_full_evidence(*, status: Any = None, run_level: Any = None, budget_stage: Any = None) -> bool:
    status_text = str(status or "").strip().lower()
    run_text = str(run_level or "").strip().lower()
    stage_text = str(budget_stage or "").strip().lower()
    return status_text in {"full_evaluated", "fine_tuned"} or run_text == "full_run" or stage_text == "full_run"


def _is_negative_node(node: Dict[str, Any]) -> bool:
    status = str(node.get("status") or "").strip().lower()
    decision = str(node.get("decision") or "").strip().lower()
    return status in PRUNED_PARENT_STATUSES or decision in {"prune", "stop", "abort"}


def _metric_nse(metrics: Dict[str, Any]) -> Optional[float]:
    if not isinstance(metrics, dict):
        return None
    try:
        value = float(metrics.get("NSE"))
    except (TypeError, ValueError):
        return None
    return value if value == value and value not in {float("inf"), float("-inf")} else None


def _training_attempt_rank(attempt: Dict[str, Any]) -> tuple[float, float, float]:
    metrics = attempt.get("metrics") if isinstance(attempt.get("metrics"), dict) else {}

    def finite_metric(*names: str, default: float) -> float:
        for name in names:
            try:
                value = float(metrics.get(name))
            except (TypeError, ValueError):
                continue
            if value == value and value not in {float("inf"), float("-inf")}:
                return value
        return default

    nse = finite_metric("NSE", "nse", default=float("-inf"))
    kge = finite_metric("KGE", "kge", default=float("-inf"))
    absolute_bias = abs(finite_metric("PBIAS", "pbias", "Bias", "bias", default=float("inf")))
    return nse, kge, -absolute_bias


def _node_has_valid_evaluation(node: Dict[str, Any]) -> bool:
    status = str(node.get("status") or "").strip().lower()
    return status == "evaluated" or _status_stage_rank(status) > 0


def _node_nse(node: Dict[str, Any]) -> Optional[float]:
    metrics = node.get("metric_snapshot") if isinstance(node.get("metric_snapshot"), dict) else {}
    value = _metric_nse(metrics)
    if value is not None:
        return value
    best_metrics = node.get("best_metric_snapshot") if isinstance(node.get("best_metric_snapshot"), dict) else {}
    return _metric_nse(best_metrics)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip().lower()).strip("_")
    return slug or "hypothesis"


def _node_type_for_action(action: Dict[str, Any]) -> str:
    effect = str((action or {}).get("tree_effect") or "").strip().lower()
    if effect == "update_current_node":
        return "training_update"
    if effect == "create_child_node":
        return "architecture_redesign"
    if effect == "terminal":
        return "terminal_action"
    return "search_action"


def _ucb_priority_key(node: Dict[str, Any]) -> float:
    """Sort key for UCB1-based active node selection."""
    return float(node.get("search_priority") or 0.0)


def _architecture_signature(architecture: Any) -> str:
    """Return a compact, comparable signature for an architecture dict.

    Returns an empty string for None / non-dict inputs so that the
    root node (which has no architecture) is never flagged as duplicate.
    """
    if not isinstance(architecture, dict):
        return ""
    graph_hash = architecture_graph_hash(architecture)
    if graph_hash:
        return "hydrograph_" + graph_hash
    arch = architecture
    dd = arch.get("data_driven_model") if isinstance(arch.get("data_driven_model"), dict) else {}
    cm = arch.get("conceptual_model") if isinstance(arch.get("conceptual_model"), dict) else {}
    coupling = arch.get("coupling") if isinstance(arch.get("coupling"), dict) else {}
    physics_raw = arch.get("physics_module")
    physics = physics_raw if isinstance(physics_raw, dict) else {}
    physics_module = str(
        physics.get("module_type")
        or arch.get("physics_module_type")
        or (physics_raw if not isinstance(physics_raw, dict) else "")
        or ""
    )
    coupling_object = str(coupling.get("object") or arch.get("coupling_object") or "")
    coupling_constraint = str(coupling.get("constraint_type") or arch.get("coupling_constraint_type") or "")
    try:
        from hydroautoscientist.domain.architecture_semantics import physics_formula_token

        physics_formula = physics_formula_token(physics_module, coupling_object, coupling_constraint)
    except Exception:  # pragma: no cover - duplicate checks should stay best-effort.
        physics_formula = physics_module
    parts = [
        str(arch.get("architecture_type") or arch.get("architecture_family") or ""),
        str(dd.get("model_type") or arch.get("data_driven_backbone") or ""),
        str(cm.get("model_type") or arch.get("conceptual_module") or ""),
        physics_module,
        physics_formula,
        str(coupling.get("strategy") or arch.get("coupling_strategy") or ""),
        str(coupling.get("level") or arch.get("coupling_level") or ""),
        coupling_object,
        coupling_constraint,
    ]
    return "|".join(p.strip().lower() for p in parts)


def _sig_present(value: Any) -> bool:
    return str(value or "").strip().lower() not in {"", "none", "null"}


def _architecture_identity_complete(architecture: Any) -> bool:
    signature = _architecture_signature(architecture)
    if not signature:
        return False
    parts = signature.split("|")
    parts.extend([""] * max(0, 9 - len(parts)))
    family, data_driven, conceptual, physics_module, physics_formula, coupling_strategy, *_ = parts
    data_driven_ok = _sig_present(data_driven)
    conceptual_ok = _sig_present(conceptual)
    physics_ok = _sig_present(physics_module) or _sig_present(physics_formula)
    coupling_ok = _sig_present(coupling_strategy)
    if family == "pure_data_driven":
        return data_driven_ok
    if family == "pure_conceptual":
        return conceptual_ok
    if family == "hybrid":
        return data_driven_ok and conceptual_ok and coupling_ok
    if family == "physics_guided":
        return data_driven_ok and physics_ok and coupling_ok
    return data_driven_ok and (conceptual_ok or physics_ok or coupling_ok)


def _find_existing_architecture_node(
    tree: Dict[str, Any],
    architecture: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    sig = _architecture_signature(architecture)
    if not sig or not _architecture_identity_complete(architecture):
        return None
    for node in tree.get("nodes", {}).values():
        if not isinstance(node, dict):
            continue
        node_architecture = node.get("architecture")
        if not _architecture_identity_complete(node_architecture):
            continue
        if _architecture_signature(node_architecture) == sig:
            return node
    return None


def _record_duplicate_architecture_hypothesis(
    existing_node: Dict[str, Any],
    *,
    hypothesis: Dict[str, Any],
    iteration: int,
    state_id: str,
    architecture_signature: str,
    architecture_display_name: str,
) -> None:
    attempts = list(existing_node.get("duplicate_hypothesis_attempts") or [])
    attempts.append(
        {
            "hypothesis_id": hypothesis.get("hypothesis_id") or hypothesis.get("action_id"),
            "tree_hypothesis_id": hypothesis.get("tree_hypothesis_id"),
            "iteration": iteration,
            "state_id": state_id,
            "architecture_signature": architecture_signature,
            "architecture_display_name": architecture_display_name,
            "policy_prior": hypothesis.get("policy_prior"),
            "description": hypothesis.get("description") or hypothesis.get("rationale"),
            "reason": "duplicate_architecture_signature",
            "existing_node_id": existing_node.get("node_id"),
        }
    )
    existing_node["duplicate_hypothesis_attempts"] = attempts
    existing_node["duplicate_hypothesis_count"] = len(attempts)
    hypothesis_info = existing_node.get("hypothesis")
    if isinstance(hypothesis_info, dict):
        hypothesis_info["duplicate_hypothesis_count"] = len(attempts)
    existing_node["updated_at"] = _now()

def _architecture_display_metadata(architecture: Any) -> Dict[str, str]:
    """Return tree-facing architecture labels derived from structured fields."""
    if not isinstance(architecture, dict):
        return {"architecture_signature": "", "architecture_display_name": ""}
    arch = architecture.get("architecture") if isinstance(architecture.get("architecture"), dict) else architecture
    arch = arch if isinstance(arch, dict) else {}
    data_driven = arch.get("data_driven_model") if isinstance(arch.get("data_driven_model"), dict) else {}
    conceptual = arch.get("conceptual_model") if isinstance(arch.get("conceptual_model"), dict) else {}
    physics = arch.get("physics_module") if isinstance(arch.get("physics_module"), dict) else {}
    coupling = arch.get("coupling") if isinstance(arch.get("coupling"), dict) else {}
    try:
        from hydroautoscientist.domain.architecture_semantics import (
            canonical_component_token,
            component_identity,
            physics_formula_token,
        )

        data_driven_backbone = canonical_component_token(
            arch.get("data_driven_backbone") or data_driven.get("model_type") or "none"
        ) or "none"
        conceptual_module = canonical_component_token(
            arch.get("conceptual_module") or conceptual.get("model_type") or "none"
        ) or "none"
        coupling_strategy = canonical_component_token(
            arch.get("coupling_strategy") or coupling.get("strategy") or "none"
        ) or "none"
        physics_module = component_identity(
            arch.get("physics_module_type") or physics or arch.get("physics_module"),
            "module_type",
            "model_type",
            "physics_module",
            "physics_module_type",
        )
        coupling_object = component_identity(
            arch.get("coupling_object") or coupling.get("object"),
            "object",
            "coupling_object",
        )
        coupling_constraint_type = component_identity(
            arch.get("coupling_constraint_type") or arch.get("constraint_type") or coupling.get("constraint_type"),
            "constraint_type",
            "coupling_constraint_type",
        )
        physics_formula = canonical_component_token(
            arch.get("physics_formula") or physics_formula_token(physics_module, coupling_object, coupling_constraint_type) or "none"
        ) or "none"
    except Exception:  # pragma: no cover - metadata should remain best-effort.
        data_driven_backbone = str(arch.get("data_driven_backbone") or data_driven.get("model_type") or "none").strip().lower()
        conceptual_module = str(arch.get("conceptual_module") or conceptual.get("model_type") or "none").strip().lower()
        coupling_strategy = str(arch.get("coupling_strategy") or coupling.get("strategy") or "none").strip().lower()
        physics_formula = str(arch.get("physics_formula") or "none").strip().lower()
    display_values = [data_driven_backbone, conceptual_module, physics_formula, coupling_strategy]
    architecture_display_name = "" if not any(value and value != "none" for value in display_values) else "_".join(
        value for value in display_values if value
    )
    return {
        "architecture_signature": _architecture_signature(arch),
        "architecture_display_name": architecture_display_name,
    }


def _architecture_exists_under_parent(
    tree: Dict[str, Any],
    parent_id: str,
    architecture: Dict[str, Any],
) -> bool:
    """Check whether *architecture* already exists among siblings."""
    sig = _architecture_signature(architecture)
    if not sig or not _architecture_identity_complete(architecture):
        return False
    for node in tree.get("nodes", {}).values():
        if not isinstance(node, dict):
            continue
        if node.get("parent_id") != parent_id:
            continue
        node_architecture = node.get("architecture")
        if _architecture_identity_complete(node_architecture) and _architecture_signature(node_architecture) == sig:
            return True
    return False


def _normalize_conceptual_name(architecture: Dict[str, Any]) -> Dict[str, Any]:
    """Canonicalise conceptual model names in *architecture* in-place.

    Planner LLM outputs may use shorthand like ``dxaj`` or ``diff_xaj``
    that need to be normalised to ``differentiable_xaj`` for consistent
    search-tree display and fingerprint matching.
    """
    from hydroautoscientist.domain.architecture_semantics import canonical_component_token

    # Handle nested dict: conceptual_model.model_type
    conceptual = architecture.get("conceptual_model")
    if isinstance(conceptual, dict) and "model_type" in conceptual:
        raw = str(conceptual.get("model_type") or "")
        normalised = canonical_component_token(raw)
        if normalised:
            conceptual["model_type"] = normalised

    # Handle flat string: conceptual_module
    if "conceptual_module" in architecture:
        raw = str(architecture.get("conceptual_module") or "")
        normalised = canonical_component_token(raw)
        if normalised:
            architecture["conceptual_module"] = normalised

    return architecture


def _clamp01(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, numeric))
